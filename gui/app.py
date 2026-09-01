#!/usr/bin/env python3
"""Noor Stage 6 — Visual Prosthesis Dashboard (web GUI).

A self-contained, zero-dependency web dashboard that drives the full
Noor pipeline:

    Camera image → Optics → Cone mosaic → mRGC encoding
    → Spike generation → Electrode mapping → Stimulation patterns

and visualizes every stage side-by-side with an interactive electrode
heat map, parameter tuning, and stimuli export (JSON/CSV for implant
firmware).

Why a web dashboard?  Noor runs on a headless server; a browser UI is the
least-friction way to access it from anywhere (e.g. over Tailscale) with no
desktop GUI stack.  Backend = Python stdlib ``http.server`` only (no Flask,
no GUI toolkit) — matplotlib renders the figures server-side.

Performance note
----------------
Building a full, surround-validated mosaic (stage 3) is *expensive* (on the
order of minutes for even a small patch).  Two strategies keep the UI usable:

  * **Pipelines are cached** keyed by every mosaic-affecting parameter, so a
    config is built once and every subsequent run is fast.
  * **Fast-preview mode** (`do_stage3=False`) builds center-connectivity only,
    in seconds, for interactive exploration.  The full validated surround model
    is available behind a toggle (built in the background with progress).

Run:
    python gui/app.py --host 0.0.0.0 --port 8777
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Import Noor (works when run from repo root or via pip install -e .)
# ---------------------------------------------------------------------------
try:
    import noor
except ImportError:  # pragma: no cover
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import noor

from noor.electrode import PRESETS


# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

class PipelineManager:
    """Build & cache VisualProsthesisPipeline objects by config key.

    A pipeline's mosaic is expensive to build, so we cache it keyed by every
    mosaic-affecting parameter.  Builds run in a background thread so the HTTP
    layer never blocks.
    """

    def __init__(self):
        self._cache = {}        # key -> pipeline (ready)
        self._pending = {}      # key -> dict(status, stage, started, error, pipeline)
        self._lock = threading.Lock()
        self._next_job = None   # optional forced build handled through pending

    def config_key(self, cfg: dict) -> str:
        parts = (
            cfg.get("extent_w", 0.3), cfg.get("extent_h", 0.3),
            cfg.get("center_x", 0.0), cfg.get("center_y", 0.0),
            cfg.get("phi", 0.5), cfg.get("seed", 7),
            cfg.get("array", "cortivis"), cfg.get("mapping", "nearest"),
            bool(cfg.get("do_stage3", False)),
        )
        return "|".join(str(round(float(p), 4)) if isinstance(p, (int, float)) else str(p)
                        for p in parts)

    def status(self, key: str) -> dict | None:
        if key in self._cache:
            return {"state": "ready", "key": key}
        with self._lock:
            p = self._pending.get(key)
        if p:
            return {
                "state": p["state"], "stage": p.get("stage"),
                "started": p.get("started"), "error": p.get("error"), "key": key,
            }
        return {"state": "absent", "key": key}

    def get(self, key: str):
        if key in self._cache:
            return self._cache[key]
        return None

    def build(self, cfg: dict) -> str:
        """Ensure a pipeline for `cfg` exists.  Builds in background if needed.

        Returns the config key.  Non-blocking.
        """
        key = self.config_key(cfg)
        if key in self._cache or key in self._pending:
            return key

        with self._lock:
            if key not in self._pending:
                self._pending[key] = {
                    "state": "building", "stage": "queued",
                    "started": time.time(), "error": None, "pipeline": None,
                }
        t = threading.Thread(target=self._worker, args=(cfg, key), daemon=True)
        t.start()
        return key

    def _worker(self, cfg: dict, key: str):
        try:
            self._update(key, "building", "Mosaic  (cone + RGC lattice)")
            array = cfg["array"]
            if array not in PRESETS:
                raise ValueError(f"unknown array {array!r}")
            vp = noor.VisualProsthesisPipeline(
                extent_deg=(cfg.get("extent_w", 0.3), cfg.get("extent_h", 0.3)),
                center_deg=(cfg.get("center_x", 0.0), cfg.get("center_y", 0.0)),
                array=array,
                mapping_method=cfg.get("mapping", "nearest"),
                phi=cfg.get("phi", 0.5),
                seed=cfg.get("seed", 7),
                do_stage3=bool(cfg.get("do_stage3", False)),
            )
            self._cache[key] = vp
            self._update(key, "ready", "ready", pipeline=None)
        except Exception:
            self._update(key, "error", "failed", error=traceback.format_exc())

    def _update(self, key, state, stage=None, error=None, pipeline=None):
        with self._lock:
            p = self._pending.get(key)
            if p:
                p.update(state=state, stage=stage, error=error, pipeline=pipeline)
            if state == "ready":
                self._pending.pop(key, None)

    def summary(self):
        return {
            "cached": len(self._cache),
            "pending": {k: v["state"] for k, v in self._pending.items()},
        }


class ResultStore:
    """Store the latest computed run results (figures + summary + exports)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.current = None          # dict of the last successful run
        self.last_job_id = None
        self.exported = {}           # filename -> path

    def store(self, job_id, result: dict):
        with self._lock:
            self.last_job_id = job_id
            self.current = result

    def register_export(self, filename: str, path: str):
        with self._lock:
            self.exported[filename] = path


MANAGER = PipelineManager()
RESULTS = ResultStore()
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DOWNLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloads")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Image helpers (sample stimulus + figure rendering)
# ---------------------------------------------------------------------------

def make_sample_image(px: int = 96, grating_cycles: float = 6.0,
                      crt=0.6) -> np.ndarray:
    """Generate a grayscale grating with a bright disc — a clear spatial
    structure for visualizing the retinal response."""
    y, x = np.mgrid[0:px, 0:px]
    # normalize to [-1, 1]
    xn = (x - px / 2) / (px / 2)
    yn = (y - px / 2) / (px / 2)
    r = np.sqrt(xn ** 2 + yn ** 2)
    grating = 0.5 + 0.5 * np.sin(2 * np.pi * grating_cycles * xn)
    disc = r < 0.45
    img = grating.copy()
    img[disc] = 0.5 + crt * 0.5 * np.sin(2 * np.pi * grating_cycles * xn[disc] * 0.5)
    # tint with slight color so L/M/S cones respond differently
    rgb = np.stack([img, np.roll(img, 1, axis=1), np.roll(img, -1, axis=1)], axis=-1)
    rgb = np.clip(rgb, 0, 1)
    return rgb


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=96, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


_COLORS = {"L": "#e23b3b", "M": "#3b9e3b", "S": "#2f6fd6"}


def render_result(vp, res, image, show_type_color=True) -> dict:
    """Render every stage into base64 PNGs."""
    figs = {}
    mosaic = vp.mosaic
    cone = mosaic.cone_mosaic

    # --- input image ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.imshow(np.clip(image, 0, 1))
    ax.set_title("Input image")
    ax.axis("off")
    figs["input"] = fig_to_b64(fig)

    # --- cone mosaic (types colored) -----------------------------------
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    pos = cone.positions
    types = cone.types
    for t in ("L", "M", "S"):
        m = types == t
        if m.any():
            ax.scatter(pos[m, 0], pos[m, 1], s=1.5, c=_COLORS[t],
                       label=t, alpha=0.7, linewidths=0)
    ax.set_title(f"Cone mosaic ({cone.n_cones})")
    ax.legend(markerscale=2, fontsize=6, loc="upper right")
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    figs["cones"] = fig_to_b64(fig)

    # --- cone excitation -------------------------------------------------
    exc = res.cone_excitation if res.cone_excitation is not None else \
        np.zeros(cone.n_cones)
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=exc, s=2, cmap="viridis",
                    linewidths=0)
    ax.set_title("Cone excitation")
    ax.axis("off")
    plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    figs["cone_exc"] = fig_to_b64(fig)

    # --- mRGC response ----------------------------------------------------
    resp = res.mrgc_response if res.mrgc_response is not None else \
        np.zeros(mosaic.n_cells)
    lpos = mosaic.lattice.positions
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    vmax = np.percentile(np.abs(resp), 98) + 1e-9
    sc = ax.scatter(lpos[:, 0], lpos[:, 1], c=resp, s=3, cmap="RdBu_r",
                    vmin=-vmax, vmax=vmax, linewidths=0)
    ax.set_title(f"mRGC response ({mosaic.n_cells})")
    ax.axis("off")
    plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    figs["mrgc"] = fig_to_b64(fig)

    # --- spike rate histogram -------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    if res.spike_train is not None:
        tc, rate = res.spike_train.rate_histogram(bin_ms=max(2.0, res.duration_ms / 20))
        ax.plot(tc, rate, lw=1.8)
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("pop. rate (Hz)")
    ax.set_title("Population spike rate")
    fig.tight_layout()
    figs["spikes"] = fig_to_b64(fig)

    # --- electrode activation --------------------------------------------
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    epos = vp.array.positions_um
    current = np.zeros(vp.array.n_electrodes)
    if res.stim_patterns:
        last = res.stim_patterns[-1]
        for e in last.electrodes:
            current[e.electrode_idx] = e.current_uA
    cmax = current.max() if current.max() > 0 else 1.0
    sizes = 8 + 50 * (current / cmax)
    sc = ax.scatter(epos[:, 0], epos[:, 1], s=sizes, c=current, cmap="hot",
                    vmin=0, vmax=cmax, linewidths=0.3, edgecolor="k")
    ax.set_title(f"Electrode activation — {vp.array.name}")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_aspect("equal", adjustable="box")
    plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="µA")
    figs["electrode"] = fig_to_b64(fig)

    # --- electrode detail list (for clicking) ----------------------------
    electrodes = []
    for e_idx in range(vp.array.n_electrodes):
        cells = vp.mapping.electrode_cells(e_idx)
        electrodes.append({
            "idx": e_idx,
            "x_um": float(epos[e_idx, 0]),
            "y_um": float(epos[e_idx, 1]),
            "cells": len(cells),
            "current_uA": float(current[e_idx]),
            "sample_cells": [int(c) for c in list(cells)[:6]],
        })

    return {"figures": figs, "electrodes": electrodes, "current_peak_uA": float(cmax)}


# ---------------------------------------------------------------------------
# Stimulus export
# ---------------------------------------------------------------------------

def export_stim(vp, res, fmt: str) -> str:
    """Export stimulation patterns to the downloads dir; returns filename.

    Old export files are pruned so the downloads dir stays small (keeps the
    most recent 40 files across formats).
    """
    fname = f"stim_{int(time.time())}.{fmt}"
    path = os.path.join(DOWNLOAD_DIR, fname)
    if fmt == "json":
        res.export_json(path)
    elif fmt == "csv":
        res.export_csv(path)
    else:
        raise ValueError(f"unknown format {fmt}")
    RESULTS.register_export(fname, path)
    _prune_downloads(keep=40)
    return fname


def _prune_downloads(keep: int = 40):
    """Delete the oldest exported stim_* files beyond `keep`."""
    try:
        files = sorted(
            (f for f in os.listdir(DOWNLOAD_DIR) if f.startswith("stim_")),
            key=lambda f: os.path.getmtime(os.path.join(DOWNLOAD_DIR, f)),
            reverse=True,
        )
        for f in files[keep:]:
            try:
                os.remove(os.path.join(DOWNLOAD_DIR, f))
                RESULTS.exported.pop(f, None)
            except OSError:
                pass
    except OSError:
        pass


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class NoorHandler(BaseHTTPRequestHandler):
    server_version = "NoorGUI/1.0"

    # ---- helpers ----------------------------------------------------------
    def _json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {"raw": raw}
        return {}

    def _serve_static(self, path):
        rel = path.lstrip("/")
        fp = os.path.normpath(os.path.join(STATIC_DIR, rel))
        if not fp.startswith(STATIC_DIR) or not os.path.isfile(fp):
            self.send_error(404)
            return
        ctype = {
            ".html": "text/html", ".js": "application/javascript",
            ".css": "text/css", ".png": "image/png", ".svg": "image/svg+xml",
        }.get(os.path.splitext(fp)[1], "application/octet-stream")
        with open(fp, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_download(self, path):
        fname = path.rsplit("/", 1)[-1]
        fp = RESULTS.exported.get(fname)
        if not fp or not os.path.isfile(fp):
            self.send_error(404)
            return
        with open(fp, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # ---- routes -----------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self._serve_static("index.html")
        if path.startswith("/static/"):
            return self._serve_static(path[len("/static/"):])
        if path.startswith("/downloads/"):
            return self._serve_download(path)
        if path == "/api/meta":
            return self._json({
                "version": noor.__version__,
                "arrays": {k: {
                    "name": v.name, "n": v.n_electrodes, "pitch_um": v.pitch_um,
                    "geometry": v.geometry, "max_uA": v.max_current_uA,
                    "min_uA": v.min_current_uA,
                } for k, v in PRESETS.items()},
                "download_dir": DOWNLOAD_DIR,
            })
        if path == "/api/status":
            q = parse_qs(parsed.query)
            key = q.get("key", [None])[0]
            if key:
                return self._json(MANAGER.status(key))
            return self._json({"manager": MANAGER.summary(),
                               "has_result": RESULTS.current is not None})
        if path == "/api/result":
            if not RESULTS.current:
                return self._json({"error": "no result yet"}, 404)
            # strip non-serializable working objects (vp/res) kept for export
            clean = {k: v for k, v in RESULTS.current.items()
                     if k not in ("vp", "res")}
            return self._json(clean)
        return self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_body()

        if path == "/api/build":
            key = MANAGER.build(body.get("config", {}))
            return self._json({"key": key, "status": MANAGER.status(key)})

        if path == "/api/run":
            cfg = body.get("config", {})
            key = MANAGER.build(cfg)   # ensure mosaic (async)
            img = body.get("image")
            if img:
                img = _decode_image(img, cfg.get("px", 96))
            else:
                img = make_sample_image(px=cfg.get("px", 96),
                                        grating_cycles=cfg.get("grating", 6.0))
            params = {
                "duration_ms": cfg.get("duration_ms", 60.0),
                "dt_ms": cfg.get("dt_ms", 1.0),
                "spike_model": cfg.get("spike_model", "poisson"),
                "current_scale": cfg.get("current_scale", 1.0),
            }
            job_id = str(uuid.uuid4())[:8]
            t = threading.Thread(target=_run_job, args=(job_id, key, cfg, img, params),
                                 daemon=True)
            t.start()
            return self._json({"job_id": job_id, "key": key,
                               "status": MANAGER.status(key)})

        if path == "/api/export":
            fmt = body.get("fmt", "json")
            if not RESULTS.current or "vp" not in RESULTS.current:
                return self._json({"error": "run a pipeline first"}, 400)
            try:
                fname = export_stim(RESULTS.current["vp"], RESULTS.current["res"], fmt)
            except Exception as e:
                return self._json({"error": str(e)}, 500)
            return self._json({"file": fname, "url": f"/downloads/{fname}"})

        return self.send_error(404)

    def log_message(self, fmt, *args):
        return  # silence per-request logs


def _decode_image(img: dict, px: int) -> np.ndarray:
    """Decode a {data:<base64>} or {url:<...>} image upload to float [0,1] RGB."""
    from PIL import Image
    if "data" in img:
        raw = base64.b64decode(img["data"])
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    else:
        pil = Image.open(img["url"]).convert("RGB")
    pil = pil.resize((px, px))
    return np.asarray(pil, dtype=float) / 255.0


def _run_job(job_id, key, cfg, img, params):
    """Wait for the mosaic build (if not ready), run the fast pipeline, render."""
    # poll for mosaic readiness (it may already be cached)
    deadline = time.time() + 3600
    while True:
        if MANAGER.get(key) is not None:
            break
        st = MANAGER.status(key)
        if st and st.get("state") == "error":
            RESULTS.store(job_id, {"error": st.get("error"), "job_id": job_id})
            return
        if time.time() > deadline:
            RESULTS.store(job_id, {"error": "mosaic build timed out", "job_id": job_id})
            return
        time.sleep(1.0)

    vp = MANAGER.get(key)
    try:
        t0 = time.time()
        res = vp.run(img, **params)
        rendered = render_result(vp, res, img)
        summary = vp.summary()
        summary["run_time_s"] = round(time.time() - t0, 2)
        summary["mapping_method"] = vp.mapping_method
        # nail down details for front-end summary
        summary["spikes"] = {
            "n_cells": res.spike_train.n_cells if res.spike_train else 0,
            "duration_ms": res.duration_ms,
        }
        payload = {
            "job_id": job_id,
            "key": key,
            "summary": summary,
            "figures": rendered["figures"],
            "electrodes": rendered["electrodes"],
            "current_peak_uA": rendered["current_peak_uA"],
            "available_exports": ["json", "csv"],
            "vp": vp,          # kept in-memory for export (not serialized)
            "res": res,
        }
        RESULTS.store(job_id, payload)
    except Exception:
        RESULTS.store(job_id, {"error": traceback.format_exc(), "job_id": job_id})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None, warm: bool = True):
    ap = argparse.ArgumentParser(description="Noor Stage 6 dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--no-warm", action="store_true",
                    help="skip background warm-up of the default preview mosaic")
    args = ap.parse_args(argv)

    if warm and not args.no_warm:
        # warm cache with the default fast-preview config in background so the
        # first user run is instant
        default_cfg = dict(
            extent_w=1.2, extent_h=1.2, center_x=8.0, center_y=0.0,
            phi=0.5, seed=7, array="prima", mapping="nearest", do_stage3=False,
        )
        MANAGER.build(default_cfg)

    srv = ThreadingHTTPServer((args.host, args.port), NoorHandler)
    print(f"Noor dashboard → http://{args.host}:{args.port}")
    print(f"Build cache warming with default config: {MANAGER.config_key(default_cfg)}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
        srv.shutdown()


if __name__ == "__main__":
    main()
