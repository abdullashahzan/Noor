# Noor — Stage 6 Dashboard & API

The Stage 6 dashboard is a **zero-dependency web GUI** for the Noor pipeline.
It runs on the stdlib `http.server` + matplotlib (Agg, server-side PNG rendering),
so it works on headless / ARM boxes with **no flask, gradio, or tkinter**.

Flow: **Camera/Image → Cone excitation → mRGC response → Spike train → Electrode
current map**, all visualized side-by-side with live parameter tuning.

---

## Launch

```bash
# from the repo root (adds repo to sys.path):
python examples/gui_launch.py --host 127.0.0.1 --port 8777

# optional flags:
#   --no-warm   skip the background warm-up build of the default config
```

`examples/gui_launch.py` is a thin wrapper around `gui.main(argv)`.

Open `http://127.0.0.1:8777/` in a browser.

> **Warm-up / build cost.** The default config (1.2°×1.2° @ 8° eccentricity,
> PRIMA, fast preview) is built once at startup in the background (~20 s) and
> cached. A **full** ("validated") build with surround weights can take
> **minutes** — the dashboard shows a live "building…" status while it runs.

---

## HTTP API

All responses are JSON. Only the `image` field and file uploads carry binary data.

### `GET /` , `GET /index.html`
The dashboard SPA (HTML + CSS + JS).

### `GET /static/<file>`
Static assets (`style.css`, `app.js`).

### `GET /downloads/<file>`
Served exported JSON/CSV files written to `DOWNLOAD_DIR`.

### `GET /api/meta`
Version and the available electrode-array presets:

```json
{
  "version": "1.1.0",
  "arrays": {
    "prima":   {"name": "PRIMA-378", "n": 378, "pitch_um": 70.0,  "geometry": "hex", "max_uA": 120.0, "min_uA": 0.0},
    "orion":   {"name": "Orion-60",  "n": 60,  "pitch_um": 400.0, "geometry": "grid","max_uA": 120.0, "min_uA": 0.0},
    "cortivis":{"name": "CORTIVIS-96","n": 96, "pitch_um": 150.0, "geometry": "grid","max_uA": 120.0, "min_uA": 0.0}
  },
  "download_dir": "..."
}
```

### `GET /api/status[?key=<config_key>]`
Pipeline build state.
- With `key`: returns status of that config (`idle | building | ready | error`).
- Without: returns the global manager summary:
  ```json
  {"manager": {"cached": 1, "pending": {}}, "has_result": false}
  ```

### `POST /api/build`
Body: `{"config": {...}}`. Ensures the mosaic for `config` is (being) built.
Returns `{"key": <config_key>, "status": {...}}`.

### `POST /api/run`
Body:
```json
{
  "config": {
    "extent_w": 1.2, "extent_h": 1.2,
    "center_x": 8.0, "center_y": 0.0,
    "phi": 0.5, "seed": 7,
    "array": "prima", "mapping": "nearest", "do_stage3": false,
    "px": 96, "grating": 6.0
  },
  "image": "<optional base64 PNG>",   // omit for a generated grating stimulus
  "duration_ms": 60, "dt_ms": 1.0,
  "spike_model": "poisson", "current_scale": 1.0
}
```
Builds the mosaic (async, cached), runs the stimulus through the pipeline in a
background thread, and returns:
```json
{"job_id": "abc12345", "key": "1.2|1.2|8.0|0.0|0.5|7.0|prima|nearest|0.0",
 "status": {"state": "ready", "key": "..."}}
```
Use `GET /api/status?key=...` to poll until `ready`, then `GET /api/result`.

### `GET /api/result`
The most recent completed run:
```json
{
  "job_id": "...", "key": "...",
  "summary": {
    "mosaic":  {"n_cells": 1450, "n_cones": 3203, "extent_deg": [1.2,1.2], "center_deg": [8.0,0.0]},
    "array":   {"name": "PRIMA-378", "n_electrodes": 397, "pitch_um": 70.0, "geometry": "hex"},
    "mapping": {"method":"nearest","mapped_cells":1450,"total_cells":1450,"mapping_coverage":1.0,
                "active_electrodes":41,"electrodes_with_cells":41},
    "run_time_s": 0.82,
    "spikes":  {"n_cells":1450,"duration_ms":60}
  },
  "figures":   {"input":"<b64>","cones":"<b64>","cone_exc":"<b64>","mrgc":"<b64>","spikes":"<b64>","electrode":"<b64>"},
  "electrodes":[{"electrode":0,"x_um":0.0,"y_um":0.0,"current_uA":12.4,"n_cells":38}, ...],
  "current_peak_uA": 12.4,
  "available_exports": ["json","csv"]
}
```

### `POST /api/export`
Body: `{"fmt": "json" | "csv"}` (default `json`). Writes the latest result to
`DOWNLOAD_DIR` and returns:
```json
{"file": "stim_1788086907.json", "url": "/downloads/stim_1788086907.json"}
```
Fetch via `GET /downloads/<file>`.

---

## Library API

The GUI wraps the existing pipeline object.

```python
import noor

vp = noor.VisualProsthesisPipeline(
    extent_deg=(1.2, 1.2), center_deg=(8.0, 0.0),
    array="prima", mapping_method="nearest",
    phi=0.5, seed=7,
    do_stage3=False,          # True = full surround-validated build (slow)
)
summary = vp.summary()                       # stage-by-stage summary dict
img     = noor.make_sample_image(px=96, grating_cycles=6.0)   # stimulus
result  = vp.run(img, duration_ms=60.0, dt_ms=1.0,
                 spike_model="poisson", current_scale=1.0)
```
`result` exposes: `cone_excitation`, `cone_contrast`, `mrgc_response`,
`spike_trains`, `electrode_currents`, `electrode_map`, and figure-producing
helpers used by the dashboard.

Fidelity switch:
- `do_stage3=False` → **fast preview** (center-only build, ~20 s for defaults).
- `do_stage3=True` → **full validated** (adds surround weights; minutes).
