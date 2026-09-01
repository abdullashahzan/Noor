/* Noor Stage 6 dashboard frontend */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    meta: null,
    key: null,
    jobId: null,
    running: false,
    pollTimer: null,
    uploadedB64: null,
    hasResult: false,
  };
  const FIGURES = ["input", "cones", "cone_exc", "mrgc", "spikes", "electrode"];

  // -------------------------------------------------------------------------
  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
    if (!res.ok) {
      let txt = res.statusText;
      try { const j = await res.json(); txt = j.error || txt; } catch (_) {}
      throw new Error(txt);
    }
    return res.json();
  }

  function readConfig() {
    return {
      extent_w: parseFloat($("extent_w").value),
      extent_h: parseFloat($("extent_h").value),
      center_x: parseFloat($("center_x").value),
      center_y: parseFloat($("center_y").value),
      phi: parseFloat($("phi").value),
      seed: 7,
      array: $("array").value,
      mapping: $("mapping").value,
      do_stage3: $("fidelity").value === "full",
      duration_ms: parseFloat($("duration_ms").value),
      current_scale: parseFloat($("current_scale").value),
      spike_model: $("spike_model").value,
      px: parseInt($("px").value, 10) || 96,
      grating: parseFloat($("grating").value) || 6,
    };
  }

  // -------------------------------------------------------------------------
  function setChip(kind, text) {
    const chip = $("chip-build");
    chip.className = "chip chip-" + kind;
    chip.textContent = text;
  }

  function setStatus(text, cls) {
    const el = $("build-status");
    el.textContent = text;
    el.className = "build-status" + (cls ? " " + cls : "");
  }

  function showError(msg) {
    $("err").textContent = msg;
    console.error(msg);
  }

  // -------------------------------------------------------------------------
  async function pollBuild(key) {
    clearTimeout(state.pollTimer);
    try {
      const st = await api("/api/status?key=" + encodeURIComponent(key));
      if (st.state === "ready") {
        setChip("ready", "mosaic: ready (cached)");
        setStatus("Mosaic ready. Click Run (or it will run automatically).");
        return true;
      }
      if (st.state === "building") {
        setChip("building", "mosaic: building…");
        setStatus("Building mosaic: " + (st.stage || "…") +
                  (st.started ? " (" + Math.round((Date.now() / 1000 - st.started)) + "s)" : ""));
      } else if (st.state === "error") {
        setChip("error", "mosaic: error");
        setStatus(st.error || "build failed", "error");
        showError(st.error || "build failed");
        state.running = false;
        return false;
      } else if (st.state === "absent") {
        setChip("idle", "mosaic: not built");
        return false;
      }
      state.pollTimer = setTimeout(() => pollBuild(key), 800);
    } catch (e) {
      state.pollTimer = setTimeout(() => pollBuild(key), 1500);
    }
    return false;
  }

  // -------------------------------------------------------------------------
  async function runPipeline(auto = true) {
    if (state.running) return;
    state.running = true;
    $("run").disabled = true;
    $("export-json").disabled = true;
    $("export-csv").disabled = true;
    $("err").textContent = "";
    setStatus("Starting pipeline…", "working");
    setChip("building", "mosaic: queued");

    const cfg = readConfig();
    const body = { config: cfg };
    if (state.uploadedB64) body.image = { data: state.uploadedB64 };

    try {
      const r = await api("/api/run", { method: "POST", body: JSON.stringify(body) });
      state.key = r.key;
      state.jobId = r.job_id;
      if (!auto) setStatus("Pipeline started in background…", "working");
      await pollBuild(r.key);
      // poll for the async result
      pollResult();
    } catch (e) {
      showError("run error: " + e.message);
      state.running = false;
      $("run").disabled = false;
      setStatus("run failed", "error");
      setChip("error", "mosaic: error");
    }
  }

  function pollResult() {
    clearTimeout(state.pollTimer);
    setTimeout(async () => {
      try {
        const res = await api("/api/result");
        if (res.job_id !== state.jobId) {
          // a newer job superseded; keep waiting
          state.pollTimer = setTimeout(pollResult, 600);
          return;
        }
        if (res.error) {
          showError(res.error);
          state.running = false;
          $("run").disabled = false;
          setStatus("result error", "error");
          return;
        }
        renderResult(res);
        state.running = false;
        $("run").disabled = false;
        $("export-json").disabled = false;
        $("export-csv").disabled = false;
        setChip("ready", "mosaic: ready");
        setStatus("Done in " + (res.summary.run_time_s || 0) + "s.");
      } catch (e) {
        state.pollTimer = setTimeout(pollResult, 800);
      }
    }, 800);
  }

  function renderResult(res) {
    state.hasResult = true;
    $("summary").classList.remove("hidden");
    const s = res.summary;
    const elec = res.electrodes;
    const active = elec.filter(e => e.current_uA > 0).length;
    const mapped = (s.mapping && s.mapping.electrodes_with_cells != null)
      ? s.mapping.electrodes_with_cells : elec.length;
    $("summary").innerHTML =
      "<table>" +
      row("Mosaic cells", s.mosaic.n_cells) +
      row("Cones", s.mosaic.n_cones) +
      row("Extent (°)", s.mosaic.extent_deg.join(" × ")) +
      row("Eccentricity (°)", s.mosaic.center_deg.join(", ")) +
      row("Array", s.array.name + " (" + s.array.n_electrodes + " el)") +
      row("Mapping", s.mapping.method + " · coverage " +
          Math.round(100 * (s.mapping.mapping_coverage || 0)) + "%") +
      row("Active electrodes", active + " / " + mapped + " mapped") +
      row("Peak current", res.current_peak_uA.toFixed(1) + " µA") +
      row("Spike cells", s.spikes.n_cells) +
      row("Run time", s.run_time_s + " s") +
      "</table>";

    FIGURES.forEach(id => {
      const data = res.figures[id];
      if (data) $("f-" + id).src = "data:image/png;base64," + data;
    });

    renderElectrodeList(elec);
  }

  function row(k, v) {
    return "<tr><td>" + k + "</td><td>" + v + "</td></tr>";
  }

  function renderElectrodeList(elec) {
    const panel = $("electrode-panel");
    panel.classList.remove("hidden");
    const active = elec.filter(e => e.current_uA > 0)
                       .sort((a, b) => b.current_uA - a.current_uA);
    const top = active.slice(0, 20);
    let html = top.map(e =>
      `el #${e.idx}  ${e.current_uA.toFixed(1)}µA  ·  x=${e.x_um.toFixed(0)} y=${e.y_um.toFixed(0)}  ·  ${e.cells} cells`
    ).join("\n");
    if (!top.length) html = "(no active electrodes in last frame)";
    $("elec-detail").textContent = html;
  }

  // -------------------------------------------------------------------------
  async function loadMeta() {
    try {
      state.meta = await api("/api/meta");
      $("ver").textContent = state.meta.version;
      const sel = $("array");
      sel.innerHTML = "";
      for (const [k, v] of Object.entries(state.meta.arrays)) {
        const o = document.createElement("option");
        o.value = k;
        o.textContent = `${v.name} — ${v.n} el (${v.geometry})`;
        if (k === "prima") o.selected = true;
        sel.appendChild(o);
      }
      updateArrayInfo();
      updateFidelityHint();
      setChip("meta", "arrays: " + Object.keys(state.meta.arrays).join(", "));
    } catch (e) {
      showError("failed to load meta: " + e.message);
    }
  }

  function updateArrayInfo() {
    const k = $("array").value;
    const v = state.meta && state.meta.arrays[k];
    if (v) $("array-info").textContent =
      `pitch ${v.pitch_um} µm · ${v.geometry} · safe ${v.min_uA}–${v.max_uA} µA`;
  }

  function updateFidelityHint() {
    const full = $("fidelity").value === "full";
    $("fidelity-hint").textContent = full
      ? "Surround-validated model. First build takes several minutes (background)."
      : "Center-connectivity only. Builds in seconds. Use Full for validated numerics.";
  }

  // -------------------------------------------------------------------------
  function bindEvents() {
    $("array").addEventListener("change", updateArrayInfo);
    $("fidelity").addEventListener("change", updateFidelityHint);
    $("phi").addEventListener("input", () => $("phi-val").textContent =
      parseFloat($("phi").value).toFixed(2));

    document.querySelectorAll('input[name="img"]').forEach(r =>
      r.addEventListener("change", () => {
        $("file").style.display = r.value === "upload" ? "block" : "none";
      }));
    $("file").addEventListener("change", (e) => {
      const f = e.target.files[0];
      if (!f) return;
      const rd = new FileReader();
      rd.onload = () => {
        const b64 = rd.result.split(",")[1];
        state.uploadedB64 = b64;
      };
      rd.readAsDataURL(f);
    });

    $("run").addEventListener("click", () => runPipeline(false));

    $("export-json").addEventListener("click", () => doExport("json"));
    $("export-csv").addEventListener("click", () => doExport("csv"));
  }

  async function doExport(fmt) {
    setStatus("Exporting " + fmt.toUpperCase() + "…", "working");
    try {
      const r = await api("/api/export", {
        method: "POST", body: JSON.stringify({ fmt }),
      });
      setStatus("Exported: " + r.file);
      const a = document.createElement("a");
      a.href = r.url; a.download = r.file; document.body.appendChild(a);
      a.click(); a.remove();
    } catch (e) {
      showError("export error: " + e.message);
    }
  }

  // -------------------------------------------------------------------------
  window.addEventListener("DOMContentLoaded", async () => {
    bindEvents();
    await loadMeta();
    // default fast-preview hot cache is built server-side; run it on load
    await runPipeline(true);
  });
})();
