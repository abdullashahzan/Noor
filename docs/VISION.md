# Noor — Full Vision

## The Goal

**Camera → Encoder → Electrode Array → Visual Cortex → Perception**

A complete, deployable system that:
1. Takes any camera image as input
2. Encodes it through a biophysically accurate retinal model (the mRGC pipeline)
3. Maps the retinal output to a customizable electrode array
4. Outputs stimulation patterns that replicate what the visual cortex expects to receive

The end user (a blind patient with a cortical implant) sees what the camera sees.

---

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────────┐    ┌─────────────┐
│  CAMERA /   │───▶│   OPTICS     │───▶│  CONE        │───▶│  mRGC         │───▶│  CORTICAL   │
│  IMAGE      │    │  (PSF, ACA,  │    │  MOSAIC      │    │  ENCODER      │    │  ENCODER    │
│  INPUT      │    │   aberrations)│    │  (L/M/S)     │    │  (center-sur) │    │  (spikes)   │
└─────────────┘    └──────────────┘    └──────────────┘    └───────────────┘    └──────┬──────┘
                                                                                        │
                                                                                        ▼
                                                                              ┌───────────────────┐
                                                                              │  ELECTRODE         │
                                                                              │  MAPPER            │
                                                                              │  (mRGC → electrode │
                                                                              │   assignment +     │
                                                                              │   stim params)     │
                                                                              └────────┬──────────┘
                                                                                       │
                                                                                       ▼
                                                                              ┌───────────────────┐
                                                                              │  STIMULATION       │
                                                                              │  ENGINE            │
                                                                              │  (current levels,  │
                                                                              │   pulse shapes,    │
                                                                              │   temporal pattern) │
                                                                              └────────┬──────────┘
                                                                                       │
                                                                                       ▼
                                                                              ┌───────────────────┐
                                                                              │  GUI / DASHBOARD   │
                                                                              │  (real-time viz,   │
                                                                              │   electrode map,   │
                                                                              │   signal monitor)  │
                                                                              └───────────────────┘
```

---

## Pipeline Stages (detailed)

### Stage 0: Image Input
- Camera feed (USB, IP camera, video file, or static image)
- Preprocessing: resize to retinal patch, color space conversion (sRGB → LMS cone fundamentals)
- Background adaptation (Eq. 5: contrast normalization)

### Stage 1: Optics (existing in Noor)
- Point spread function (diffraction + monochromatic aberrations)
- Axial chromatic aberration (Thibos model)
- Eccentricity-dependent degradation
- Output: retinal irradiance image per wavelength

### Stage 2: Cone Mosaic (existing in Noor)
- L/M/S cone positions (eccentricity-dependent density)
- Aperture sampling
- Cone fundamental absorption → electrical signals
- S-cone-free zone handling

### Stage 3: mRGC Encoding (existing in Noor)
- Center connections (supra-Gaussian, ϕ tradeoff)
- Surround connections (double exponential, H1-mediated)
- Contrast normalization (Eq. 5)
- Output: one response value per mRGC cell (continuous signal)

### Stage 4: Cortical Encoder (NEW — Act 2)
- Convert continuous mRGC responses to **spike trains** (Poisson process or gamma renewal)
- Temporal dynamics: response latency, refractory period, adaptation
- Noise model: trial-to-trial variability
- Output: spike times for each mRGC → each "channel" to the cortex

### Stage 5: Electrode Mapper (NEW — Act 2)
- **Configurable electrode array**: grid, hex, custom positions
- **Assignment algorithm**: each mRGC → one or more electrodes
  - Nearest-neighbor spatial mapping
  - Overlapping receptive fields → weighted sum on shared electrode
  - Custom assignment: user can pin specific mRGCs to specific electrodes
- **Stimulation parameters per electrode**:
  - Current amplitude (μA)
  - Pulse width (μs)
  - Pulse shape (cathodic-first, biphasic, charge-balanced)
  - Temporal pattern (rate coding, temporal coding)
- **Hardware abstraction**: output format configurable for different implant architectures

### Stage 6: GUI / Dashboard (NEW — Act 3) — ✅ DONE (v1.1.0)
- **Real-time pipeline visualization** (every stage's output) ✅
- **Electrode array map** (heat map of activation, clickable for per-electrode details) ✅
- **Camera feed** → **retinal image** → **mRGC response** → **electrode signal** side-by-side ✅
- **Parameter tuning** (eccentricity, electrode array, fidelity/fast-preview, stimulation intensity) ✅
- **Export** (stimulation patterns as JSON/CSV for implant firmware) ✅
- **Validation mode** (compare encoder output against known visual cortex responses) 🔜 (next)

**Delivered:** zero-dependency web dashboard (`gui/`, stdlib `http.server` + matplotlib
Agg). Launch: `python examples/gui_launch.py --host 127.0.0.1 --port 8777`. Routes /
config: [`docs/API.md`](API.md). Default config = 1.2°×1.2° @ 8° ecc, PRIMA array,
fast preview (41 active electrodes, ~20 s warm build).

---

## What Makes This Different

1. **Biophysically grounded**: Not a naive pixel-to-electrode map. The retinal encoding stage is validated against published electrophysiology (Cottaris et al. 2025).

2. **Customizable electrode mapping**: The user (clinician/engineer) can:
   - Choose electrode array geometry
   - Assign specific retinal regions to specific electrodes
   - Adjust per-electrode stimulation parameters
   - Override automatic mapping with manual assignments

3. **Full-stack**: From photons to stimulation patterns. No black boxes.

4. **Validated**: Every stage has measurable outputs that can be compared against生理 data.

---

## Validation Strategy

Each stage produces outputs that can be independently validated:

| Stage | Output | Validation method |
|---|---|---|
| Optics | PSF/OTF at each wavelength | Compare against Campbell & Gubisch (1966), Thibos (1992) |
| Cone mosaic | Density, spacing, type ratios | Compare against Curcio et al. (1990), Connors & Boynton |
| mRGC center | Convergence vs eccentricity | Paper Fig. 3 (1→6-9 cones) |
| mRGC surround | vSTF DoG ratios | Paper Fig. 6/8 (Croner & Kaplan targets) |
| CSF | Spatial frequency tuning | Paper Fig. 13 |
| Spike generation | ISI distribution, Fano factor | Compare against primate retinal recordings |
| Electrode mapping | Spatial resolution, coverage | Compare against Second Sight/Orion implant specs |
| Full pipeline | Perceived image vs camera image | Psychophysical testing (future) |

**When validation is needed**: I email Shahzan with exactly what to validate and a prompt for Claude to execute the validation.

---

## Reference Hardware (for calibration)

Current cortical visual prostheses:
- **Orion (Second Sight)**: 60 electrodes, epiretinal
- **PRIMA (Pixium Vision)**: 378 electrodes, subretinal  
- **CORTIVIS**: 96 electrodes, visual cortex
- **Nestor (Cortigent)**: 100 electrodes, visual cortex

The system should support any array configuration, but these provide calibration targets.

---

## File Structure (target)

```
noor/
├── noor/                    # core package
│   ├── params.py            # all parameters
│   ├── cone_mosaic.py       # stage 1
│   ├── center.py            # stage 2
│   ├── surround.py          # stage 3
│   ├── optics.py            # stage 0/1 optics
│   ├── rgc.py               # mRGC responses
│   ├── spike.py             # stage 4: spike generation (NEW)
│   ├── electrode.py         # stage 5: electrode mapping (NEW)
│   ├── stim.py              # stage 5: stimulation patterns (NEW)
│   ├── cortex.py            # stage 4/5: cortical signal model (NEW)
│   └── pipeline.py          # full pipeline orchestrator (NEW)
├── gui/                     # Stage 6 web dashboard (NEW) — stdlib http.server
│   ├── app.py               # HTTP API + figure renderers + PipelineManager
│   ├── __init__.py          # package init (importable by launcher)
│   └── static/              # frontend (index.html, style.css, app.js)
├── validation/              # existing + new gates
├── config/                  # electrode array configs (generated from PRESETS)
│   ├── default.json
│   ├── prima.json
│   ├── orion.json
│   ├── cortivis.json
│   └── custom_template.json
├── docs/
│   ├── MODEL.md
│   ├── VISION.md            # this file
│   ├── API.md              # Stage 6 dashboard + library API reference
│   └── TUTORIALS.md
└── examples/
    ├── camera_to_cortex.py
    ├── electrode_demo.py
    └── gui_launch.py       # launch the dashboard (thin wrapper)
```
