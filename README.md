<div align="center">

# 🌟 Noor

**An open-source Python implementation of the image-computable midget retinal ganglion cell (mRGC) model**

*Reproducing Cottaris, Wandell & Brainard (2025, bioRxiv) — the full pipeline from photons to neural responses.*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)
[![DOI Paper](https://img.shields.io/badge/Paper-10.1101%2F2025.10.20.683437-red.svg)](https://doi.org/10.1101/2025.10.20.683437)

</div>

---

## What is Noor? (60-second version)

The retina is the first stage of vision. Light enters the eye, lands on **cone
photoreceptors**, and the signal is transformed by neural circuits before it
ever reaches the brain. Understanding this transformation is fundamental to
vision science, to building retinal prosthetics, and to designing experiments.

**Noor simulates the retina in a computer.** You give it a patch of visual
space (say, the fovea — the center of vision), and it builds:

1. 🟥🟩🟦 **A cone mosaic** — where the L, M, and S cones are, matching human anatomy
2. 📍 **The mRGC lattice** — the positions of midget retinal ganglion cells, the "output channels" that send signals to the brain
3. 🔗 **Center connections** — which cones drive each cell's receptive-field center
4. 🌐 **Surround connections** — the wide, H1-horizontal-cell-mediated surround
5. 👁️ **Optics** — diffraction, chromatic aberration, and the eye's real blur
6. 📈 **Responses** — spatial contrast sensitivity (CSF), vSTFs, and responses to any contrast image

Everything is **validated against the published paper's figures** (Figs. 3, 4,
6/8, 13) — the four validation gates are included and runnable in one command.

---

## Quick start (30 seconds)

```bash
pip install -e .          # from the repository root
```

```python
import noor

# Build a 1x1 degree patch of foveal retina (paper default parameters)
mosaic = noor.build_mosaic(extent_deg=(1.0, 1.0), center_deg=(0.0, 0.0), seed=7)

print(mosaic.n_cells, "midget RGCs")          # 4367 cells
print(mosaic.cone_mosaic.n_cones, "cones")    # 4367 cones

# Compute the spatial contrast sensitivity function (CSF)
import numpy as np
omega = np.logspace(np.log10(0.2), np.log10(40.0), 22)   # c/deg
vstf = mosaic.vstf(omega, use_optics=True)
csf = noor.csf_from_vstf(vstf, omega)
```

That's it. You now have a complete, anatomically-grounded model of early human
vision running on your laptop.

### 🖥️ Stage 6 — Run the visual-prosthesis dashboard (GUI)

```bash
python examples/gui_launch.py --host 127.0.0.1 --port 8777
```

Open `http://127.0.0.1:8777/` for a full interactive dashboard: input image,
cone mosaic, cone excitation, mRGC response, spike trains, and the electrode
current map **side-by-side**, with live parameter tuning and JSON/CSV export.
Fully zero-dependency (stdlib + matplotlib), so it runs on a headless ARM box.
See [`docs/API.md`](docs/API.md) for the full API and configuration.

---

## What can I do with Noor?

| You want to... | Do this |
|---|---|
| **Plot a cone mosaic** | `ConeMosaic.generate((extent), (center_deg))` + scatter `mosaic.positions` |
| **See RF convergence** (cones per cell) vs eccentricity | Run `validation/fig3_convergence.py` |
| **Compute vSTFs & DoG fits** for any cell | `mosaic.vstf(omega, cells=[k])` + `noor.fit_dog_constrained(...)` |
| **Compute CSFs** (achromatic, L-M, with/without optics) | Run `validation/fig13_csf.py` or use `csf_from_vstf` |
| **Explore the phi tradeoff** (compactness vs purity) | `connect_stage2b(..., phi=phi)` — see `validation/fig4_phi.py` |
| **Simulate any eccentricity** (0–20°+) | Set `center_deg=(ecc_deg, 0.0)` — density maps, spacing, optics, and connectivity all adapt |
| **Tune the model** | Every parameter lives in `noor/params.py`, one file, fully commented with equation references |
| **Understand the science** | Read [docs/MODEL.md](docs/MODEL.md) (the model, plain English + math) |
| **Learn step by step** | Work through [docs/TUTORIALS.md](docs/TUTORIALS.md) |

**Every scenario is a few lines of code.** Want a 12° peripheral patch with a
specific seed? `build_mosaic((2.0, 2.0), (12.0, 0.0), seed=3)`. Done.

---

## Installation

```bash
git clone https://github.com/abdullashahzan/noor.git
cd noor
pip install -e .          # installs numpy, scipy, matplotlib
```

Or without cloning, from anywhere:

```bash
pip install numpy scipy matplotlib
# then add the noor/ folder to your PYTHONPATH, or pip install -e /path/to/noor
```

**Requirements:** Python 3.9+, NumPy, SciPy, Matplotlib. That's all. No GPU,
no external data downloads, no proprietary toolboxes (ISETBio not required —
Noor is a self-contained reimplementation).

---

## Reproducing the paper (the validation gates)

Noor ships with the four validation gates that reproduce the paper's key
figures. Run them all:

```bash
cd validation
python run_all.py
```

| Gate | Paper figure | What it validates | Result |
|---|---|---|---|
| `fig3_convergence.py` | Fig. 3 | RF center convergence: fovea 1 cone, 6°→2–3, 12°→3–4, 20°→6–9 | ✅ PASS |
| `fig4_phi.py` | Fig. 4 | φ tradeoff: spatial compactness ↔ spectral purity | ✅ PASS |
| `fig6_vstf_dog.py` | Figs. 6/8 | vSTF DoG ratios (Rs/Rc, Ks/Kc·(Rs/Rc)²) track Croner & Kaplan means within τ=0.15 | ✅ PASS |
| `fig13_csf.py` | Fig. 13 | CSF: cone low-pass, mRGC band-pass, L-M vs achromatic, high-freq convergence | ✅ PASS |

Each script prints a detailed numeric report and saves a figure to
`validation/figures/`.

---

## How the model works (the 30,000-foot view)

```
scene/image
    │  (optics: diffraction + chromatic aberration + aberrations)
    ▼
cone mosaic (L/M/S positions, apertures, eccentricity-scaled densities)
    │  (Eq. A1–A9: center connectivity, φ tradeoff, super-Gaussian divergence)
    ▼
mRGC RF centers (convergence 1 at fovea → 6–9 at 20°)
    │  (Eq. B10–B12: H1 double-exponential surround, C&K-constrained DoG fits)
    ▼
surround weights (per-cell interpolation + jitter)
    │  (Eq. 4–5)
    ▼
responses: vSTF, CSF, or response to any cone-contrast image
```

The **math** (all equations documented in [docs/MODEL.md](docs/MODEL.md) and
in `noor/params.py`):

- **Eq. 1** — Difference-of-Gaussians: `DoG(ω) = Kc·Rc²·exp[−(πRcω)²] − Ks·Rs²·exp[−(πRsω)²]`
- **Eq. 3–4** — Response: `R = (Σ W_center·C − Σ W_surround·C) / Σ W_center`
- **Eq. 5** — Contrast: `C = (E_stim − E_bkgnd) / E_bkgnd`
- **Eq. A1** — Convergence: `n_pool(e) = floor(D_cones(e) / D_mRGC(e))`
- **Eq. A8** — Super-Gaussian divergence weights
- **Eq. B12** — Surround: `W_s(r) = K_wide·exp(−r/R_wide) + K_narrow·exp(−r/R_narrow)`

---

## Repository layout

```
noor/
├── noor/                    # the package
│   ├── params.py            # ALL model parameters (the one place to tune)
│   ├── cone_mosaic.py       # stage 1: cone mosaic + RGC lattice
│   ├── center.py            # stage 2: center connectivity (Eq. A1–A9)
│   ├── surround.py          # stage 3: surround connectivity (Eq. B10–B12)
│   ├── optics.py            # physiological optics (OTF, chromatic aberration)
│   ├── rgc.py               # responses (Eq. 4–5), vSTF, CSF, build_mosaic
│   ├── pipeline.py          # VisualProsthesisPipeline (camera→electrode)
│   │                        #   + spike & electrode stages
│   └── __init__.py          # public API
├── config/                  # electrode-array JSON presets (prima/orion/cortivis)
├── gui/                     # Stage 6 web dashboard (stdlib http.server)
│   ├── app.py               #   HTTP API + figure renderers
│   └── static/              #   index.html / style.css / app.js
├── examples/                # runnable example scripts
│   └── gui_launch.py        #   launch the dashboard
├── validation/              # the 4 paper-figure gates
│   ├── run_all.py           # run everything
│   ├── fig3_convergence.py
│   ├── fig4_phi.py
│   ├── fig6_vstf_dog.py
│   ├── fig13_csf.py
│   └── common.py            # shared plotting helpers
├── docs/
│   ├── MODEL.md             # the model explained (math + biology)
│   ├── API.md               # full API reference
│   └── TUTORIALS.md         # step-by-step walkthroughs
├── examples/                # runnable example scripts
├── pyproject.toml
├── LICENSE                  # MIT
└── CITATION.cff
```

---

## Documentation

- **[docs/MODEL.md](docs/MODEL.md)** — The science: every stage, every equation, every parameter, with the biology behind it. Written for graduate students and professors alike.
- **[docs/API.md](docs/API.md)** — Every function and class, with signatures, parameters, and examples.
- **[docs/TUTORIALS.md](docs/TUTORIALS.md)** — Six tutorials that take you from "hello world" to designing your own simulations. No prior vision-science knowledge needed.

---

## Contributing

Noor is a contribution to the vision science community. Found a bug? Want a
feature? Open an issue or pull request. Please run `validation/run_all.py`
before submitting changes and make sure all four gates still pass.

---

## Citation

If Noor contributes to your research, please cite **both** the model paper and
the software:

```bibtex
@software{noor2026,
  title = {Noor: An open-source Python implementation of the image-computable mRGC model},
  author = {Shahzan, Abdulla},
  year = {2026},
  url = {https://github.com/abdullashahzan/noor},
  license = {MIT}
}

@article{cottaris2025mrgc,
  title = {An image-computable model of the human retina that can be used to simulate the encoding of natural scenes},
  author = {Cottaris, Nicolas P. and Wandell, Brian A. and Brainard, David H.},
  year = {2025},
  journal = {bioRxiv},
  doi = {10.1101/2025.10.20.683437}
}
```

See [CITATION.cff](CITATION.cff) for the machine-readable version.

---

## License

MIT — free for research and commercial use. See [LICENSE](LICENSE).

<div align="center">

*"If you have a problem, I will solve it." — Noor, meaning **light** in Arabic. May this code bring light to vision science.*

</div>
