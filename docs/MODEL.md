# The Model — Noor, explained

This document explains the science behind Noor: what the model computes, why
each stage exists, and the biology it represents. It mirrors the structure of
the original model paper (Cottaris, Wandell & Brainard 2025, bioRxiv
[10.1101/2025.10.20.683437](https://doi.org/10.1101/2025.10.20.683437)) and
uses its equation numbering.

---

## Table of contents

1. [Big picture](#1-big-picture)
2. [Stage 1 — Cone mosaic & RGC lattice](#2-stage-1--cone-mosaic--rgc-lattice)
3. [Stage 2 — Center connections](#3-stage-2--center-connections)
4. [Stage 3 — Surround connections](#4-stage-3--surround-connections)
5. [Optics](#5-optics)
6. [Responses — vSTF and CSF](#6-responses--vstf-and-csf)
7. [All parameters at a glance](#7-all-parameters-at-a-glance)
8. [Frequently asked questions](#8-frequently-asked-questions)

---

## 1. Big picture

The retina is a neural image processor. It converts the pattern of light
entering the eye into a pattern of neural activity that travels down the optic
nerve to the brain. Noor simulates this conversion for a patch of retina.

The core cell type in Noor is the **midget retinal ganglion cell (mRGC)** —
the most numerous output cell of the human retina (~90% of all RGCs). Each
mRGC has a **receptive field** with a classic structure:

- a **center** — driven by one or a few cones (the "private line" of the fovea),
- a **surround** — driven by a wide pool of cones through horizontal cells
  (the H1 type), antagonistic to the center.

The cell's response is roughly **center minus surround**:

```
R = (center response) − (surround response)
```

This center-surround antagonism is what makes the retina a *spatial
differentiator*: it emphasizes edges and suppresses uniform regions. It is the
first step of every visual computation that follows.

Noor builds this from first principles: anatomical density maps → lattices →
connectivity → optics → responses. Every stage is grounded in published
measurements of the human retina.

```
        ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
 scene │  OPTICS  │→   │   CONES  │→   │  mRGCs   │→   │RESPONSES│
 image │ (blur,   │    │ (L/M/S,  │    │ (center− │    │ (vSTF,  │
       │  chromatic│    │  mosaic) │    │  surround)│    │  CSF)    │
        └──────────┘     └──────────┘     └──────────┘     └──────────┘
          optics.py      cone_mosaic.py   center.py       rgc.py
                                           surround.py
```

---

## 2. Stage 1 — Cone mosaic & RGC lattice

*Code: `noor/cone_mosaic.py`*

### 2.1 Cone density

Human cone density is highest at the fovea and falls off steeply with
eccentricity (distance from the center of vision). Noor uses a log-linear
interpolation through measured anchor points (Curcio et al. 1990):

| Eccentricity (deg) | 0 | 0.5 | 1 | 2 | 3 | 5 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|
| Density (×10³ cones/mm²) | 288 | 230 | 160 | 100 | 65 | 35 | 15 | 9 | 6.5 | 4 |

The foveal peak of 288,000 cones/mm² matches the paper ("near the high end of
densities reported in humans").

### 2.2 Cone types

Cone positions are assigned L (long-wavelength), M (middle), or S (short)
types with fractions 0.60 : 0.30 : 0.10 — but with a crucial anatomical detail:
**there are no S cones in the very center of the fovea** (inside 0.35°). This
is the paper's Fig. 3A "empty regions": S cones exist there but are *not
pooled* by mRGC centers. Any S cone drawn inside the free zone is redrawn as
L or M.

### 2.3 Cone apertures

Each cone has a physical aperture that grows with eccentricity (fraction of
local inter-cone spacing). Apertures matter because they band-limit the
spatial-frequency response — a point-like cone would respond to arbitrarily
fine gratings; a real cone cannot.

### 2.4 The mRGC lattice

The mRGC RF-center lattice is generated with the same density-adaptive
algorithm as the cones, using the ON-mRGC density:

```
D_ON(e) = ½ · D_LM(e) / n_pool(e)        (derived from Eq. A1)
```

where `n_pool(e)` is the convergence (cones per center) from the paper's
Fig. 3: **1 at the fovea, 2–3 at 6°, 3–4 at 12°, 6–9 at 20°**. Because the
foveal mRGC density equals the cone density, each foveal cell gets exactly one
cone — the anatomical "private line" of the fovea.

**Snapping:** each RF center is snapped onto the nearest unclaimed cone so
every cell has a center (full coverage, as in the paper's Fig. 3A). Without
this, two independently jittered lattices leave ~20–74% of cells centerless.

### 2.5 The lattice generator

```
density-adaptive hexagonal lattice → jitter → local collision relaxation
```

This is a documented equivalent of the paper's ISETBio iterative algorithm:
local spacing tracks the density map, jitter breaks lattice symmetry, and
collision relaxation prevents overlapping/voids while preserving density
statistics.

---

## 3. Stage 2 — Center connections

*Code: `noor/center.py`*

### 3.1 Stage 2A — convergent-only connections (Eq. A1)

Each RF center claims `n_pool(e)` nearest **unconnected** L/M cones within
`0.6 ×` local RF spacing, processed from the fovea outward. Any leftover
unconnected cones are assigned to their nearest RF center (so *every* cone is
connected to exactly one center).

```
n_pool(e) = floor(D_cones(e) / D_mRGC_RF(e))        (Eq. A1)
```

### 3.2 Stage 2B — the φ tradeoff (Eq. A2–A7)

Real mosaics balance two competing goals:

- **Spatial compactness** — each cell's cones should be tightly clustered
  (uniform, orderly tiling).
- **Spectral purity** — each cell's cones should be the same type (L-only or
  M-only), which improves color opponency.

The paper formalizes this with a cost function:

```
C(t, t') = φ·C_χ + (1−φ)·C_λ                                (Eq. A2)
C_χ = |N_t − N_t'| + 1/(‖P_t − P_t'‖/(σ_t + σ_t'))          (Eq. A3–A5)
C_λ = min(N_L, N_M)/(N_L + N_M)                             (Eq. A7)
```

- φ = 1.0 → maximize compactness (paper default; Fig. 4 left)
- φ = 0.5 → balanced
- φ = 0.0 → maximize purity (Fig. 4 right)

The optimization runs two heuristic steps: transfers from high-numerosity
neighbors, then swaps with nearest neighbors. All costs are evaluated
incrementally in O(1) per candidate move.

### 3.3 Stage 2C — divergent connections (Eq. A8–A9)

Single cones may connect to *multiple* nearby RF centers, with weights from a
**super-Gaussian ellipsoid**:

```
G(x, y; n) = exp(−½·(√(x′² + y′²))ⁿ)                      (Eq. A8)
```

The exponent `n` varies with eccentricity:
- n = 10 below 7° — flat-top, minimal divergence (foveal private lines stay clean)
- n = 2 at ≥15° — Gaussian, maximal overlap (peripheral RFs overlap, matching
  in-vitro measurements)

The ellipsoid is fit to each cell's exclusively-connected cones and scaled so
neighboring RF maps abut at e^{−1/2} sensitivity.

---

## 4. Stage 3 — Surround connections

*Code: `noor/surround.py`*

### 4.1 The biology

The mRGC surround is mediated by **H1 horizontal cells**: a wide, separate
population of cones feeding back antagonistically. Anatomically (Packer &
Dacey), the H1 surround's cone-weight profile is a **double exponential**:

```
W_s(r) = K_wide·exp(−r/R_wide) + K_narrow·exp(−r/R_narrow)   (Eq. B12)
```

A wide, shallow component + a narrow, steep component. The surround extends
far beyond the center (R_wide ≫ center size) and pools from *all* nearby L/M
cones.

### 4.2 Stage 3B — constrained optimization (Eq. B11)

Noor optimizes each cell's surround parameters so its resulting **vSTF** (see
§6) is well-fit by a **difference-of-Gaussians (DoG)** whose shape ratios
match the Croner & Kaplan (1995) population means:

```
Rs/Rc                 ∈ target ± τ        (τ = 0.15)
Ks/Kc·(Rs/Rc)²        ∈ target ± τ
```

while the double-exponential parameters stay inside the physiological H1
windows (R_narrow/R_wide ∈ [0.07, 0.35], V_narrow/V_wide windows by
eccentricity). The optimizer (Nelder-Mead with multiple eccentricity-scaled
starts, log-space radii) minimizes the DoG-fit residual plus window penalties.

### 4.3 Stage 3C — interpolation across the mosaic

Optimizing every cell individually is expensive, so:

1. Surround functions are optimized at a sparse grid of nodes (default 5×5).
2. Each cell's surround is the inverse-distance-weighted blend of its 3
   nearest node functions, evaluated on the cell's own cone set.
3. A noisy scalar multiplier adds population variance matching Croner &
   Kaplan's measured spread.

The result: a complete, physiological surround weight map for every cell.

---

## 5. Optics

*Code: `noor/optics.py`*

The eye's optics blur the image before it reaches the cones. Noor implements a
lightweight but calibrated model:

- **Diffraction-limited OTF** for a circular pupil (Hopkins 1955).
- **Axial chromatic aberration** — defocus vs wavelength
  (Thibos et al. 1992): `D(λ) = A + B/(λ − C)` diopters.
- **Monochromatic-aberration envelope** — the real eye's MTF rolls off much
  faster than diffraction alone (Campbell & Gubisch 1966):
  `exp(−(ω/σ(e))²)` with σ = 16 c/deg at the fovea (3 mm pupil).
- **Eccentricity scaling** — σ shrinks away from the fovea (off-axis
  aberrations degrade the periphery): `σ(e) = σ₀ / √(1 + (e/e_ref)^p)`.
- **Focus rule** — the eye focuses to maximize Strehl at 550 nm; other
  wavelengths get their chromatic defocus relative to 550 nm.

Wavelengths are weighted photopically (triangular peak at 555 nm) and averaged
into a single visual OTF. A `physiological=False` flag returns the pure
diffraction-limited OTF (the paper's Fig. 13 right panel).

---

## 6. Responses — vSTF and CSF

*Code: `noor/rgc.py`*

### 6.1 The response equation (Eq. 4)

For any cone-contrast vector `C` (Eq. 5: `C = (E_stim − E_bkgnd)/E_bkgnd`),
each cell's response is:

```
R(k) = [ Σ_i W_center(k,i)·C_i − Σ_i W_surround(k,i)·C_i ] / Σ_i |W_center(k,i)|
```

The center weights are normalized to sum to 1 (the paper's convention), so the
response is a contrast-weighted difference of center and surround inputs.

### 6.2 vSTF — spatial frequency tuning

The **vSTF** (spatial-frequency tuning) of a cell is the magnitude of its
response to drifting gratings as a function of spatial frequency. In Noor it
is computed analytically (linear model): the Fourier magnitude of the
center-minus-surround cone weight map along the grating direction, times the
optics OTF. This is equivalent to the paper's forward grating simulation for a
linear model, and far cheaper.

The vSTF is fit with a **difference-of-Gaussians** (Eq. 1):

```
DoG(ω) = Kc·Rc²·exp[−(π·Rc·ω)²] − Ks·Rs²·exp[−(π·Rs·ω)²]
```

whose parameters (Kc, Rc, Ks, Rs) are the classic description of
center-surround receptive fields. The *ratios* Rs/Rc and Ks/Kc·(Rs/Rc)² are
the physiological signatures validated against Croner & Kaplan.

### 6.3 CSF — contrast sensitivity

The **CSF** is the population-level contrast sensitivity: for each spatial
frequency, the RMS response of all cells to a grating (template-matching
observer with Gaussian noise), normalized to peak 1. The paper's Fig. 13
expectations, all validated by Noor's Gate 4:

- **Cone CSF is low-pass** — no spatial antagonism at the cones.
- **mRGC achromatic CSF is band-pass** — low-frequency attenuation from
  center-surround antagonism.
- **mRGC L–M CSF has weaker low-frequency attenuation** at the fovea
  (single-cone centers don't create strong L–M spatial antagonism).
- **Achromatic and L–M CSFs converge at high frequencies** (≥25 c/deg, the
  optics-limited regime) — chromatic and center-surround differences vanish
  under the common band limit.

---

## 7. All parameters at a glance

Every parameter lives in **`noor/params.py`** — the single place to tune the
model. Each is commented with its source (paper equation, figure, or
measurement). Highlights:

| Parameter | Value | Meaning |
|---|---|---|
| `PEAK_CONE_DENSITY_MM2` | 288,000 | Foveal cone density (cones/mm²) |
| `MM_PER_DEG` | 0.30 | Retinal magnification (mm/deg) |
| `L/M/S_FRACTION` | 0.60/0.30/0.10 | Cone type fractions |
| `S_FREE_ZONE_DEG` | 0.35 | Radius of S-cone-free fovea (deg) |
| `CONE_APERTURE_FRAC` | 0.45 | Aperture radius as fraction of spacing |
| `NPOOL_ANCHORS_*` | 1/2.5/3.5/7.5 | Convergence anchors at 0/6/12/20° |
| `CONNECT_FRAC_SPACING` | 0.6 | Max connection distance (×RF spacing) |
| `PHI_DEFAULT` | 1.0 | Compactness vs purity tradeoff |
| `N_FOVEA` / `N_PERIPHERY` | 10 / 2 | Super-Gaussian exponent range |
| `DOG_TOL` | 0.15 | DoG ratio tolerance (τ) |
| `RNARROW_RWIDE_RANGE` | [0.07, 0.35] | H1 radius ratio window |
| `VNARROW_VWIDE_RANGES` | … | H1 amplitude windows by eccentricity |
| `STAGE3C_GRID_NX/NY` | 5×5 | Surround optimization grid |
| `GATE_MAX_CELLS` | 400 | Cells sampled per gate mosaic |
| `CK_*` | … | Croner & Kaplan target trends |
| `OTF_ABERR_SIGMA_CPD` | 16.0 | Foveal aberration envelope σ |
| `PUPIL_MM` | 3.0 | Pupil diameter |
| `FOCUS_WAVELENGTH_NM` | 550 | Focus wavelength (max Strehl) |
| `SEED` | 20260801 | Default random seed |

---

## 8. Frequently asked questions

**Q: Is ISETBio required?**
No. Noor is a self-contained reimplementation. The paper's pipeline lives in
ISETBio (MATLAB); Noor reproduces the model in pure Python/NumPy/SciPy.

**Q: What eccentricities are supported?**
The density anchors and model parameters are calibrated for roughly 0–30°.
The paper's headline validations cover 0–20°.

**Q: How do I simulate a different scenario?**
Change `center_deg` (eccentricity), `extent_deg` (patch size), `seed`
(reproducibility), and `phi` (tradeoff) in `build_mosaic(...)`. Tune anything
else in `params.py`. See [TUTORIALS.md](TUTORIALS.md).

**Q: How long does a simulation take?**
A small foveal patch (e.g. 1×1°) takes seconds to a minute on a laptop. Large
peripheral patches with full surround optimization take longer (the 3C stage
parallelizes over nodes; set `RETINA_N_WORKERS` to cap workers).

**Q: Why does the 20° convergence report 5.9 average when the paper says 6–9?**
The gate's pass criterion for 6/12/20° is *range overlap* (the achieved
per-cell range overlaps the paper's target range), not mean-inside-range. The
20° mosaic achieves mean 5.9 with range 1–11, which overlaps 6–9. Only the
fovea (0°) is a strict point-containment test (mean 1.0, range 1–3). This is
documented in the gate script and validation report. The density anchor
(`NPOOL_ANCHORS_N`) is intentionally not retuned because it cascades into
every downstream mosaic.

**Q: Is the model deterministic?**
With a fixed seed, yes — `build_mosaic(..., seed=7)` always produces the same
mosaic. Population statistics (gates) use multiple seeds/mosaics.

**Q: Can I use Noor for prosthetic vision research?**
The model computes the healthy retina's encoding — the natural benchmark for
any device that aims to restore it. Extensions for connectome-level detail and
prosthetic encoding are active research; the Act-1 core here is the validated
foundation.
