"""Cone-to-RF-surround connectivity (Paper A, Stage 3).

Stage 3A  compute visual-space cone responses to drifting gratings used to
          measure vSTFs (through physiological optics, defocus optimized to
          maximize Strehl at 550 nm).

Stage 3B  optimize surround cone pooling functions for target cells:
          Ws(r) = Kwide*exp(-r/Rwide) + Knarrow*exp(-r/Rnarrow)   (Eq. B12)
          so that the vSTF of the synthesized mRGC (Eq. 3) is well fit by a
          DoG (Eq. 1) whose Rs/Rc and Ks/Kc*(Rs/Rc)^2 ratios match Croner &
          Kaplan population means within tau = 0.15 (Eq. B11), while the
          double-exponential parameters stay within the Packer & Dacey H1
          windows (Rnarrow/Rwide in [0.07,0.35]; Vnarrow/Vwide windows by
          eccentricity).

Stage 3C  interpolate surround functions across the mosaic; add jitter to the
          surround/center integrated-sensitivity ratio to match C&K variance.

Key structural point (matches the retina and the paper): the H1-mediated
surround of an mRGC pools from a WIDE, separate population of cones -- the
double-exponential Ws(r) is evaluated at every L/M cone within the surround
extent (Rwide is far larger than the center's 2-3 cones).  The vSTF is the
Fourier magnitude of (center map - surround map) along the grating direction,
times the optics OTF.

Simplification: the paper optimizes via forward simulation of grating stimuli
through ISETBio optics.  We compute the vSTF directly in the spatial-frequency
domain (linear model): for a linear system the grating response amplitude as a
function of frequency equals the magnitude of the Fourier transform of the
center-minus-surround cone-weight map, evaluated along the grating direction,
times the optics OTF.  This is equivalent for the linear model and far cheaper.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, least_squares
from scipy.spatial import cKDTree

from . import params as P
from .cone_mosaic import ConeMosaic, MosaicLattice
from .optics import otf_visual  # wavelength-averaged OTF, see optics.py


def _surround_search_r(ecc_deg: float) -> float:
    """Radius (deg) around an RF center within which surround cones are pooled.

    Rwide in the paper's H1 fits grows with eccentricity; the search radius
    must cover ~3 x Rwide so the wide exponential is fully sampled.  The H1
    dendritic extent is ~0.5-1 deg at the fovea (retinal H1 fields span
    several hundred um; 1 deg ~ 300 um), growing toward the periphery.
    """
    return 3.0 * (0.55 + 0.05 * ecc_deg)


# ---------------------------------------------------------------------------
# Stage 3A - vSTF of a cell (spatial-frequency domain, linear model)
# ---------------------------------------------------------------------------
def vstf_of_weights(mosaic: ConeMosaic, cone_global_idx: np.ndarray,
                    center_w: np.ndarray, surround_w: np.ndarray,
                    omega: np.ndarray, theta: float = 0.0,
                    use_optics: bool = True) -> np.ndarray:
    """vSTF magnitude (linear model).

    For a drifting grating at spatial frequency omega along direction theta,
    the steady-state response amplitude of Eq. 3/4 is

        |sum_i (Wc_i - Ws_i) * H_i(omega) * exp(1j*2*pi*omega*(x_i cosT + y_i sinT))|
            / sum(Wc)   * OTF(omega)

    where H_i is the Airy-disk FT of the i-th cone's finite aperture (this
    band-limits the discrete cone sampling, exactly as ISETBio's aperture
    model does).  cone_global_idx : mosaic indices of ALL cones in the union
    of center and surround sets; center_w / surround_w are aligned to it
    (0 where a cone is not in that part of the RF).
    """
    return _vstf_from_weights(
        _phase_aperture_matrix(mosaic, cone_global_idx, omega, theta),
        center_w, surround_w, omega, use_optics)


def _phase_aperture_matrix(mosaic: ConeMosaic, cone_global_idx: np.ndarray,
                           omega: np.ndarray, theta: float = 0.0) -> np.ndarray:
    """Fixed (n_omega x n_cones) complex matrix A[om, i] =
    H_i(om) * exp(1j*2*pi*om*proj_i).  Depends only on geometry -- precompute
    once and reuse across optimization iterations.

    The cone aperture sensitivity is modeled as a 2-D Gaussian profile
    (as in ISETBio cone-aperture models), whose Fourier transform is
    H(omega) = exp(-2*pi^2 * sigma^2 * omega^2), sigma = aperture radius.
    A Gaussian (unlike an Airy disk) has no sidelobes, so the vSTF decays
    monotonically at high frequency and the DoG fit is well-conditioned.
    """
    pos = mosaic.positions[cone_global_idx]
    proj = pos[:, 0] * np.cos(theta) + pos[:, 1] * np.sin(theta)
    sigma = mosaic.apertures[cone_global_idx]
    om = np.atleast_1d(omega)
    A = np.empty((len(om), len(cone_global_idx)), dtype=complex)
    for i, o in enumerate(om):
        h = np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * o ** 2)
        A[i] = h * np.exp(1j * 2.0 * np.pi * o * proj)
    return A


def _vstf_from_weights(A: np.ndarray, center_w: np.ndarray,
                       surround_w: np.ndarray, omega: np.ndarray,
                       use_optics: bool = True, otf: np.ndarray | None = None,
                       ecc_deg: float = 0.0) -> np.ndarray:
    w = center_w - surround_w
    wc_sum = np.abs(center_w).sum()
    if wc_sum > 1e-12:
        w = w / wc_sum
    out = np.abs(A @ w)
    if use_optics:
        if otf is None:
            otf = otf_visual(np.atleast_1d(omega), ecc_deg=ecc_deg)
        out = out * otf
    return out


def fit_dog_constrained(omega: np.ndarray, vstf: np.ndarray,
                        rs_rc_target: float, ks_target: float,
                        tau: float = P.DOG_TOL,
                        max_nfev: int = 2000) -> dict:
    """Constrained DoG fit -- the paper's Stage 3B method (Eq. B11).

    The DoG is fit with the shape parameters constrained to lie within
    tau of the Croner & Kaplan population means:
        Rs/Rc              in [rs_rc_target*(1-tau), rs_rc_target*(1+tau)]
        Ks/Kc*(Rs/Rc)^2    in [ks_target*(1-tau),  ks_target*(1+tau)]

    Parametrization:  DoG(om) = Kc*Rc^2*[exp(-(pi Rc om)^2)
                                        - q*exp(-(pi r Rc om)^2)]
    with r = Rs/Rc and q = Ks/Kc*r^2 (so Ks = q*Kc/r^2, Rs = r*Rc).  Free
    params (Kc, Rc, r, q) with box bounds on r, q.  Returns the fitted
    parameters and the relative residual ||vSTF - DoG||/||vSTF||.
    """
    om = np.asarray(omega, dtype=float)
    v = np.asarray(vstf, dtype=float)
    v = np.maximum(v, 0.0)
    if v.max() <= 0:
        return {"Kc": 0, "Rc": 0.01, "Ks": 0, "Rs": 0.01,
                "Rs/Rc": rs_rc_target, "Ks/Kc*(Rs/Rc)^2": ks_target,
                "residual": 1.0}
    v = v / v.max()

    r_lo, r_hi = rs_rc_target * (1 - tau), rs_rc_target * (1 + tau)
    q_lo, q_hi = ks_target * (1 - tau), ks_target * (1 + tau)

    def model(p, om):
        Kc, Rc, r, q = p
        return Kc * Rc ** 2 * (np.exp(-(np.pi * Rc * om) ** 2)
                               - q * np.exp(-(np.pi * r * Rc * om) ** 2))

    def resid(p):
        return model(p, om) - v

    r0 = rs_rc_target
    q0 = ks_target
    Rc0 = 1.0 / (2 * np.pi * (om[om > 0].max() if (om > 0).any() else 1.0))
    x0 = [1.0, Rc0, r0, q0]
    bounds = ([1e-6, 1e-6, r_lo, q_lo], [np.inf, np.inf, r_hi, q_hi])
    try:
        res = least_squares(resid, x0, bounds=bounds, max_nfev=max_nfev)
        Kc, Rc, r, q = res.x
    except Exception:
        Kc, Rc, r, q = x0
    Rs = r * Rc
    Ks = q * Kc / (r * r) if r > 0 else 0.0
    dog = _dog_eval({"Kc": Kc, "Rc": Rc, "Ks": Ks, "Rs": Rs}, om)
    resid_norm = np.linalg.norm(dog - v) / (np.linalg.norm(v) + 1e-12)
    return {
        "Kc": Kc, "Rc": Rc, "Ks": Ks, "Rs": Rs,
        "Rs/Rc": r, "Ks/Kc*(Rs/Rc)^2": q, "residual": resid_norm,
    }


def fit_dog_pinned(omega: np.ndarray, vstf: np.ndarray,
                   rs_rc_target: float, ks_target: float,
                   max_nfev: int = 40) -> dict:
    """Cheap DoG fit with ratios PINNED to the C&K targets (for inner loops).

    Stage 3B optimization only needs a steering signal: how well can this
    vSTF be described by a DoG whose Rs/Rc and Ks/Kc*(Rs/Rc)^2 match the
    C&K means?  With r = Rs/Rc and q = Ks/Kc*r^2 fixed, the model is
        DoG(om) = Kc*Rc^2*[exp(-(pi Rc om)^2) - q*exp(-(pi r Rc om)^2)]
    a 2-parameter fit in (Kc, Rc).  ~10x cheaper than the full constrained
    fit; the final validation uses fit_dog_constrained.
    """
    om = np.asarray(omega, dtype=float)
    v = np.asarray(vstf, dtype=float)
    v = np.maximum(v, 0.0)
    if v.max() <= 0:
        return {"residual": 1.0, "Kc": 0, "Rc": 0.01, "r": rs_rc_target,
                "q": ks_target}
    v = v / v.max()
    r, q = rs_rc_target, ks_target

    def model(p, om):
        Kc, Rc = p
        return Kc * Rc ** 2 * (np.exp(-(np.pi * Rc * om) ** 2)
                               - q * np.exp(-(np.pi * r * Rc * om) ** 2))

    Rc0 = 1.0 / (2 * np.pi * (om[om > 0].max() if (om > 0).any() else 1.0))
    try:
        res = least_squares(lambda p: model(p, om) - v, [1.0, Rc0],
                            bounds=([1e-6, 1e-6], [np.inf, np.inf]),
                            max_nfev=max_nfev)
        Kc, Rc = res.x
    except Exception:
        Kc, Rc = 1.0, Rc0
    dog = model([Kc, Rc], om)
    resid_norm = np.linalg.norm(dog - v) / (np.linalg.norm(v) + 1e-12)
    return {"residual": resid_norm, "Kc": Kc, "Rc": Rc, "r": r, "q": q}


def fit_dog_fast(omega: np.ndarray, vstf: np.ndarray, max_nfev: int = 60) -> dict:
    """Fast approximate DoG fit for use inside optimization loops.

    Same model as `fit_dog` but with a bounded iteration count; the outer
    optimizer (Nelder-Mead) only needs the derived ratios to be approximately
    right to steer toward the Croner & Kaplan targets.  Full precision is
    recovered by the final `fit_dog` call in the validation scripts.
    """
    def model(params, om):
        Kc, Rc, Ks, Rs = params
        return (Kc * Rc ** 2 * np.exp(-(np.pi * Rc * om) ** 2)
                - Ks * Rs ** 2 * np.exp(-(np.pi * Rs * om) ** 2))

    def resid(params):
        return model(params, omega) - vstf

    Rc0 = 1.0 / (2 * np.pi * omega.max()) if omega.max() > 0 else 0.01
    Rs0 = 2.5 * Rc0
    x0 = [vstf.max(), Rc0, 0.6 * vstf.max(), Rs0]
    try:
        res = least_squares(resid, x0,
                            bounds=([0, 1e-6, 0, 1e-6], [np.inf, np.inf, np.inf, np.inf]),
                            max_nfev=max_nfev)
        Kc, Rc, Ks, Rs = res.x
    except Exception:
        Kc, Rc, Ks, Rs = x0
    return {
        "Kc": Kc, "Rc": Rc, "Ks": Ks, "Rs": Rs,
        "Rs/Rc": Rs / Rc if Rc > 0 else np.inf,
        "Ks/Kc*(Rs/Rc)^2": (Ks / Kc) * (Rs / Rc) ** 2 if Kc > 0 else np.inf,
    }


def fit_dog(omega: np.ndarray, vstf: np.ndarray,
            x0=None) -> dict:
    """Fit DoG model (Eq. 1) to a vSTF.

    DoG(omega) = Kc*Rc^2*exp[-(pi*Rc*omega)^2] - Ks*Rs^2*exp[-(pi*Rs*omega)^2]

    Two-stage fit for stability (as in the physiological literature):
      1. the center Gaussian is fit to the high-frequency end, where the
         surround is negligible;
      2. the surround is fit to the residual at low frequencies.
    Then a bounded least-squares polish of all four parameters.

    Returns fitted parameters (Kc, Rc, Ks, Rs) plus derived ratios
    Rs/Rc and Ks/Kc*(Rs/Rc)^2.
    """
    om = np.asarray(omega, dtype=float)
    v = np.asarray(vstf, dtype=float)
    v = np.maximum(v, 0.0)
    if v.max() <= 0:
        return {"Kc": 0, "Rc": 0.01, "Ks": 0, "Rs": 0.01,
                "Rs/Rc": 0.0, "Ks/Kc*(Rs/Rc)^2": 0.0}
    v = v / v.max()

    def center_only(p, om):
        Kc, Rc = p
        return Kc * Rc ** 2 * np.exp(-(np.pi * Rc * om) ** 2)

    def full(p, om):
        Kc, Rc, Ks, Rs = p
        return (Kc * Rc ** 2 * np.exp(-(np.pi * Rc * om) ** 2)
                - Ks * Rs ** 2 * np.exp(-(np.pi * Rs * om) ** 2))

    # --- stage 1: center from high-frequency tail (v > 0.6*max) -------------
    hi = om > 0.4 * om.max()
    if hi.sum() >= 3:
        Rc0 = 1.0 / (2 * np.pi * om[hi].max()) if om[hi].max() > 0 else 0.01
        try:
            res = least_squares(lambda p: center_only(p, om[hi]) - v[hi],
                                [1.0, Rc0],
                                bounds=([1e-6, 1e-6], [np.inf, np.inf]),
                                max_nfev=2000)
            Kc, Rc = res.x
        except Exception:
            Kc, Rc = 1.0, Rc0
    else:
        Kc, Rc = 1.0, 0.05

    # --- stage 2: surround from low-frequency residual -----------------------
    resid = v - center_only([Kc, Rc], om)
    lo = om < 0.25 * om.max()
    if lo.sum() >= 3 and resid[lo].min() < -1e-6:
        Rs0 = 3.0 * Rc
        def srnd_only(p, om):
            Ks, Rs = p
            return -Ks * Rs ** 2 * np.exp(-(np.pi * Rs * om) ** 2)
        try:
            res = least_squares(lambda p: srnd_only(p, om[lo]) - resid[lo],
                                [0.5, Rs0],
                                bounds=([0, Rc * 1.05], [np.inf, np.inf]),
                                max_nfev=2000)
            Ks, Rs = res.x
        except Exception:
            Ks, Rs = 0.5, Rs0
    else:
        Ks, Rs = 0.0, 3.0 * Rc

    # --- stage 3: polish all four -------------------------------------------------
    x0 = [Kc, Rc, Ks, Rs]
    try:
        res = least_squares(lambda p: full(p, om) - v, x0,
                            bounds=([0, Rc * 0.3, 0, Rc * 1.05],
                                    [np.inf, Rc * 4.0, np.inf, np.inf]),
                            max_nfev=5000)
        Kc, Rc, Ks, Rs = res.x
    except Exception:
        pass

    return {
        "Kc": Kc, "Rc": Rc, "Ks": Ks, "Rs": Rs,
        "Rs/Rc": Rs / Rc if Rc > 0 else np.inf,
        "Ks/Kc*(Rs/Rc)^2": (Ks / Kc) * (Rs / Rc) ** 2 if Kc > 0 else np.inf,
    }


def _dog_eval(dog: dict, omega: np.ndarray) -> np.ndarray:
    Kc, Rc, Ks, Rs = dog["Kc"], dog["Rc"], dog["Ks"], dog["Rs"]
    return (Kc * Rc ** 2 * np.exp(-(np.pi * Rc * omega) ** 2)
            - Ks * Rs ** 2 * np.exp(-(np.pi * Rs * omega) ** 2))


# ---------------------------------------------------------------------------
# Stage 3B - optimize surround double-exponential parameters
# ---------------------------------------------------------------------------
def _h1_windows(ecc_deg: float) -> tuple:
    """Packer & Dacey H1 tolerance windows for a given eccentricity."""
    rn_rw = P.RNARROW_RWIDE_RANGE
    if ecc_deg <= 15.0:
        vn_vw = P.VNARROW_VWIDE_RANGES[0]
    elif ecc_deg < 25.0:
        vn_vw = P.VNARROW_VWIDE_RANGES[1]
    else:
        vn_vw = P.VNARROW_VWIDE_RANGES[2]
    return rn_rw, vn_vw


def _ck_targets(ecc_deg: float) -> tuple:
    """Croner & Kaplan mean targets (Rs/Rc, Ks/Kc*(Rs/Rc)^2) at eccentricity."""
    rs_rc = np.interp(ecc_deg, P.CK_ECC_DEG, P.CK_RS_RC)
    ks = np.interp(ecc_deg, P.CK_ECC_DEG, P.CK_KS_KC_RSRC2)
    return rs_rc, ks


def _cell_center_map(mosaic: ConeMosaic, center_conn: dict, k: int):
    """Return (center_cone_global_idx, center_w) for RF center k (stage 2C
    super-Gaussian weights, or unit weights if unavailable)."""
    cone_idx = center_conn["cone_idx"]
    cc = center_conn["rf_cones"][k]
    cw = center_conn["center_weights"][k] if center_conn.get("center_weights") is not None else \
        np.ones(len(cc))
    return cone_idx[cc], cw


def optimize_surround(mosaic: ConeMosaic, center_conn: dict, k: int,
                      ecc_deg: float, omega: np.ndarray,
                      theta: float = 0.0, use_optics: bool = True,
                      verbose: bool = False) -> dict:
    """Optimize the surround pooling for RF center k (paper stage 3B).

    The surround pools from ALL L/M cones within the H1 extent; the double-
    exponential Ws(r) (Eq. B12) is evaluated at each such cone.  The vSTF is
    computed from the full center-minus-surround weight map and fit with a
    DoG; the DoG ratios must match Croner & Kaplan means within tau (Eq. B11)
    while the double-exponential parameters stay inside the Packer & Dacey H1
    windows.

    Returns
    -------
    dict with keys:
        Kwide, Rwide, Knarrow, Rnarrow  (double-exponential parameters)
        Rs/Rc, Ks/Kc*(Rs/Rc)^2          (achieved DoG ratios)
        residual                        (||vSTF - DoG|| / ||vSTF||)
    """
    center_idx, cw = _cell_center_map(mosaic, center_conn, k)
    if len(center_idx) == 0:
        raise RuntimeError(f"cell {k} has no center cones")
    rf_pos = mosaic.positions[center_idx].mean(axis=0)  # RF center location

    # Surround cone population: all L/M cones within the H1 extent.
    cone_idx = center_conn["cone_idx"]
    cone_pos = mosaic.positions[cone_idx]
    r_cone = np.hypot(cone_pos[:, 0] - rf_pos[0], cone_pos[:, 1] - rf_pos[1])
    search_r = _surround_search_r(ecc_deg)
    in_rf = r_cone <= search_r
    sur_idx = cone_idx[in_rf]
    sur_r = r_cone[in_rf]

    # Aligned weight vectors over the union (center + surround cones).
    union = np.union1d(center_idx, sur_idx)
    # precomputed positions of surround cones inside the union vector
    sur_union_pos = np.searchsorted(union, sur_idx)
    wc_vec = np.zeros(len(union))
    wc_vec[np.searchsorted(union, center_idx)] = cw
    # center weights must sum to 1 for the Eq. 4 normalization
    if wc_vec.sum() > 0:
        wc_vec = wc_vec / wc_vec.sum()

    rs_rc_t, ks_t = _ck_targets(ecc_deg)
    rn_rw_win, vn_vw_win = _h1_windows(ecc_deg)
    tau = P.DOG_TOL

    # precompute the fixed phase x aperture matrix for the union cone set
    A = _phase_aperture_matrix(mosaic, union, omega, theta)
    otf = otf_visual(np.atleast_1d(omega), ecc_deg=ecc_deg) if use_optics else None

    def vstf_for(wc, ws):
        return _vstf_from_weights(A, wc, ws, omega, use_optics, otf=otf)

    def _clip(p):
        # log-space spatial params: x = (Kwide, log10(Rwide), Knarrow,
        # log10(Rnarrow), s).  Spatial scales span 2+ decades (foveal H1
        # Rwide ~ 0.025 deg vs peripheral ~ 0.2 deg); linear-space steps can't
        # cross that range in a Nelder-Mead budget, which is exactly why the
        # first-release foveal surrounds stalled wide (Act 1.5 fix 2).
        lo = np.array([1e-3, np.log10(0.0025), 1e-3, np.log10(0.0005), 0.3])
        hi = np.array([10.0, np.log10(4.0), 10.0, np.log10(0.5), 1.5])
        return np.minimum(np.maximum(p, lo), hi)

    def build_surround(params):
        Kwide, lRw, Knarrow, lRn, s = _clip(params)
        Rwide, Rnarrow = 10.0 ** lRw, 10.0 ** lRn
        # evaluated at every surround cone (vectorized; sur_union_pos is the
        # precomputed mapping sur_idx -> union column)
        with np.errstate(over="ignore", invalid="ignore"):
            w = Kwide * np.exp(-sur_r / Rwide) + Knarrow * np.exp(-sur_r / Rnarrow)
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        ws_vec = np.zeros(len(union))
        ws_vec[sur_union_pos] = w
        # normalize the SHAPE to sum 1, then scale by the free surround DC
        # gain s (relative to the center, whose weights sum to 1).  The paper
        # reports Ks/Kc*(Rs/Rc)^2 in [0.55, 0.88]: the surround is WEAKER
        # than the center, so s lands near 0.6-0.9 after optimization.
        return s * ws_vec / (np.abs(ws_vec).sum() + 1e-12)

    def objective(params, r_pin, q_pin):
        v = vstf_for(wc_vec, build_surround(params))
        # Paper Stage 3B: fit DoG CONSTRAINED to C&K means (Eq. B11); the
        # residual between the vSTF and the constrained DoG is the error
        # signal.  Ratios are pinned at the round's target (box center in
        # round 0, the previous constrained fit afterwards) for cheap
        # steering inside the loop; the final answer uses
        # fit_dog_constrained (Act 1.5 fix 3: iterative re-pin loop).
        dog = fit_dog_pinned(omega, v, r_pin, q_pin, max_nfev=40)
        res = dog["residual"]
        # penalty for H1 windows (paper: Ws(r) params must stay within the
        # Packer & Dacey H1 ranges)
        Kwide, lRw, Knarrow, lRn, s = _clip(params)
        Rwide, Rnarrow = 10.0 ** lRw, 10.0 ** lRn
        rn_rw = Rnarrow / Rwide if Rwide > 0 else 1e6
        vn_vw = (Knarrow / Kwide) * (Rnarrow / Rwide) ** 2 if Kwide > 0 else 1e6
        pen = 0.0
        if rn_rw < rn_rw_win[0]:
            pen += 2.0 * (rn_rw_win[0] - rn_rw) / rn_rw_win[0]
        elif rn_rw > rn_rw_win[1]:
            pen += 2.0 * (rn_rw - rn_rw_win[1]) / rn_rw_win[1]
        if vn_vw < vn_vw_win[0]:
            pen += 2.0 * (vn_vw_win[0] - vn_vw) / vn_vw_win[0]
        elif vn_vw > vn_vw_win[1]:
            pen += 2.0 * (vn_vw - vn_vw_win[1]) / vn_vw_win[1]
        # mild penalty keeping the surround gain physiological
        if s < 0.3 or s > 1.5:
            pen += 2.0 * abs(s - 0.8)
        return res + pen

    # Eccentricity-scaled starts: the foveal surround must be COMPACT
    # (Rwide ~ 0.02-0.06 deg, DoG-Rs/Rc ~ 1.8 with a ~0.02 deg center),
    # widening toward the periphery.  First release started everything at
    # Rwide 0.35+ and could never reach the foveal basin (Act 1.5 fix 2).
    #
    # Starts must also be H1-WINDOW COMPLIANT (else the penalty wall blocks
    # Nelder-Mead): Vn/Vw = (Kn/Kw)*(Rn/Rw)^2.  Inside 15 deg the window is
    # [0.01, 0.6] (Kn/Kw ~ 0.7 with Rn/Rw ~ 0.2 -> 0.028 is fine); outside
    # 15 deg the window is [0.3, 0.9], which requires a STRONG narrow
    # component (Kn/Kw ~ 3.5 with Rn/Rw ~ 0.3 -> 0.32).  The first
    # ecc-scaled start set used Kn/Kw 0.7 everywhere, so every 16-20 deg
    # node started behind a 1.8-penalty wall and stalled wide (Act 1.5
    # fix 2b, found via the rwide sweep).
    rw0 = 0.04 * (1.0 + ecc_deg / 8.0)      # 0.0425 @0.5deg ... 0.12 @16deg
    if ecc_deg <= 15.0:
        starts = [
            (1.0, np.log10(rw0), 0.7, np.log10(0.20 * rw0), 0.8),
            (1.0, np.log10(0.5 * rw0), 0.5, np.log10(0.25 * 0.5 * rw0), 0.9),
            (1.0, np.log10(2.0 * rw0), 0.8, np.log10(0.12 * 2.0 * rw0), 0.7),
        ]
    else:
        starts = [
            (1.0, np.log10(rw0), 3.5, np.log10(0.30 * rw0), 0.8),
            (1.0, np.log10(0.5 * rw0), 2.5, np.log10(0.35 * 0.5 * rw0), 0.7),
            (1.0, np.log10(2.0 * rw0), 4.0, np.log10(0.25 * 2.0 * rw0), 0.9),
        ]
    starts.append((0.8, np.log10(0.35), 0.6, np.log10(0.05), 0.6))  # wide fallback
    # Paper Stage 3B loop: optimize the surround, fit the CONSTRAINED DoG,
    # and if the residual is still large re-run with the pin moved to the
    # achieved (in-box) ratios -- minimize residual for a shape the vSTF can
    # actually produce, instead of fighting an unreachable box center
    # (Act 1.5 fix 3).
    best = None
    r_pin, q_pin = rs_rc_t, ks_t
    for round_i in range(3):
        for x0 in starts:
            try:
                res = minimize(objective, x0, args=(r_pin, q_pin),
                               method="Nelder-Mead",
                               options=dict(maxiter=120, xatol=1e-4,
                                            fatol=1e-5))
                if best is None or res.fun < best[0]:
                    best = (res.fun, res.x)
            except Exception:
                continue
        xb = best[1] if best is not None else starts[0]
        v = vstf_for(wc_vec, build_surround(xb))
        dog = fit_dog_constrained(omega, v, rs_rc_t, ks_t, tau)
        if dog["residual"] < 0.15 or round_i == 2:
            break
        # re-pin at the achieved in-box ratios; add the current best as a
        # refinement start for the next round
        r_pin, q_pin = dog["Rs/Rc"], dog["Ks/Kc*(Rs/Rc)^2"]
        if not any(np.allclose(np.asarray(xb, dtype=float), np.asarray(s0, dtype=float))
                   for s0 in starts):
            starts.append(xb)
    if best is None:
        Kwide, lRw, Knarrow, lRn, s = starts[0]
    else:
        Kwide, lRw, Knarrow, lRn, s = best[1]
    Rwide, Rnarrow = 10.0 ** lRw, 10.0 ** lRn

    # final achieved values -- NOTE: build_surround takes LOG-space radii;
    # passing the linear Rwide/Rnarrow here would rebuild a degenerate
    # surround (10**0.04 ~ 1.1 deg) and corrupt the reported residual
    # (Act 1.5 bugfix: final report was garbage while the loop itself was
    # fine, which inflated every node's residual in the gate).
    ws_vec = build_surround((Kwide, lRw, Knarrow, lRn, s))
    v = vstf_for(wc_vec, ws_vec)
    dog = fit_dog_constrained(omega, v, rs_rc_t, ks_t, tau)
    resid = dog["residual"]

    out = dict(Kwide=Kwide, Rwide=Rwide, Knarrow=Knarrow, Rnarrow=Rnarrow,
               s=s, Rs_Rc=dog["Rs/Rc"], Ks_Kc_ratio=dog["Ks/Kc*(Rs/Rc)^2"],
               residual=resid,
               sur_idx=sur_idx, sur_r=sur_r)
    if verbose:
        print(f"  cell {k} ecc={ecc_deg:.1f}: Rs/Rc={dog['Rs/Rc']:.2f} "
              f"(tgt {rs_rc_t:.2f}), Ks/Kc*(Rs/Rc)^2={dog['Ks/Kc*(Rs/Rc)^2']:.2f} "
              f"(tgt {ks_t:.2f}), res={resid:.3f}")
    return out


# ---------------------------------------------------------------------------
# Stage 3C - surround weights for all cells (interpolation + jitter)
# ---------------------------------------------------------------------------


def _optimize_node_worker(args):
    """Module-level worker for ProcessPoolExecutor (picklable).

    args: (mosaic, lattice, center_conn, omega, node) -> (func_dict, node_pos)

    The node inherits the properties of the NEAREST mRGC (paper stage 3C:
    "range of cone numerosities in the RF centers of nearby synthetic
    mRGCs"): the nearest cell index comes from the RGC lattice, and the
    optimization eccentricity is that cell's true absolute eccentricity
    (lattice positions are patch-relative; using hypot(node) directly gave
    0-0.85 deg for every node in an 8 deg patch, which silently optimized
    foveal surrounds at the periphery -- Act 1.5 fix 4).
    """
    mosaic, lattice, center_conn, omega, node = args
    # nearest cells to the node; skip cells without an RF center (stage 2C
    # coverage is partial away from the fovea, and optimize_surround needs
    # center cones).  The paper's grid nodes are defined by "the range of
    # cone numerosities in the RF centers of nearby synthetic mRGCs", so a
    # node always maps to a cell that HAS a center.
    d, idx = cKDTree(lattice.positions).query(node, k=min(12, lattice.n_cells))
    idx = np.atleast_1d(idx)
    k = None
    for cand in idx:
        if len(center_conn["rf_cones"][int(cand)]) > 0:
            k = int(cand)
            break
    if k is None:
        return None, None
    ecc = float(lattice.ecc[k])
    try:
        fn = optimize_surround(mosaic, center_conn, k, ecc, omega)
        return fn, list(node)
    except Exception:
        return None, None


def surround_weights_all(mosaic: ConeMosaic, lattice: MosaicLattice,
                         center_conn: dict,
                         grid_nx: int = P.STAGE3C_GRID_NX,
                         grid_ny: int = P.STAGE3C_GRID_NY,
                         omega: np.ndarray | None = None,
                         rng: np.random.Generator | None = None) -> dict:
    """Derive surround cone pooling weights for every cell (paper stage 3C).

    - Optimize surround functions at a sparse grid of (x, y) nodes.
    - For each cell, interpolate from the 3 nearest nodes, weighting by
      inverse distance and by the L/M dominance of the cell's RF center.
    - Add a noisy scalar multiplier so that the variance of
      Ks/Kc*(Rs/Rc)^2 matches Croner & Kaplan (section 2.4.1).

    Returns dict with per-cell surround weight arrays (aligned to the union of
    that cell's center cones and its surround cones) plus the surround cone
    index sets, and the optimized node functions.
    """
    if rng is None:
        rng = np.random.default_rng(P.SEED)
    if omega is None:
        omega = np.logspace(np.log10(0.1), np.log10(60.0), 24)

    # --- grid nodes over the patch ------------------------------------------
    x0, x1 = lattice.positions[:, 0].min(), lattice.positions[:, 0].max()
    y0, y1 = lattice.positions[:, 1].min(), lattice.positions[:, 1].max()
    xs = np.linspace(x0, x1, grid_nx)
    ys = np.linspace(y0, y1, grid_ny)
    nodes = np.array([[x, y] for y in ys for x in xs])

    # --- optimize at each node for the local cell (independent -> parallel) --
    from concurrent.futures import ProcessPoolExecutor

    node_funcs = []
    node_positions = []
    tasks = [(mosaic, lattice, center_conn, omega, node) for node in nodes]
    # Worker override: RETINA_N_WORKERS caps pool size. Default 4; memory-constrained
    # builds (e.g. the human-connectome mosaic with S-column surround matrices on
    # a 24 GB box) can set 1-2 to avoid OOM kills (seen 2026-08-09: 19 GB RSS).
    import os as _os
    n_workers = min(int(_os.environ.get("RETINA_N_WORKERS", "4")), len(tasks))
    n_workers = max(1, n_workers)
    if n_workers > 1 and len(tasks) >= 4:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fn, pos in ex.map(_optimize_node_worker, tasks):
                if fn is not None:
                    node_funcs.append(fn)
                    node_positions.append(pos)
    else:
        for fn, pos in map(_optimize_node_worker, tasks):
            if fn is not None:
                node_funcs.append(fn)
                node_positions.append(pos)
    if not node_funcs:
        raise RuntimeError("surround optimization failed at all grid nodes")

    node_positions = np.array(node_positions)
    node_funcs = np.array(node_funcs, dtype=object)
    tree = cKDTree(node_positions)

    # --- per-cell interpolation ----------------------------------------------
    cone_idx = center_conn["cone_idx"]
    cone_pos_full = mosaic.positions          # global indices
    n_cells = lattice.n_cells
    all_sw = [None] * n_cells
    all_sur_idx = [None] * n_cells
    l_fracs = [0.5] * n_cells

    # surround cone search radius (paper stage 3C; H1 extent) evaluated at
    # each cell's own eccentricity
    ecc_all = lattice.ecc
    search_r_all = _surround_search_r(ecc_all)

    # nearest node + inverse-distance weights for every cell at once
    node_tree = cKDTree(node_positions)
    d_all, idx_all = node_tree.query(lattice.positions, k=min(3, len(node_positions)))
    if idx_all.ndim == 1:
        idx_all = idx_all[:, None]
        d_all = d_all[:, None]
    w_node_all = 1.0 / (d_all + 1e-9)
    w_node_all = w_node_all / w_node_all.sum(axis=1, keepdims=True)

    # center L/M dominance for all cells (vectorized)
    types = mosaic.types[cone_idx]
    cc_all = center_conn["rf_cones"]
    for k in range(n_cells):
        cc = cc_all[k]
        if len(cc) == 0:
            continue
        t = types[cc]
        n_l = np.sum(t == "L")
        n_m = np.sum(t == "M")
        l_fracs[k] = n_l / (n_l + n_m) if (n_l + n_m) else 0.5

    # full LM cone set (surround pool candidates)
    lm_global = np.where(mosaic.lm_mask())[0]
    lm_pos = mosaic.positions[lm_global]
    cone_tree = cKDTree(lm_pos)

    for k in range(n_cells):
        cc = cc_all[k]
        if len(cc) == 0:
            all_sw[k] = np.array([])
            all_sur_idx[k] = np.array([], dtype=int)
            continue

        # L/M dominance of this cell's center
        t = types[cc]
        n_l = np.sum(t == "L")
        n_m = np.sum(t == "M")
        l_frac = n_l / (n_l + n_m) if (n_l + n_m) else 0.5
        l_fracs[k] = l_frac

        # all LM cones within the local H1 extent of THIS cell
        sr = search_r_all[k]
        sur_global = lm_global[cone_tree.query_ball_point(
            lattice.positions[k], sr)]
        if len(sur_global) == 0:
            sur_global = lm_global[np.argmin(
                np.hypot(lm_pos[:, 0] - lattice.positions[k, 0],
                         lm_pos[:, 1] - lattice.positions[k, 1]))]
            sur_global = np.atleast_1d(sur_global)
        r = np.hypot(cone_pos_full[sur_global, 0] - lattice.positions[k, 0],
                     cone_pos_full[sur_global, 1] - lattice.positions[k, 1])

        # blend the 3 nearest node double-exponentials (evaluated on THIS
        # cell's own cone distances), each scaled by its node weight
        sw = np.zeros(len(sur_global))
        s_gain = 0.0
        for wi, ni in zip(w_node_all[k], idx_all[k]):
            fn = node_funcs[ni]
            with np.errstate(over="ignore", invalid="ignore"):
                w = (fn["Kwide"] * np.exp(-r / fn["Rwide"])
                     + fn["Knarrow"] * np.exp(-r / fn["Rnarrow"]))
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            sw += wi * w
            s_gain += wi * fn["s"]

        # noisy scalar multiplier (section 2.4.1): match C&K variance;
        # normalize the surround profile to sum 1, then scale by the
        # surround DC gain s (consistent with optimize_surround)
        sw = s_gain * sw / (np.abs(sw).sum() + 1e-12)
        noise = 1.0 + rng.normal(0.0, 0.12)
        all_sw[k] = sw * max(noise, 0.2)
        all_sur_idx[k] = sur_global

    return {
        "surround_weights": all_sw,
        "surround_idx": all_sur_idx,
        "node_functions": node_funcs,
        "node_positions": node_positions,
        "omega": omega,
        "l_fracs": l_fracs,
    }
