"""Validation gate 3: Fig. 6/8 -- vSTF DoG fits vs Croner & Kaplan.

Paper Fig. 6: typical mRGC vSTF fit with DoG; ratios Rs/Rc and
Ks/Kc*(Rs/Rc)^2 track the Croner & Kaplan population means across
 eccentricity (Fig. 8, 66,128 synthetic mRGCs).  Stage 3B fits the DoG
CONSTRAINED so both shape ratios lie within tau = 0.15 of the C&K means
(Eq. B11); the residual between vSTF and the constrained fit is the error
signal.  We synthesize small mosaics at several eccentricities, compute each
cell's vSTF (linear model, with optics), fit the constrained DoG, and check
(1) the achieved ratios sit within tau of the C&K targets and (2) the
residual is small (vSTF genuinely DoG-like).
"""
from __future__ import annotations

import numpy as np

from common import savefig
import matplotlib.pyplot as plt

from noor.rgc import build_mosaic
from noor import params as P
from noor.surround import fit_dog_constrained


def main():
    eccs = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    omega = np.logspace(np.log10(0.15), np.log10(50.0), 28)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle("Fig. 6/8 validation -- vSTF DoG ratios vs Croner & Kaplan",
                 fontsize=11)

    all_rs_rc, all_ks, all_res = [], [], []
    for e in eccs:
        # smaller patches at foveal eccentricities: only need median ratios
        extent = (0.6, 0.3) if e < 1.0 else ((0.8, 0.4) if e < 2.0
                                             else (1.6, 0.5))
        m = build_mosaic(extent, (e, 0.0), seed=int(10 + e))
        # sample up to GATE_MAX_CELLS for population statistics (paper Fig. 8
        # uses 66,128 mRGCs; a few hundred per eccentricity is ample for the
        # gate and keeps runtime sane)
        cell_idx = np.arange(m.n_cells)
        if m.n_cells > P.GATE_MAX_CELLS:
            rng = np.random.default_rng(int(1000 + e))
            cell_idx = rng.choice(cell_idx, size=P.GATE_MAX_CELLS, replace=False)
        vstf = m.vstf(omega, theta=0.0, use_optics=True, cells=cell_idx)
        t_rs, t_ks = _ck_targets(e)
        rs_rc, ks, res = [], [], []
        for j, k in enumerate(cell_idx):
            if m.center_conn["rf_cones"][k].size == 0:
                continue
            dog = fit_dog_constrained(omega, vstf[j], t_rs, t_ks, max_nfev=300)
            if np.isfinite(dog["Rs/Rc"]) and np.isfinite(dog["Ks/Kc*(Rs/Rc)^2"]):
                rs_rc.append(dog["Rs/Rc"])
                ks.append(dog["Ks/Kc*(Rs/Rc)^2"])
                res.append(dog["residual"])
        rs_rc, ks, res = np.array(rs_rc), np.array(ks), np.array(res)
        if len(rs_rc) == 0:
            continue
        all_rs_rc.append((e, rs_rc))
        all_ks.append((e, ks))
        all_res.append((e, res))

    # panels
    ax = axes[0]
    for e, vals in all_rs_rc:
        ax.scatter([e] * len(vals), vals, s=6, alpha=0.5, c="#1e88e5")
    ax.plot(P.CK_ECC_DEG, P.CK_RS_RC, "k--", lw=2, label="C&K mean (target)")
    ax.set_xscale("log")
    ax.set_xlabel("eccentricity (deg)")
    ax.set_ylabel("Rs/Rc")
    ax.set_title("surround/center radius ratio")
    ax.legend()

    ax = axes[1]
    for e, vals in all_ks:
        ax.scatter([e] * len(vals), vals, s=6, alpha=0.5, c="#43a047")
    ax.plot(P.CK_ECC_DEG, P.CK_KS_KC_RSRC2, "k--", lw=2, label="C&K mean (target)")
    ax.set_xscale("log")
    ax.set_xlabel("eccentricity (deg)")
    ax.set_ylabel("Ks/Kc*(Rs/Rc)^2")
    ax.set_title("integrated sensitivity ratio")
    ax.legend()

    # example vSTF + DoG fit (like paper Fig. 6A).  The illustrated cell is
    # NOT the argmax-center-weight cell: that v1-era choice coincided with the
    # old medians and then mismatched the fixed-mosaic medians (audit MIN-1).
    # We fit every example-mosaic cell and pick the one whose ratios are
    # NEAREST the gate's reported 4 deg population medians, so the example is
    # representative of the table numbers, not a lucky draw.
    ax = axes[2]
    m = build_mosaic((1.2, 0.4), (4.0, 0.0), seed=42)
    vstf = m.vstf(omega, theta=0.0, use_optics=True)
    t_rs, t_ks = _ck_targets(4.0)
    cands = []
    for k in range(m.n_cells):
        if m.center_conn["rf_cones"][k].size == 0:
            continue
        d = fit_dog_constrained(omega, vstf[k], t_rs, t_ks, max_nfev=300)
        if np.isfinite(d["Rs/Rc"]) and np.isfinite(d["Ks/Kc*(Rs/Rc)^2"]):
            cands.append((k, d))
    ref_rs = float(np.median(dict(all_rs_rc)[4.0]))
    ref_ks = float(np.median(dict(all_ks)[4.0]))
    best = min(cands, key=lambda kd: ((kd[1]["Rs/Rc"] - ref_rs) / t_rs) ** 2
               + ((kd[1]["Ks/Kc*(Rs/Rc)^2"] - ref_ks) / t_ks) ** 2)
    k, dog = best
    # Plot EXACTLY the pair the fit + residual are defined on.  The
    # constrained fit peak-normalizes the vSTF internally
    # (surround.py fit_dog_constrained: v = v / v.max()), so the fit curve
    # and res=0.01 live on the peak-normalized scale -- plotting the raw
    # vSTF against them showed a ~2.7x amplitude mismatch that visually
    # contradicted the reported residual (3rd-audit finding, 2026-08-06).
    # Ratios and residuals in the gate table are scale-invariant; only this
    # panel was inconsistent.
    v_ex = np.maximum(vstf[k], 0.0)
    v_ex = v_ex / v_ex.max()
    ax.semilogx(omega, v_ex, "o", ms=4, c="#00acc1",
                label="model vSTF (peak-normalized)")
    ax.semilogx(omega, _dog_eval_safe(dog, omega), "-", c="k", lw=1.5,
                label="DoG fit")
    ax.set_xlabel("spatial frequency (c/deg)")
    ax.set_ylabel("response modulation (peak-normalized)")
    ax.set_title(f"example cell (ecc 4 deg, nearest 4-deg median): "
                 f"Rs/Rc={dog['Rs/Rc']:.2f}, "
                 f"Ks/Kc*(Rs/Rc)^2={dog['Ks/Kc*(Rs/Rc)^2']:.2f}, "
                 f"res={dog['residual']:.2f}", fontsize=10)
    # regression guard: the plotted pair must be the pair the residual is
    # defined on (both peak at 1 on the normalized scale)
    fit_peak = float(np.max(_dog_eval_safe(dog, omega)))
    assert abs(fit_peak - 1.0) < 0.10, \
        f"fit peak {fit_peak:.3f} not on the peak-normalized scale"
    print(f"\n  example cell {k} (4 deg, nearest-median): raw peak "
          f"{float(np.max(vstf[k])):.3f}, fit peak {fit_peak:.3f}, "
          f"res {dog['residual']:.3f} (computed on the peak-normalized pair)")
    ax.legend()

    fig.tight_layout()
    savefig(fig, "fig6_vstf_dog.png")

    # ---- numeric gate --------------------------------------------------------
    print("\nvSTF/DoG report (paper: ratios within tau=0.15 of C&K means, "
          "residual small):")
    ok = True
    for e, rs_rc in all_rs_rc:
        ks = dict(all_ks)[e]
        res = dict(all_res)[e]
        t_rs, t_ks = _ck_targets(e)
        med_rs, med_ks = np.median(rs_rc), np.median(ks)
        in_rs = (1 - P.DOG_TOL) * t_rs <= med_rs <= (1 + P.DOG_TOL) * t_rs
        in_ks = (1 - P.DOG_TOL) * t_ks <= med_ks <= (1 + P.DOG_TOL) * t_ks
        med_res = np.median(res)
        ok &= (in_rs and in_ks and med_res < 0.15)
        print(f"  ecc={e:5.1f}: median Rs/Rc={med_rs:5.2f} (tgt {t_rs:4.2f}) "
              f"{'OK' if in_rs else 'OUT'}; Ks/Kc*R2={med_ks:5.2f} (tgt {t_ks:4.2f}) "
              f"{'OK' if in_ks else 'OUT'}; med res={med_res:.3f} "
              f"{'OK' if med_res < 0.15 else 'OUT'}")
    print(f"\nFig 6/8 gate: {'PASS' if ok else 'FAIL'}")
    return ok


def _ck_targets(ecc_deg):
    t_rs = np.interp(ecc_deg, P.CK_ECC_DEG, P.CK_RS_RC)
    t_ks = np.interp(ecc_deg, P.CK_ECC_DEG, P.CK_KS_KC_RSRC2)
    return t_rs, t_ks


def fit_dog_safe(omega, vstf):
    from noor.surround import fit_dog
    v = np.asarray(vstf, dtype=float)
    if v.max() == 0:
        return dict(Kc=0, Rc=0.01, Ks=0, Rs=0.01, **{"Rs/Rc": np.nan, "Ks/Kc*(Rs/Rc)^2": np.nan})
    try:
        return fit_dog(omega, v)
    except Exception:
        return dict(Kc=0, Rc=0.01, Ks=0, Rs=0.01, **{"Rs/Rc": np.nan, "Ks/Kc*(Rs/Rc)^2": np.nan})


def _dog_eval_safe(dog, omega):
    from noor.surround import _dog_eval
    return _dog_eval(dog, omega)


if __name__ == "__main__":
    main()
