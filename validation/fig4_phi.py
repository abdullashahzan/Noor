"""Validation gate 2: Fig. 4 -- spatial compactness / spectral purity tradeoff.

Paper Fig. 4: 3.0 x 0.5 deg mosaics at 12 deg, synthesized under phi = 1.0,
0.5, 0.0.  phi=1 -> maximal spatial compactness (uniform tiling); phi=0 ->
maximal spectral purity (RF centers become spatially disordered/overlapping).
"""
from __future__ import annotations

import numpy as np

from common import savefig, plot_cone_mosaic
import matplotlib.pyplot as plt

from noor.cone_mosaic import ConeMosaic, MosaicLattice
from noor.center import connect_stage2a, connect_stage2b
from noor.rgc import MRGCMosaic
from noor import params as P


def main():
    phi_vals = [1.0, 0.5, 0.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    fig.suptitle("Fig. 4 validation -- phi tradeoff at 12 deg (stage 2B)",
                 fontsize=11)

    report = []
    for ax, phi in zip(axes, phi_vals):
        rng = np.random.default_rng(3)
        mosaic = ConeMosaic.generate((3.0, 0.5), (12.0, 0.0), rng=rng)
        lattice = MosaicLattice.generate((3.0, 0.5), (12.0, 0.0), rng=rng)
        conn2a = connect_stage2a(mosaic, lattice, rng=rng)
        conn = connect_stage2b(mosaic, lattice, conn2a, phi=phi, rng=rng)

        plot_cone_mosaic(ax, mosaic, s=10, show_s=False)
        cone_idx = conn["cone_idx"]
        for k, cones in enumerate(conn["rf_cones"]):
            if len(cones) == 0:
                continue
            pts = mosaic.positions[cone_idx[cones]]
            cx, cy = pts.mean(axis=0)
            r = max(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy).max(), 0.012) + 0.012
            ax.add_patch(plt.Circle((cx, cy), r, fill=False, ec="green",
                                    lw=0.7, alpha=0.85))

        # spectral purity stats
        imp = []
        for cones in conn["rf_cones"]:
            if not cones:
                continue
            ts = mosaic.types[cone_idx[cones]]
            n_l = np.sum(ts == "L")
            n_m = np.sum(ts == "M")
            imp.append(min(n_l, n_m) / (n_l + n_m) if n_l + n_m else 0.0)
        imp = np.array(imp)
        report.append((phi, imp.mean(), len(conn["rf_cones"])))

        ax.set_title(f"phi = {phi:.1f}\nspectral impurity: {imp.mean():.2f}")
        ax.set_xlabel("x (deg)")
        ax.set_aspect("equal")
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-0.35, 0.35)

    axes[0].set_ylabel("y (deg)")
    fig.tight_layout()
    savefig(fig, "fig4_phi.png")

    print("\nPhi report (paper: phi=1 tiling uniform, phi=0 disordered/overlap):")
    ok = True
    for phi, imp, n in report:
        print(f"  phi={phi:.1f}: mean spectral impurity = {imp:.3f} "
              f"(cells n={n})")
    # The qualitative gate: phi=0 maximizes spectral purity (min impurity),
    # phi=1 maximizes spatial compactness (impurity can rise as tiling is
    # prioritized over spectral purity).
    if report[0][1] < report[-1][1]:
        print("  FAIL: impurity should DECREASE from phi=1 to phi=0 "
              "(phi=0 maximizes spectral purity)")
        ok = False
    else:
        print("  PASS: spectral purity increases as phi -> 0 (impurity decreases)")
    print(f"\nFig 4 gate: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    main()
