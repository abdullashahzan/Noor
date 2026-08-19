"""Shared plotting/analysis helpers for the validation suite."""
from __future__ import annotations

import os
import sys

import numpy as np

# Make the package importable when running scripts from validate/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def savefig(fig, name: str, dpi: int = 150):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")
    return path


def cone_color(t):
    """Plot color for a cone type."""
    return {"L": "#e53935", "M": "#43a047", "S": "#1e88e5"}.get(t, "#888888")


def plot_cone_mosaic(ax, mosaic, s=8, alpha=0.9, show_s=True, label=True):
    """Scatter the cone mosaic on `ax` (positions are patch-local, deg)."""
    for t in ("L", "M", "S"):
        mask = mosaic.types == t
        if not show_s and t == "S":
            continue
        ax.scatter(mosaic.positions[mask, 0], mosaic.positions[mask, 1],
                   s=s, c=cone_color(t), alpha=alpha, label=t if label else None,
                   edgecolors="none")
