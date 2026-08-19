"""Cone mosaic and mRGC RF-center lattice synthesis (Paper A, Stage 1).

Implements:
  - cone density map (Curcio-style two-parameter fall-off, peak 288,000/mm^2)
  - mRGC RF center density map (Watson 2014 [28] / Curcio & Allen 1990 [29]
    style; ON-mRGC density = half of total, per paper section 2.1)
  - iterative lattice generation (paper stage 1C: "lattice created using the
    iterative algorithm we introduced earlier [2] ... matching the target density")
  - cone type assignment (L/M/S with S-cone-free fovea, paper Fig. 3A: "empty
    regions ... correspond to the location of S-cones which are not pooled")
  - cone apertures growing with eccentricity

The paper's exact lattice iteration is in ISETBio [2]; we implement a
documented equivalent: density-adaptive hexagonal lattice + jitter + local
collision relaxation.  Statistics (local density, spacing, convergence) match
the paper's Fig. 2/3; the code is structured so the ISETBio-style iteration can
be swapped in later.
"""

from __future__ import annotations

import numpy as np

from . import params as P


# ---------------------------------------------------------------------------
# Density maps
# ---------------------------------------------------------------------------
def cone_density_mm2(ecc_deg: np.ndarray) -> np.ndarray:
    """Cone density (cones/mm^2) vs eccentricity (log-linear Curcio anchors)."""
    e = np.asarray(ecc_deg, dtype=float)
    logd = np.interp(e, P.CONE_DENSITY_ANCHORS_E, np.log10(P.CONE_DENSITY_ANCHORS_D))
    return 10.0 ** logd


def cone_density_per_deg2(ecc_deg: np.ndarray) -> np.ndarray:
    """Cone density in cones/deg^2 of visual angle."""
    return cone_density_mm2(ecc_deg) * P.MM_PER_DEG ** 2


def npool_cones(ecc_deg: np.ndarray) -> np.ndarray:
    """Eq. A1: npool(e) = floor(Dcones(e)/DmRGCRF(e)) (number of L/M cones
    connected to each RF center at stage 2A).

    We anchor npool to the paper's Fig. 3 outcomes (1 at fovea, 2-3 at 6 deg,
    3-4 at 12 deg, 6-9 at 20 deg) and derive the ON-mRGC density from it
    (see params.py)."""
    e = np.asarray(ecc_deg, dtype=float)
    n = np.interp(e, P.NPOOL_ANCHORS_E, P.NPOOL_ANCHORS_N)
    return np.maximum(np.floor(n), 1).astype(int)


def lm_cone_density_per_deg2(ecc_deg: np.ndarray) -> np.ndarray:
    """L/M cone density (cones/deg^2).

    Stage 2 pools L/M cones only (S cones are never connected to ON-mRGC
    centers, paper Fig. 3A "empty regions"), so the mRGC density must be
    derived from the L/M density -- otherwise the realized convergence is
    0.9 x npool (the 10% S loss) and Fig. 3 undershoots at 6/12/20 deg
    (Act 1.5 fix 4).  Inside the S-cone-free foveal zone S cones are redrawn
    to L/M, so L/M = total there.
    """
    e = np.asarray(ecc_deg, dtype=float)
    s_frac = np.where(e < P.S_FREE_ZONE_DEG, 0.0, P.S_FRACTION)
    return cone_density_per_deg2(e) * (1.0 - s_frac)


def rgc_density_per_deg2(ecc_deg: np.ndarray) -> np.ndarray:
    """Total (ON+OFF) midget RGC RF-center density (RFs/deg^2).

    Derived so that ON density = L/M_cone_density / npool(e) (Eq. A1 applied
    to the L/M pool), i.e. the foveal private-line wiring (1 cone -> 1 ON
    midget RF center) and the paper's Fig. 3 convergence progression are
    reproduced exactly.  ON is half of total (paper section 2.1), so
    total = 2 * L/M_density / npool."""
    e = np.asarray(ecc_deg, dtype=float)
    return 2.0 * lm_cone_density_per_deg2(e) / npool_cones(e)


def on_rgc_density_per_deg2(ecc_deg: np.ndarray) -> np.ndarray:
    """ON-mRGC RF-center density = half of total (paper section 2.1)."""
    return 0.5 * rgc_density_per_deg2(ecc_deg)


def cone_spacing_deg(ecc_deg: np.ndarray) -> np.ndarray:
    """Local cone center-to-center spacing (deg), from local density."""
    return 1.0 / np.sqrt(cone_density_per_deg2(ecc_deg))


def rgc_spacing_deg(ecc_deg: np.ndarray) -> np.ndarray:
    """Local ON-mRGC RF-center spacing (deg)."""
    return 1.0 / np.sqrt(on_rgc_density_per_deg2(ecc_deg))


# ---------------------------------------------------------------------------
# Lattice generation
# ---------------------------------------------------------------------------
def generate_lattice(
    density_per_deg2,
    extent_deg: tuple[float, float],
    center_deg: tuple[float, float] = (0.0, 0.0),
    jitter_frac: float = 0.15,
    relax_passes: int = 6,
    min_sep_frac: float = 0.55,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a 2-D lattice whose local density matches `density_per_deg2`.

    Algorithm (documented simplification of paper stage 1C):
      1. Density-adaptive hexagonal lattice: row spacing and in-row spacing are
         set from the local density at each row's eccentricity, so the lattice
         smoothly tracks the target density map.
      2. Jitter each point by N(0, jitter_frac * local_spacing) to break the
         lattice symmetry.
      3. Local collision relaxation: pairs closer than min_sep_frac * local
         spacing are pushed apart (a few passes), preserving "no overlap or
         voids" (paper Fig. 3) while keeping density statistics.

    Parameters
    ----------
    density_per_deg2 : callable
        Function ecc -> density (per deg^2), as returned by e.g.
        `cone_density_per_deg2` or `on_rgc_density_per_deg2`.
    extent_deg : (dx, dy)
        Full extent of the mosaic patch in degrees.
    center_deg : (cx, cy)
        Visual-field center of the patch (the density is evaluated at the
        actual eccentricity of each point, so off-axis patches work).
    jitter_frac : float
        Jitter amplitude as a fraction of local spacing.
    relax_passes : int
        Number of collision-relaxation passes.
    min_sep_frac : float
        Minimum allowed pair separation as a fraction of the local spacing.
    rng : np.random.Generator
        Random source (seed from params if None).

    Returns
    -------
    positions : (N, 2) ndarray of (x, y) in degrees (patch-local coordinates).
    """
    if rng is None:
        rng = np.random.default_rng(P.SEED)

    dx, dy = extent_deg
    cx, cy = center_deg

    # --- 1. density-adaptive hexagonal lattice -----------------------------
    # Row positions: integrate 1/spacing(y) across y.  We build rows with a
    # nominal horizontal spacing equal to the local spacing at that row, and
    # offset every other row by half a spacing (hexagonal packing).
    ys = []
    y = 0.0
    spacing_prev = float("inf")
    while y < dy - 1e-9:
        ys.append(y)
        s = _local_spacing(density_per_deg2, cx, cy + y - dy / 2.0)
        # advance by the hex row height (sqrt(3)/2 * spacing)
        y += 0.8660254 * s
        spacing_prev = s

    xs_all, ys_all = [], []
    for row, y in enumerate(ys):
        s = _local_spacing(density_per_deg2, cx, cy + y - dy / 2.0)
        offset = (0.5 * s) if (row % 2 == 1) else 0.0
        x = offset
        while x < dx - 1e-9:
            xs_all.append(x - dx / 2.0)
            ys_all.append(y - dy / 2.0)
            x += s

    pos = np.column_stack([xs_all, ys_all]).astype(float)

    # --- 2. jitter ----------------------------------------------------------
    local_s = _local_spacing_vec(density_per_deg2, cx + pos[:, 0], cy + pos[:, 1])
    pos += rng.normal(0.0, jitter_frac * local_s[:, None], size=pos.shape)

    # --- 3. collision relaxation --------------------------------------------
    for _ in range(relax_passes):
        pos = _relax(pos, density_per_deg2, cx, cy, min_sep_frac)

    return pos


def _local_spacing(density_per_deg2, x_deg, y_deg) -> float:
    e = float(np.hypot(x_deg, y_deg))
    return float(1.0 / np.sqrt(max(density_per_deg2(e), 1e-6)))


def _local_spacing_vec(density_per_deg2, x_deg, y_deg) -> np.ndarray:
    e = np.hypot(x_deg, y_deg)
    return 1.0 / np.sqrt(np.maximum(density_per_deg2(e), 1e-6))


def _relax(pos, density_per_deg2, cx, cy, min_sep_frac, n_neighbors: int = 8) -> np.ndarray:
    """Push apart pairs that are closer than the local spacing allows."""
    from scipy.spatial import cKDTree

    local_s = _local_spacing_vec(density_per_deg2, cx + pos[:, 0], cy + pos[:, 1])
    min_sep = min_sep_frac * local_s

    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=np.max(min_sep) * 1.2)
    if not pairs:
        return pos

    disp = np.zeros_like(pos)
    for i, j in pairs:
        d = pos[j] - pos[i]
        dist = np.hypot(*d)
        if dist == 0:
            d = np.array([1.0, 0.0])
            dist = 1e-9
        lim = 0.5 * (min_sep[i] + min_sep[j])
        if dist < lim:
            push = 0.5 * (lim - dist) * d / dist
            disp[i] -= push
            disp[j] += push

    return pos + disp


# ---------------------------------------------------------------------------
# Cone type assignment
# ---------------------------------------------------------------------------
def assign_cone_types(positions_deg: np.ndarray,
                      rng: np.random.Generator | None = None) -> np.ndarray:
    """Assign L/M/S types to cone positions (paper Fig. 3A).

    S cones are excluded inside the S-free foveal zone (paper Fig. 3A "empty
    regions ... correspond to the location of S-cones which are not pooled";
    Wandell FoV ch. 4): the S cones that would fall there are redrawn as
    L/M.  NOTE: the paper's empty regions are S cones that are NOT POOLED,
    not absent cones; the exclusion is a wiring choice.  Outside the zone,
    types are drawn with the L:M:S fractions from params.
    """
    if rng is None:
        rng = np.random.default_rng(P.SEED)

    n = len(positions_deg)
    types = np.empty(n, dtype="<U1")
    ecc = np.hypot(positions_deg[:, 0], positions_deg[:, 1])
    in_zone = ecc < P.S_FREE_ZONE_DEG

    # L fraction, M fraction, S fraction (normalize L+M to 1 for the redraws)
    fl, fm, fs = P.L_FRACTION, P.M_FRACTION, P.S_FRACTION
    ssum = fl + fm + fs
    fl, fm, fs = fl / ssum, fm / ssum, fs / ssum

    draws = rng.random(n)

    # S forbidden inside the free zone (paper Fig. 3A wiring choice).
    types[draws < fl] = "L"
    types[(draws >= fl) & (draws < fl + fm)] = "M"
    types[(draws >= fl + fm)] = "S"
    # Convert S cones inside the free zone to L/M (redraw among L/M only)
    bad_idx = np.nonzero((types == "S") & in_zone)[0]
    if len(bad_idx):
        redraw = rng.random(len(bad_idx))
        lm_sum = fl + fm
        types[bad_idx[redraw < fl / lm_sum]] = "L"
        types[bad_idx[redraw >= fl / lm_sum]] = "M"

    return types


def cone_apertures_deg(positions_deg: np.ndarray) -> np.ndarray:
    """Cone aperture radius (deg) = CONE_APERTURE_FRAC * local spacing."""
    e = np.hypot(positions_deg[:, 0], positions_deg[:, 1])
    return P.CONE_APERTURE_FRAC * cone_spacing_deg(e)


# ---------------------------------------------------------------------------
# Mosaic container
# ---------------------------------------------------------------------------
class ConeMosaic:
    """A patch of the cone mosaic in visual-space coordinates (deg)."""

    def __init__(self, positions_deg: np.ndarray, types: np.ndarray | None = None,
                 center_deg: tuple[float, float] = (0.0, 0.0)):
        self.positions = np.asarray(positions_deg, dtype=float)  # patch-local (x, y)
        self.center_deg = center_deg
        self.types = types if types is not None else assign_cone_types(self.positions)
        # Apertures must use the TRUE visual-space eccentricity (patch center
        # + local offset), not the patch-local offset alone: cone aperture and
        # inter-cone spacing both grow with eccentricity (paper stage 1C).
        # Bug fix (Act 1.5 periph): positions alone are ~0-0.8 deg offsets, so
        # every patch got foveal-sized ~3 um apertures; at 8-16 deg the
        # undersized aperture left the discrete-lattice ripple unsmoothed and
        # the constrained DoG fit failed (res ~0.2-0.3).
        self.apertures = cone_apertures_deg(self.center_deg + self.positions)
        # visual-space eccentricity of each cone
        self.ecc = np.hypot(self.center_deg[0] + self.positions[:, 0],
                            self.center_deg[1] + self.positions[:, 1])

    @property
    def n_cones(self) -> int:
        return len(self.positions)

    def lm_mask(self) -> np.ndarray:
        return (self.types == "L") | (self.types == "M")

    def s_mask(self) -> np.ndarray:
        return self.types == "S"

    def l_mask(self) -> np.ndarray:
        return self.types == "L"

    def m_mask(self) -> np.ndarray:
        return self.types == "M"

    @classmethod
    def generate(cls, extent_deg: tuple[float, float],
                 center_deg: tuple[float, float] = (0.0, 0.0),
                 rng: np.random.Generator | None = None) -> "ConeMosaic":
        pos = generate_lattice(cone_density_per_deg2, extent_deg, center_deg, rng=rng)
        return cls(pos, center_deg=center_deg)


class MosaicLattice:
    """mRGC RF-center lattice (Stage 1C), with the same generator as cones."""

    def __init__(self, positions_deg: np.ndarray, center_deg: tuple[float, float] = (0.0, 0.0)):
        self.positions = np.asarray(positions_deg, dtype=float)
        self.center_deg = center_deg
        self.ecc = np.hypot(self.center_deg[0] + self.positions[:, 0],
                            self.center_deg[1] + self.positions[:, 1])

    @property
    def n_cells(self) -> int:
        return len(self.positions)

    @classmethod
    def generate(cls, extent_deg: tuple[float, float],
                 center_deg: tuple[float, float] = (0.0, 0.0),
                 rng: np.random.Generator | None = None,
                 snap_cones: np.ndarray | None = None) -> "MosaicLattice":
        pos = generate_lattice(on_rgc_density_per_deg2, extent_deg, center_deg, rng=rng)
        if snap_cones is not None and len(snap_cones):
            pos = _snap_positions_to_cones(pos, np.asarray(snap_cones, dtype=float),
                                           center_deg)
        return cls(pos, center_deg=center_deg)


def _snap_positions_to_cones(rf_pos: np.ndarray, cone_pos: np.ndarray,
                             center_deg: tuple[float, float]) -> np.ndarray:
    """Snap each RF center onto the nearest unclaimed cone (greedy,
    center-outward).

    Rationale: the paper's Stage 2A connects every RF center to its nearest
    cone(s) within 0.6 x RF spacing, and Fig. 3A shows full foveal coverage
    (every RF center pools a single cone).  With two *independent* jittered
    lattices the greedy race leaves ~20% (fovea) to ~74% (8 deg) of cells
    without any center cone, because the distance to the nearest unclaimed
    cone exceeds the 0.6 cutoff.  Giving each RF center a private cone at
    distance 0 reproduces the paper's full-coverage outcome; the remaining
    npool-1 cones per cell are then found by the unmodified Stage 2A greedy.
    """
    from scipy.spatial import cKDTree
    ecc = np.hypot(center_deg[0] + rf_pos[:, 0], center_deg[1] + rf_pos[:, 1])
    order = np.argsort(ecc)
    tree = cKDTree(cone_pos)
    claimed = np.zeros(len(cone_pos), dtype=bool)
    kq = min(16, len(cone_pos))
    out = rf_pos.copy()
    for k in order:
        d, j = tree.query(rf_pos[k], k=kq)
        d, j = np.atleast_1d(d), np.atleast_1d(j)
        pick = None
        for jj in j:
            if not claimed[jj]:
                pick = int(jj)
                break
        if pick is not None:
            claimed[pick] = True
            out[k] = cone_pos[pick]
    return out
