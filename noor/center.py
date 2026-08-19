"""Cone-to-RF-center connectivity (Paper A, Stage 2).

Stage 2A  convergent-only connections (Eq. A1; Appendix A.1)
    npool(e) = floor(Dcones(e)/DmRGCRF(e)); draw nearest unconnected L/M cones
    within CONNECT_FRAC_SPACING * local RF spacing; leftovers go to nearest RF.
    S cones are not connected (they do not contribute to ON-center mRGCs).

Stage 2B  optimization of connections (Appendix A.2)
    Cost C(t,ti) = phi*C_chi + (1-phi)*C_lambda  (Eq. A2)
      C_chi   = C_chiN + C_chiO   (Eq. A3)
      C_chiN  = |(NL+NM)_t - (NL+NM)_ti|          (Eq. A4, numerosity diff)
      C_chiO  = 1 / (||Pt-Pti|| / (sigma_t+sigma_ti))  (Eq. A5, overlap)
      C_lambda= min(NL,NM)/(NL+NM)                (Eq. A7, spectral impurity)
    Step 1: transfers from higher-numerosity neighbors; step 2: swaps.
    phi = 1.0 -> max spatial compactness (paper default), phi = 0 -> max purity.

Stage 2C  divergent connections (Appendix A.3)
    Super-Gaussian ellipsoid G(x,y,n) (Eq. A8/A9); exponent n(e) sigmoidal from
    10 (fovea, flat-top, minimal divergence) to 2 (>=15 deg, Gaussian,
    in-vitro RF overlap [32]).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import params as P
from .cone_mosaic import (ConeMosaic, MosaicLattice, npool_cones,
                          _local_spacing, _local_spacing_vec, on_rgc_density_per_deg2)


# ---------------------------------------------------------------------------
# Stage 2A - convergent-only connections
# ---------------------------------------------------------------------------
def connect_stage2a(mosaic: ConeMosaic, lattice: MosaicLattice,
                    rng: np.random.Generator | None = None) -> dict:
    """Connect each L/M cone to exactly one RF center (mutually exclusive).

    Returns a connectivity dict:
        center_cone_idx : list over RF cells of arrays of cone indices (L/M only)
        center_weights  : list over RF cells of weight arrays (1.0 for 2A)
    """
    if rng is None:
        rng = np.random.default_rng(P.SEED)

    lm = mosaic.lm_mask()
    cone_pos = mosaic.positions[lm]
    cone_idx = np.nonzero(lm)[0]
    n_cone = len(cone_idx)

    rf_pos = lattice.positions
    n_rf = len(rf_pos)

    # npool for each RF center (Eq. A1), evaluated at the RF's eccentricity
    n_pool = npool_cones(lattice.ecc)

    # local RF spacing for the connection-distance limit
    rf_spacing = _local_spacing_vec(on_rgc_density_per_deg2,
                                    lattice.center_deg[0] + rf_pos[:, 0],
                                    lattice.center_deg[1] + rf_pos[:, 1])
    max_dist = P.CONNECT_FRAC_SPACING * rf_spacing

    # Build tree of cones (L/M only)
    cone_tree = cKDTree(cone_pos)
    rf_tree = cKDTree(rf_pos)

    assigned = np.zeros(n_cone, dtype=bool)
    # cone -> RF assignment (fill later)
    cone_to_rf = np.full(n_cone, -1, dtype=int)
    # rf -> list of cone indices (into cone_idx)
    rf_cones: list[list[int]] = [[] for _ in range(n_rf)]

    # Process RF centers from center outward (paper: "Starting with the cell
    # whose RF center is at the most central location ... move outward")
    order = np.argsort(lattice.ecc)
    for k in order:
        if n_pool[k] <= 0:
            continue
        # nearest unconnected cones (query exactly npool candidates)
        kq = max(1, min(int(n_pool[k]), n_cone))
        d, idx = cone_tree.query(rf_pos[k], k=kq)
        d, idx = np.atleast_1d(d), np.atleast_1d(idx)
        for dist_j, j in zip(d, idx):
            if len(rf_cones[k]) >= n_pool[k]:
                break
            if assigned[j]:
                continue
            if dist_j > max_dist[k]:
                continue
            assigned[j] = True
            cone_to_rf[j] = k
            rf_cones[k].append(int(j))

    # Any unconnected cones -> nearest RF center (paper: "Any L- and M-cones
    # that remain unconnected ... are then connected to their nearest mRGC
    # center, so that all cones are connected to one mRGC center")
    unassigned = np.nonzero(~assigned)[0]
    if len(unassigned):
        d, idx = cone_tree.query(rf_pos, k=1)
        # for each unassigned cone find nearest RF
        d2, idx2 = rf_tree.query(cone_pos[unassigned], k=1)
        for j, k in zip(unassigned, idx2):
            if cone_to_rf[j] == -1:
                cone_to_rf[j] = int(k)
                rf_cones[int(k)].append(int(j))

    return {
        "rf_cones": rf_cones,           # list of lists of cone indices (into cone_idx)
        "cone_idx": cone_idx,           # global mosaic indices of L/M cones
        "cone_to_rf": cone_to_rf,
        "n_pool": n_pool,
    }


# ---------------------------------------------------------------------------
# Stage 2B - optimize connections (phi tradeoff)
# ---------------------------------------------------------------------------
class _CellState:
    """Incremental per-RF-center state: numerosity, centroid, sigma, L/M counts.
    All updated in O(cones) per cone move; costs are then O(1) to evaluate."""
    __slots__ = ("n", "cent", "sig", "nL", "nM", "cones", "cone_types", "cone_pos")

    def __init__(self, cones, cone_pos, cone_types):
        self.cone_pos = cone_pos
        self.cone_types = cone_types
        self.cones = list(cones)
        self._rebuild()

    def _rebuild(self):
        c = self.cones
        self.n = len(c)
        if c:
            pts = self.cone_pos[c]
            self.cent = pts.mean(axis=0)
            self.sig = pts.std(axis=0).mean() + 1e-9
            self.nL = int(np.sum(self.cone_types[c] == "L"))
            self.nM = int(np.sum(self.cone_types[c] == "M"))
        else:
            self.cent = np.zeros(2)
            self.sig = 1e-9
            self.nL = self.nM = 0

    def impurity(self):
        """Eq. A7: C_lambda = min(NL,NM)/(NL+NM)."""
        d = self.nL + self.nM
        return min(self.nL, self.nM) / d if d else 0.0

    def add(self, j):
        """Add cone j (O(1) weighted centroid update; sigma via rebuild, n<=~10)."""
        p = self.cone_pos[j]
        if self.n:
            self.cent = (self.cent * self.n + p) / (self.n + 1)
        else:
            self.cent = p.copy()
        self.cones.append(int(j))
        self.n += 1
        if self.cone_types[j] == "L":
            self.nL += 1
        else:
            self.nM += 1
        self._rebuild_sig()

    def remove(self, j):
        self.cones.remove(int(j))
        self._rebuild()

    def _rebuild_sig(self):
        pts = self.cone_pos[self.cones]
        self.sig = pts.std(axis=0).mean() + 1e-9


def _mk_states(rf_cones, cone_pos, cone_types):
    return [_CellState(c, cone_pos, cone_types) for c in rf_cones]


def _pair_cost_chi(st_t, st_ti):
    """Eq. A3-A5 pairwise: C_chi = |Nt-Nti| + 1/(||Pt-Pti||/(sigt+sigti))."""
    c_chiN = abs(st_t.n - st_ti.n)                          # Eq. A4
    denom = np.hypot(st_t.cent[0] - st_ti.cent[0],
                     st_t.cent[1] - st_ti.cent[1]) / (st_t.sig + st_ti.sig)
    c_chiO = 1.0 / (denom + 1e-9)                           # Eq. A5
    return c_chiN + c_chiO


def _pair_cost(st_t, st_ti, phi):
    """Eq. A2 pairwise total cost (O(1))."""
    return phi * _pair_cost_chi(st_t, st_ti) + (1 - phi) * (st_t.impurity() + st_ti.impurity())


def connect_stage2b(mosaic: ConeMosaic, lattice: MosaicLattice,
                    stage2a: dict, phi: float = P.PHI_DEFAULT,
                    rng: np.random.Generator | None = None) -> dict:
    """Refine stage-2A connections by transfers and swaps (Appendix A.2).

    Returns a new connectivity dict (same structure as stage 2A) with
    `phi` recorded.  Implements the paper's two-step heuristic:
      (1) transfers from neighbors with numerosity >= target+2,
      (2) swaps with any of the 6 nearest neighbors.
    Costs are evaluated pairwise in O(1) using incremental cell state.
    """
    if rng is None:
        rng = np.random.default_rng(P.SEED)

    cone_idx = stage2a["cone_idx"]
    cone_types = mosaic.types[cone_idx]
    cone_pos = mosaic.positions[cone_idx]
    rf_pos = lattice.positions
    n_rf = len(rf_pos)

    states = _mk_states(stage2a["rf_cones"], cone_pos, cone_types)
    rf_tree = cKDTree(rf_pos)

    max_n = max((s.n for s in states), default=1)

    def nbrs_of(t):
        d, nbrs = rf_tree.query(rf_pos[t], k=min(7, n_rf))
        nbrs = np.atleast_1d(nbrs)
        return [int(j) for j in nbrs if j != t]

    # --- Step 1: transfers (donors with numerosity >= target + 2) ----------
    for pass_target in range(1, max_n + 1):
        targets = [k for k in range(n_rf) if states[k].n == pass_target]
        targets.sort(key=lambda k: lattice.ecc[k])
        for t in targets:
            st_t = states[t]
            for ti in nbrs_of(t):
                st_ti = states[ti]
                if st_ti.n < st_t.n + 2:
                    continue
                # best single-cone transfer from ti to t
                best = None
                for j in list(st_ti.cones):
                    # simulate: j: ti -> t
                    cost_before = _pair_cost(st_t, st_ti, phi)
                    st_t.add(j)
                    st_ti.remove(j)
                    cost_after = _pair_cost(st_t, st_ti, phi)
                    if cost_after < cost_before and (best is None or cost_after < best[0]):
                        best = (cost_after, ti, j)
                    # revert
                    st_t.remove(j)
                    st_ti.add(j)
                if best is not None:
                    _, ti_b, j = best
                    st_ti_b = states[ti_b]
                    st_t.add(j)
                    st_ti_b.remove(j)

    # --- Step 2: swaps with nearest neighbors --------------------------------
    for pass_target in range(1, max_n + 1):
        targets = [k for k in range(n_rf) if states[k].n == pass_target]
        targets.sort(key=lambda k: lattice.ecc[k])
        for t in targets:
            st_t = states[t]
            best = None
            for ti in nbrs_of(t):
                st_ti = states[ti]
                for j in list(st_t.cones):
                    for ji in list(st_ti.cones):
                        cost_before = _pair_cost(st_t, st_ti, phi)
                        # simulate swap
                        st_t.remove(j)
                        st_ti.add(j)
                        st_ti.remove(ji)
                        st_t.add(ji)
                        cost_after = _pair_cost(st_t, st_ti, phi)
                        if cost_after < cost_before and (best is None or cost_after < best[0]):
                            best = (cost_after, ti, j, ji)
                        # revert
                        st_t.remove(ji)
                        st_ti.add(ji)
                        st_ti.remove(j)
                        st_t.add(j)
            if best is not None:
                _, ti_b, j, ji = best
                st_ti_b = states[ti_b]
                st_t.remove(j)
                st_ti_b.add(j)
                st_ti_b.remove(ji)
                st_t.add(ji)

    rf_cones = [s.cones for s in states]
    cone_to_rf = np.full(len(cone_idx), -1, dtype=int)
    for k, cones in enumerate(rf_cones):
        for j in cones:
            cone_to_rf[j] = k

    return {
        "rf_cones": rf_cones,
        "cone_idx": cone_idx,
        "cone_to_rf": cone_to_rf,
        "phi": phi,
    }


# ---------------------------------------------------------------------------
# Stage 2C - divergent connections (super-Gaussian weights)
# ---------------------------------------------------------------------------
def supergaussian_exponent(ecc_deg: np.ndarray) -> np.ndarray:
    """Super-Gaussian exponent n(e): 10 below 7 deg, 2 at/above 15 deg,
    sigmoidal in between (paper Fig. 5A)."""
    e = np.asarray(ecc_deg, dtype=float)
    return P.N_PERIPHERY + (P.N_FOVEA - P.N_PERIPHERY) / (
        1.0 + np.exp(P.N_SIGMOID_SLOPE * (e - P.N_SIGMOID_MID_DEG))
    )


def _supergaussian_weights(rf_pos_k, cone_pos_near, sigma_x, sigma_y, alpha, n):
    """Eq. A8/A9: G(x,y,n) evaluated at cone positions near RF center k."""
    dx = cone_pos_near[:, 0] - rf_pos_k[0]
    dy = cone_pos_near[:, 1] - rf_pos_k[1]
    x = dx * np.cos(alpha) + dy * np.sin(alpha)
    y = -dx * np.sin(alpha) + dy * np.cos(alpha)
    xp = x / sigma_x
    yp = y / sigma_y
    r = np.sqrt(xp ** 2 + yp ** 2)
    return np.exp(-0.5 * r ** n)


def connect_stage2c(mosaic: ConeMosaic, lattice: MosaicLattice,
                    stage2b: dict, rng: np.random.Generator | None = None) -> dict:
    """Relax exclusivity: single cones may connect to multiple nearby RF
    centers, with weights from a super-Gaussian ellipsoid (Appendix A.3).

    For each RF center we fit an ellipse to its exclusively-connected cones
    (from stage 2B), then evaluate the super-Gaussian at all nearby cones.
    The ellipsoid is scaled so that G = k*e^{-1/2} at the most remote
    exclusively-connected cone (k chosen so neighboring RF maps abut at
    e^{-1/2} sensitivity; we use k = 1 as in the paper's Fig. 5F depiction).
    """
    if rng is None:
        rng = np.random.default_rng(P.SEED)

    rf_cones = stage2b["rf_cones"]
    cone_idx = stage2b["cone_idx"]
    cone_pos = mosaic.positions[cone_idx]
    rf_pos = lattice.positions
    n_rf = len(rf_pos)

    # exponent per RF center (from its eccentricity)
    n_e = supergaussian_exponent(lattice.ecc)

    # For each RF center, find cones within a LOCAL search radius: the
    # surround pooling never extends more than a few RF spacings, and a
    # whole-patch radius would make this O(n^2) at foveal densities.
    tree = cKDTree(cone_pos)
    local_spacing = _local_spacing_vec(
        on_rgc_density_per_deg2,
        lattice.center_deg[0] + rf_pos[:, 0],
        lattice.center_deg[1] + rf_pos[:, 1],
    )
    search_r = 4.0 * np.max(local_spacing)

    weights = [np.array([], dtype=float) for _ in range(n_rf)]
    cone_sets = [np.array([], dtype=int) for _ in range(n_rf)]

    for k in range(n_rf):
        excl = np.array(rf_cones[k], dtype=int)
        # Fit ellipse to exclusive cones (if >= 2 points; else use spacing)
        if len(excl) >= 2:
            pts = cone_pos[excl] - rf_pos[k]
            cov = np.cov(pts.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            sigma_x = np.sqrt(max(eigvals[0], 1e-9))
            sigma_y = np.sqrt(max(eigvals[1], 1e-9))
            alpha = np.arctan2(eigvecs[1, 1], eigvecs[0, 1]) if sigma_y > sigma_x else \
                    np.arctan2(eigvecs[1, 0], eigvecs[0, 0])
            sigma_x, sigma_y = max(sigma_x, 1e-9), max(sigma_y, 1e-9)
        else:
            s = _local_spacing(on_rgc_density_per_deg2,
                                lattice.center_deg[0] + rf_pos[k, 0],
                                lattice.center_deg[1] + rf_pos[k, 1])
            sigma_x = sigma_y = 0.6 * s
            alpha = 0.0

        # Scale so G at the most remote exclusive cone = k*e^{-1/2}
        if len(excl):
            g_excl = _supergaussian_weights(rf_pos[k], cone_pos[excl], sigma_x, sigma_y, alpha, n_e[k])
            g_remote = g_excl.max()
            if g_remote > 1e-12:
                scale = np.sqrt(-2.0 * np.log(g_remote)) ** (1.0 / n_e[k]) if g_remote < 1.0 else 1.0
                # Adjust sigma: we want G(remote) = e^{-1/2}.  Since G ~ exp(-0.5*r^n),
                # r_remote^n = 1 -> scale radii so max r maps to 1.
                if g_remote < 1.0:
                    r_remote = (-2.0 * np.log(g_remote)) ** (1.0 / n_e[k])
                    sigma_x *= r_remote
                    sigma_y *= r_remote

        # Nearby cones (all L/M cones in patch; S not connected)
        near = tree.query_ball_point(rf_pos[k], r=search_r)
        near = np.array([j for j in near if mosaic.types[cone_idx[j]] in ("L", "M")], dtype=int)
        if not len(near):
            continue
        w = _supergaussian_weights(rf_pos[k], cone_pos[near], sigma_x, sigma_y, alpha, n_e[k])
        # Keep cones with weight >= 0.05 (numerical floor); renormalize? The
        # paper keeps raw weights; the RF-center sum is normalized at response
        # time (Eq. 4).  We store raw weights.
        keep = w >= 0.01
        weights[k] = w[keep]
        cone_sets[k] = near[keep]

    return {
        "rf_cones": cone_sets,
        "center_weights": weights,
        "cone_idx": cone_idx,
        "exponent": n_e,
        "phi": stage2b.get("phi", P.PHI_DEFAULT),
    }
