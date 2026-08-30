"""mRGC response computation (Paper A, Eqs. 3-5) and mosaic assembly.

Eq. 4   Rstim(k,t) = (1/sum(Wcenter)) * [sum(Wcenter*Cstim) - sum(Wsurround*Cstim)]
Eq. 5   Cstim(:,t) = (Estim(:,t) - Ebkgnd(:)) / Ebkgnd(:)

This module also provides the high-level `build_mosaic` pipeline that runs
stages 1 -> 2A -> 2B -> 2C -> 3C and returns a self-contained `MRGCMosaic`
object with center and surround weight matrices, plus helpers to compute
vSTFs and CSFs.
"""

from __future__ import annotations

import numpy as np

from . import params as P
from .cone_mosaic import ConeMosaic, MosaicLattice
from .center import connect_stage2a, connect_stage2b, connect_stage2c
from .surround import surround_weights_all
from .optics import otf_visual


class MRGCMosaic:
    """A fully synthesized ON-midget RGC mosaic (stages 1-3).

    Holds the center and surround cone-weight matrices (Eq. 4) for every
    cell in the lattice, ready for response, vSTF, or CSF computations.
    """

    def __init__(self, mosaic: ConeMosaic, lattice: MosaicLattice,
                 center_conn: dict, surround_conn: dict):
        self.cone_mosaic = mosaic
        self.lattice = lattice
        self.center_conn = center_conn
        self.surround_conn = surround_conn

        # --- build weight matrices Wcenter, Wsurround (n_cells x n_cones_LM) --
        n_cells = lattice.n_cells
        cone_idx = center_conn["cone_idx"]
        n_lm = len(cone_idx)
        self.Wcenter = np.zeros((n_cells, n_lm), dtype=np.float32)
        self.Wsurround = np.zeros((n_cells, n_lm), dtype=np.float32)

        for k in range(n_cells):
            cc = center_conn["rf_cones"][k]
            if len(cc) == 0:
                continue
            cw = center_conn["center_weights"][k]
            if np.abs(cw).sum() > 0:
                cw = cw / np.abs(cw).sum()
            self.Wcenter[k, cc] = cw.astype(np.float32)
            sur_idx = surround_conn["surround_idx"][k]
            sw = surround_conn["surround_weights"][k]
            if len(sur_idx) and len(sw) == len(sur_idx):
                sur = np.asarray(sur_idx, dtype=int)
                sw = np.asarray(sw, dtype=float)
                lm_sel = mosaic.types[sur] != "S"
                col = np.searchsorted(cone_idx, sur[lm_sel])
                self.Wsurround[k, col] = sw[lm_sel].astype(np.float32)

        self._cone_pos = mosaic.positions[cone_idx]
        self._cone_types = mosaic.types[cone_idx]

    # ------------------------------------------------------------------
    @property
    def n_cells(self) -> int:
        return self.lattice.n_cells

    def response(self, cone_contrast: np.ndarray) -> np.ndarray:
        """Eq. 4: response of all cells to cone contrast responses.

        cone_contrast : (n_lm,) or (n_lm, n_t) array of Cstim values
        Returns (n_cells,) or (n_cells, n_t).
        """
        cc = np.asarray(cone_contrast, dtype=float)
        # matmul needs shape (n_lm, n_t); a 1-D input of length n_lm must be
        # column-shaped (n_lm, 1), but np.atleast_2d would give (1, n_lm).
        if cc.ndim == 1:
            cc = cc[:, None]
        else:
            cc = cc.reshape(cc.shape[0], -1)
        wc_sum = np.abs(self.Wcenter).sum(axis=1, keepdims=True)
        wc_sum[wc_sum == 0] = 1.0
        center_resp = self.Wcenter @ cc
        surround_resp = self.Wsurround @ cc
        resp = (center_resp - surround_resp) / wc_sum
        return resp[:, 0] if cone_contrast.ndim == 1 else resp

    def vstf(self, omega: np.ndarray, theta: float = 0.0,
             use_optics: bool = True,
             cells: np.ndarray | None = None) -> np.ndarray:
        """vSTF magnitude per cell (n_cells, n_omega) -- or (len(cells),
        n_omega) if a subset `cells` is given.

        Uses the full center-minus-surround weight map (extended surround
        cone set) -- this is the linear-model equivalent of the paper's
        forward grating simulation (Eqs. 3-4).  Vectorized: one phase x
        aperture matrix over ALL LM cones, then a single matmul for every
        cell."""
        om = np.atleast_1d(np.asarray(omega, dtype=float))
        n_lm = self.Wcenter.shape[1]
        if n_lm == 0:
            return np.zeros((self.n_cells, len(om)))
        if cells is None:
            cells = np.arange(self.n_cells)
        cells = np.atleast_1d(np.asarray(cells, dtype=int))
        A = _phase_aperture_matrix(self.cone_mosaic, self._cone_pos_idx(),
                                   om, theta)          # (n_om, n_lm)
        W = self.Wcenter[cells] - self.Wsurround[cells]  # (len(cells), n_lm)
        out = np.abs(W @ A.T)                           # (len(cells), n_om)
        wc_sum = np.abs(self.Wcenter[cells]).sum(axis=1, keepdims=True)
        wc_sum[wc_sum == 0] = 1.0
        out = out / wc_sum
        if use_optics:
            # per-cell optics: the aberration envelope widens with the cell's
            # own eccentricity (paper stage 3A "optics appropriate for the
            # eccentricity")
            out = out * otf_visual(om, ecc_deg=self.lattice.ecc[cells])
        return out

    def _cone_pos_idx(self):
        return self.center_conn["cone_idx"]


# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------
def build_mosaic(extent_deg: tuple[float, float],
                 center_deg: tuple[float, float] = (0.0, 0.0),
                 phi: float = P.PHI_DEFAULT,
                 do_stage2b: bool = True,
                 do_stage2c: bool = True,
                 do_stage3: bool = True,
                 seed: int = P.SEED) -> MRGCMosaic:
    """Run the full synthesis pipeline (stages 1-3).

    Returns a complete `MRGCMosaic`: cone mosaic, RF-center lattice, center
    and surround connectivities -- everything needed for Eq. 4 responses.
    """
    rng = np.random.default_rng(seed)

    cone_mosaic = ConeMosaic.generate(extent_deg, center_deg, rng=rng)
    lattice = MosaicLattice.generate(extent_deg, center_deg, rng=rng,
                                     snap_cones=cone_mosaic.positions[
                                         cone_mosaic.lm_mask()])

    conn = connect_stage2a(cone_mosaic, lattice, rng=rng)
    if do_stage2b:
        conn = connect_stage2b(cone_mosaic, lattice, conn, phi=phi, rng=rng)
    if do_stage2c:
        conn = connect_stage2c(cone_mosaic, lattice, conn, rng=rng)

    surround = None
    if do_stage3:
        surround = surround_weights_all(cone_mosaic, lattice, conn, rng=rng)
    else:
        n_cells = lattice.n_cells
        surround = {
            "surround_weights": [np.array([]) for _ in range(n_cells)],
            "surround_idx": [np.array([], dtype=int) for _ in range(n_cells)],
            "node_functions": [],
            "node_positions": np.zeros((0, 2)),
            "omega": np.array([]),
            "l_fracs": [0.5] * n_cells,
        }

    return MRGCMosaic(cone_mosaic, lattice, conn, surround)


def cone_contrast_from_image(cone_mosaic: ConeMosaic,
                             stim_excitations: np.ndarray,
                             bkgnd_excitations: np.ndarray) -> np.ndarray:
    """Eq. 5: Cstim = (Estim - Ebkgnd)/Ebkgnd, elementwise per cone."""
    b = np.asarray(bkgnd_excitations, dtype=float)
    b[b == 0] = 1.0
    return (np.asarray(stim_excitations, dtype=float) - b) / b


def csf_from_vstf(vstf: np.ndarray, omega: np.ndarray,
                  noise_std: float = 1.0) -> np.ndarray:
    """Contrast sensitivity from vSTF magnitudes.

    Template-matching observer with additive Gaussian noise: sensitivity is
    proportional to |vSTF| / noise_std (the paper's Fig. 13 uses 80.6%
    correct; the absolute level is arbitrary, so we return a normalized
    relative CSF).
    """
    cs = np.abs(vstf) / noise_std
    # normalize so the peak is 1.0 for plotting convenience
    peak = cs.max() if cs.max() > 0 else 1.0
    return cs / peak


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
