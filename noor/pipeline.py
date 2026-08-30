"""Full pipeline orchestrator: Camera → Electrode stimulation.

Ties together all stages into a single callable pipeline:

    Image → Optics → Cone mosaic → mRGC encoding → Spike generation
    → Electrode mapping → Stimulation patterns

Usage:
    from noor.pipeline import VisualProsthesisPipeline

    vp = VisualProsthesisPipeline(
        extent_deg=(4.0, 4.0),
        center_deg=(8.0, 0.0),
        array="prima",
    )
    result = vp.run(image_array, duration_ms=200.0)
    result.export_json("output/stim.json")
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Literal

from . import params as P
from .rgc import build_mosaic, MRGCMosaic, cone_contrast_from_image
from .spike import generate_spikes, SpikeTrain, response_to_rate
from .electrode import (
    ElectrodeSpec, ElectrodeMapping, StimPattern,
    make_grid_array, make_hex_array,
    map_nearest_neighbor, map_spatial_pooling,
    apply_custom_pins,
    generate_stim_pattern,
    export_pattern_json, export_pattern_csv,
    PRIMA_378, ORION_60, CORTIVIS_96, PRESETS,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Complete output of the visual prosthesis pipeline.

    Contains intermediate results from every stage for visualization
    and analysis.
    """
    # Stage 1: retinal image (after optics)
    retinal_image: np.ndarray | None = None

    # Stage 2: cone mosaic responses
    cone_excitation: np.ndarray | None = None
    cone_contrast: np.ndarray | None = None

    # Stage 3: mRGC responses (continuous)
    mrgc_response: np.ndarray | None = None

    # Stage 4: spike trains
    spike_train: SpikeTrain | None = None

    # Stage 5: electrode mapping and stimulation
    mapping: ElectrodeMapping | None = None
    stim_patterns: list[StimPattern] = field(default_factory=list)

    # Metadata
    mosaic: MRGCMosaic | None = None
    array: ElectrodeSpec | None = None
    duration_ms: float = 0.0

    def export_json(self, filepath: str) -> None:
        """Export stimulation patterns as JSON."""
        if self.array and self.stim_patterns:
            export_pattern_json(self.stim_patterns, self.array, filepath)

    def export_csv(self, filepath: str) -> None:
        """Export stimulation patterns as CSV."""
        if self.array and self.stim_patterns:
            export_pattern_csv(self.stim_patterns, self.array, filepath)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class VisualProsthesisPipeline:
    """Full visual prosthesis pipeline: camera → electrode stimulation.

    Parameters
    ----------
    extent_deg : tuple[float, float]
        Retinal patch size (width, height) in degrees.
    center_deg : tuple[float, float]
        Center of the patch in retinal coordinates (eccentricity, angle) in degrees.
    array : str or ElectrodeSpec
        Electrode array: preset name ("prima", "orion", "cortivis") or custom spec.
    mapping_method : str
        How to assign mRGCs to electrodes: "nearest" or "pooling".
    mm_per_deg : float
        Retinal magnification factor.
    phi : float
        Cone pooling tradeoff (0 = spectral purity, 1 = spatial compactness).
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        extent_deg: tuple[float, float] = (4.0, 4.0),
        center_deg: tuple[float, float] = (8.0, 0.0),
        array: str | ElectrodeSpec = "prima",
        mapping_method: Literal["nearest", "pooling"] = "nearest",
        mm_per_deg: float = 0.3,
        phi: float = P.PHI_DEFAULT,
        seed: int = P.SEED,
        do_stage3: bool = True,
    ):
        """do_stage3: run the surround-optimization stage (stage 3C).

        Disabling it (``do_stage3=False``) builds only the center-connectivity
        mosaic far faster -- useful for an interactive preview where the
        surround's spatial-frequency shaping is not required.
        """
        self.extent_deg = extent_deg
        self.center_deg = center_deg
        self.mm_per_deg = mm_per_deg
        self.phi = phi
        self.seed = seed
        self.do_stage3 = do_stage3

        # resolve electrode array
        if isinstance(array, str):
            if array.lower() in PRESETS:
                self.array = PRESETS[array.lower()]
            else:
                raise ValueError(
                    f"Unknown array preset: {array!r}. "
                    f"Available: {list(PRESETS.keys())}. "
                    f"Or pass an ElectrodeSpec object."
                )
        else:
            self.array = array

        self.mapping_method = mapping_method

        # build the mRGC mosaic (stages 1-3)
        self.mosaic = build_mosaic(
            extent_deg, center_deg, phi=phi, seed=seed,
            do_stage3=do_stage3,
        )

        # build the electrode mapping (static — depends only on geometry)
        self._build_mapping()

    def _build_mapping(self) -> None:
        """Map mRGC positions to electrode positions."""
        # cell positions relative to the array center (in degrees)
        cell_pos = self.mosaic.lattice.positions  # (n_cells, 2) in deg
        # center the array on the patch center
        cell_pos_centered = cell_pos - cell_pos.mean(axis=0)

        if self.mapping_method == "nearest":
            self.mapping = map_nearest_neighbor(
                cell_pos_centered, self.array,
                mm_per_deg=self.mm_per_deg,
            )
        elif self.mapping_method == "pooling":
            self.mapping = map_spatial_pooling(
                cell_pos_centered, self.array,
                mm_per_deg=self.mm_per_deg,
            )
        else:
            raise ValueError(f"Unknown mapping method: {self.mapping_method!r}")

    def run(
        self,
        image: np.ndarray,
        duration_ms: float = 200.0,
        dt_ms: float = 0.1,
        spike_model: Literal["poisson", "gamma", "adex"] = "gamma",
        baseline_hz: float = 30.0,
        contrast_gain: float = 15.0,
        fano_factor: float = 0.9,
        frame_ms: float = 20.0,
        current_scale: float = 1.0,
    ) -> PipelineResult:
        """Run the full pipeline on an image.

        Parameters
        ----------
        image : np.ndarray
            Input image (H x W x 3, sRGB or LMS).  If uint8, converted to [0,1].
        duration_ms : float
            Duration of the neural response simulation (ms).
        dt_ms : float
            Time step for spike generation (ms).
        spike_model : str
            Spike generation model.
        baseline_hz, contrast_gain, fano_factor : spike model parameters.
        frame_ms : float
            Stimulation frame duration (ms).
        current_scale : float
            Current amplitude scaling (μA per Hz).

        Returns
        -------
        PipelineResult with all intermediate and final outputs.
        """
        result = PipelineResult(
            mosaic=self.mosaic,
            array=self.array,
            duration_ms=duration_ms,
        )

        # --- Stage 1-2: image → cone contrast ---
        # For now, use a simplified path: convert image to LMS cone
        # excitations via the cone fundamentals.
        img = np.asarray(image, dtype=float)
        if img.max() > 1.0:
            img = img / 255.0

        # sRGB → LMS (Stockman & Sharpe 2000 cone fundamentals, approximated)
        # This is a simplification; the full optics model handles wavelength-
        # resolved images through the OTF.
        lms = self._rgb_to_lms(img)

        # spatial averaging: collapse image to per-cone excitations
        # (each cone samples from its aperture region)
        cone_exc = self._image_to_cone_excitation(lms)
        result.cone_excitation = cone_exc

        # contrast normalization (Eq. 5)
        bkgnd = np.ones_like(cone_exc) * cone_exc.mean()
        cone_contrast = cone_contrast_from_image(
            self.mosaic.cone_mosaic, cone_exc, bkgnd)
        result.cone_contrast = cone_contrast

        # --- Stage 3: mRGC response ---
        # response() operates on the L/M cone subset ordered by cone_idx
        # (the Wcenter columns); slice the all-cone contrast to match.
        lm_idx = self.mosaic.center_conn["cone_idx"]
        mrgc_resp = self.mosaic.response(cone_contrast[lm_idx])
        result.mrgc_response = mrgc_resp

        # --- Stage 4: spike generation ---
        # tile the response across time (steady-state stimulus)
        resp_tiled = np.tile(mrgc_resp[:, None], (1, max(1, int(duration_ms / dt_ms))))

        spike_train = generate_spikes(
            resp_tiled,
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            model=spike_model,
            baseline_hz=baseline_hz,
            contrast_gain=contrast_gain,
            fano_factor=fano_factor,
            seed=self.seed,
        )
        result.spike_train = spike_train

        # --- Stage 5: electrode mapping & stimulation ---
        patterns = generate_stim_pattern(
            spike_train, self.array, self.mapping,
            frame_ms=frame_ms,
            current_scale=current_scale,
        )
        result.stim_patterns = patterns
        result.mapping = self.mapping

        return result

    def run_mrgc_only(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """Run only the mRGC encoding stage (no spikes, no electrodes).

        Useful for visualizing the retinal representation before
        the electrode stage.
        """
        img = np.asarray(image, dtype=float)
        if img.max() > 1.0:
            img = img / 255.0

        lms = self._rgb_to_lms(img)
        cone_exc = self._image_to_cone_excitation(lms)
        bkgnd = np.ones_like(cone_exc) * cone_exc.mean()
        cone_contrast = cone_contrast_from_image(
            self.mosaic.cone_mosaic, cone_exc, bkgnd)
        # slice to the L/M cone subset ordered by cone_idx (matches Wcenter)
        return self.mosaic.response(
            cone_contrast[self.mosaic.center_conn["cone_idx"]])

    # --- internal helpers ---------------------------------------------------

    def _rgb_to_lms(self, img: np.ndarray) -> np.ndarray:
        """Approximate sRGB → LMS conversion (Stockman & Sharpe 2000)."""
        # 3x3 matrix (sRGB D65 to LMS, simplified)
        # Source: Baldwin et al. 2016, "Colour rendering metrics revisited"
        M = np.array([
            [0.38971, 0.68898, -0.07868],
            [-0.22981, 1.18340, 0.04641],
            [0.00000, 0.00000, 1.00000],
        ])
        if img.ndim == 3 and img.shape[2] == 3:
            h, w = img.shape[:2]
            flat = img.reshape(-1, 3) @ M.T
            return flat.reshape(h, w, 3)
        return img

    def _image_to_cone_excitation(self, lms_image: np.ndarray) -> np.ndarray:
        """Map image LMS values to per-cone excitations.

        Simplified: each cone gets the LMS value of its nearest pixel.
        The full optics model would convolve with the PSF first.
        """
        n_cones = self.mosaic.cone_mosaic.n_cones
        cone_pos = self.mosaic.cone_mosaic.positions  # (n_cones, 2) in deg

        # map cone positions to image pixel coordinates
        img_h, img_w = lms_image.shape[:2]
        # normalize cone positions to [0, 1] within the patch
        pos_min = cone_pos.min(axis=0)
        pos_max = cone_pos.max(axis=0)
        pos_range = pos_max - pos_min
        pos_range[pos_range == 0] = 1.0
        norm_pos = (cone_pos - pos_min) / pos_range

        px = np.clip((norm_pos[:, 0] * (img_w - 1)).astype(int), 0, img_w - 1)
        py = np.clip((norm_pos[:, 1] * (img_h - 1)).astype(int), 0, img_h - 1)

        # L cones read R channel, M cones read G, S cones read B
        # (simplified; full model uses cone fundamentals)
        types = self.mosaic.cone_mosaic.types
        excitations = np.zeros(n_cones)
        for i in range(n_cones):
            ch = {"L": 0, "M": 1, "S": 2}[types[i]]
            excitations[i] = lms_image[py[i], px[i], ch]

        return excitations

    def get_electrode_image(self, patterns: list[StimPattern] | None = None) -> np.ndarray:
        """Generate a 2D image of electrode activation.

        Returns (n_rows, n_cols) array (for grid) or flattened activation
        vector (for hex/custom).
        """
        if patterns is None:
            patterns = self.stim_patterns
        if not patterns:
            return np.zeros((0,))

        # use the last frame as a snapshot
        p = patterns[-1]
        activation = np.zeros(self.array.n_electrodes)
        for e in p.electrodes:
            activation[e.electrode_idx] = e.current_uA

        return activation

    def summary(self) -> dict:
        """Return a summary of the pipeline configuration."""
        mapped_cells = len(self.mapping.reverse)
        total_cells = self.mosaic.n_cells
        active_electrodes = sum(
            1 for e_idx in self.mapping.mapping
            if len(self.mapping.mapping[e_idx]) > 0
        )
        return {
            "mosaic": {
                "n_cells": total_cells,
                "n_cones": self.mosaic.cone_mosaic.n_cones,
                "extent_deg": self.extent_deg,
                "center_deg": self.center_deg,
            },
            "array": {
                "name": self.array.name,
                "n_electrodes": self.array.n_electrodes,
                "pitch_um": self.array.pitch_um,
                "geometry": self.array.geometry,
            },
            "mapping": {
                "method": self.mapping_method,
                "mapped_cells": mapped_cells,
                "total_cells": total_cells,
                "mapping_coverage": mapped_cells / total_cells if total_cells > 0 else 0,
                "active_electrodes": active_electrodes,
                "electrodes_with_cells": sum(
                    1 for e_idx in self.mapping.mapping
                    if len(self.mapping.mapping[e_idx]) > 0
                ),
            },
        }
