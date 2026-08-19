"""Noor: an open-source Python implementation of the image-computable
midget retinal ganglion cell (mRGC) model.

Noor reproduces the model of Cottaris, Wandell & Brainard (2025, bioRxiv
10.1101/2025.10.20.683437) -- "Paper A" throughout the docs: a full
synthesis pipeline from cone mosaic to mRGC responses:

    stage 1   cone mosaic + mRGC RF-center lattice   (cone_mosaic.py)
    stage 2   center connections (Eq. A1-A9)         (center.py)
    stage 3   surround connections (Eq. B10-B12)     (surround.py)
    optics    physiological + diffraction-limited    (optics.py)
    response  Eq. 4-5, vSTF, CSF                     (rgc.py)

Quick start:
    from noor.rgc import build_mosaic
    m = build_mosaic(extent_deg=(1.0, 1.0), center_deg=(0.0, 0.0), seed=7)
    print(m.n_cells, "mRGCs over", m.cone_mosaic.n_cones, "cones")

The four paper-figure validations live in ``validation/`` and are run with
``python validation/run_all.py``.
"""

from __future__ import annotations

from . import params as P

# --- stage 1: cone mosaic & lattice -------------------------------------
from .cone_mosaic import (ConeMosaic, MosaicLattice,
                          generate_lattice, assign_cone_types,
                          cone_density_mm2, cone_density_per_deg2,
                          lm_cone_density_per_deg2, rgc_density_per_deg2,
                          on_rgc_density_per_deg2, npool_cones,
                          cone_spacing_deg, rgc_spacing_deg,
                          cone_apertures_deg)

# --- stage 2: center connections -----------------------------------------
from .center import (connect_stage2a, connect_stage2b, connect_stage2c,
                     supergaussian_exponent)

# --- stage 3: surround connections ---------------------------------------
from .surround import (optimize_surround, surround_weights_all,
                       fit_dog, fit_dog_constrained,
                       vstf_of_weights)

# --- optics --------------------------------------------------------------
from .optics import (otf_visual, otf_wavelength, psf_visual,
                     defocus_diopters, focus_correction,
                     aberration_sigma_cpd)

# --- responses & pipeline -------------------------------------------------
from .rgc import (MRGCMosaic, build_mosaic,
                  cone_contrast_from_image, csf_from_vstf)

# --- spike generation (Stage 4) -------------------------------------------
from .spike import (SpikeTrain, generate_spikes, response_to_rate,
                    poisson_spikes, gamma_spikes, adex_spikes,
                    compute_fano_factor, compute_isi_cv, compute_latency)

# --- electrode mapping & stimulation (Stage 5) -----------------------------
from .electrode import (ElectrodeSpec, ElectrodeMapping, StimPattern,
                        make_grid_array, make_hex_array,
                        map_nearest_neighbor, map_spatial_pooling,
                        apply_custom_pins,
                        generate_stim_pattern,
                        export_pattern_json, export_pattern_csv,
                        PRIMA_378, ORION_60, CORTIVIS_96, PRESETS)

# --- full pipeline ----------------------------------------------------------
from .pipeline import VisualProsthesisPipeline, PipelineResult

__version__ = "1.0.0"

__all__ = [
    # pipeline
    "build_mosaic", "MRGCMosaic", "VisualProsthesisPipeline", "PipelineResult",
    # cone mosaic
    "ConeMosaic", "MosaicLattice", "generate_lattice", "assign_cone_types",
    "cone_density_mm2", "cone_density_per_deg2", "lm_cone_density_per_deg2",
    "rgc_density_per_deg2", "on_rgc_density_per_deg2", "npool_cones",
    "cone_spacing_deg", "rgc_spacing_deg", "cone_apertures_deg",
    # center
    "connect_stage2a", "connect_stage2b", "connect_stage2c",
    "supergaussian_exponent",
    # surround
    "optimize_surround", "surround_weights_all",
    "fit_dog", "fit_dog_constrained", "vstf_of_weights",
    # optics
    "otf_visual", "otf_wavelength", "psf_visual",
    "defocus_diopters", "focus_correction", "aberration_sigma_cpd",
    # responses
    "cone_contrast_from_image", "csf_from_vstf",
    # spike generation
    "SpikeTrain", "generate_spikes", "response_to_rate",
    "poisson_spikes", "gamma_spikes", "adex_spikes",
    "compute_fano_factor", "compute_isi_cv", "compute_latency",
    # electrode
    "ElectrodeSpec", "ElectrodeMapping", "StimPattern",
    "make_grid_array", "make_hex_array",
    "map_nearest_neighbor", "map_spatial_pooling",
    "apply_custom_pins",
    "generate_stim_pattern",
    "export_pattern_json", "export_pattern_csv",
    "PRIMA_378", "ORION_60", "CORTIVIS_96", "PRESETS",
    # params
    "P",
]
