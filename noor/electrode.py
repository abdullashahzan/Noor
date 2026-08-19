"""Electrode array mapping and stimulation patterns (Stage 5).

Maps mRGC spike trains to a configurable electrode array and generates
the electrical stimulation patterns that drive each electrode.

The key design principle: the electrode mapper is CUSTOMIZABLE.  The user
(clinician/engineer) can:
  1. Choose electrode array geometry (grid, hexagonal, custom)
  2. Assign specific mRGCs to specific electrodes (automatic or manual)
  3. Adjust per-electrode stimulation parameters
  4. Override the automatic mapping with pin assignments

Hardware models for calibration:
  - PRIMA (Pixium): 378 electrodes, subretinal, 70 μm pitch
  - Orion (Second Sight): 60 electrodes, epiretinal
  - CORTIVIS: 96 electrodes, visual cortex
  - Nestor (Cortigent): 100 electrodes, visual cortex

Output format: stimulation patterns compatible with common implant
firmware (JSON/CSV export).
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Literal
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Electrode array specification
# ---------------------------------------------------------------------------

@dataclass
class ElectrodeSpec:
    """Configuration for an electrode array.

    Attributes
    ----------
    name : str
        Human-readable name (e.g., "PRIMA-378").
    n_electrodes : int
        Total number of electrodes.
    positions_um : (n_electrodes, 2)
        Center position of each electrode (μm) in array coordinates.
    pitch_um : float
        Inter-electrode pitch (μm).  For hex arrays, center-to-center distance.
    geometry : str
        Array geometry: "grid", "hex", "custom".
    max_current_uA : float
        Maximum safe stimulation current per electrode (μA).
    min_current_uA : float
        Minimum perceptual threshold current (μA).
    pulse_width_us : float
        Default phase duration (μs) for biphasic pulses.
    inter_phase_gap_us : float
        Gap between cathodic and anodic phases (μs).
    """

    name: str
    n_electrodes: int
    positions_um: np.ndarray
    pitch_um: float
    geometry: str = "hex"
    max_current_uA: float = 200.0
    min_current_uA: float = 1.0
    pulse_width_us: float = 200.0
    inter_phase_gap_us: float = 40.0

    def extent_deg(self, mm_per_deg: float = 0.3) -> tuple[float, float]:
        """Array extent in degrees of visual angle."""
        pos = self.positions_um / 1000.0  # → mm
        dx = pos[:, 0].max() - pos[:, 0].min()
        dy = pos[:, 1].max() - pos[:, 1].min()
        return (dx / mm_per_deg, dy / mm_per_deg)


def make_grid_array(n_cols: int, n_rows: int, pitch_um: float,
                    name: str = "custom-grid",
                    **kwargs) -> ElectrodeSpec:
    """Create a rectangular grid electrode array.

    Parameters
    ----------
    n_cols, n_rows : int
        Number of columns and rows.
    pitch_um : float
        Inter-electrode distance (μm).
    """
    xs = np.arange(n_cols) * pitch_um
    ys = np.arange(n_rows) * pitch_um
    xx, yy = np.meshgrid(xs, ys)
    positions = np.column_stack([xx.ravel(), yy.ravel()])
    return ElectrodeSpec(
        name=name,
        n_electrodes=len(positions),
        positions_um=positions,
        pitch_um=pitch_um,
        geometry="grid",
        **kwargs,
    )


def make_hex_array(n_rings: int, pitch_um: float,
                   name: str = "custom-hex",
                   **kwargs) -> ElectrodeSpec:
    """Create a hexagonal (honeycomb) electrode array.

    Parameters
    ----------
    n_rings : int
        Number of rings around the center electrode (0 = single electrode).
    pitch_um : float
        Center-to-center distance (μm).
    """
    positions = [[0.0, 0.0]]
    for ring in range(1, n_rings + 1):
        n_in_ring = 6 * ring
        for j in range(n_in_ring):
            angle = 2 * np.pi * j / n_in_ring
            x = ring * pitch_um * np.cos(angle)
            y = ring * pitch_um * np.sin(angle)
            positions.append([x, y])
    positions = np.array(positions)
    return ElectrodeSpec(
        name=name,
        n_electrodes=len(positions),
        positions_um=positions,
        pitch_um=pitch_um,
        geometry="hex",
        **kwargs,
    )


# --- Preset arrays -----------------------------------------------------------

PRIMA_378 = make_hex_array(
    n_rings=11, pitch_um=70.0, name="PRIMA-378",
    max_current_uA=200.0, min_current_uA=5.0,
    pulse_width_us=200.0, inter_phase_gap_us=40.0,
)

ORION_60 = make_grid_array(
    n_cols=10, n_rows=6, pitch_um=400.0, name="Orion-60",
    max_current_uA=500.0, min_current_uA=10.0,
    pulse_width_us=500.0, inter_phase_gap_us=100.0,
)

CORTIVIS_96 = make_grid_array(
    n_cols=12, n_rows=8, pitch_um=150.0, name="CORTIVIS-96",
    max_current_uA=300.0, min_current_uA=5.0,
    pulse_width_us=300.0, inter_phase_gap_us=50.0,
)

PRESETS = {
    "prima": PRIMA_378,
    "orion": ORION_60,
    "cortivis": CORTIVIS_96,
}


# ---------------------------------------------------------------------------
# mRGC → electrode mapping
# ---------------------------------------------------------------------------

@dataclass
class ElectrodeMapping:
    """Mapping from mRGC cells to electrodes.

    Attributes
    ----------
    mapping : dict[int, list[int]]
        electrode_idx → list of mRGC cell indices assigned to it.
    reverse : dict[int, int]
        cell_idx → electrode_idx (each cell maps to at most one electrode).
    weights : dict[int, dict[int, float]]
        electrode_idx → {cell_idx: spatial_weight} for weighted averaging.
    """
    mapping: dict[int, list[int]] = field(default_factory=dict)
    reverse: dict[int, int] = field(default_factory=dict)
    weights: dict[int, dict[int, float]] = field(default_factory=dict)

    def electrode_count(self) -> int:
        return len(self.mapping)

    def cell_electrode(self, cell_idx: int) -> int | None:
        """Which electrode does this cell map to?"""
        return self.reverse.get(cell_idx, None)

    def electrode_cells(self, elec_idx: int) -> list[int]:
        """Which cells map to this electrode?"""
        return self.mapping.get(elec_idx, [])


def map_nearest_neighbor(
    cell_positions_deg: np.ndarray,
    array: ElectrodeSpec,
    mm_per_deg: float = 0.3,
    max_dist_um: float | None = None,
) -> ElectrodeMapping:
    """Map each mRGC to its nearest electrode.

    Parameters
    ----------
    cell_positions_deg : (n_cells, 2)
        RF center positions in degrees (relative to array center).
    array : ElectrodeSpec
        Target electrode array.
    mm_per_deg : float
        Retinal magnification factor (mm of retina per deg visual angle).
    max_dist_um : float or None
        Maximum mapping distance (μm).  Cells beyond this are unmapped.
        Default: 2 × electrode pitch.
    """
    if max_dist_um is None:
        max_dist_um = 2.0 * array.pitch_um

    # convert cell positions to μm (retinal coordinates)
    cell_pos_um = np.asarray(cell_positions_deg, dtype=float) * mm_per_deg * 1000.0

    # build KD-tree over electrode positions
    tree = cKDTree(array.positions_um)

    mapping = {i: [] for i in range(array.n_electrodes)}
    reverse = {}
    weights = {i: {} for i in range(array.n_electrodes)}

    for c_idx in range(len(cell_pos_um)):
        dist, e_idx = tree.query(cell_pos_um[c_idx])
        e_idx = int(e_idx)
        dist = float(dist)

        if dist > max_dist_um:
            continue  # cell too far from any electrode

        # weight = inverse distance (closer = stronger drive)
        w = 1.0 / (dist + 1.0)  # +1 to avoid division by zero at dist=0

        mapping[e_idx].append(c_idx)
        reverse[c_idx] = e_idx
        weights[e_idx][c_idx] = w

    # normalize weights per electrode
    for e_idx in weights:
        total = sum(weights[e_idx].values())
        if total > 0:
            weights[e_idx] = {c: w / total for c, w in weights[e_idx].items()}

    return ElectrodeMapping(mapping=mapping, reverse=reverse, weights=weights)


def map_spatial_pooling(
    cell_positions_deg: np.ndarray,
    array: ElectrodeSpec,
    mm_per_deg: float = 0.3,
    pool_radius_mult: float = 1.5,
) -> ElectrodeMapping:
    """Map cells to electrodes with spatial pooling (weighted average).

    Each electrode pools from ALL cells within a radius (not just the
    nearest).  The weight decays as a Gaussian with the electrode pitch
    as the width parameter.

    Parameters
    ----------
    pool_radius_mult : float
        Pooling radius = pool_radius_mult × electrode pitch.
    """
    cell_pos_um = np.asarray(cell_positions_deg, dtype=float) * mm_per_deg * 1000.0
    tree = cKDTree(array.positions_um)

    pool_r = pool_radius_mult * array.pitch_um
    sigma = array.pitch_um  # Gaussian width = pitch

    mapping = {i: [] for i in range(array.n_electrodes)}
    reverse = {}
    weights = {i: {} for i in range(array.n_electrodes)}

    for c_idx in range(len(cell_pos_um)):
        neighbors = tree.query_ball_point(cell_pos_um[c_idx], pool_r)
        for e_idx in neighbors:
            dist = np.hypot(
                cell_pos_um[c_idx, 0] - array.positions_um[e_idx, 0],
                cell_pos_um[c_idx, 1] - array.positions_um[e_idx, 1],
            )
            w = np.exp(-0.5 * (dist / sigma) ** 2)
            mapping[e_idx].append(c_idx)
            if c_idx not in reverse or w > weights[e_idx].get(c_idx, 0):
                reverse[c_idx] = e_idx
            weights[e_idx][c_idx] = w

    # normalize per electrode
    for e_idx in weights:
        total = sum(weights[e_idx].values())
        if total > 0:
            weights[e_idx] = {c: w / total for c, w in weights[e_idx].items()}

    return ElectrodeMapping(mapping=mapping, reverse=reverse, weights=weights)


# ---------------------------------------------------------------------------
# Custom assignment (user pins)
# ---------------------------------------------------------------------------

def apply_custom_pins(mapping: ElectrodeMapping,
                      pin_assignments: dict[int, list[int]]) -> ElectrodeMapping:
    """Override automatic mapping with user-defined pin assignments.

    Parameters
    ----------
    pin_assignments : dict
        electrode_idx → list of cell indices to assign to that electrode.
        Cells pinned to one electrode are removed from their automatic
        assignment.
    """
    import copy
    new = copy.deepcopy(mapping)

    # clear pinned cells from automatic assignments
    pinned_cells = set()
    for e_idx, cells in pin_assignments.items():
        for c in cells:
            pinned_cells.add(c)
            # remove from old electrode
            old_e = new.reverse.get(c)
            if old_e is not None and old_e in new.mapping:
                if c in new.mapping[old_e]:
                    new.mapping[old_e].remove(c)
                if c in new.weights.get(old_e, {}):
                    del new.weights[old_e][c]

    # apply pins
    for e_idx, cells in pin_assignments.items():
        for c in cells:
            new.mapping[e_idx].append(c)
            new.reverse[c] = e_idx
            new.weights[e_idx][c] = 1.0  # equal weight for pinned cells

    # re-normalize weights
    for e_idx in new.weights:
        total = sum(new.weights[e_idx].values())
        if total > 0:
            new.weights[e_idx] = {c: w / total for c, w in new.weights[e_idx].items()}

    return new


# ---------------------------------------------------------------------------
# Stimulation patterns
# ---------------------------------------------------------------------------

@dataclass
class StimElectrode:
    """Stimulation parameters for a single electrode.

    Attributes
    ----------
    electrode_idx : int
        Index in the array.
    current_uA : float
        Peak cathodic current (μA).
    pulse_width_us : float
        Cathodic phase duration (μs).
    polarity : str
        "cathodic-first" or "anodic-first".
    inter_phase_gap_us : float
        Gap between phases (μs).
    charge_per_phase_nC : float
        Charge per phase (nC) = current × pulse_width.  Must stay below
        the safe charge injection limit (~30 nC/mm² for iridium oxide).
    """
    electrode_idx: int
    current_uA: float
    pulse_width_us: float
    polarity: str = "cathodic-first"
    inter_phase_gap_us: float = 40.0
    charge_per_phase_nC: float = 0.0

    def __post_init__(self):
        self.charge_per_phase_nC = self.current_uA * self.pulse_width_us / 1000.0


@dataclass
class StimPattern:
    """Complete stimulation pattern for one time frame.

    Attributes
    ----------
    frame_idx : int
        Frame number (time step).
    time_ms : float
        Time stamp (ms).
    electrodes : list[StimElectrode]
        Per-electrode stimulation parameters.
    active_count : int
        Number of electrodes with current > 0.
    total_charge_nC : float
        Sum of absolute charge across all electrodes.
    """
    frame_idx: int
    time_ms: float
    electrodes: list[StimElectrode]
    active_count: int = 0
    total_charge_nC: float = 0.0

    def __post_init__(self):
        self.active_count = sum(1 for e in self.electrodes if e.current_uA > 0)
        self.total_charge_nC = sum(abs(e.charge_per_phase_nC) for e in self.electrodes)


def generate_stim_pattern(
    spike_train,
    array: ElectrodeSpec,
    mapping: ElectrodeMapping,
    frame_ms: float = 20.0,
    current_scale: float = 1.0,
    min_current_uA: float | None = None,
    max_current_uA: float | None = None,
) -> list[StimPattern]:
    """Generate stimulation patterns from spike trains.

    For each time frame, the stimulation current on each electrode is
    proportional to the summed spike rate of its assigned cells during
    that frame.

    Parameters
    ----------
    spike_train : SpikeTrain
        Output of noor.spike.generate_spikes().
    array : ElectrodeSpec
        Target electrode array.
    mapping : ElectrodeMapping
        mRGC → electrode assignment.
    frame_ms : float
        Frame duration (ms).  Determines the temporal resolution of the
        stimulation (typically 20-50 ms for cortical implants).
    current_scale : float
        Global multiplier for current amplitude (μA per Hz of input).
    min_current_uA : float or None
        Minimum current (below this, electrode is off).  Default from array spec.
    max_current_uA : float or None
        Maximum current (saturation).  Default from array spec.

    Returns
    -------
    list of StimPattern : one per time frame.
    """
    if min_current_uA is None:
        min_current_uA = array.min_current_uA
    if max_current_uA is None:
        max_current_uA = array.max_current_uA

    n_bins = int(spike_train.duration_ms / spike_train.dt_ms)
    frame_bins = max(1, int(frame_ms / spike_train.dt_ms))
    n_frames = n_bins // frame_bins

    # build raster matrix
    raster = spike_train.raster_array()  # (n_cells, n_bins)

    patterns = []
    for f in range(n_frames):
        start_bin = f * frame_bins
        end_bin = min(start_bin + frame_bins, n_bins)

        # spike count per cell in this frame
        cell_counts = raster[:, start_bin:end_bin].sum(axis=1).astype(float)
        cell_rate = cell_counts / (frame_ms / 1000.0)  # Hz in this frame

        # compute per-electrode current
        electrodes = []
        for e_idx in range(array.n_electrodes):
            cells = mapping.electrode_cells(e_idx)
            if not cells:
                electrodes.append(StimElectrode(
                    electrode_idx=e_idx, current_uA=0.0,
                    pulse_width_us=array.pulse_width_us,
                    inter_phase_gap_us=array.inter_phase_gap_us,
                ))
                continue

            # weighted sum of cell rates → electrode drive
            drive = 0.0
            for c in cells:
                w = mapping.weights.get(e_idx, {}).get(c, 1.0 / len(cells))
                drive += w * cell_rate[c]

            # map drive to current
            current = drive * current_scale
            current = np.clip(current, 0.0, max_current_uA)

            # threshold: below min → off
            if current < min_current_uA:
                current = 0.0

            electrodes.append(StimElectrode(
                electrode_idx=e_idx,
                current_uA=float(current),
                pulse_width_us=array.pulse_width_us,
                inter_phase_gap_us=array.inter_phase_gap_us,
            ))

        time_ms = f * frame_ms + frame_ms * 0.5
        pattern = StimPattern(
            frame_idx=f, time_ms=time_ms, electrodes=electrodes)
        patterns.append(pattern)

    return patterns


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_pattern_json(patterns: list[StimPattern],
                       array: ElectrodeSpec,
                       filepath: str) -> None:
    """Export stimulation patterns as JSON (for implant firmware)."""
    data = {
        "array": {
            "name": array.name,
            "n_electrodes": array.n_electrodes,
            "pitch_um": array.pitch_um,
            "geometry": array.geometry,
            "positions_um": array.positions_um.tolist(),
        },
        "n_frames": len(patterns),
        "frame_ms": patterns[0].time_ms * 2 if patterns else 20.0,  # approximate
        "patterns": [],
    }
    for p in patterns:
        frame_data = {
            "frame": p.frame_idx,
            "time_ms": p.time_ms,
            "active_count": p.active_count,
            "total_charge_nC": round(p.total_charge_nC, 2),
            "electrodes": [],
        }
        for e in p.electrodes:
            if e.current_uA > 0:
                frame_data["electrodes"].append({
                    "idx": e.electrode_idx,
                    "current_uA": round(e.current_uA, 1),
                    "pulse_width_us": e.pulse_width_us,
                    "polarity": e.polarity,
                    "charge_nC": round(e.charge_per_phase_nC, 2),
                })
        data["patterns"].append(frame_data)

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def export_pattern_csv(patterns: list[StimPattern],
                       array: ElectrodeSpec,
                       filepath: str) -> None:
    """Export stimulation patterns as CSV (spreadsheet analysis)."""
    lines = ["frame,time_ms"]
    for e in range(array.n_electrodes):
        lines[0] += f",elec{e}_uA"
    lines[0] += ",active_count,total_charge_nC"

    for p in patterns:
        row = [f"{p.frame_idx}", f"{p.time_ms:.1f}"]
        for e in p.electrodes:
            row.append(f"{e.current_uA:.1f}")
        row.append(str(p.active_count))
        row.append(f"{p.total_charge_nC:.2f}")
        lines.append(",".join(row))

    with open(filepath, "w") as f:
        f.write("\n".join(lines))
