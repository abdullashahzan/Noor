"""Spike generation for mRGC responses (Stage 4).

Converts the continuous center-surround response of each mRGC into a
biologically plausible spike train.  The output is what drives the
electrode mapper (Stage 5).

Biological target (primate mRGC recordings):
  - Spontaneous rate: 10-60 Hz ( ON midget; Meister & Berry 1999 )
  - Contrast modulation: ΔR/R baseline ~ 0.1-2.0 (Croner & Kaplan 1995)
  - Fano factor: ~0.8-1.2 (near-Poisson at moderate contrast)
  - ISI CV: ~0.3-1.0 (Poisson = 1.0; gamma renewal < 1.0)
  - Refractory period: ~0.5-1.0 ms absolute, ~2-5 ms relative
  - Latency: ~30-80 ms (foveal midget; Schiller & Stryker 1972)
  - Adaptation: firing rate adapts over ~100-500 ms (Shapley & Enroth-Cugell)

Models implemented:
  1. Poisson process (rate-coded) — simplest, adequate for steady-state
  2. Gamma renewal process — realistic ISI distribution, controllable Fano factor
  3. Adaptive exponential integrate-and-fire (AdEx) — full temporal dynamics

The choice depends on the application:
  - Electrode mapper (Stage 5): Poisson or gamma is sufficient
  - Cortical simulation: AdEx for temporal fidelity
  - Real-time prosthetic: Poisson (fastest, parallelizable)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpikeTrain:
    """Output of spike generation for one or more cells.

    Attributes
    ----------
    spike_times : list[np.ndarray]
        Spike times (ms) for each cell.  Length = n_cells.
    rates : np.ndarray
        Mean firing rate (Hz) for each cell.
    n_spikes : np.ndarray
        Total spike count per cell.
    dt_ms : float
        Time step used for generation (ms).
    duration_ms : float
        Total duration of the simulation (ms).
    cell_indices : np.ndarray
        Indices of the cells in the source mosaic.
    """
    spike_times: list[np.ndarray]
    rates: np.ndarray
    n_spikes: np.ndarray
    dt_ms: float
    duration_ms: float
    cell_indices: np.ndarray

    @property
    def n_cells(self) -> int:
        return len(self.spike_times)

    def raster_array(self) -> np.ndarray:
        """Binary (n_cells x n_timepoints) spike matrix."""
        n_bins = int(self.duration_ms / self.dt_ms)
        mat = np.zeros((self.n_cells, n_bins), dtype=np.int8)
        for i, st in enumerate(self.spike_times):
            bins = (st / self.dt_ms).astype(int)
            bins = bins[(bins >= 0) & (bins < n_bins)]
            mat[i, bins] = 1
        return mat

    def rate_histogram(self, bin_ms: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        """Population rate histogram.

        Returns (time_bins_center_ms, population_rate_hz).
        """
        n_bins = int(self.duration_ms / bin_ms)
        edges = np.linspace(0, self.duration_ms, n_bins + 1)
        counts = np.zeros(n_bins)
        for st in self.spike_times:
            counts += np.histogram(st, bins=edges)[0]
        # population rate = total spikes / (n_cells * bin_duration_s)
        dt_s = bin_ms / 1000.0
        rate = counts / (self.n_cells * dt_s) if self.n_cells > 0 else counts
        centers = 0.5 * (edges[:-1] + edges[1:])
        return centers, rate


# ---------------------------------------------------------------------------
# Rate conversion: mRGC response → instantaneous firing rate (Hz)
# ---------------------------------------------------------------------------

def response_to_rate(response: np.ndarray,
                     baseline_hz: float = 30.0,
                     contrast_gain: float = 15.0,
                     max_rate_hz: float = 200.0,
                     min_rate_hz: float = 1.0) -> np.ndarray:
    """Convert continuous mRGC response to instantaneous firing rate.

    The mRGC response from Noor (Eq. 4) is a contrast-normalized value
    centered near zero (positive = excitation, negative = inhibition).
    Firing rate is an asymmetric rectified function of this signal:

        rate = baseline + contrast_gain * max(0, response)

    ON cells fire faster with positive contrast; negative contrast drives
    rate toward baseline (not below, since spikes can't be negative).

    Parameters
    ----------
    response : (n_cells,) or (n_cells, n_t)
        Raw mRGC response from MRGCMosaic.response().
    baseline_hz : float
        Spontaneous firing rate in response to uniform field (Hz).
    contrast_gain : float
        Hz per unit response (slope of the rate-vs-response function).
    max_rate_hz : float
        Saturation ceiling (Hz).  Real mRGCs don't exceed ~200 Hz.
    min_rate_hz : float
        Minimum rate floor (Hz).  Prevents complete silence.

    Returns
    -------
    rate_hz : same shape as response
        Instantaneous firing rate (Hz) at each time point.
    """
    r = np.asarray(response, dtype=float)
    rate = baseline_hz + contrast_gain * np.maximum(r, 0.0)
    return np.clip(rate, min_rate_hz, max_rate_hz)


# ---------------------------------------------------------------------------
# Model 1: Poisson process (rate-coded)
# ---------------------------------------------------------------------------

def poisson_spikes(rate_hz: np.ndarray,
                   duration_ms: float = 1000.0,
                   dt_ms: float = 0.1,
                   rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Generate Poisson spike trains from instantaneous rates.

    For each time bin, the probability of a spike is rate * dt.
    This is the standard Poisson approximation for neural spike trains
    (Softky & Koch 1993; Aston & Cohen 2007).

    Parameters
    ----------
    rate_hz : (n_cells,) or (n_cells, n_t)
        Instantaneous firing rate (Hz).  If 1D, rate is constant over time.
    duration_ms : float
        Total simulation time (ms).
    dt_ms : float
        Time bin size (ms).  Smaller = more accurate but slower.
    rng : numpy Generator
        Random state.

    Returns
    -------
    list of np.ndarray : spike times (ms) for each cell.
    """
    if rng is None:
        rng = np.random.default_rng()

    rate = np.atleast_2d(np.asarray(rate_hz, dtype=float))
    n_cells = rate.shape[0]
    n_t = rate.shape[1] if rate.ndim > 1 else 1
    n_bins = int(duration_ms / dt_ms)

    # tile constant rate across time if 1D
    if n_t == 1:
        rate = np.tile(rate, (1, n_bins))
        n_t = n_bins
    elif n_t != n_bins:
        # interpolate to match bin count
        t_orig = np.linspace(0, duration_ms, n_t)
        t_bins = np.linspace(0, duration_ms, n_bins)
        rate_new = np.zeros((n_cells, n_bins))
        for i in range(n_cells):
            rate_new[i] = np.interp(t_bins, t_orig, rate[i])
        rate = rate_new
        n_t = n_bins

    # spike probability per bin
    p_spike = rate[:, :n_bins] * (dt_ms / 1000.0)
    p_spike = np.clip(p_spike, 0.0, 1.0)

    # draw spikes
    spikes_mat = rng.random((n_cells, n_bins)) < p_spike

    # convert to spike time lists
    spike_times = []
    bin_times = np.arange(n_bins) * dt_ms + dt_ms * 0.5
    for i in range(n_cells):
        spike_times.append(bin_times[spikes_mat[i]])

    return spike_times


# ---------------------------------------------------------------------------
# Model 2: Gamma renewal process (realistic ISI distribution)
# ---------------------------------------------------------------------------

def gamma_spikes(rate_hz: np.ndarray,
                 duration_ms: float = 1000.0,
                 dt_ms: float = 0.1,
                 fano_factor: float = 0.9,
                 refract_ms: float = 0.8,
                 rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Generate spike trains with gamma-distributed ISI (inter-spike intervals).

    The gamma renewal process is the standard model for regularly-spiking
    neurons like midget RGCs (Berry & Meister 1993; Coombs et al. 1997):
      - Fano factor < 1: more regular than Poisson (CV < 1)
      - Adjustable via the shape parameter k = 1/Var(CV²) ≈ 1/Fano
      - Refractory period enforced as a hard minimum ISI

    Parameters
    ----------
    rate_hz : (n_cells,) or (n_cells, n_t)
        Instantaneous firing rate (Hz).
    duration_ms : float
        Simulation time (ms).
    dt_ms : float
        Time step (ms).  Rate is assumed constant within each bin.
    fano_factor : float
        Fano factor of the spike count in a window.  F=1 = Poisson;
        F<1 = more regular (gamma).  Real mRGCs: ~0.8-1.0.
    refract_ms : float
        Absolute refractory period (ms).  No two spikes closer than this.
    rng : numpy Generator

    Returns
    -------
    list of np.ndarray : spike times (ms) for each cell.
    """
    if rng is None:
        rng = np.random.default_rng()

    rate = np.atleast_2d(np.asarray(rate_hz, dtype=float))
    n_cells = rate.shape[0]
    n_bins = int(duration_ms / dt_ms)

    # expand to per-bin rates
    if rate.shape[1] == 1:
        rate = np.tile(rate, (1, n_bins))
    elif rate.shape[1] != n_bins:
        t_orig = np.linspace(0, duration_ms, rate.shape[1])
        t_bins = np.linspace(0, duration_ms, n_bins)
        rate_new = np.zeros((n_cells, n_bins))
        for i in range(n_cells):
            rate_new[i] = np.interp(t_bins, t_orig, rate[i])
        rate = rate_new

    # gamma shape parameter from Fano factor:
    # For a gamma renewal process, Fano ≈ 1/k for large k,
    # and Fano ≈ 1 for small k (Poisson limit).
    # More precisely: CV² = 1/k, so Fano = CV² * mean_rate * window
    # For a rate-coded process we use k directly as the shape parameter.
    k = max(1.0 / max(fano_factor, 0.01), 1.0)  # k >= 1

    spike_times = []
    for i in range(n_cells):
        spikes = []
        t = 0.0
        while t < duration_ms:
            # rate at current time
            bin_idx = min(int(t / dt_ms), n_bins - 1)
            r = rate[i, bin_idx]
            if r <= 0:
                t += dt_ms
                continue

            # mean ISI at this rate
            mean_isi = 1000.0 / r  # ms

            # gamma-distributed ISI: shape=k, scale=mean_isi/k
            isi = rng.gamma(k, mean_isi / k)
            isi = max(isi, refract_ms)  # enforce refractory period
            t += isi
            if t < duration_ms:
                spikes.append(t)

        spike_times.append(np.array(spikes, dtype=float))

    return spike_times


# ---------------------------------------------------------------------------
# Model 3: Adaptive Exponential Integrate-and-Fire (AdEx)
# ---------------------------------------------------------------------------

def adex_spikes(response: np.ndarray,
                 duration_ms: float = 1000.0,
                 dt_ms: float = 0.02,
                 baseline_hz: float = 30.0,
                 contrast_gain: float = 15.0,
                 v_rest: float = -70.0,
                 v_thresh: float = -55.0,
                 v_reset: float = -75.0,
                 tau_m: float = 20.0,
                 tau_w: float = 300.0,
                 a: float = 4.0,
                 b: float = 0.08,
                 delta_t: float = 2.0,
                 refract_ms: float = 1.0,
                 rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Generate spikes using the AdEx neuron model (Brette & Gerstner 2005).

    The AdEx captures:
      - Spike generation (exponential spike initiation near threshold)
      - Spike-frequency adaptation (slow potassium current, time constant tau_w)
      - Refractory period (hard reset)
      - Subthreshold dynamics (passive membrane)

    This is the most biologically accurate model but also the slowest.
    Use for cortical simulation or when temporal spike patterns matter.

    Parameters
    ----------
    response : (n_cells,) or (n_cells, n_t)
        Raw mRGC response (NOT rate — this model does its own rate conversion).
    duration_ms, dt_ms : simulation parameters
    baseline_hz, contrast_gain : rate conversion (same as poisson_spikes)
    v_rest, v_thresh, v_reset : membrane potentials (mV)
    tau_m : membrane time constant (ms)
    tau_w : adaptation time constant (ms)
    a : subthreshold adaptation coupling (nS)
    b : spike-triggered adaptation current (pA)
    delta_t : slope factor (mV) — controls spike sharpness
    refract_ms : refractory period (ms)
    rng : random state (for input noise)

    Returns
    -------
    list of np.ndarray : spike times (ms) for each cell.
    """
    if rng is None:
        rng = np.random.default_rng()

    resp = np.atleast_2d(np.asarray(response, dtype=float))
    n_cells = resp.shape[0]
    n_bins = int(duration_ms / dt_ms)

    # convert response to input current (pA)
    rate = response_to_rate(resp, baseline_hz, contrast_gain)
    if rate.shape[1] == 1:
        rate = np.tile(rate, (1, n_bins))
    elif rate.shape[1] != n_bins:
        t_orig = np.linspace(0, duration_ms, rate.shape[1])
        t_bins = np.linspace(0, duration_ms, n_bins)
        rate_new = np.zeros((n_cells, n_bins))
        for i in range(n_cells):
            rate_new[i] = np.interp(t_bins, t_orig, rate[i])
        rate = rate_new

    # rate → input current: simple linear mapping
    # at baseline_hz, current = 0 (v_rest); positive rate → depolarizing current
    I_input = (rate - baseline_hz) * 2.0  # pA per Hz above baseline

    spike_times = []
    for i in range(n_cells):
        v = v_rest * np.ones(n_bins)
        w = np.zeros(n_bins)
        spikes = []

        refract_counter = 0
        for t in range(1, n_bins):
            if refract_counter > 0:
                refract_counter -= 1
                v[t] = v_reset
                w[t] = w[t-1]
                continue

            # AdEx dynamics (Euler method)
            dv = (-v[t-1] + v_rest + delta_t * np.exp((v[t-1] - v_thresh) / delta_t)
                  - w[t-1] + I_input[i, t-1]) / tau_m
            dw = (a * (v[t-1] - v_rest) - w[t-1]) / tau_w

            v[t] = v[t-1] + dv * dt_ms
            w[t] = w[t-1] + dw * dt_ms

            # spike?
            if v[t] >= v_thresh:
                spikes.append(t * dt_ms)
                v[t] = v_reset
                w[t] += b
                refract_counter = int(refract_ms / dt_ms)

        spike_times.append(np.array(spikes, dtype=float))

    return spike_times


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------

def generate_spikes(
    mrgc_response: np.ndarray,
    duration_ms: float = 1000.0,
    dt_ms: float = 0.1,
    model: Literal["poisson", "gamma", "adex"] = "gamma",
    baseline_hz: float = 30.0,
    contrast_gain: float = 15.0,
    fano_factor: float = 0.9,
    refract_ms: float = 0.8,
    cell_indices: np.ndarray | None = None,
    seed: int = 42,
) -> SpikeTrain:
    """Generate spike trains from mRGC responses (main entry point).

    Parameters
    ----------
    mrgc_response : (n_cells,) or (n_cells, n_t)
        Continuous response from MRGCMosaic.response() (Eq. 4).
    duration_ms : float
        Simulation duration (ms).
    dt_ms : float
        Time step (ms).
    model : str
        Spike generation model: "poisson", "gamma", or "adex".
    baseline_hz : float
        Spontaneous firing rate (Hz).
    contrast_gain : float
        Hz per unit response.
    fano_factor : float
        Fano factor (gamma model only).
    refract_ms : float
        Refractory period (ms).
    cell_indices : array or None
        Indices of cells in the source mosaic (for traceability).
    seed : int
        Random seed.

    Returns
    -------
    SpikeTrain object with spike times, rates, and metadata.
    """
    rng = np.random.default_rng(seed)
    resp = np.atleast_2d(np.asarray(mrgc_response, dtype=float))
    n_cells = resp.shape[0]

    if cell_indices is None:
        cell_indices = np.arange(n_cells)

    # convert to rate for Poisson/gamma models
    rate = response_to_rate(resp, baseline_hz, contrast_gain)

    if model == "poisson":
        spike_times = poisson_spikes(rate, duration_ms, dt_ms, rng=rng)
    elif model == "gamma":
        spike_times = gamma_spikes(rate, duration_ms, dt_ms,
                                   fano_factor=fano_factor,
                                   refract_ms=refract_ms, rng=rng)
    elif model == "adex":
        spike_times = adex_spikes(resp, duration_ms, dt_ms,
                                  baseline_hz=baseline_hz,
                                  contrast_gain=contrast_gain,
                                  refract_ms=refract_ms, rng=rng)
    else:
        raise ValueError(f"Unknown model: {model!r}. Use 'poisson', 'gamma', or 'adex'.")

    # compute statistics
    rates_out = np.array([1000.0 * len(st) / duration_ms if duration_ms > 0 else 0.0
                          for st in spike_times])
    n_spikes = np.array([len(st) for st in spike_times])

    return SpikeTrain(
        spike_times=spike_times,
        rates=rates_out,
        n_spikes=n_spikes,
        dt_ms=dt_ms,
        duration_ms=duration_ms,
        cell_indices=cell_indices,
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def compute_fano_factor(spike_train: SpikeTrain, window_ms: float = 50.0) -> np.ndarray:
    """Fano factor of spike counts in sliding windows.

    Fano factor = var(count) / mean(count).
    Poisson → F ≈ 1.0; gamma renewal → F < 1.0.

    Returns (n_cells,) array of Fano factors.
    """
    n_bins = int(spike_train.duration_ms / window_ms)
    fano = np.zeros(spike_train.n_cells)

    for i, st in enumerate(spike_train.spike_times):
        edges = np.linspace(0, spike_train.duration_ms, n_bins + 1)
        counts = np.histogram(st, bins=edges)[0].astype(float)
        mu = counts.mean()
        if mu > 0:
            fano[i] = counts.var() / mu
        else:
            fano[i] = np.nan

    return fano


def compute_isi_cv(spike_train: SpikeTrain) -> np.ndarray:
    """Coefficient of variation of inter-spike intervals.

    CV = std(ISI) / mean(ISI).
    Poisson → CV ≈ 1.0; gamma renewal → CV < 1.0.
    Regular (clock-like) → CV ≈ 0.

    Returns (n_cells,) array of CV values.
    """
    cv = np.zeros(spike_train.n_cells)
    for i, st in enumerate(spike_train.spike_times):
        if len(st) < 3:
            cv[i] = np.nan
            continue
        isi = np.diff(st)
        mu = isi.mean()
        if mu > 0:
            cv[i] = isi.std() / mu
        else:
            cv[i] = np.nan
    return cv


def compute_latency(spike_train: SpikeTrain) -> np.ndarray:
    """First-spike latency for each cell.

    Returns (n_cells,) array of latencies (ms).  Cells with no spikes → NaN.
    """
    lat = np.full(spike_train.n_cells, np.nan)
    for i, st in enumerate(spike_train.spike_times):
        if len(st) > 0:
            lat[i] = st[0]
    return lat
