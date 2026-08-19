"""Simplified human optics for the mRGC model (Paper A stage 3A; Wandell FoV ch. 1).

Implements the key optical effects needed for vSTF/CSF computations:

  - Wavelength-dependent defocus from axial chromatic aberration (Thibos et al.
    1992; FoV ch. 1): D(lambda) = A + B/(lambda - C) diopters.
  - Diffraction-limited OTF for a circular pupil (Hopkins 1955 / FoV ch. 1
    Eq. 1.19-ish), combined with defocus.
  - Wavelength-averaged visual OTF used by the surround optimization and CSF
    computations, with the paper's stage-3A focus rule: defocus adjusted so the
    Strehl ratio is maximized at 550 nm.

This is a deliberately lightweight model -- enough to reproduce the paper's
qualitative optical effects (blur grows with eccentricity via the OTF roll-off;
chromatic aberration smears L-M stimuli).  ISETBio's wavefront optics can be
substituted later without changing the rest of the pipeline.
"""

from __future__ import annotations

import numpy as np

from . import params as P


def defocus_diopters(wavelength_nm: float) -> float:
    """Axial chromatic aberration: defocus (D) relative to the eye's nominal
    focus, as a function of wavelength (Thibos et al. 1992)."""
    lam = np.asarray(wavelength_nm, dtype=float)
    return P.CHROMATIC_A + P.CHROMATIC_B / (lam - P.CHROMATIC_C)


def focus_correction(wavelength_nm: float, focus_wl: float = P.FOCUS_WAVELENGTH_NM) -> float:
    """Defocus (D) of `wavelength_nm` relative to the wavelength the eye is
    focused at (paper: focus chosen to maximize Strehl at 550 nm)."""
    return defocus_diopters(wavelength_nm) - defocus_diopters(focus_wl)


def _diffraction_otf(rho: np.ndarray, wavelength_nm: float, pupil_mm: float) -> np.ndarray:
    """Diffraction-limited OTF of a circular pupil (Hopkins 1955).

    rho : normalized spatial frequency (cycles / (1/(lambda*F#))).  The
    diffraction cutoff is rho = 1; the OTF is zero beyond.
    """
    rho = np.asarray(rho, dtype=float)
    otf = np.zeros_like(rho)
    valid = rho < 1.0
    r = rho[valid]
    otf[valid] = (2.0 / np.pi) * (
        np.arccos(r) - r * np.sqrt(np.maximum(1.0 - r * r, 0.0))
    )
    return otf


def otf_wavelength(omega_cpd: np.ndarray, wavelength_nm: float,
                   pupil_mm: float = P.PUPIL_MM,
                   defocus_d: float = 0.0) -> np.ndarray:
    """Visual OTF at a given wavelength and defocus (spatial frequency c/deg).

    Uses the standard diffraction+defocus approximation (FoV ch. 1; Goodman):
      - diffraction cutoff: nu_c = pupil_mm * 1e-3 / wavelength_m  (c/rad)
        converted to c/deg via * pi/180.
      - defocus phase error W20 = defocus_d * (pupil_radius_m)^2 / 2  (waves)
        -> OTF = diffraction OTF * |sinc-like| defocus factor
      - rho normalized by cutoff.
    """
    omega = np.asarray(omega_cpd, dtype=float)
    lam_m = wavelength_nm * 1e-9
    # diffraction cutoff in c/deg:  (pupil diameter / wavelength) radians^-1 -> deg^-1
    cutoff = (pupil_mm * 1e-3 / lam_m) * (np.pi / 180.0)
    rho = omega / cutoff

    otf = _diffraction_otf(rho, wavelength_nm, pupil_mm)

    if defocus_d != 0.0:
        # defocus phase error in waves (W020 = D * a^2 / 2, a = pupil radius in m)
        a = pupil_mm * 1e-3 / 2.0
        w20 = defocus_d * a * a / (2.0 * lam_m)
        # defocus OTF factor (standard approximation)
        with np.errstate(divide="ignore", invalid="ignore"):
            phi = 2.0 * np.pi * w20 * rho * (1.0 - rho)
            defocus_factor = np.where(phi != 0, np.abs(np.sin(phi) / phi), 1.0)
        otf = otf * defocus_factor

    return np.maximum(otf, 0.0)


def aberration_sigma_cpd(ecc_deg: np.ndarray | float) -> np.ndarray:
    """Aberration-envelope sigma vs eccentricity (c/deg).

    sigma(e) = OTF_ABERR_SIGMA_CPD / sqrt(1 + (e / OTF_ABERR_ECC_REF_DEG)^P)

    Foveal value = the Campbell & Gubisch 3 mm pupil calibration; the sigma
    shrinks with eccentricity because off-axis aberrations (coma, oblique
    astigmatism, field curvature) degrade the peripheral image more than the
    central image.  This is the paper's "optics appropriate for the
    eccentricity" rule (stage 3A) and the key Act 1.5 lever for matching
    C&K in-vivo center sizes away from the fovea.
    """
    e = np.asarray(ecc_deg, dtype=float)
    return P.OTF_ABERR_SIGMA_CPD / np.sqrt(
        1.0 + (e / P.OTF_ABERR_ECC_REF_DEG) ** P.OTF_ABERR_ECC_POWER)


def otf_visual(omega_cpd: np.ndarray,
               wavelengths_nm: tuple = P.WAVELENGTHS_NM,
               pupil_mm: float = P.PUPIL_MM,
               focus_wl: float = P.FOCUS_WAVELENGTH_NM,
               weights: np.ndarray | None = None,
               ecc_deg: np.ndarray | float = 0.0,
               physiological: bool = True) -> np.ndarray:
    """Wavelength-averaged visual OTF with the paper's focus rule (max Strehl
    at 550 nm: defocus at 550 nm is set to zero, other wavelengths get their
    chromatic defocus relative to 550 nm).

    Diffraction alone overestimates the eye's high-frequency response (real
    eyes have monochromatic aberrations: the OTF at 40-50 c/deg is ~0.02-0.05,
    not ~0.3).  We fold those aberrations into a Gaussian envelope
    exp(-(omega/sigma(ecc))^2), calibrated to classic human-eye MTF
    measurements (Campbell & Gubisch 1966; FoV ch. 1).  The envelope sigma
    SHRINKS with eccentricity (off-axis aberrations).  This envelope is what
    band-limits the computed vSTFs; without it the point-like foveal cone
    centers produce flat high-frequency tails and DoG fits degenerate.

    ``ecc_deg`` may be a scalar or an array; the result broadcasts to
    (..., n_omega) so per-cell eccentricity works for vSTF computations.

    ``physiological=False`` returns the diffraction-limited OTF (no
    monochromatic-aberration envelope, no chromatic defocus) -- the paper's
    Fig. 13 right panel.
    """
    omega = np.asarray(omega_cpd, dtype=float)
    if weights is None:
        # photopic-ish weighting: roughly V(lambda) sampled at our wavelengths
        # (simple triangular peak at 555 nm)
        lam = np.asarray(wavelengths_nm, dtype=float)
        weights = np.exp(-((lam - 555.0) / 120.0) ** 2)
        weights = weights / weights.sum()

    otf = np.zeros_like(omega, dtype=float)
    for wl, w in zip(wavelengths_nm, weights):
        d = focus_correction(wl, focus_wl) if physiological else 0.0
        otf += w * otf_wavelength(omega, wl, pupil_mm, defocus_d=d)

    if physiological:
        # monochromatic-aberration envelope (real-eye MTF band limit), with
        # the envelope widening (more blur) as eccentricity grows: broadcast
        # ecc against the frequency axis.
        sig = aberration_sigma_cpd(ecc_deg)
        om = omega.reshape((1,) * sig.ndim + omega.shape)
        aberr = np.exp(-(om / sig[..., None]) ** 2)
        otf = otf * aberr
    else:
        # diffraction-limited path: the OTF is position-independent, but the
        # (..., n_omega) contract still holds when an eccentricity array is
        # passed (per-cell broadcast) -- fig13's CSF gate relies on this.
        e = np.asarray(ecc_deg)
        if e.ndim > 0 and otf.ndim == 1 and e.size > 1:
            otf = np.broadcast_to(otf, (e.shape[0], otf.shape[0]))
    return otf


def psf_visual(extent_deg: float = 0.5, n: int = 256,
               wavelengths_nm: tuple = P.WAVELENGTHS_NM) -> tuple:
    """Visual PSF via inverse FFT of the OTF (for visualization).

    Returns (x_deg, y_deg, psf)."""
    omega_max = 1.0 / (2 * extent_deg / n)  # Nyquist of the sampled grid
    omega = np.fft.fftfreq(n, d=extent_deg / n)  # c/deg
    O = np.zeros((n, n))
    oy, ox = np.meshgrid(omega, omega)
    om = np.hypot(ox, oy)
    O[:] = otf_visual(om.ravel()).reshape(n, n)
    psf = np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(O))).real
    psf = np.maximum(psf, 0)
    psf /= psf.sum()
    x = (np.arange(n) - n / 2) * extent_deg / n
    return x, x, psf
