"""Model parameters for the Cottaris/Wandell/Brainard mRGC model (Paper A).

All values here are extracted from the paper text (Research/extracts/2025.10.20.683437v2.full.txt)
unless annotated otherwise.  Where the paper gives a range or a figure-only value, we
pick a documented default and note the source.  This module is the single place to tune
the model; the validation scripts read from here.

Paper equations (referenced throughout the code):
    Eq. 1  DoG(omega) = Kc*Rc^2*exp[-(pi*Rc*omega)^2] - Ks*Rs^2*exp[-(pi*Rs*omega)^2]
    Eq. 2  Ws(r)      = Kwide*exp(-r/Rwide) + Knarrow*exp(-r/Rnarrow)
    Eq. 3  RmRGC(w,t) = Rcenter(w,t) - Rsurround(w,t)
    Eq. 4  Rstim(k,t) = (1/sum(Wcenter)) * [sum(Wcenter*Cstim) - sum(Wsurround*Cstim)]
    Eq. 5  Cstim      = (Estim - Ebkgnd)/Ebkgnd
    Eq. A1 npool(e)   = floor(Dcones(e)/DmRGCRF(e))
    Eq. A2 C(t,ti)    = phi*C_chi + (1-phi)*C_lambda
    Eq. A7 C_lambda   = min(NL,NM)/(NL+NM)
    Eq. A8 G(x,y,n)   = exp(-0.5*(sqrt(x'^2+y'^2))^n)   (super-Gaussian ellipsoid)
    Eq. B10/B12 surround double exponential (Packer & Dacey H1)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Retinal geometry
# ---------------------------------------------------------------------------
# Human foveal peak cone density used by the paper: 288,000 cones/mm^2 ("near the
# high end of densities reported in humans [41]; macaque average ~200,000").
PEAK_CONE_DENSITY_MM2 = 288_000.0

# Retinal magnification: mm of retina per degree of visual angle.
# (Wandell FoV book, ~0.29-0.30 mm/deg at the fovea; we use 0.3.)
MM_PER_DEG = 0.30

# Degrees of visual angle per mm.
DEG_PER_MM = 1.0 / MM_PER_DEG

# ---------------------------------------------------------------------------
# Cone mosaic (Stage 1 input)
# ---------------------------------------------------------------------------
# Cone density map: log-linear interpolation through Curcio-style temporal
# meridian anchor points (Curcio et al. 1990 [41]), scaled so the foveal peak
# is the paper's 288,000 cones/mm^2 ("near the high end of densities reported
# in humans").  The paper's own cone mosaic comes from ISETBio [2]; the
# anchors below reproduce its foveal->peripheral fall-off.
#   ecc (deg):       0    0.5   1    2    3    5    10   15   20   30
CONE_DENSITY_ANCHORS_E = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0)
CONE_DENSITY_ANCHORS_D = (288e3, 230e3, 160e3, 100e3, 65e3, 35e3, 15e3, 9e3, 6.5e3, 4e3)

# Cone type fractions (outside the S-cone-free zone).  L:M:S = 0.60:0.30:0.10
# is a common human value; the foveal mosaic is dominated by L and M.
L_FRACTION = 0.60
M_FRACTION = 0.30
S_FRACTION = 0.10

# S cones are absent from the very central fovea (Wandell FoV ch. 4; Kim et al.
# 2025: 17 S pedicles of 313 at the foveal center).  Eccentricity (deg) inside
# which no S cones are placed.
S_FREE_ZONE_DEG = 0.35

# Cone aperture: fraction of local inter-cone spacing used as the aperture radius.
# The paper: "cone aperture and inter-cone spacing both increase with eccentricity".
CONE_APERTURE_FRAC = 0.45

# ---------------------------------------------------------------------------
# mRGC RF center lattice (Stage 1)
# ---------------------------------------------------------------------------
# The paper uses human midget RGC RF density along the four principal meridians
# from Watson 2014 [28] and Curcio & Allen 1990 [29], with ON-mRGC density =
# half the total mRGC density.  We do NOT have Watson's exact parameter values
# (figure-only in the paper), so we anchor the model to the paper's Fig. 3
# convergence outcome instead: ON-mRGC density is derived from the cone density
# divided by the reported convergence (cones per RF center):
#     fovea -> 1, 6 deg -> 2-3, 12 deg -> 3-4, 20 deg -> 6-9.
# This is the density ratio the paper itself reports (Eq. A1); the rest of the
# model (stages 2B/2C/3) is then validated independently against Figs 4/6/13.
#   ecc (deg):       0    6     12    20
NPOOL_ANCHORS_E = (0.0, 6.0, 12.0, 20.0)
NPOOL_ANCHORS_N = (1.0, 2.5, 3.5, 7.5)

# ---------------------------------------------------------------------------
# Stage 2A - convergent-only connections
# ---------------------------------------------------------------------------
# Max number of nearest candidate cones considered for each RF center.
NPOOL_NEIGHBORS = 6
# Connection distance limit: fraction of the local mRGC RF center spacing.
CONNECT_FRAC_SPACING = 0.6

# ---------------------------------------------------------------------------
# Stage 2B - spatial compactness / spectral purity tradeoff
# ---------------------------------------------------------------------------
# phi = 1.0 -> maximize spatial compactness (used for all mosaics in the paper),
# phi = 0.0 -> maximize spectral purity (L/M selective pooling).
PHI_DEFAULT = 1.0

# ---------------------------------------------------------------------------
# Stage 2C - divergent connections (super-Gaussian weights)
# ---------------------------------------------------------------------------
# Super-Gaussian exponent n(e): flat-top (n=10, minimal divergence) below 7 deg,
# Gaussian (n=2) at/above 15 deg; sigmoidal transition in between.
# "The slope and mid-point of the sigmoidal variation of n are currently chosen
#  arbitrarily, with the only restrictions that above 15o n is stable at 2.0,
#  and below 7o n is stable at 10.0."
N_FOVEA = 10.0
N_PERIPHERY = 2.0
N_SIGMOID_MID_DEG = 11.0
N_SIGMOID_SLOPE = 1.0  # steepness of the sigmoid

# Weight threshold for labeling a cone as "pooled" in mosaic visualizations.
POOL_WEIGHT_LABEL = 0.1

# ---------------------------------------------------------------------------
# Stage 3B - surround optimization
# ---------------------------------------------------------------------------
# DoG fit constraint tolerance (tau = 0.15): model Rs/Rc and Ks/Kc*(Rs/Rc)^2 must
# stay within (1 +/- tau) of the Croner & Kaplan population means.
DOG_TOL = 0.15

# Double-exponential (H1) parameter tolerance windows (paper Appendix B.1):
#   Rnarrow/Rwide in [0.07, 0.35] for all mosaics
#   Vnarrow/Vwide in [0.01, 0.6]  for ecc <= 15 deg
#                    [0.3, 0.9]   for 15..25 deg
#                    [0.6, 1.3]   for ecc >= 25 deg
RNARROW_RWIDE_RANGE = (0.07, 0.35)
VNARROW_VWIDE_RANGES = [(0.01, 0.6), (0.3, 0.9), (0.6, 1.3)]  # ecc bins: <=15, 15-25, >=25

# Initial (random) surround parameters; the optimizer explores around these.
SURROUND_INIT = dict(
    Kwide=1.0,
    Rwide_deg=0.12,
    Knarrow=0.8,
    Rnarrow_deg=0.02,
)

# Stage 3C: sparse optimization grid.
STAGE3C_GRID_NX = 5
STAGE3C_GRID_NY = 5

# max cells sampled per mosaic in the population gates (Fig. 6/8); the paper
# uses 66,128 mRGCs, a few hundred per eccentricity is ample for the gate
GATE_MAX_CELLS = 400

# ---------------------------------------------------------------------------
# Croner & Kaplan 1995 target trends (macaque mRGCs, Fig. 6B / Fig. 8 dashed lines)
# ---------------------------------------------------------------------------
# The paper targets the C&K population MEANS of:
#   Rs/Rc                    (surround/center characteristic radius ratio)
#   Ks/Kc*(Rs/Rc)^2          (surround/center integrated sensitivity ratio)
# as functions of eccentricity.  The exact tabulated values are figure-only in
# the paper; we fit the classic C&K trends with these anchor points
# (temporal-equivalent eccentricity in deg):
#   ecc:    0.5,  1,  2,  4,  8,  16,  30
CK_ECC_DEG = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
# Rs/Rc trend (typical macaque midget: ~1.5-2 at fovea, rising with eccentricity)
CK_RS_RC = (1.8, 1.9, 2.1, 2.4, 2.9, 3.4, 3.8)
# Ks/Kc*(Rs/Rc)^2 trend (integrated sensitivity ratio, ~0.5-1.0 across ecc)
CK_KS_KC_RSRC2 = (0.55, 0.6, 0.65, 0.72, 0.8, 0.88, 0.95)

# ---------------------------------------------------------------------------
# Optics (simplified physiological optics for vSTF / CSF computations)
# ---------------------------------------------------------------------------
# Wavelengths (nm) at which the optics are evaluated.
WAVELENGTHS_NM = (420.0, 460.0, 500.0, 540.0, 580.0, 620.0, 660.0)

# Pupil diameter in mm.
PUPIL_MM = 3.0

# Monochromatic-aberration envelope for the visual OTF: the real human eye's
# MTF rolls off much faster than diffraction-limited optics (Campbell & Gubisch
# 1966).  exp(-(omega/sigma)^2); sigma = 16 c/deg gives MTF(30 c/deg) ~ 0.03,
# MTF(50 c/deg) ~ 0.002, matching classic measurements with a 3 mm pupil.
# NOTE: this is the FOVEAL value.  The 22 c/deg used in the first release
# gave MTF(30) ~ 0.16, an order of magnitude too high vs C&G; 16 matches the
# documented calibration.  Sigma then DECREASES with eccentricity (off-axis
# aberrations: coma, oblique astigmatism, field curvature) per the paper's
# "optics appropriate for the eccentricity" stage-3A rule -- this is the
# dominant lever that grows the effective RF center toward C&K in-vivo values
# away from the fovea (Act 1.5 fix 1).
OTF_ABERR_SIGMA_CPD = 16.0
# Eccentricity fall-off of the aberration envelope:
#   sigma(e) = OTF_ABERR_SIGMA_CPD / sqrt(1 + (e / OTF_ABERR_ECC_REF_DEG)^P)
# sigma(8 deg) ~ 12.9, sigma(16 deg) ~ 10.0 with the defaults below (calibrated
# against the Act 1.5 probe; tuning targets are C&K Rs/Rc at each ecc).
OTF_ABERR_ECC_REF_DEG = 12.0
OTF_ABERR_ECC_POWER = 1.5

# Axial chromatic aberration (diopters of defocus vs wavelength), classic model:
# D(lambda) = A + B/(lambda - C)  (Thibos et al. 1992, human eye)
CHROMATIC_A = 1.7312
CHROMATIC_B = 0.63346
CHROMATIC_C = 0.21410

# Default focus: maximize Strehl at 550 nm (paper stage 3A).
FOCUS_WAVELENGTH_NM = 550.0

# ---------------------------------------------------------------------------
# Response computation
# ---------------------------------------------------------------------------
# Background (mean) chromaticity for contrast stimuli (paper 3.6.1):
# mean (x,y) chromaticity (0.30, 0.32), mean luminance 100 cd/m^2.
BACKGROUND_XY = (0.30, 0.32)
BACKGROUND_LUM_CDM2 = 100.0

# Template-matching observer: threshold criterion = 80.6% correct (d' ~ 1.18
# for 2AFC-ish template matching with Gaussian noise; paper uses 80.6%).
THRESHOLD_PCORRECT = 0.806

# ---------------------------------------------------------------------------
# Computational knobs
# ---------------------------------------------------------------------------
# Random seed for reproducible mosaics.
SEED = 20260801


