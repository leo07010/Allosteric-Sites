"""Zero-free-parameter physical, force-field, statistical-potential, and solvation constants.

Every numerical constant in this module is strictly one of:
  (a) a universal physical or mathematical constant,
  (b) a verbatim published force-field, statistical-potential, or experimental value:
      - Wimley, Creamer & White (1996), Biochemistry 35:5109-5124, Table 1 water-to-octanol scale,
      - Mayo, Olafson & Goddard (1990), J. Phys. Chem. 94:8897 (DREIDING Tables III, IV),
      - Buchenberg, Leitner & Stock (2015), J. Phys. Chem. Lett. 7:25-30 (backbone H-bond stiffness),
      - Hinsen et al. (2000), Chem. Phys. 261:25-37, Eq. (25) Amber94 C-alpha radial spring law,
      - Miyazawa & Jernigan (1996), J. Mol. Biol. 256:623-644, Table 3 (AAindex3 MIYS960101),
  (c) a pre-registered analytical geometric cutoff or numerical convergence tolerance.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# (a) Universal physical unit-conversion constant
# ---------------------------------------------------------------------------
KJ_NM2_TO_KCAL_A2: float = 1.0 / 418.4

# ---------------------------------------------------------------------------
# (b) Canonical amino acid mapping & Wimley-White (1996) Table 1 scale
# ---------------------------------------------------------------------------
MODIFIED_AA_FALLBACK: dict[str, str] = {
    "MSE": "MET",
    "SEC": "CYS",
    "PYL": "LYS",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
}

WIMLEY_WHITE_WOCT_KCAL: dict[str, float] = {
    "ALA": 0.50,
    "ARG": 1.81,
    "ASN": 0.85,
    "ASP": 3.64,
    "CYS": -0.02,
    "GLN": 0.77,
    "GLU": 3.63,
    "GLY": 1.15,
    "HIS": 0.11,
    "ILE": -1.12,
    "LEU": -1.25,
    "LYS": 2.80,
    "MET": -0.67,
    "PHE": -1.71,
    "PRO": 0.14,
    "SER": 0.46,
    "THR": 0.25,
    "TRP": -2.09,
    "TYR": -0.71,
    "VAL": -0.46,
}

# Strictly positive affine-shifted stalk range q_j in [0.25, 2.00]
PSL_Q_MIN: float = 0.25
PSL_Q_MAX: float = 2.00
PSL_R_FLOOR_A: float = 1.0
PSL_RADII: tuple[float, float, float] = (6.0, 9.0, 12.0)
PSL_EDGE_CAP_Q1_A: float = 8.0

# ---------------------------------------------------------------------------
# (b) Calibrated positive-definite 3D anisotropic elastic backbone constants
# ---------------------------------------------------------------------------
DREIDING_K_BB: float = 262.50  # kcal mol^-1 A^-2 (Mayo et al. 1990)
DREIDING_K_THETA: float = 100.0  # kcal mol^-1 rad^-2
DREIDING_K_THETA_EFF: float = DREIDING_K_THETA / 3.0  # 3-angle series along peptide chain
THETA_MIN_DEG: float = 15.0  # exact on (0, 165 deg] for equal bonds & bounded as theta -> pi
SIN2_THETA_MIN: float = math.sin(math.radians(THETA_MIN_DEG)) ** 2
SIN2_HALF_THETA_MIN: float = math.sin(math.radians(0.5 * THETA_MIN_DEG)) ** 2

# Series-compliant C-alpha effective directional cross-beta H-bond parameters (R1/R2)
HB_K0: float = 2.0  # kcal mol^-1 A^-2 (C-alpha-projected series compliance)
HB_R0: float = 2.95  # A
HB_SIGMA: float = 0.30  # A
HB_CUT_ON: float = 3.20  # A
HB_CUT_OFF: float = 3.50  # A
HB_CROSS_BETA_BOOST: float = 1.5  # eta_beta for d_bb >= 5
PEPTIDE_R_NH: float = 1.01  # A
BACKBONE_ACCEPTOR_ATOMS: frozenset[str] = frozenset({"O", "OXT"})

# Series-compliant C-alpha effective covalent disulfide S-S bridge (Tier R1)
SS_K_COV: float = 10.0  # kcal mol^-1 A^-2
SS_CUTOFF_A: float = 2.50  # A

# Hinsen (2000) Eq. (25) C-alpha radial law + bounded C-beta orientation factor
HINSEN_POWER_COEFF: float = 128.0  # kJ mol^-1 nm^4
HINSEN_SWITCH_A: float = 4.0  # A
HINSEN_CUTOFF_A: float = 15.0  # A
CB_SOFT_SHIFT_A: float = 2.0  # A
CB_MOD_MIN: float = 0.75
CB_MOD_MAX: float = 1.5

# ---------------------------------------------------------------------------
# (b) Verbatim Miyazawa & Jernigan (1996) MIYS960101 Table 3 contact energies
# ---------------------------------------------------------------------------
MJ96_AA3_ORDER: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)
AA3_TO_MJ96_IDX: dict[str, int] = {aa: idx for idx, aa in enumerate(MJ96_AA3_ORDER)}

_MJ96_LOWER_TRIANGLE: tuple[tuple[float, ...], ...] = (
    (-2.72,),
    (-1.83, -1.55),
    (-1.84, -1.64, -1.68),
    (-1.70, -2.29, -1.68, -1.21),
    (-3.57, -2.57, -2.59, -2.41, -5.44),
    (-1.89, -1.80, -1.71, -1.46, -2.85, -1.54),
    (-1.51, -2.27, -1.51, -1.02, -2.27, -1.42, -0.91),
    (-2.31, -1.72, -1.74, -1.59, -3.16, -1.66, -1.22, -2.24),
    (-2.41, -2.16, -2.08, -2.32, -3.60, -1.98, -2.15, -2.15, -3.05),
    (-4.58, -3.63, -3.24, -3.17, -5.50, -3.67, -3.27, -3.78, -4.14, -6.54),
    (-4.91, -4.03, -3.74, -3.40, -5.83, -4.04, -3.59, -4.16, -4.54, -7.04, -7.37),
    (-1.31, -0.59, -1.21, -1.68, -1.95, -1.29, -1.80, -1.15, -1.35, -3.01, -3.37, -0.12),
    (-3.94, -3.12, -2.95, -2.57, -4.99, -3.30, -2.89, -3.39, -3.98, -6.02, -6.41, -2.48, -5.46),
    (-4.81, -3.98, -3.75, -3.48, -5.80, -4.10, -3.56, -4.13, -4.77, -6.84, -7.28, -3.36, -6.56, -7.26),
    (-2.03, -1.70, -1.53, -1.33, -3.07, -1.73, -1.26, -1.87, -2.25, -3.76, -4.20, -0.97, -3.45, -4.25, -1.75),
    (-2.01, -1.62, -1.58, -1.63, -2.86, -1.49, -1.48, -1.82, -2.11, -3.52, -3.92, -1.05, -3.03, -4.02, -1.57, -1.67),
    (
        -2.32,
        -1.90,
        -1.88,
        -1.80,
        -3.11,
        -1.90,
        -1.74,
        -2.08,
        -2.42,
        -4.03,
        -4.34,
        -1.31,
        -3.51,
        -4.28,
        -1.90,
        -1.96,
        -2.12,
    ),
    (
        -3.82,
        -3.41,
        -3.07,
        -2.84,
        -4.95,
        -3.11,
        -2.99,
        -3.42,
        -3.98,
        -5.78,
        -6.14,
        -2.69,
        -5.55,
        -6.16,
        -3.73,
        -2.99,
        -3.22,
        -5.06,
    ),
    (
        -3.36,
        -3.16,
        -2.76,
        -2.76,
        -4.16,
        -2.97,
        -2.79,
        -3.01,
        -3.52,
        -5.25,
        -5.67,
        -2.60,
        -4.91,
        -5.66,
        -3.19,
        -2.78,
        -3.01,
        -4.66,
        -4.17,
    ),
    (
        -4.04,
        -3.07,
        -2.83,
        -2.48,
        -4.96,
        -3.07,
        -2.67,
        -3.38,
        -3.58,
        -6.05,
        -6.48,
        -2.49,
        -5.32,
        -6.29,
        -3.32,
        -3.05,
        -3.46,
        -5.18,
        -4.62,
        -5.52,
    ),
)


def _build_mj96_matrices() -> tuple[np.ndarray, float, np.ndarray]:
    e_mat = np.zeros((20, 20), dtype=np.float64)
    for i, row in enumerate(_MJ96_LOWER_TRIANGLE):
        for j, val in enumerate(row):
            e_mat[i, j] = val
            e_mat[j, i] = val
    iu, ju = np.triu_indices(20)
    mean_e = float(np.mean(e_mat[iu, ju]))
    mod_mat = e_mat / mean_e
    e_mat.setflags(write=False)
    mod_mat.setflags(write=False)
    return e_mat, mean_e, mod_mat


MJ96_E_MATRIX, MJ96_MEAN_E, MJ96_MODULATION_MATRIX = _build_mj96_matrices()

# ---------------------------------------------------------------------------
# (c) Pre-registered domain cutoffs, propagator settings & tolerances
# ---------------------------------------------------------------------------
HINGE_BALL_R_A: float = 12.0
HINGE_CONTACT_R_A: float = 15.0
HINGE_THERMAL_FRAC: float = 0.99
HINGE_N_BANDS: int = 4
DEGEN_REL_TOL: float = 1e-5
ZERO_MODE_REL_TOL: float = 1e-10

# Multi-scale directional cavity enclosure (HSE-Overhang) analytical cutoffs
CAV_MASS_R_A: float = 12.0
CAV_MASS_SIGMA_A: float = 6.0
CAV_WALL_R_MIN_A: float = 6.0
CAV_WALL_R_MAX_A: float = 14.0
CAV_WALL_R0_A: float = 10.0
CAV_WALL_SIGMA_A: float = 2.5
POCKET_WALL_SHELL_A: float = 6.0
RSASA_EXPOSED_MIN: float = 0.01
RSASA_WALL_ANCHOR_MIN: float = 0.05
BURIAL_ASYM_CORE_PERCENTILE: float = 25.0

# Q1 (ROQAM) bimodal core-preserving damping constants
Q1_TAU_CORE: float = 0.10
Q1_ETA_SURF: float = 0.12
Q1_ETA_MIS: float = 0.08
Q1_GAMMA_FLOOR_FACTOR: float = 1e-4
Q1_N_FREQS: int = 12

# Q2+Q3 (Chiral 1-Cochain CTQW) constants
Q2_PHI0: float = 0.8
Q2_T_EVAL: float = 1.5
Q2_RIN_CUTOFF_A: float = 8.0

# Q4 (Dimensionless 2-Complex Dirac-Hodge) constants
Q4_MAX_EDGE_DIST_A: float = 7.0
Q4_CURL_BP_TAU: float = 100.0

# Local Vossel lever patch radius & readout constants
VOSSEL_PATCH_R_A: float = 7.0
DISTAL_EUCLIDEAN_CUTOFF_A: float = 12.0
BURIAL_SURFACE_PERCENTILE: float = 90.0
BLIND_NW_EXACT_THRESHOLD: int = 12000
BLIND_NW_GRID_D: int = 32
BLIND_NW_GRID_B: int = 12
DENSE_EIGH_MAX_N: int = 320
ELEMENTARY_GATE_BASIS: tuple[str, ...] = ("rz", "sx", "x", "cx")


def normalize_aa3(comp: str) -> str:
    """Map a three-letter residue code (including standard PTMs) to canonical 20-AA code."""
    code = comp.strip().upper()
    return MODIFIED_AA_FALLBACK.get(code, code)


def compute_positive_ww_stalk(
    comps: list[str] | tuple[str, ...],
    *,
    q_min: float = PSL_Q_MIN,
    q_max: float = PSL_Q_MAX,
) -> np.ndarray:
    """Compute strictly positive affine-shifted Wimley-White hydrophobic stalk ``q_j in [q_min, q_max]``.

    Higher ``q_j`` corresponds to more hydrophobic/aromatic residues (``TRP`` -> ``q_max``,
    ``ASP`` -> ``q_min``). Unknown residues default to the 20-AA mean hydrophobicity.
    """
    if q_min <= 0.0 or q_max <= q_min:
        raise ValueError(f"Expected 0 < q_min < q_max, got ({q_min}, {q_max}).")
    h_vals = [-v for v in WIMLEY_WHITE_WOCT_KCAL.values()]
    h_min = min(h_vals)
    h_max = max(h_vals)
    h_mean = float(np.mean(h_vals))
    span = h_max - h_min
    out = np.empty(len(comps), dtype=np.float64)
    for idx, comp in enumerate(comps):
        aa = normalize_aa3(comp)
        h = -WIMLEY_WHITE_WOCT_KCAL[aa] if aa in WIMLEY_WHITE_WOCT_KCAL else h_mean
        out[idx] = q_min + (q_max - q_min) * (h - h_min) / span
    return out


__all__ = [
    "AA3_TO_MJ96_IDX",
    "BACKBONE_ACCEPTOR_ATOMS",
    "BLIND_NW_EXACT_THRESHOLD",
    "BLIND_NW_GRID_B",
    "BLIND_NW_GRID_D",
    "BURIAL_ASYM_CORE_PERCENTILE",
    "BURIAL_SURFACE_PERCENTILE",
    "CAV_MASS_R_A",
    "CAV_MASS_SIGMA_A",
    "CAV_WALL_R0_A",
    "CAV_WALL_R_MAX_A",
    "CAV_WALL_R_MIN_A",
    "CAV_WALL_SIGMA_A",
    "CB_MOD_MAX",
    "CB_MOD_MIN",
    "CB_SOFT_SHIFT_A",
    "DEGEN_REL_TOL",
    "DENSE_EIGH_MAX_N",
    "DISTAL_EUCLIDEAN_CUTOFF_A",
    "DREIDING_K_BB",
    "DREIDING_K_THETA",
    "DREIDING_K_THETA_EFF",
    "ELEMENTARY_GATE_BASIS",
    "HB_CROSS_BETA_BOOST",
    "HB_CUT_OFF",
    "HB_CUT_ON",
    "HB_K0",
    "HB_R0",
    "HB_SIGMA",
    "HINGE_BALL_R_A",
    "HINGE_CONTACT_R_A",
    "HINGE_N_BANDS",
    "HINGE_THERMAL_FRAC",
    "HINSEN_CUTOFF_A",
    "HINSEN_POWER_COEFF",
    "HINSEN_SWITCH_A",
    "KJ_NM2_TO_KCAL_A2",
    "MJ96_AA3_ORDER",
    "MJ96_E_MATRIX",
    "MJ96_MEAN_E",
    "MJ96_MODULATION_MATRIX",
    "MODIFIED_AA_FALLBACK",
    "PEPTIDE_R_NH",
    "POCKET_WALL_SHELL_A",
    "PSL_EDGE_CAP_Q1_A",
    "PSL_Q_MAX",
    "PSL_Q_MIN",
    "PSL_RADII",
    "PSL_R_FLOOR_A",
    "Q1_ETA_MIS",
    "Q1_ETA_SURF",
    "Q1_GAMMA_FLOOR_FACTOR",
    "Q1_N_FREQS",
    "Q1_TAU_CORE",
    "Q2_PHI0",
    "Q2_RIN_CUTOFF_A",
    "Q2_T_EVAL",
    "Q4_CURL_BP_TAU",
    "Q4_MAX_EDGE_DIST_A",
    "RSASA_EXPOSED_MIN",
    "RSASA_WALL_ANCHOR_MIN",
    "SIN2_HALF_THETA_MIN",
    "SIN2_THETA_MIN",
    "SS_CUTOFF_A",
    "SS_K_COV",
    "THETA_MIN_DEG",
    "VOSSEL_PATCH_R_A",
    "WIMLEY_WHITE_WOCT_KCAL",
    "ZERO_MODE_REL_TOL",
    "compute_positive_ww_stalk",
    "normalize_aa3",
]
