"""3D Mechanistic Actionability, Spatial Block-Bootstrap UQ, and Blind 1NKP Tooling.

Implements Track IV clinical/medicinal-chemistry interpretability and pre-registered
blind c-Myc/Max (``PDB 1NKP``) validation tooling for the Sheaf-Quantum Allostery
framework:

1. **Pole-Free Exact Shapley Sum-to-1.0 Attribution (Proposition 3.1):**
   Exact :math:`2^C` finite-coalition Shapley attribution paired with max-scaled
   magnitude weights and directional sign polarities ``(w_c, s_c)``, guaranteeing
   ``max |sum w_c - 1.0| <= 1e-12`` across concordant, exact-cancellation-pole,
   extreme-scale, and zero-signal regimes.
2. **Spatial Block-Bootstrap UQ (Lahiri 2003):**
   Deterministic ``SE(3)``- and permutation-invariant 3D contiguous Ward spatial
   clustering (``M_b in [8, 12]``) with block-size-weighted ratio resampling,
   studentized ``t_{M_b - 1}`` 95% confidence intervals, and automatic finite-domain
   ``small_block_count_uq_warning`` whenever ``M_b < 10``.
3. **3D Actionability Exporters & Medicinal-Chemist Site Cards:**
   Generates Top-5 ranked medicinal-chemist site cards (with exact Shapley channel
   breakdown, spatial UQ intervals, and Kozakov et al. 2015 FTMap druggability
   caveats), Mol* JSON annotation payloads, UCSF ChimeraX ``.cxc`` + ``.defattr``
   scripts, and PyMOL ``.pml`` scripts.
4. **Pre-Registered Blind ``1NKP`` (c-Myc/Max) 3-Assembly Cleaner & Validator:**
   Parses ``pdb_00001nkp.cif`` via public ``evalpipe.hygiene`` APIs, stripping
   E-box DNA, waters, and synthetic cloning/ligation tags (N-terminal ``GH`` on
   ``A:897-898`` and C-terminal ``GGC`` on ``A:982-984``, ``B:282-284``, ``E:782-784``)
   to construct the 3 exact pre-registered assemblies:
   - Assembly 1: Folded heterodimer ``A+B`` (``163`` WT residues)
   - Assembly 2: Physiological heterotetramer ``A+B+D+E`` (``324`` WT residues)
   - Assembly 3: Dissociated monomer ``Chain A`` control (``83`` WT residues, with
     explicit solution-state IDP crystallographic-helix caveat)
   with residue-level sequence verification of canonical literature validation sites
   (``Myc 366-378``, ``Myc 402-409``, ``Arg423-Arg424 / Max Gln91-Asn92``,
   tetramer salt bridges, and E-box DNA basic anchors).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import t as student_t

from evalpipe.hygiene import AA3_TO_1, CleanedStructure, load_and_clean_structure
from evalpipe.models import ProjectedSite

DEFAULT_CHANNEL_NAMES: tuple[str, str, str] = (
    "local_receptivity",
    "distal_coupling",
    "hinge_leverage",
)

# ---------------------------------------------------------------------------
# Pre-registered blind 1NKP (c-Myc/Max, Nair & Burley 2003) canonical definitions
# ---------------------------------------------------------------------------

MYC_MAX_1NKP_WT_RANGES: dict[str, tuple[int, int]] = {
    "A": (899, 981),  # c-Myc 352-434 (83 aa; strips N-term GH A:897-898 & C-term GGC A:982-984)
    "B": (202, 281),  # Max 23-102 (80 aa; strips C-term GGC B:282-284)
    "D": (499, 581),  # c-Myc 352-434 (83 aa; no terminal tags resolved)
    "E": (704, 781),  # Max 25-102 (78 aa; strips C-term GGC E:782-784)
}

MYC_MAX_1NKP_SYNTHETIC_TAGS: dict[str, list[int]] = {
    "A": [897, 898, 982, 983, 984],
    "B": [282, 283, 284],
    "D": [],
    "E": [782, 783, 784],
}

MYC_MAX_1NKP_UNIPROT_OFFSETS: dict[str, int] = {
    "A": 547,  # auth_seq_id = uniprot_myc_id + 547 (UniProt P01106)
    "D": 147,  # auth_seq_id = uniprot_myc_id + 147 (UniProt P01106)
    "B": 179,  # auth_seq_id = uniprot_max_id + 179 (UniProt P61244)
    "E": 679,  # auth_seq_id = uniprot_max_id + 679 (UniProt P61244)
}

MYC_MAX_1NKP_UNIPROT_IDS: dict[str, str] = {
    "A": "P01106",
    "D": "P01106",
    "B": "P61244",
    "E": "P61244",
}


@dataclass(frozen=True)
class AssemblySpec1NKP:
    """Pre-registered assembly specification for blind ``PDB 1NKP`` evaluation."""

    assembly_id: str
    label: str
    chains: tuple[str, ...]
    expected_wt_residues: int
    hypothesis: str
    caveats: tuple[str, ...]


MYC_MAX_1NKP_ASSEMBLIES: tuple[AssemblySpec1NKP, ...] = (
    AssemblySpec1NKP(
        assembly_id="heterodimer_AB",
        label="Assembly 1: Folded c-Myc/Max Heterodimer (A+B)",
        chains=("A", "B"),
        expected_wt_residues=163,
        hypothesis=(
            "Mechanical interface leverage hypothesis: test whether distal coupling and hinge "
            "leverage enrich Myc 366-378, Myc 402-409, and the Arg423-Arg424 / Max Gln91-Asn92 "
            "specificity tetrad in top-decile mechanical hubs despite low static cavity exposure "
            "across the 3,206 A^2 coiled-coil interface."
        ),
        caveats=(
            "Sites Myc 366-378 and 402-409 are partially buried in the folded heterodimer interface; "
            "low static cavity exposure reflects cryptic PPI-disruption vulnerability rather than a "
            "preformed druggable pocket unless FTMap consensus S > 16 is achieved.",
        ),
    ),
    AssemblySpec1NKP(
        assembly_id="heterotetramer_ABDE",
        label="Assembly 2: Physiological c-Myc/Max Heterotetramer (A+B+D+E)",
        chains=("A", "B", "D", "E"),
        expected_wt_residues=324,
        hypothesis=(
            "Quaternary tetramer-interface leverage hypothesis: test whether the antiparallel "
            "A-E / B-D head-to-tail bundle (1,375 A^2, Kd = 90 nM) concentrates hinge/coupling "
            "leverage at the Max Lys77/His81 - Myc Glu417/425/432 salt-bridge interface while "
            "retaining Site A/B vulnerability."
        ),
        caveats=(
            "Physiological antiparallel heterotetramer (Nair & Burley 2003); druggability claims "
            "require external FTMap consensus verification (Kozakov et al. 2015, S > 16).",
        ),
    ),
    AssemblySpec1NKP(
        assembly_id="monomer_A_control",
        label="Assembly 3: Dissociated c-Myc Monomer Control (Chain A)",
        chains=("A",),
        expected_wt_residues=83,
        hypothesis=(
            "Post-dissociation interface exposure control: quantifies the jump in solvent exposure "
            "(rSASA) and hydrophobic receptivity across Myc 366-378 and Myc 402-409 upon Max removal."
        ),
        caveats=(
            "MANDATORY IDP SOLUTION-STATE CAVEAT: Free monomeric c-Myc bHLHZip in solution is an "
            "intrinsically disordered ensemble (Hammoudeh et al. 2009; Han et al. 2019), NOT the "
            "rigid alpha-helical conformation excised from the Max-bound crystal structure. Treat "
            "Assembly 3 strictly as an interface-exposure control, never as a physiological rigid "
            "monomer receptor.",
        ),
    ),
)


@dataclass(frozen=True)
class CanonicalLandmark1NKP:
    """Canonical literature validation landmark on ``PDB 1NKP``."""

    landmark_id: str
    display_name: str
    citation: str
    mechanism: str
    expected_motif_by_chain: dict[str, tuple[tuple[int, str], ...]]


MYC_MAX_1NKP_LANDMARKS: tuple[CanonicalLandmark1NKP, ...] = (
    CanonicalLandmark1NKP(
        landmark_id="site_a_myc_366_378",
        display_name="Site A: c-Myc 366-378 (MYCi361/975 & 10074-G5)",
        citation="Han et al. (2019) Cancer Cell 36:483-497; Hammoudeh et al. (2009) JACS 131:7390",
        mechanism="Monomeric IDP PPI-disruption site (RRNELKRSFFALR; MYCi361/975 Kd = 3.2 uM)",
        expected_motif_by_chain={
            "A": tuple(zip(range(913, 926), "RRNELKRSFFALR", strict=True)),
            "D": tuple(zip(range(513, 526), "RRNELKRSFFALR", strict=True)),
        },
    ),
    CanonicalLandmark1NKP(
        landmark_id="site_b_myc_402_409",
        display_name="Site B: c-Myc 402-409 (10058-F4)",
        citation="Hammoudeh et al. (2009) JACS 131:7390-7401",
        mechanism="Non-competing monomeric IDP PPI-disruption site (YILSVQAE; 10058-F4 Kd = 42 uM)",
        expected_motif_by_chain={
            "A": tuple(zip(range(949, 957), "YILSVQAE", strict=True)),
            "D": tuple(zip(range(549, 557), "YILSVQAE", strict=True)),
        },
    ),
    CanonicalLandmark1NKP(
        landmark_id="zipper_specificity_tetrad",
        display_name="Zipper Specificity Tetrad (Myc Arg423-Arg424 / Max Gln91-Asn92)",
        citation="Nair & Burley (2003) Cell 112:193-205",
        mechanism="Leucine-zipper heterodimerization specificity electrostatic/H-bond tetrad",
        expected_motif_by_chain={
            "A": ((970, "R"), (971, "R")),
            "B": ((270, "Q"), (271, "N")),
            "D": ((570, "R"), (571, "R")),
            "E": ((770, "Q"), (771, "N")),
        },
    ),
    CanonicalLandmark1NKP(
        landmark_id="tetramer_salt_bridges",
        display_name="Tetramer Salt-Bridge Interface (Myc E417/R421/R424/E425/E432 - Max K77/H81)",
        citation="Nair & Burley (2003) Cell 112:193-205",
        mechanism="Antiparallel heterotetramer stabilization interface (1,375 A^2, Kd = 90 nM)",
        expected_motif_by_chain={
            "A": ((964, "E"), (968, "R"), (971, "R"), (972, "E"), (979, "E")),
            "B": ((256, "K"), (260, "H")),
            "D": ((564, "E"), (568, "R"), (571, "R"), (572, "E"), (579, "E")),
            "E": ((756, "K"), (760, "H")),
        },
    ),
    CanonicalLandmark1NKP(
        landmark_id="dna_basic_anchor",
        display_name="E-box DNA Recognition Basic Anchor (Myc H359/E363/R367; Max H28/E32/R36)",
        citation="Nair & Burley (2003) Cell 112:193-205",
        mechanism="Orthosteric 5'-CACGTG-3' E-box DNA-contacting basic-region triad",
        expected_motif_by_chain={
            "A": ((906, "H"), (910, "E"), (914, "R")),
            "B": ((207, "H"), (211, "E"), (215, "R")),
            "D": ((506, "H"), (510, "E"), (514, "R")),
            "E": ((707, "H"), (711, "E"), (715, "R")),
        },
    ),
)


# =============================================================================
# 1. Pole-Free Exact Shapley Sum-to-1.0 Attribution (Proposition 3.1)
# =============================================================================


def compute_exact_shapley(
    x: Sequence[float] | np.ndarray,
    x0: Sequence[float] | np.ndarray,
    fusion_fn: Callable[[np.ndarray], float],
) -> np.ndarray:
    """Compute exact finite-coalition Shapley values over ``2^C`` subsets.

    Satisfies exact efficiency: ``sum(phi) == fusion_fn(x) - fusion_fn(x0)``.
    Designed for low channel counts (e.g. ``C = 3`` biophysical channels, ``8``
    coalition evaluations; supports up to ``C <= 12`` cleanly).
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    x0_arr = np.asarray(x0, dtype=np.float64).ravel()
    if x_arr.shape != x0_arr.shape:
        raise ValueError(f"x shape {x_arr.shape} must match x0 shape {x0_arr.shape}.")
    n_channels = int(x_arr.shape[0])
    if n_channels == 0:
        raise ValueError("Channel vector must be non-empty.")
    if n_channels > 12:
        raise ValueError(f"Exact 2^C Shapley requires C <= 12, got C={n_channels}.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(x0_arr))):
        raise ValueError("All channel values and baseline values must be finite.")

    coalition_vals = np.empty(1 << n_channels, dtype=np.float64)
    buf = x0_arr.copy()
    for mask in range(1 << n_channels):
        buf[:] = x0_arr
        for c in range(n_channels):
            if (mask >> c) & 1:
                buf[c] = x_arr[c]
        val = float(fusion_fn(buf))
        if not math.isfinite(val):
            raise ValueError(f"fusion_fn returned non-finite value {val!r} for coalition mask {mask}.")
        coalition_vals[mask] = val

    fact = [math.factorial(k) for k in range(n_channels + 1)]
    denom = float(fact[n_channels])
    phi = np.zeros(n_channels, dtype=np.float64)
    for c in range(n_channels):
        bit = 1 << c
        for mask in range(1 << n_channels):
            if mask & bit:
                continue
            subset_size = mask.bit_count()
            weight = (fact[subset_size] * fact[n_channels - subset_size - 1]) / denom
            phi[c] += weight * (coalition_vals[mask | bit] - coalition_vals[mask])
    return phi


def normalize_shapley_attribution(
    phi: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Convert raw Shapley values into pole-free sum-to-1.0 magnitude weights and signs.

    Implements Proposition 3.1:
    - Computes ``scale = max_c |phi_c|``.
    - If ``scale <= eps``, sets ``weights = [1/C, ..., 1/C]``, ``signs = [0, ..., 0]``,
      and ``degenerate = True``.
    - Otherwise scales by ``scale`` first (eliminating floating-point underflow/overflow
      at extreme ``1e+/-100`` scales) and normalizes ``w_c = (|phi_c|/scale) / sum_j(|phi_j|/scale)``,
      guaranteeing ``|sum_c w_c - 1.0| <= C * eps_mach << 1e-12`` even when channels cancel
      exactly (``sum_c phi_c == 0``).

    Returns:
        ``(weights, signs, degenerate)`` where ``weights`` sums to ``1.0``, ``signs`` is in
        ``{-1.0, 0.0, +1.0}``, and ``degenerate`` flags zero-signal inputs.
    """
    phi_arr = np.asarray(phi, dtype=np.float64).ravel()
    n_channels = int(phi_arr.shape[0])
    if n_channels == 0:
        raise ValueError("Shapley attribution vector must be non-empty.")
    if not np.all(np.isfinite(phi_arr)):
        raise ValueError("Shapley attribution values must be finite.")
    if eps < 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}.")

    abs_phi = np.abs(phi_arr)
    scale = float(np.max(abs_phi))
    if scale <= eps:
        return (
            np.full(n_channels, 1.0 / float(n_channels), dtype=np.float64),
            np.zeros(n_channels, dtype=np.float64),
            True,
        )

    scaled = abs_phi / scale
    weights = scaled / float(np.sum(scaled))
    signs = np.where(abs_phi > eps, np.sign(phi_arr), 0.0).astype(np.float64)
    return weights, signs, False


def attribute_residues_shapley(
    channel_matrix: np.ndarray,
    *,
    baseline: Sequence[float] | np.ndarray | None = None,
    fusion_fn: Callable[[np.ndarray], float] | None = None,
    channel_names: Sequence[str] = DEFAULT_CHANNEL_NAMES,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute pole-free exact Shapley attribution across all ``N`` residues.

    Args:
        channel_matrix: ``(N, C)`` array of per-residue channel scores.
        baseline: Optional ``(C,)`` reference vector (defaults to zeros, matching
            centered unit-variance rank-probit channels).
        fusion_fn: Optional scalar fusion callable ``f(v) -> float``. When ``None``,
            uses exact equal-weight linear mean ``mean(v)`` (zero-parameter rank-probit
            free-energy fusion default).
        channel_names: Length-``C`` sequence of human-readable channel names.
        eps: Degeneracy threshold for max-scaled magnitude normalization.
    """
    mat = np.asarray(channel_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"channel_matrix must be 2D (N, C), got shape {mat.shape}.")
    n_res, n_ch = mat.shape
    if len(channel_names) != n_ch:
        raise ValueError(f"channel_names length ({len(channel_names)}) must match C ({n_ch}).")
    if not np.all(np.isfinite(mat)):
        raise ValueError("channel_matrix must contain only finite values.")

    x0 = np.zeros(n_ch, dtype=np.float64) if baseline is None else np.asarray(baseline, dtype=np.float64).ravel()
    if x0.shape != (n_ch,):
        raise ValueError(f"baseline shape {x0.shape} must match ({n_ch},).")

    if fusion_fn is None:
        # Exact closed-form Shapley for equal-weight additive fusion f(v) = mean(v)
        phi_mat = (mat - x0[None, :]) / float(n_ch)
        f_diffs = np.mean(mat - x0[None, :], axis=1)
    else:
        phi_mat = np.zeros((n_res, n_ch), dtype=np.float64)
        f_x0 = float(fusion_fn(x0))
        f_diffs = np.zeros(n_res, dtype=np.float64)
        for i in range(n_res):
            phi_mat[i] = compute_exact_shapley(mat[i], x0, fusion_fn)
            f_diffs[i] = float(fusion_fn(mat[i])) - f_x0

    weights_mat = np.zeros((n_res, n_ch), dtype=np.float64)
    signs_mat = np.zeros((n_res, n_ch), dtype=np.float64)
    degen_arr = np.zeros(n_res, dtype=bool)
    max_sum_err = 0.0
    max_eff_err = 0.0

    for i in range(n_res):
        w, s, deg = normalize_shapley_attribution(phi_mat[i], eps=eps)
        weights_mat[i] = w
        signs_mat[i] = s
        degen_arr[i] = deg
        max_sum_err = max(max_sum_err, abs(float(np.sum(w)) - 1.0))
        max_eff_err = max(max_eff_err, abs(float(np.sum(phi_mat[i])) - float(f_diffs[i])))

    return {
        "channel_names": list(channel_names),
        "baseline": [float(v) for v in x0],
        "phi": phi_mat,
        "weights": weights_mat,
        "signs": signs_mat,
        "total_magnitude": np.sum(np.abs(phi_mat), axis=1),
        "score_diff": f_diffs,
        "degenerate": degen_arr,
        "max_sum_to_1_err": float(max_sum_err),
        "max_efficiency_err": float(max_eff_err),
    }


# =============================================================================
# 2. Spatial Block-Bootstrap UQ (Lahiri 2003)
# =============================================================================


def se3_invariant_ward_blocks(
    ca_coords: np.ndarray,
    n_blocks: int,
    *,
    residue_keys: Sequence[str] | None = None,
) -> list[list[int]]:
    """Deterministic ``SE(3)``- and permutation-invariant 3D contiguous Ward spatial blocks.

    Orders residues canonically by sorted pairwise Euclidean distance profile (strictly
    invariant to 3D rotations/translations and input permutations), with an optional
    canonical ``residue_keys`` tie-breaker for exact point-group-symmetric homo-oligomers
    with tied distance spectra.
    """
    coords = np.asarray(ca_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"ca_coords must have shape (N, 3), got {coords.shape}.")
    n = int(coords.shape[0])
    if n == 0:
        raise ValueError("ca_coords must be non-empty.")
    if not np.all(np.isfinite(coords)):
        raise ValueError("ca_coords must contain only finite coordinates.")
    if residue_keys is not None and len(residue_keys) != n:
        raise ValueError(f"residue_keys length ({len(residue_keys)}) must match N ({n}).")

    k = int(n_blocks)
    if k < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}.")
    k = min(k, n)

    if k == 1:
        return [list(range(n))]
    if k == n:
        return [[i] for i in range(n)]

    dmat = squareform(pdist(coords))
    if residue_keys is not None:
        # Canonical residue keys are strictly SE(3) x S_N invariant; sorting directly by
        # residue_keys eliminates 1e-15 floating-point tie flips on symmetric helices/oligomers.
        order = sorted(range(n), key=lambda idx: str(residue_keys[idx]))
    else:
        sort_keys = [tuple(np.round(np.sort(dmat[i]), 6)) for i in range(n)]
        order = sorted(range(n), key=lambda idx: sort_keys[idx])

    # Round pairwise distances to 1e-6 A (0.1 femtometer) so exact geometric distance ties on
    # symmetric helices/oligomers remain bit-exact inside Ward linkage under SE(3) rotations.
    dmat_ord = np.round(dmat[np.ix_(order, order)], 6)
    np.fill_diagonal(dmat_ord, 0.0)
    condensed = squareform(dmat_ord, checks=False)
    z_link = linkage(condensed, method="ward")
    raw_labels = fcluster(z_link, t=k, criterion="maxclust")

    groups: dict[int, list[int]] = {}
    for pos, lbl in enumerate(raw_labels):
        groups.setdefault(int(lbl), []).append(order[pos])

    rank_of = {orig_idx: pos for pos, orig_idx in enumerate(order)}
    return sorted(
        (sorted(members) for members in groups.values()),
        key=lambda grp: min(rank_of[idx] for idx in grp),
    )


def select_spatial_block_count(n_residues: int) -> int:
    """Select default spatial block count ``M_b in [8, 12]`` for Lahiri (2003) block bootstrap."""
    n = int(n_residues)
    if n < 2:
        raise ValueError(f"Need at least 2 residues for block-bootstrap UQ, got {n}.")
    if n < 16:
        return max(2, min(n, 8))
    return int(min(12, max(8, round(n / 20.0))))


def spatial_block_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    ca_coords: np.ndarray,
    *,
    n_blocks: int | None = None,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    residue_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute studentized ``t_{M_b-1}`` 95% CI via 3D spatial block bootstrap (Lahiri 2003).

    Partitions residues into ``M_b`` contiguous 3D Ward blocks (default ``M_b in [8, 12]``),
    resamples blocks with replacement using the block-size-weighted ratio estimator
    ``theta^(b) = sum(S(U_r)) / sum(|U_r|)``, and applies finite-block ``t_{M_b-1}``
    studentization with ``sqrt(M_b / (M_b - 1))`` debiasing. Automatically emits
    ``small_block_count_uq_warning = True`` whenever ``M_b < 10``.
    """
    y = np.asarray(values, dtype=np.float64).ravel()
    coords = np.asarray(ca_coords, dtype=np.float64)
    n = int(y.shape[0])
    if coords.shape != (n, 3):
        raise ValueError(f"ca_coords shape {coords.shape} must match ({n}, 3).")
    if n < 2:
        raise ValueError(f"Need at least 2 observations for block bootstrap, got {n}.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(coords))):
        raise ValueError("values and ca_coords must be strictly finite.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}.")

    m_req = select_spatial_block_count(n) if n_blocks is None else int(n_blocks)
    if m_req < 2:
        raise ValueError(f"n_blocks must be >= 2 for studentized t_(M_b-1) CI, got {m_req}.")
    blocks = se3_invariant_ward_blocks(coords, min(m_req, n), residue_keys=residue_keys)
    m_eff = len(blocks)
    if m_eff < 2:
        raise ValueError("Spatial clustering collapsed to fewer than 2 blocks.")

    dmat = squareform(pdist(coords))
    block_sizes = np.asarray([len(b) for b in blocks], dtype=np.float64)
    block_sums = np.asarray([float(np.sum(y[b])) for b in blocks], dtype=np.float64)
    block_diams = [float(np.max(dmat[np.ix_(b, b)])) if len(b) > 1 else 0.0 for b in blocks]
    mean_block_diam = float(np.mean(block_diams))

    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, m_eff, size=(int(n_bootstrap), m_eff))
    boot_means = np.sum(block_sums[boot_idx], axis=1) / np.sum(block_sizes[boot_idx], axis=1)

    point_est = float(np.mean(y))
    se_raw = float(np.std(boot_means, ddof=1))
    se_debiased = se_raw * math.sqrt(float(m_eff) / float(m_eff - 1))
    t_crit = float(student_t.ppf(1.0 - 0.5 * alpha, df=m_eff - 1))
    ci_t_low = point_est - t_crit * se_debiased
    ci_t_high = point_est + t_crit * se_debiased
    pct_low, pct_high = (float(v) for v in np.quantile(boot_means, [0.5 * alpha, 1.0 - 0.5 * alpha]))

    small_block_warning = bool(m_eff < 10)
    warning_msg = (
        f"Finite-domain UQ caution (Lahiri 2003): M_b={m_eff} < 10 spatial blocks "
        f"(mean diameter {mean_block_diam:.1f} A); cross-boundary correlation may cause "
        "mild under-coverage for long-range fields (sigma >= 6 A)."
        if small_block_warning
        else None
    )

    return {
        "point_estimate": point_est,
        "ci_low": float(ci_t_low),
        "ci_high": float(ci_t_high),
        "percentile_ci_low": pct_low,
        "percentile_ci_high": pct_high,
        "se_block": float(se_debiased),
        "t_critical": t_crit,
        "df": int(m_eff - 1),
        "alpha": float(alpha),
        "n_residues": n,
        "n_blocks": int(m_eff),
        "block_sizes": [int(s) for s in block_sizes],
        "mean_block_diameter_A": mean_block_diam,
        "n_bootstrap": int(n_bootstrap),
        "small_block_count_uq_warning": small_block_warning,
        "warning_message": warning_msg,
    }


# =============================================================================
# 3. 3D Actionability Exporters & Medicinal-Chemist Site Cards
# =============================================================================


def classify_ftmap_druggability(
    ftmap_consensus_s: float | None,
    *,
    has_secondary_within_8a: bool | None = None,
    median_rsasa: float | None = None,
) -> dict[str, Any]:
    """Classify pocket druggability under the Kozakov et al. (2015) FTMap threshold gate.

    - ``S > 16`` (with secondary site within 8 A if reported): ``preformed_druggable``
    - ``13 <= S <= 16``: ``borderline_druggable``
    - ``S < 13``: ``undruggable_or_cryptic_ppi_vulnerability``
    - ``None``: ``unverified_requires_ftmap``
    """
    caveats: list[str] = []
    if ftmap_consensus_s is None:
        tier = "unverified_requires_ftmap"
        caveats.append(
            "Static FTMap consensus strength S not yet computed; per Kozakov et al. (2015) "
            "Nat. Protoc., preformed druggability requires S > 16 with a secondary consensus site < 8 A."
        )
    else:
        s_val = float(ftmap_consensus_s)
        if not math.isfinite(s_val) or s_val < 0.0:
            raise ValueError(f"ftmap_consensus_s must be finite and >= 0, got {ftmap_consensus_s!r}.")
        if s_val > 16.0 and has_secondary_within_8a is not False:
            tier = "preformed_druggable"
        elif s_val >= 13.0:
            tier = "borderline_druggable"
            caveats.append(
                f"Borderline FTMap consensus S={s_val:.1f} (13 <= S <= 16); verify side-chain "
                "opening (FTFlex) or cryptic conformational gating."
            )
        else:
            tier = "undruggable_or_cryptic_ppi_vulnerability"
            caveats.append(
                f"Low FTMap consensus S={s_val:.1f} < 13: do NOT claim a preformed druggable pocket; "
                "interpret as cryptic / PPI-disruption mechanical vulnerability requiring conformational opening."
            )

    if median_rsasa is not None and float(median_rsasa) < 0.15:
        caveats.append(
            f"Low median solvent accessibility (rSASA={float(median_rsasa):.3f} < 0.15): site is "
            "buried or lies within an oligomeric interface; ligand access requires cryptic opening "
            "or subunit dissociation."
        )

    return {
        "druggability_tier": tier,
        "ftmap_consensus_s": None if ftmap_consensus_s is None else float(ftmap_consensus_s),
        "has_secondary_within_8a": has_secondary_within_8a,
        "caveats": caveats,
    }


def _cluster_top_sites_from_scores(
    structure: CleanedStructure,
    scores: np.ndarray,
    *,
    top_k: int = 5,
    cluster_radius_A: float = 10.0,
    min_site_size: int = 4,
    max_site_size: int = 18,
) -> list[ProjectedSite]:
    """Deterministically cluster high-scoring residues into Top-K 3D pockets when ProjectedSite is omitted."""
    n = len(structure.residues)
    if n == 0 or top_k <= 0:
        return []

    order = sorted(
        range(n),
        key=lambda i: (
            -float(scores[i]),
            structure.residues[i].chain,
            structure.residues[i].auth_seq_id,
            structure.residues[i].ins_code,
            structure.residues[i].key,
        ),
    )
    used: set[int] = set()
    sites: list[ProjectedSite] = []

    for seed_idx in order:
        if len(sites) >= top_k:
            break
        if seed_idx in used:
            continue
        dists = structure.ca_dmat[seed_idx]
        members = [j for j in order if j not in used and float(dists[j]) <= cluster_radius_A][:max_site_size]
        if len(members) < min(min_site_size, n - len(used)):
            # Expand to nearest remaining residues so tiny synthetic structures still form clean sites
            rem = [j for j in order if j not in used]
            rem.sort(
                key=lambda j: (
                    round(float(dists[j]), 6),
                    -float(scores[j]),
                    structure.residues[j].key,
                )
            )
            members = rem[: min(min_site_size, len(rem))]
        if not members:
            continue
        for j in members:
            used.add(j)
        coords = structure.ca_coords[members]
        centroid = np.mean(coords, axis=0)
        diam = float(np.max(structure.ca_dmat[np.ix_(members, members)])) if len(members) > 1 else 0.0
        site_score = float(np.mean(scores[members]))
        sites.append(
            ProjectedSite(
                rank=len(sites) + 1,
                score=site_score,
                centroid_xyz=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                residue_keys=[structure.residues[j].key for j in members],
                n_residues=len(members),
                max_diameter_A=diam,
            )
        )
    return sites


def build_medicinal_chemist_site_cards(
    structure: CleanedStructure,
    scores: Sequence[float] | np.ndarray,
    channel_matrix: np.ndarray,
    *,
    channel_names: Sequence[str] = DEFAULT_CHANNEL_NAMES,
    sites: Sequence[ProjectedSite] | None = None,
    fusion_fn: Callable[[np.ndarray], float] | None = None,
    baseline: Sequence[float] | np.ndarray | None = None,
    top_k: int = 5,
    n_blocks: int | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    ftmap_consensus_by_rank: Mapping[int, float] | None = None,
    extra_caveats: Sequence[str] = (),
) -> dict[str, Any]:
    """Build structured Top-K medicinal-chemist site cards with Shapley attribution and spatial UQ."""
    n = len(structure.residues)
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    if score_arr.shape != (n,):
        raise ValueError(f"scores shape {score_arr.shape} must match n_residues ({n}).")
    if not np.all(np.isfinite(score_arr)):
        raise ValueError("scores must contain only finite values.")

    attr = attribute_residues_shapley(
        channel_matrix,
        baseline=baseline,
        fusion_fn=fusion_fn,
        channel_names=channel_names,
    )
    res_keys = [r.key for r in structure.residues]
    global_uq = spatial_block_bootstrap_ci(
        score_arr,
        structure.ca_coords,
        n_blocks=n_blocks,
        n_bootstrap=n_bootstrap,
        seed=seed,
        residue_keys=res_keys,
    )

    ranked_sites = (
        list(sites)[:top_k] if sites is not None else _cluster_top_sites_from_scores(structure, score_arr, top_k=top_k)
    )

    cards: list[dict[str, Any]] = []
    for idx_s, site in enumerate(ranked_sites, start=1):
        idxs = [structure.key_to_idx[k] for k in site.residue_keys if k in structure.key_to_idx]
        if not idxs:
            continue
        site_scores = score_arr[idxs]
        site_rsasa = structure.rsasa_array[idxs]
        mean_rsasa = float(np.mean(site_rsasa))
        median_rsasa = float(np.median(site_rsasa))

        # Exact site-level Shapley attribution (sum/mean of residue Shapley vectors -> pole-free normalized)
        site_phi = np.mean(attr["phi"][idxs], axis=0)
        site_w, site_sgn, site_deg = normalize_shapley_attribution(site_phi)
        dom_idx = int(np.argmax(site_w))
        dom_name = str(attr["channel_names"][dom_idx])

        # Site score enrichment contrast vs global spatial block-bootstrap distribution.
        # Note: se_block estimates the uncertainty of the global protein mean reference baseline
        # (not local within-pocket variance across the k pocket residues), so we expose BOTH the
        # explicit contrast CI (site_mean - global_mean) and the reference-scaled site band with
        # explicit estimand labels.
        site_mean_score = float(np.mean(site_scores))
        global_pt = float(global_uq["point_estimate"])
        global_se = max(float(global_uq["se_block"]), 1e-12)
        enrichment_contrast = site_mean_score - global_pt
        enrichment_z_vs_global = enrichment_contrast / global_se
        site_ci_low = site_mean_score - float(global_uq["t_critical"]) * float(global_uq["se_block"])
        site_ci_high = site_mean_score + float(global_uq["t_critical"]) * float(global_uq["se_block"])
        contrast_ci_low = site_mean_score - float(global_uq["ci_high"])
        contrast_ci_high = site_mean_score - float(global_uq["ci_low"])

        ftmap_s = None if ftmap_consensus_by_rank is None else ftmap_consensus_by_rank.get(site.rank)
        drug = classify_ftmap_druggability(ftmap_s, median_rsasa=median_rsasa)
        all_caveats = list(drug["caveats"]) + [str(c) for c in extra_caveats]
        if global_uq["small_block_count_uq_warning"] and global_uq["warning_message"]:
            all_caveats.append(str(global_uq["warning_message"]))

        # Residue composition summary
        comp_counts: dict[str, int] = {}
        for j in idxs:
            comp = structure.residues[j].comp
            comp_counts[comp] = comp_counts.get(comp, 0) + 1

        cards.append(
            {
                "rank": int(site.rank),
                "site_id": f"{structure.pdb_id}_site_{idx_s}",
                "score": float(site.score),
                "mean_residue_score": site_mean_score,
                "n_residues": len(idxs),
                "chains": sorted({structure.residues[j].chain for j in idxs}),
                "residue_keys": [structure.residues[j].key for j in idxs],
                "centroid_xyz": [round(float(c), 3) for c in site.centroid_xyz],
                "max_diameter_A": round(float(site.max_diameter_A), 3),
                "mean_rsasa": round(mean_rsasa, 4),
                "median_rsasa": round(median_rsasa, 4),
                "residue_composition": dict(sorted(comp_counts.items())),
                "shapley_attribution": {
                    "channel_names": list(attr["channel_names"]),
                    "shapley_phi": [float(v) for v in site_phi],
                    "weights": {name: float(w) for name, w in zip(attr["channel_names"], site_w, strict=True)},
                    "signs": {name: float(s) for name, s in zip(attr["channel_names"], site_sgn, strict=True)},
                    "dominant_channel": dom_name,
                    "sum_to_1_err": abs(float(np.sum(site_w)) - 1.0),
                    "attribution_degenerate": bool(site_deg),
                },
                "uq": {
                    "ci_estimand": "site_mean_with_global_block_se_reference",
                    "ci_low": float(site_ci_low),
                    "ci_high": float(site_ci_high),
                    "enrichment_contrast_vs_global": {
                        "estimand": "site_mean_minus_global_block_bootstrapped_mean",
                        "point": float(enrichment_contrast),
                        "ci_low": float(contrast_ci_low),
                        "ci_high": float(contrast_ci_high),
                    },
                    "se_block": float(global_uq["se_block"]),
                    "t_critical": float(global_uq["t_critical"]),
                    "enrichment_z_vs_surface_mean": float(enrichment_z_vs_global),
                    "n_blocks": int(global_uq["n_blocks"]),
                    "small_block_count_uq_warning": bool(global_uq["small_block_count_uq_warning"]),
                },
                "druggability": {
                    "tier": drug["druggability_tier"],
                    "ftmap_consensus_s": drug["ftmap_consensus_s"],
                    "caveats": all_caveats,
                },
            }
        )

    return {
        "schema_version": "1.0.0",
        "pdb_id": structure.pdb_id,
        "resolution_tier": structure.resolution_tier.value,
        "chains": list(structure.chains),
        "n_residues": n,
        "global_uq": global_uq,
        "attribution_summary": {
            "channel_names": list(attr["channel_names"]),
            "max_sum_to_1_err": float(attr["max_sum_to_1_err"]),
            "max_efficiency_err": float(attr["max_efficiency_err"]),
            "n_degenerate_residues": int(np.sum(attr["degenerate"])),
        },
        "site_cards": cards,
    }


def _score_to_hex_color(norm_val: float) -> str:
    """Map normalized ``[0, 1]`` score to a perceptually ordered blue-white-red hex color."""
    v = max(0.0, min(1.0, float(norm_val)))
    if v <= 0.5:
        t = v * 2.0
        r = round(44 + t * (245 - 44))
        g = round(123 + t * (245 - 123))
        b = round(182 + t * (245 - 182))
    else:
        t = (v - 0.5) * 2.0
        r = round(245 + t * (215 - 245))
        g = round(245 + t * (25 - 245))
        b = round(245 + t * (28 - 245))
    return f"#{r:02X}{g:02X}{b:02X}"


def extract_top_coupling_edges(
    structure: CleanedStructure,
    coupling_matrix: np.ndarray,
    *,
    top_fraction: float = 0.01,
    min_ca_distance_A: float = 10.0,
    max_edges: int = 50,
) -> list[dict[str, Any]]:
    """Extract top distal coupling edges (``d_CA >= min_ca_distance_A``) for 3D spline overlay."""
    n = len(structure.residues)
    mat = np.asarray(coupling_matrix, dtype=np.float64)
    if mat.shape != (n, n):
        raise ValueError(f"coupling_matrix shape {mat.shape} must match ({n}, {n}).")
    sym = 0.5 * (mat + mat.T)
    ii, jj = np.where(np.triu(structure.ca_dmat >= float(min_ca_distance_A), k=1))
    if ii.size == 0:
        return []
    vals = sym[ii, jj]
    finite_mask = np.isfinite(vals) & (vals > 0.0)
    ii, jj, vals = ii[finite_mask], jj[finite_mask], vals[finite_mask]
    if ii.size == 0:
        return []
    n_keep = max(1, min(int(max_edges), math.ceil(float(top_fraction) * ii.size)))
    order = np.argsort(-vals)[:n_keep]
    edges: list[dict[str, Any]] = []
    for k in order:
        i = int(ii[k])
        j = int(jj[k])
        ri = structure.residues[i]
        rj = structure.residues[j]
        edges.append(
            {
                "source_key": ri.key,
                "target_key": rj.key,
                "source_chain": ri.chain,
                "source_seq_id": int(ri.auth_seq_id),
                "source_ins_code": ri.ins_code,
                "target_chain": rj.chain,
                "target_seq_id": int(rj.auth_seq_id),
                "target_ins_code": rj.ins_code,
                "source_xyz": [round(float(c), 3) for c in ri.ca_xyz],
                "target_xyz": [round(float(c), 3) for c in rj.ca_xyz],
                "ca_distance_A": round(float(structure.ca_dmat[i, j]), 3),
                "coupling_strength": float(vals[k]),
            }
        )
    return edges


def export_molstar_payload(
    structure: CleanedStructure,
    scores: Sequence[float] | np.ndarray,
    attributions: Mapping[str, Any],
    site_cards_report: Mapping[str, Any],
    *,
    coupling_edges: Sequence[Mapping[str, Any]] = (),
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a clean JSON-serializable Mol* (``Sehnal et al. 2021``) 3D annotation payload."""
    n = len(structure.residues)
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    if score_arr.shape != (n,):
        raise ValueError(f"scores shape {score_arr.shape} must match n_residues ({n}).")

    s_min = float(np.min(score_arr)) if n > 0 else 0.0
    s_max = float(np.max(score_arr)) if n > 0 else 1.0
    span = s_max - s_min if s_max > s_min else 1.0

    ch_names = list(attributions["channel_names"])
    weights_mat = np.asarray(attributions["weights"], dtype=np.float64)
    signs_mat = np.asarray(attributions["signs"], dtype=np.float64)

    residue_annotations: list[dict[str, Any]] = []
    for i, res in enumerate(structure.residues):
        norm_s = (float(score_arr[i]) - s_min) / span
        w_dict = {name: round(float(weights_mat[i, c]), 6) for c, name in enumerate(ch_names)}
        s_dict = {name: round(float(signs_mat[i, c])) for c, name in enumerate(ch_names)}
        dom = ch_names[int(np.argmax(weights_mat[i]))]
        residue_annotations.append(
            {
                "residue_key": res.key,
                "auth_asym_id": res.chain,
                "auth_seq_id": int(res.auth_seq_id),
                "pdbx_PDB_ins_code": res.ins_code,
                "comp_id": res.comp,
                "score": round(float(score_arr[i]), 6),
                "normalized_score": round(norm_s, 6),
                "color_hex": _score_to_hex_color(norm_s),
                "dominant_channel": dom,
                "shapley_weights": w_dict,
                "shapley_signs": s_dict,
                "tooltip": (
                    f"{res.key} ({res.comp}) | score={float(score_arr[i]):.3f} | "
                    + ", ".join(
                        f"{name}={weights_mat[i, c]:.2f}({signs_mat[i, c]:+.0f})" for c, name in enumerate(ch_names)
                    )
                ),
            }
        )

    site_selections: list[dict[str, Any]] = []
    palette = ("#D7191C", "#FDAE61", "#2B83BA", "#ABDDA4", "#7B3294")
    for idx_c, card in enumerate(site_cards_report.get("site_cards", [])):
        targets = []
        for rk in card["residue_keys"]:
            r_idx = structure.key_to_idx.get(rk)
            if r_idx is not None:
                res = structure.residues[r_idx]
                targets.append(
                    {
                        "auth_asym_id": res.chain,
                        "auth_seq_id": int(res.auth_seq_id),
                        "pdbx_PDB_ins_code": res.ins_code,
                    }
                )
        site_selections.append(
            {
                "rank": int(card["rank"]),
                "site_id": str(card["site_id"]),
                "color_hex": palette[idx_c % len(palette)],
                "centroid_xyz": card["centroid_xyz"],
                "score": float(card["score"]),
                "dominant_channel": card["shapley_attribution"]["dominant_channel"],
                "druggability_tier": card["druggability"]["tier"],
                "targets": targets,
            }
        )

    return {
        "schema": "molstar_allostery_annotation_v1",
        "pdb_id": structure.pdb_id,
        "resolution_tier": structure.resolution_tier.value,
        "chains": list(structure.chains),
        "color_scale": {"min_score": s_min, "max_score": s_max, "palette": "blue_white_red"},
        "metadata": dict(metadata or {}),
        "global_uq": site_cards_report.get("global_uq"),
        "residues": residue_annotations,
        "top_sites": site_selections,
        "coupling_splines": [dict(edge) for edge in coupling_edges],
    }


def export_chimerax_script(
    structure: CleanedStructure,
    scores: Sequence[float] | np.ndarray,
    attributions: Mapping[str, Any],
    site_cards_report: Mapping[str, Any],
    *,
    structure_ref: str = "target.cif",
    defattr_filename: str = "allostery_scores.defattr",
    coupling_edges: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, str]:
    """Generate UCSF ChimeraX ``.cxc`` script and companion ``.defattr`` residue-attribute file."""
    n = len(structure.residues)
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    if score_arr.shape != (n,):
        raise ValueError(f"scores shape {score_arr.shape} must match n_residues ({n}).")

    # 1. Build .defattr residue attribute file
    defattr_lines = [
        "# UCSF ChimeraX residue attribute file for allosteric discovery scores",
        "attribute: allostery_score",
        "match mode: 1-to-1",
        "recipient: residues",
    ]
    for i, res in enumerate(structure.residues):
        defattr_lines.append(f"\t/{res.chain}:{res.auth_seq_id}{res.ins_code}\t{float(score_arr[i]):.6f}")
    defattr_text = "\n".join(defattr_lines) + "\n"

    # 2. Build .cxc command script
    ch_names = list(attributions["channel_names"])
    cxc_lines = [
        f"# UCSF ChimeraX 3D Actionability Script for {structure.pdb_id}",
        f"# Channels: {', '.join(ch_names)}",
        f"open {structure_ref}",
        "hide atoms",
        "show cartoons",
        "lighting soft",
        "set bgColor white",
        f"open {defattr_filename}",
        "color byattribute allostery_score palette blue:white:red key true",
    ]

    site_colors = ("crimson", "darkorange", "royalblue", "seagreen", "purple")
    for idx_c, card in enumerate(site_cards_report.get("site_cards", [])):
        rank = int(card["rank"])
        by_chain: dict[str, list[str]] = {}
        for rk in card["residue_keys"]:
            r_idx = structure.key_to_idx.get(rk)
            if r_idx is not None:
                res = structure.residues[r_idx]
                by_chain.setdefault(res.chain, []).append(f"{res.auth_seq_id}{res.ins_code}")
        if not by_chain:
            continue
        spec = " ".join(f"/{ch}:{','.join(nums)}" for ch, nums in sorted(by_chain.items()))
        col = site_colors[idx_c % len(site_colors)]
        dom = card["shapley_attribution"]["dominant_channel"]
        tier = card["druggability"]["tier"]
        cxc_lines.append(f"# Site {rank}: score={float(card['score']):.3f}, dominant={dom}, druggability={tier}")
        cxc_lines.append(f"name frozen allo_site_{rank} {spec}")
        cxc_lines.append(f"show allo_site_{rank} atoms")
        cxc_lines.append(f"style allo_site_{rank} stick")
        cxc_lines.append(f"color allo_site_{rank} {col} target a")

    if coupling_edges:
        cxc_lines.append("# Top distal allosteric coupling pathways")
        for edge in coupling_edges:
            s_ins = str(edge.get("source_ins_code", ""))
            t_ins = str(edge.get("target_ins_code", ""))
            s_spec = f"/{edge['source_chain']}:{edge['source_seq_id']}{s_ins}@CA"
            t_spec = f"/{edge['target_chain']}:{edge['target_seq_id']}{t_ins}@CA"
            cxc_lines.append(f"distance {s_spec} {t_spec}")

    cxc_lines.append("view")
    return "\n".join(cxc_lines) + "\n", defattr_text


def _format_pymol_resi(auth_seq_id: int, ins_code: str = "") -> str:
    """Format residue number + insertion code for PyMOL ``resi`` syntax (escaping negative IDs)."""
    seq_int = int(auth_seq_id)
    prefix = f"\\-{abs(seq_int)}" if seq_int < 0 else str(seq_int)
    return f"{prefix}{ins_code}"


def export_pymol_script(
    structure: CleanedStructure,
    scores: Sequence[float] | np.ndarray,
    attributions: Mapping[str, Any],
    site_cards_report: Mapping[str, Any],
    *,
    structure_ref: str = "target.cif",
    coupling_edges: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Generate a self-contained PyMOL ``.pml`` script with per-residue scores and Top-K pockets."""
    n = len(structure.residues)
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    if score_arr.shape != (n,):
        raise ValueError(f"scores shape {score_arr.shape} must match n_residues ({n}).")

    ch_names = list(attributions["channel_names"])
    lines = [
        f"# PyMOL 3D Actionability Script for {structure.pdb_id}",
        f"# Channels: {', '.join(ch_names)}",
        f"load {structure_ref}, target",
        "bg_color white",
        "hide everything, target",
        "show cartoon, target",
        "alter target, b=0.0",
    ]
    for i, res in enumerate(structure.residues):
        resi = _format_pymol_resi(res.auth_seq_id, res.ins_code)
        lines.append(f"alter (target and chain {res.chain} and resi {resi}), b={float(score_arr[i]):.6f}")

    lines.append("spectrum b, blue_white_red, target")

    pymol_colors = ("tv_red", "orange", "marine", "forest", "purple")
    for idx_c, card in enumerate(site_cards_report.get("site_cards", [])):
        rank = int(card["rank"])
        by_chain: dict[str, list[str]] = {}
        for rk in card["residue_keys"]:
            r_idx = structure.key_to_idx.get(rk)
            if r_idx is not None:
                res = structure.residues[r_idx]
                by_chain.setdefault(res.chain, []).append(_format_pymol_resi(res.auth_seq_id, res.ins_code))
        if not by_chain:
            continue
        clauses = [f"(chain {ch} and resi {'+'.join(nums)})" for ch, nums in sorted(by_chain.items())]
        sel_expr = " or ".join(clauses)
        col = pymol_colors[idx_c % len(pymol_colors)]
        dom = card["shapley_attribution"]["dominant_channel"]
        lines.append(f"# Site {rank}: score={float(card['score']):.3f}, dominant={dom}")
        lines.append(f"select allo_site_{rank}, target and ({sel_expr})")
        lines.append(f"show sticks, allo_site_{rank}")
        lines.append(f"color {col}, allo_site_{rank}")

    if coupling_edges:
        lines.append("# Top distal allosteric coupling pathways")
        for idx_e, edge in enumerate(coupling_edges, start=1):
            s_resi = _format_pymol_resi(int(edge["source_seq_id"]), str(edge.get("source_ins_code", "")))
            t_resi = _format_pymol_resi(int(edge["target_seq_id"]), str(edge.get("target_ins_code", "")))
            s_sel = f"(target and chain {edge['source_chain']} and resi {s_resi} and name CA)"
            t_sel = f"(target and chain {edge['target_chain']} and resi {t_resi} and name CA)"
            lines.append(f"distance coup_{idx_e}, {s_sel}, {t_sel}")
        lines.append("hide labels, coup_*")

    lines.append("orient target")
    return "\n".join(lines) + "\n"


# =============================================================================
# 4. Pre-Registered Blind 1NKP (c-Myc/Max) 3-Assembly Cleaner & Validator
# =============================================================================


def map_1nkp_landmarks_for_structure(structure: CleanedStructure) -> dict[str, dict[str, Any]]:
    """Map and sequence-verify all canonical c-Myc/Max literature landmarks on a cleaned 1NKP assembly."""
    present_chains = set(structure.chains)
    key_to_res = {r.key: r for r in structure.residues}
    mapped: dict[str, dict[str, Any]] = {}

    for lm in MYC_MAX_1NKP_LANDMARKS:
        keys: list[str] = []
        observed_seq: list[str] = []
        expected_seq: list[str] = []
        mismatches: list[str] = []
        missing: list[str] = []
        uniprot_labels: list[str] = []

        for chain_id in sorted(lm.expected_motif_by_chain):
            if chain_id not in present_chains:
                continue
            offset = MYC_MAX_1NKP_UNIPROT_OFFSETS[chain_id]
            u_prefix = "Myc" if chain_id in ("A", "D") else "Max"
            for auth_seq_id, exp_aa1 in lm.expected_motif_by_chain[chain_id]:
                rk = f"{chain_id}:{auth_seq_id}"
                expected_seq.append(exp_aa1)
                res = key_to_res.get(rk)
                if res is None:
                    missing.append(rk)
                    continue
                obs_aa1 = AA3_TO_1.get(res.comp, "X")
                keys.append(rk)
                observed_seq.append(obs_aa1)
                uniprot_labels.append(f"{u_prefix}:{auth_seq_id - offset}{obs_aa1}")
                if obs_aa1 != exp_aa1:
                    mismatches.append(f"{rk}(expected={exp_aa1}, observed={obs_aa1})")

        mapped[lm.landmark_id] = {
            "landmark_id": lm.landmark_id,
            "display_name": lm.display_name,
            "citation": lm.citation,
            "mechanism": lm.mechanism,
            "residue_keys": keys,
            "n_residues": len(keys),
            "expected_sequence": "".join(expected_seq),
            "observed_sequence": "".join(observed_seq),
            "uniprot_labels": uniprot_labels,
            "missing_keys": missing,
            "sequence_mismatches": mismatches,
            "verified": bool(len(keys) > 0 and not missing and not mismatches),
        }
    return mapped


def load_and_validate_1nkp_assemblies(
    cif_path: str | Path,
) -> dict[str, dict[str, Any]]:
    """Clean ``pdb_00001nkp.cif`` via public ``evalpipe.hygiene`` into the 3 pre-registered assemblies.

    Explicitly strips E-box DNA strands, solvent/waters, and synthetic cloning/ligation tags
    (``GH`` on ``A:897-898`` and ``GGC`` on ``A:982-984``, ``B:282-284``, ``E:782-784``) and
    validates exact WT residue counts (``163``, ``324``, ``83``), zero tag retention, and
    100% sequence identity on all canonical c-Myc/Max literature landmarks.
    """
    path = Path(cif_path)
    if not path.exists():
        raise FileNotFoundError(f"1NKP mmCIF structure not found: {path}")

    # Load untrimmed polymer once solely to verify that synthetic tags were present and stripped cleanly
    raw_full = load_and_clean_structure(path)
    raw_keys = {r.key for r in raw_full.residues}

    assemblies: dict[str, dict[str, Any]] = {}
    for spec in MYC_MAX_1NKP_ASSEMBLIES:
        seq_ranges = {ch: MYC_MAX_1NKP_WT_RANGES[ch] for ch in spec.chains}
        cleaned = load_and_clean_structure(path, chains=list(spec.chains), seq_ranges=seq_ranges)

        n_obs = len(cleaned.residues)
        if n_obs != spec.expected_wt_residues:
            raise ValueError(
                f"1NKP assembly '{spec.assembly_id}' expected {spec.expected_wt_residues} WT residues, got {n_obs}."
            )

        cleaned_keys = {r.key for r in cleaned.residues}
        stripped_tags: list[str] = []
        retained_tags: list[str] = []
        for ch in spec.chains:
            for tag_seq in MYC_MAX_1NKP_SYNTHETIC_TAGS[ch]:
                tk = f"{ch}:{tag_seq}"
                if tk in cleaned_keys:
                    retained_tags.append(tk)
                elif tk in raw_keys:
                    stripped_tags.append(tk)
        if retained_tags:
            raise ValueError(f"Synthetic cloning/ligation tags retained in '{spec.assembly_id}': {retained_tags}")

        landmarks = map_1nkp_landmarks_for_structure(cleaned)
        failed_landmarks = [lid for lid, info in landmarks.items() if not info["verified"]]
        if failed_landmarks:
            raise ValueError(f"1NKP landmark verification failed in '{spec.assembly_id}': {failed_landmarks}")

        # Build explicit residue-key -> UniProt mapping
        uniprot_map = {
            r.key: {
                "uniprot_id": MYC_MAX_1NKP_UNIPROT_IDS[r.chain],
                "protein": "c-Myc" if r.chain in ("A", "D") else "Max",
                "uniprot_seq_id": int(r.auth_seq_id) - MYC_MAX_1NKP_UNIPROT_OFFSETS[r.chain],
                "aa1": AA3_TO_1.get(r.comp, "X"),
            }
            for r in cleaned.residues
        }

        assemblies[spec.assembly_id] = {
            "spec": spec,
            "structure": cleaned,
            "n_residues": n_obs,
            "chains": list(cleaned.chains),
            "stripped_het_counts": dict(cleaned.stripped_het_counts),
            "stripped_synthetic_tags": stripped_tags,
            "landmarks": landmarks,
            "uniprot_residue_map": uniprot_map,
            "caveats": list(spec.caveats),
        }

    return assemblies


def evaluate_1nkp_blind_predictions(
    assembly_bundle: Mapping[str, Any],
    scores: Sequence[float] | np.ndarray,
    *,
    top_fraction: float = 0.10,
    top_sites: Sequence[ProjectedSite] | None = None,
    ftmap_consensus_s: float | None = None,
) -> dict[str, Any]:
    """Compute pre-registered blind 1NKP localization endpoints without any target-specific tuning.

    Reports per-landmark top-10% enrichment, mean percentile rank, minimum heavy-atom/C-alpha
    distance from Top-3 predicted sites, and Jaccard overlap, paired with mandatory Kozakov
    (2015) FTMap druggability and assembly-specific biological caveats.
    """
    structure: CleanedStructure = assembly_bundle["structure"]
    landmarks: Mapping[str, Mapping[str, Any]] = assembly_bundle["landmarks"]
    spec: AssemblySpec1NKP = assembly_bundle["spec"]

    n = len(structure.residues)
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    if score_arr.shape != (n,):
        raise ValueError(f"scores shape {score_arr.shape} must match assembly n_residues ({n}).")
    if not np.all(np.isfinite(score_arr)):
        raise ValueError("scores must contain only finite values.")

    k_top = max(1, math.ceil(float(top_fraction) * n))
    order = np.argsort(-score_arr)
    top_set = {structure.residues[int(idx)].key for idx in order[:k_top]}

    # Compute mid-rank percentiles in [0, 1] (higher = higher score)
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = np.sort(score_arr)
    for i, val in enumerate(score_arr):
        lo = int(np.searchsorted(sorted_vals, val, side="left"))
        hi = int(np.searchsorted(sorted_vals, val, side="right"))
        ranks[i] = 0.5 * (lo + hi - 1) / max(n - 1, 1)

    sites_top3 = (
        list(top_sites)[:3] if top_sites is not None else _cluster_top_sites_from_scores(structure, score_arr, top_k=3)
    )
    top3_keys = [set(s.residue_keys) for s in sites_top3]
    top3_indices = [[structure.key_to_idx[k] for k in s.residue_keys if k in structure.key_to_idx] for s in sites_top3]

    landmark_metrics: dict[str, dict[str, Any]] = {}
    for lid, linfo in landmarks.items():
        lkeys = list(linfo["residue_keys"])
        lidxs = [structure.key_to_idx[k] for k in lkeys if k in structure.key_to_idx]
        if not lidxs:
            continue
        lset = set(lkeys)
        n_in_top = len(lset & top_set)
        frac_in_top = n_in_top / float(len(lset))
        enrichment_top10 = frac_in_top / (k_top / float(n))
        mean_pct = float(np.mean(ranks[lidxs]))
        mean_rsasa = float(np.mean(structure.rsasa_array[lidxs]))

        best_ji = 0.0
        min_ca_dist = float("inf")
        for skeys, sidxs in zip(top3_keys, top3_indices, strict=True):
            union = lset | skeys
            if union:
                best_ji = max(best_ji, len(lset & skeys) / float(len(union)))
            if sidxs:
                min_ca_dist = min(min_ca_dist, float(np.min(structure.ca_dmat[np.ix_(lidxs, sidxs)])))

        landmark_metrics[lid] = {
            "display_name": str(linfo["display_name"]),
            "n_residues": len(lidxs),
            "n_in_top_decile": int(n_in_top),
            "top_decile_recall": round(frac_in_top, 4),
            "top_decile_enrichment": round(enrichment_top10, 4),
            "mean_percentile_rank": round(mean_pct, 4),
            "mean_rsasa": round(mean_rsasa, 4),
            "top3_max_jaccard": round(best_ji, 4),
            "top3_min_ca_distance_A": round(min_ca_dist, 3) if math.isfinite(min_ca_dist) else None,
        }

    druggability = classify_ftmap_druggability(
        ftmap_consensus_s,
        median_rsasa=float(np.median(structure.rsasa_array)),
    )

    return {
        "assembly_id": spec.assembly_id,
        "label": spec.label,
        "n_residues": n,
        "chains": list(structure.chains),
        "top_decile_count": k_top,
        "landmark_metrics": landmark_metrics,
        "druggability_disclosure": druggability,
        "caveats": list(spec.caveats) + list(druggability["caveats"]),
    }


__all__ = [
    "DEFAULT_CHANNEL_NAMES",
    "MYC_MAX_1NKP_ASSEMBLIES",
    "MYC_MAX_1NKP_LANDMARKS",
    "MYC_MAX_1NKP_SYNTHETIC_TAGS",
    "MYC_MAX_1NKP_UNIPROT_IDS",
    "MYC_MAX_1NKP_UNIPROT_OFFSETS",
    "MYC_MAX_1NKP_WT_RANGES",
    "AssemblySpec1NKP",
    "CanonicalLandmark1NKP",
    "attribute_residues_shapley",
    "build_medicinal_chemist_site_cards",
    "classify_ftmap_druggability",
    "compute_exact_shapley",
    "evaluate_1nkp_blind_predictions",
    "export_chimerax_script",
    "export_molstar_payload",
    "export_pymol_script",
    "extract_top_coupling_edges",
    "load_and_validate_1nkp_assemblies",
    "map_1nkp_landmarks_for_structure",
    "normalize_shapley_attribution",
    "se3_invariant_ward_blocks",
    "select_spatial_block_count",
    "spatial_block_bootstrap_ci",
]
