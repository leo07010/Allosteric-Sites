"""Unit and structural tests for ``submissions.sheaf_quantum_allostery.actionability``.

Mirrors ``submissions/sheaf_quantum_allostery/actionability.py`` 1-to-1.
Offline tests verify:
- Proposition 3.1 pole-free exact Shapley sum-to-1.0 attribution across concordant,
  exact-cancellation-pole, extreme-scale, and zero-signal regimes.
- Lahiri (2003) 3D spatial block-bootstrap UQ, SE(3)+permutation invariance of Ward
  blocks, studentized ``t_{M_b - 1}`` calibration, and automatic finite-domain
  ``small_block_count_uq_warning`` when ``M_b < 10``.
- Medicinal-chemist site cards, Kozakov et al. (2015) FTMap druggability classification,
  Mol* JSON payload export, UCSF ChimeraX ``.cxc`` + ``.defattr`` export, and PyMOL
  ``.pml`` export.
- Blind ``1NKP`` landmark mapping & evaluation helper logic on synthetic structures.

Real crystallographic ``data/structures/pdb_00001nkp.cif`` 3-assembly verification is
marked ``@pytest.mark.requires_structures`` so offline CI passes cleanly while local
full verification checks all 3 exact WT assemblies (``163``, ``324``, ``83`` aa) and
canonical literature validation motifs verbatim.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from evalpipe.hygiene import CleanedStructure
from evalpipe.models import ProjectedSite, ResidueInfo, ResolutionTier

from .actionability import (
    DEFAULT_CHANNEL_NAMES,
    MYC_MAX_1NKP_ASSEMBLIES,
    MYC_MAX_1NKP_LANDMARKS,
    MYC_MAX_1NKP_WT_RANGES,
    attribute_residues_shapley,
    build_medicinal_chemist_site_cards,
    classify_ftmap_druggability,
    compute_exact_shapley,
    evaluate_1nkp_blind_predictions,
    export_chimerax_script,
    export_molstar_payload,
    export_pymol_script,
    extract_top_coupling_edges,
    load_and_validate_1nkp_assemblies,
    normalize_shapley_attribution,
    se3_invariant_ward_blocks,
    select_spatial_block_count,
    spatial_block_bootstrap_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CIF_1NKP = REPO_ROOT / "data" / "structures" / "pdb_00001nkp.cif"


def _make_synthetic_structure(n_residues: int = 80, seed: int = 7) -> CleanedStructure:
    """Create a deterministic offline 3D protein-like CleanedStructure."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_residues, dtype=np.float64)
    # Compact folded helix-bundle geometry
    coords = np.column_stack(
        [
            8.0 * np.cos(0.35 * t) + 1.5 * np.sin(1.2 * t) + 0.1 * rng.standard_normal(n_residues),
            8.0 * np.sin(0.35 * t) + 1.5 * np.cos(1.1 * t) + 0.1 * rng.standard_normal(n_residues),
            0.55 * t + 0.1 * rng.standard_normal(n_residues),
        ]
    )
    comps_cycle = ("ALA", "LEU", "VAL", "ARG", "GLU", "TYR", "PHE", "SER")
    dmat = squareform(pdist(coords))
    nbr10 = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.int64)
    rsasa = np.clip(0.05 + 0.55 * (1.0 - nbr10 / max(float(np.max(nbr10)), 1.0)), 0.0, 1.0)

    residues: list[ResidueInfo] = []
    heavy_atoms: list[list[tuple[str, str, np.ndarray]]] = []
    key_to_idx: dict[str, int] = {}
    for i in range(n_residues):
        chain = "A" if i < n_residues // 2 else "B"
        seq_id = (i + 1) if chain == "A" else (i - n_residues // 2 + 1)
        key = f"{chain}:{seq_id}"
        xyz = (float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]))
        residues.append(
            ResidueInfo(
                key=key,
                chain=chain,
                auth_seq_id=seq_id,
                ins_code="",
                comp=comps_cycle[i % len(comps_cycle)],
                ca_xyz=xyz,
                cb_or_centroid_xyz=xyz,
                rsasa=float(rsasa[i]),
                ca_neighbors_10a=int(nbr10[i]),
            )
        )
        heavy_atoms.append([("CA", "C", coords[i].copy())])
        key_to_idx[key] = i

    return CleanedStructure(
        pdb_id="SYNP",
        cif_path="<synthetic>",
        chains=["A", "B"],
        method="SYNTHETIC",
        resolution_A=1.8,
        title="Synthetic test protein",
        resolution_tier=ResolutionTier.R1,
        b_factor_valid=False,
        b_factor_reason="synthetic",
        stripped_het_counts={},
        residues=residues,
        ca_coords=coords,
        cb_coords=coords.copy(),
        rsasa_array=rsasa,
        ca_neighbors_10a_array=nbr10,
        z_b_array=np.zeros(n_residues, dtype=np.float64),
        ca_dmat=dmat,
        key_to_idx=key_to_idx,
        heavy_atoms_by_idx=heavy_atoms,
    )


# ---------------------------------------------------------------------------
# 1. Pole-Free Exact Shapley Sum-to-1.0 Attribution Tests (Proposition 3.1)
# ---------------------------------------------------------------------------


def test_shapley_pole_free_sum_to_one_all_regimes() -> None:
    """Verify exact sum-to-1.0 (<= 1e-12) and efficiency across all 4 boundary regimes."""

    def nonlinear_fusion(v: np.ndarray) -> float:
        return float(0.5 * v[0] + 0.3 * v[1] + 0.2 * v[2] + 0.15 * v[0] * v[1])

    x0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    cases = {
        "concordant_positive": np.array([2.0, 1.5, 1.0]),
        "exact_cancellation_pole": np.array([2.0, 0.0, -5.0]),  # f(x) - f(x0) == 0.0!
        "all_zero_degenerate": np.array([0.0, 0.0, 0.0]),
        "extreme_scale_1e80": np.array([1e80, 0.0, -2.5e80]),
    }

    for cname, x in cases.items():
        phi = compute_exact_shapley(x, x0, nonlinear_fusion)
        w, sgn, deg = normalize_shapley_attribution(phi)
        assert abs(float(np.sum(w)) - 1.0) <= 1e-12, f"Sum-to-1 violated on {cname}"
        assert np.all((w >= 0.0) & (w <= 1.0))

        # Exact efficiency & signed reconstruction
        f_diff = nonlinear_fusion(x) - nonlinear_fusion(x0)
        rel_scale = max(1.0, abs(f_diff), float(np.sum(np.abs(phi))))
        assert abs(float(np.sum(phi)) - f_diff) <= 1e-11 * rel_scale
        z_mag = float(np.sum(np.abs(phi)))
        assert abs(z_mag * float(np.sum(sgn * w)) - f_diff) <= 1e-11 * rel_scale

        if cname == "exact_cancellation_pole":
            assert abs(f_diff) <= 1e-12
            assert not deg
            assert np.allclose(w, [0.5, 0.0, 0.5], atol=1e-12)
            assert np.allclose(sgn, [1.0, 0.0, -1.0])
        elif cname == "all_zero_degenerate":
            assert deg
            assert np.allclose(w, [1.0 / 3.0] * 3, atol=1e-12)
            assert np.allclose(sgn, [0.0, 0.0, 0.0])


def test_attribute_residues_shapley_batch_linear_and_nonlinear() -> None:
    """Verify batch Shapley attribution matches closed-form linear & nonlinear efficiency."""
    mat = np.array(
        [
            [1.2, 0.8, 0.4],
            [2.0, 0.0, -2.0],  # exact cancellation under equal-weight linear mean
            [0.0, 0.0, 0.0],  # degenerate zero-signal
            [-1.5, -0.5, 0.2],
        ],
        dtype=np.float64,
    )
    res_lin = attribute_residues_shapley(mat)
    assert res_lin["channel_names"] == list(DEFAULT_CHANNEL_NAMES)
    assert res_lin["max_sum_to_1_err"] <= 1e-12
    assert res_lin["max_efficiency_err"] <= 1e-12
    assert bool(res_lin["degenerate"][2]) is True
    assert bool(res_lin["degenerate"][1]) is False
    assert np.allclose(res_lin["weights"][1], [0.5, 0.0, 0.5], atol=1e-12)

    res_nl = attribute_residues_shapley(mat, fusion_fn=lambda v: float(np.mean(v) + 0.1 * v[0] * v[2]))
    assert res_nl["max_sum_to_1_err"] <= 1e-12
    assert res_nl["max_efficiency_err"] <= 1e-12


def test_shapley_rejects_invalid_inputs() -> None:
    """Verify non-finite or mismatched inputs fail cleanly."""
    with pytest.raises(ValueError, match="finite"):
        normalize_shapley_attribution([1.0, float("nan"), 0.5])
    with pytest.raises(ValueError, match="match"):
        compute_exact_shapley([1.0, 2.0], [0.0], lambda v: float(np.sum(v)))


# ---------------------------------------------------------------------------
# 2. Spatial Block-Bootstrap UQ Tests (Lahiri 2003)
# ---------------------------------------------------------------------------


def test_ward_blocks_se3_and_permutation_invariance() -> None:
    """Verify 3D Ward spatial blocks are invariant under arbitrary SE(3) + permutation."""
    st = _make_synthetic_structure(n_residues=64, seed=11)
    keys = [r.key for r in st.residues]
    blocks_orig = se3_invariant_ward_blocks(st.ca_coords, n_blocks=8, residue_keys=keys)
    assert len(blocks_orig) == 8
    assert sorted(idx for grp in blocks_orig for idx in grp) == list(range(64))

    rng = np.random.default_rng(101)
    q_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    shift = np.array([-42.5, 19.3, 88.1])
    perm = rng.permutation(64)
    coords_xf = st.ca_coords[perm] @ q_mat.T + shift[None, :]
    keys_xf = [keys[int(i)] for i in perm]

    blocks_xf = se3_invariant_ward_blocks(coords_xf, n_blocks=8, residue_keys=keys_xf)
    orig_key_sets = [sorted(keys[i] for i in grp) for grp in blocks_orig]
    xf_key_sets = [sorted(keys_xf[i] for i in grp) for grp in blocks_xf]
    assert orig_key_sets == xf_key_sets


def test_spatial_block_bootstrap_ci_and_small_block_warning() -> None:
    """Verify Lahiri (2003) studentized CI, M_b in [8, 12] selection, and M_b < 10 warning."""
    assert select_spatial_block_count(120) == 8
    assert select_spatial_block_count(200) == 10
    assert select_spatial_block_count(400) == 12

    st = _make_synthetic_structure(n_residues=100, seed=21)
    # Correlated Gaussian field with true mean 0.5
    dmat = st.ca_dmat
    cov = np.exp(-0.5 * (dmat / 4.0) ** 2) + 1e-6 * np.eye(100)
    rng = np.random.default_rng(2026)
    y = 0.5 + np.linalg.cholesky(cov) @ rng.standard_normal(100)

    uq_small = spatial_block_bootstrap_ci(y, st.ca_coords, n_blocks=8, n_bootstrap=500, seed=42)
    assert uq_small["n_blocks"] == 8
    assert uq_small["df"] == 7
    assert uq_small["small_block_count_uq_warning"] is True
    assert uq_small["warning_message"] is not None
    assert uq_small["ci_low"] < uq_small["point_estimate"] < uq_small["ci_high"]
    assert uq_small["mean_block_diameter_A"] > 0.0

    uq_large = spatial_block_bootstrap_ci(y, st.ca_coords, n_blocks=10, n_bootstrap=500, seed=42)
    assert uq_large["n_blocks"] == 10
    assert uq_large["small_block_count_uq_warning"] is False
    assert uq_large["warning_message"] is None
    assert uq_large["ci_low"] < uq_large["point_estimate"] < uq_large["ci_high"]


def test_symmetric_helix_spatial_block_bootstrap_se3_perm_invariance() -> None:
    """Verify exact SE(3) x S_N invariance (<= 1e-12) on an ideal symmetric 3D helix."""
    n = 80
    t = np.arange(n, dtype=np.float64)
    # Ideal reverse-symmetric helix with exact distance-spectrum ties between i and n-1-i
    coords = np.column_stack([2.3 * np.cos(1.745 * t), 2.3 * np.sin(1.745 * t), 1.5 * t])
    keys = [f"A:{i + 1}" for i in range(n)]
    rng = np.random.default_rng(77)
    y = rng.standard_normal(n)

    blocks0 = se3_invariant_ward_blocks(coords, n_blocks=8, residue_keys=keys)
    uq0 = spatial_block_bootstrap_ci(y, coords, n_blocks=8, n_bootstrap=500, seed=42, residue_keys=keys)

    for rot_seed in (101, 202, 303):
        rr = np.random.default_rng(rot_seed)
        q_mat, _ = np.linalg.qr(rr.standard_normal((3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        shift = rr.uniform(-250.0, 250.0, size=3)
        perm = rr.permutation(n)
        coords_xf = coords[perm] @ q_mat.T + shift[None, :]
        keys_xf = [keys[int(i)] for i in perm]
        y_xf = y[perm]

        blocks_xf = se3_invariant_ward_blocks(coords_xf, n_blocks=8, residue_keys=keys_xf)
        assert [sorted(keys[i] for i in g) for g in blocks0] == [sorted(keys_xf[i] for i in g) for g in blocks_xf]

        uq_xf = spatial_block_bootstrap_ci(y_xf, coords_xf, n_blocks=8, n_bootstrap=500, seed=42, residue_keys=keys_xf)
        assert abs(uq0["ci_low"] - uq_xf["ci_low"]) <= 1e-12
        assert abs(uq0["ci_high"] - uq_xf["ci_high"]) <= 1e-12
        assert abs(uq0["se_block"] - uq_xf["se_block"]) <= 1e-12


def test_exporters_preserve_insertion_codes_and_escape_negative_resids() -> None:
    """Verify insertion codes and negative auth_seq_id survive coupling edges, ChimeraX, and PyMOL."""
    st = _make_synthetic_structure(n_residues=24, seed=13)
    # Patch residue 0 to negative auth_seq_id (-2) and residue 20 to insertion code (120C)
    r0 = st.residues[0].model_copy(update={"auth_seq_id": -2, "ins_code": "", "key": "A:-2"})
    r20 = st.residues[20].model_copy(update={"auth_seq_id": 120, "ins_code": "C", "key": "B:120C"})
    new_residues = list(st.residues)
    new_residues[0] = r0
    new_residues[20] = r20
    new_k2i = {r.key: idx for idx, r in enumerate(new_residues)}
    st_mod = CleanedStructure(
        pdb_id=st.pdb_id,
        cif_path=st.cif_path,
        chains=st.chains,
        method=st.method,
        resolution_A=st.resolution_A,
        title=st.title,
        resolution_tier=st.resolution_tier,
        b_factor_valid=st.b_factor_valid,
        b_factor_reason=st.b_factor_reason,
        stripped_het_counts=st.stripped_het_counts,
        residues=new_residues,
        ca_coords=st.ca_coords,
        cb_coords=st.cb_coords,
        rsasa_array=st.rsasa_array,
        ca_neighbors_10a_array=st.ca_neighbors_10a_array,
        z_b_array=st.z_b_array,
        ca_dmat=st.ca_dmat,
        key_to_idx=new_k2i,
        heavy_atoms_by_idx=st.heavy_atoms_by_idx,
    )

    n = len(st_mod.residues)
    ch_mat = np.ones((n, 3), dtype=np.float64)
    ch_mat[0] = [3.0, 2.5, 2.0]
    ch_mat[20] = [2.8, 2.2, 1.9]
    scores = np.mean(ch_mat, axis=1)
    cmat = np.zeros((n, n), dtype=np.float64)
    cmat[0, 20] = cmat[20, 0] = 9.5

    edges = extract_top_coupling_edges(st_mod, cmat, top_fraction=1.0, min_ca_distance_A=5.0, max_edges=1)
    assert len(edges) == 1
    assert edges[0]["source_seq_id"] == -2 and edges[0]["source_ins_code"] == ""
    assert edges[0]["target_seq_id"] == 120 and edges[0]["target_ins_code"] == "C"

    report = build_medicinal_chemist_site_cards(st_mod, scores, ch_mat, top_k=2, n_blocks=4, n_bootstrap=200)
    card0 = report["site_cards"][0]
    assert card0["uq"]["ci_estimand"] == "site_mean_with_global_block_se_reference"
    assert card0["uq"]["enrichment_contrast_vs_global"]["estimand"] == "site_mean_minus_global_block_bootstrapped_mean"

    attr = attribute_residues_shapley(ch_mat)
    cxc_text, defattr_text = export_chimerax_script(st_mod, scores, attr, report, coupling_edges=edges)
    assert "/A:-2@CA /B:120C@CA" in cxc_text
    assert "/B:120C\t" in defattr_text

    pml_text = export_pymol_script(st_mod, scores, attr, report, coupling_edges=edges)
    assert "resi \\-2" in pml_text
    assert "resi 120C" in pml_text
    assert "chain A and resi \\-2 and name CA" in pml_text
    assert "chain B and resi 120C and name CA" in pml_text


# ---------------------------------------------------------------------------
# 3. 3D Actionability Exporters & Medicinal-Chemist Site Cards
# ---------------------------------------------------------------------------


def test_ftmap_druggability_classification_gates() -> None:
    """Verify Kozakov et al. (2015) FTMap S > 16 / 13-16 / < 13 / None gates."""
    assert classify_ftmap_druggability(18.0)["druggability_tier"] == "preformed_druggable"
    assert classify_ftmap_druggability(14.5)["druggability_tier"] == "borderline_druggable"
    low = classify_ftmap_druggability(9.0, median_rsasa=0.08)
    assert low["druggability_tier"] == "undruggable_or_cryptic_ppi_vulnerability"
    assert len(low["caveats"]) == 2
    unv = classify_ftmap_druggability(None)
    assert unv["druggability_tier"] == "unverified_requires_ftmap"


def test_site_cards_and_3d_exporters_offline() -> None:
    """Verify Top-5 medicinal-chemist site cards, Mol* JSON, ChimeraX .cxc/.defattr, and PyMOL .pml."""
    st = _make_synthetic_structure(n_residues=96, seed=5)
    n = len(st.residues)
    rng = np.random.default_rng(99)
    ch_mat = rng.standard_normal((n, 3))
    # Plant a strong positive pocket signal on residues 10..17
    ch_mat[10:18, :] = np.array([2.5, 3.0, 1.8])
    scores = np.mean(ch_mat, axis=1)

    report = build_medicinal_chemist_site_cards(
        st,
        scores,
        ch_mat,
        top_k=5,
        n_blocks=8,
        n_bootstrap=400,
        seed=42,
        ftmap_consensus_by_rank={1: 18.5, 2: 11.0},
    )
    assert len(report["site_cards"]) == 5
    assert report["attribution_summary"]["max_sum_to_1_err"] <= 1e-12
    card1 = report["site_cards"][0]
    assert card1["rank"] == 1
    assert card1["shapley_attribution"]["sum_to_1_err"] <= 1e-12
    assert card1["druggability"]["tier"] == "preformed_druggable"
    assert report["site_cards"][1]["druggability"]["tier"] == "undruggable_or_cryptic_ppi_vulnerability"
    assert card1["uq"]["small_block_count_uq_warning"] is True

    # Distal coupling spline extraction
    cmat = np.exp(-st.ca_dmat / 15.0)
    np.fill_diagonal(cmat, 0.0)
    edges = extract_top_coupling_edges(st, cmat, top_fraction=0.01, min_ca_distance_A=10.0, max_edges=10)
    assert 1 <= len(edges) <= 10
    assert all(e["ca_distance_A"] >= 10.0 for e in edges)

    attr = attribute_residues_shapley(ch_mat)
    molstar = export_molstar_payload(st, scores, attr, report, coupling_edges=edges, metadata={"solver": "test"})
    serialized = json.dumps(molstar)
    parsed = json.loads(serialized)
    assert parsed["schema"] == "molstar_allostery_annotation_v1"
    assert len(parsed["residues"]) == n
    assert len(parsed["top_sites"]) == 5
    assert len(parsed["coupling_splines"]) == len(edges)

    cxc_text, defattr_text = export_chimerax_script(st, scores, attr, report, coupling_edges=edges)
    assert "attribute: allostery_score" in defattr_text
    assert "color byattribute allostery_score" in cxc_text
    assert "name frozen allo_site_1" in cxc_text
    assert "distance /" in cxc_text

    pml_text = export_pymol_script(st, scores, attr, report, coupling_edges=edges)
    assert "spectrum b, blue_white_red, target" in pml_text
    assert "select allo_site_1," in pml_text
    assert "distance coup_1," in pml_text


def test_1nkp_constants_integrity_offline() -> None:
    """Verify pre-registered 1NKP assembly & landmark definitions are internally consistent offline."""
    assert len(MYC_MAX_1NKP_ASSEMBLIES) == 3
    by_id = {spec.assembly_id: spec for spec in MYC_MAX_1NKP_ASSEMBLIES}
    assert by_id["heterodimer_AB"].expected_wt_residues == 163
    assert by_id["heterotetramer_ABDE"].expected_wt_residues == 324
    assert by_id["monomer_A_control"].expected_wt_residues == 83
    assert any("intrinsically disordered" in c.lower() for c in by_id["monomer_A_control"].caveats)

    # Check exact WT span lengths match expected counts
    span_len = {ch: hi - lo + 1 for ch, (lo, hi) in MYC_MAX_1NKP_WT_RANGES.items()}
    assert span_len == {"A": 83, "B": 80, "D": 83, "E": 78}
    assert len(MYC_MAX_1NKP_LANDMARKS) == 5


# ---------------------------------------------------------------------------
# 4. Real pdb_00001nkp.cif 3-Assembly Verification (requires_structures)
# ---------------------------------------------------------------------------


@pytest.mark.requires_structures
def test_1nkp_three_assemblies_and_landmarks_from_cif() -> None:
    """Verify real pdb_00001nkp.cif stripping of DNA, waters, and synthetic tags into 3 exact assemblies."""
    if not CIF_1NKP.exists():
        pytest.skip(f"Missing real 1NKP structure file: {CIF_1NKP}")

    assemblies = load_and_validate_1nkp_assemblies(CIF_1NKP)
    assert set(assemblies.keys()) == {"heterodimer_AB", "heterotetramer_ABDE", "monomer_A_control"}

    # Exact WT residue counts
    assert assemblies["heterodimer_AB"]["n_residues"] == 163
    assert assemblies["heterotetramer_ABDE"]["n_residues"] == 324
    assert assemblies["monomer_A_control"]["n_residues"] == 83

    # Verify E-box DNA and waters were stripped cleanly
    het = assemblies["heterotetramer_ABDE"]["stripped_het_counts"]
    assert het.get("HOH", 0) > 0
    assert any(nt in het for nt in ("DA", "DC", "DG", "DT"))

    # Verify synthetic N-term GH (A:897-898) and C-term GGC tags stripped cleanly
    ab_tags = set(assemblies["heterodimer_AB"]["stripped_synthetic_tags"])
    assert {"A:897", "A:898", "A:982", "A:983", "A:984", "B:282", "B:283", "B:284"}.issubset(ab_tags)
    abde_keys = set(assemblies["heterotetramer_ABDE"]["structure"].key_to_idx.keys())
    for forbidden_tag in ("A:897", "A:898", "A:982", "B:282", "E:782"):
        assert forbidden_tag not in abde_keys

    # Verify exact literature landmark sequences on heterodimer A+B
    lm_ab = assemblies["heterodimer_AB"]["landmarks"]
    assert lm_ab["site_a_myc_366_378"]["observed_sequence"] == "RRNELKRSFFALR"
    assert lm_ab["site_a_myc_366_378"]["residue_keys"][0] == "A:913"
    assert lm_ab["site_a_myc_366_378"]["residue_keys"][-1] == "A:925"
    assert lm_ab["site_b_myc_402_409"]["observed_sequence"] == "YILSVQAE"
    assert lm_ab["site_b_myc_402_409"]["residue_keys"][0] == "A:949"
    assert lm_ab["site_b_myc_402_409"]["residue_keys"][-1] == "A:956"
    assert lm_ab["zipper_specificity_tetrad"]["observed_sequence"] == "RRQN"
    assert lm_ab["tetramer_salt_bridges"]["observed_sequence"] == "ERREEKH"
    assert lm_ab["dna_basic_anchor"]["observed_sequence"] == "HERHER"

    # Verify Assembly 3 IDP caveat & interface exposure jump (monomer A > heterodimer A+B at Site A/B)
    mon_a = assemblies["monomer_A_control"]
    assert any("intrinsically disordered" in c.lower() for c in mon_a["caveats"])
    ab_st = assemblies["heterodimer_AB"]["structure"]
    mon_st = mon_a["structure"]
    site_a_keys = lm_ab["site_a_myc_366_378"]["residue_keys"]
    rsasa_ab = float(np.mean([ab_st.rsasa_array[ab_st.key_to_idx[k]] for k in site_a_keys]))
    rsasa_mon = float(np.mean([mon_st.rsasa_array[mon_st.key_to_idx[k]] for k in site_a_keys]))
    assert rsasa_mon > rsasa_ab

    # Verify blind endpoint evaluator runs end-to-end with zero warnings
    dummy_scores = np.zeros(ab_st.ca_coords.shape[0], dtype=np.float64)
    for k in site_a_keys:
        dummy_scores[ab_st.key_to_idx[k]] = 5.0
    eval_out = evaluate_1nkp_blind_predictions(assemblies["heterodimer_AB"], dummy_scores)
    assert eval_out["landmark_metrics"]["site_a_myc_366_378"]["top_decile_recall"] == 1.0
    assert eval_out["landmark_metrics"]["site_a_myc_366_378"]["top3_min_ca_distance_A"] == 0.0
    assert math.isfinite(eval_out["landmark_metrics"]["site_b_myc_402_409"]["mean_percentile_rank"])
    assert eval_out["druggability_disclosure"]["druggability_tier"] == "unverified_requires_ftmap"

    # Verify site cards & exporters also work on real 1NKP heterodimer
    ch_mat = np.column_stack([dummy_scores, 0.5 * dummy_scores, np.zeros_like(dummy_scores)])
    cards = build_medicinal_chemist_site_cards(ab_st, dummy_scores, ch_mat, top_k=3, n_bootstrap=300)
    assert len(cards["site_cards"]) == 3
    assert cards["attribution_summary"]["max_sum_to_1_err"] <= 1e-12
    site1 = ProjectedSite(
        rank=1,
        score=5.0,
        centroid_xyz=tuple(
            float(v) for v in np.mean(ab_st.ca_coords[[ab_st.key_to_idx[k] for k in site_a_keys]], axis=0)
        ),
        residue_keys=site_a_keys,
        n_residues=len(site_a_keys),
        max_diameter_A=15.0,
    )
    cards_explicit = build_medicinal_chemist_site_cards(
        ab_st, dummy_scores, ch_mat, sites=[site1], top_k=1, n_bootstrap=300
    )
    assert cards_explicit["site_cards"][0]["residue_keys"] == site_a_keys
