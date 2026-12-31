"""Unit tests for scripts/profile_tier1_allostery.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import profile_tier1_allostery as pta
import pytest

from evalpipe import DATASET_VERSION

ROOT = Path(__file__).resolve().parents[2]


def test_helper_numerics() -> None:
    assert pta._safe_float(None) is None
    assert pta._safe_float(True) is None
    assert pta._safe_float(float("nan")) is None
    assert pta._safe_float(float("inf")) is None
    assert pta._safe_float(1.5) == pytest.approx(1.5)

    assert pta._safe_mean([1.0, float("nan"), 3.0]) == pytest.approx(2.0)
    assert pta._safe_mean([float("nan")]) is None

    z_const = pta._zscore(np.array([5.0, 5.0, 5.0]))
    assert np.all(z_const == 0.0)
    z_std = pta._zscore(np.array([1.0, 2.0, 3.0]))
    assert float(np.mean(z_std)) == pytest.approx(0.0, abs=1e-12)


def test_kabsch_weighted_exact_rigid_recovery() -> None:
    pts = np.array(
        [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [3.8, 3.8, 0.0], [0.0, 3.8, 2.5]],
        dtype=np.float64,
    )
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    shift = np.array([12.0, -4.5, 3.2], dtype=np.float64)
    mobile = pts @ rot.T + shift
    r_est, t_est = pta.kabsch_weighted(mobile, pts)
    aligned = mobile @ r_est.T + t_est
    assert np.allclose(aligned, pts, atol=1e-10)

    # Verify _align_chain_pair recovers 0.0 RMSD on a 12-residue rigidly transformed chain
    n_res = 12
    apo_coords = np.column_stack(
        [
            np.arange(n_res, dtype=np.float64) * 3.8,
            np.sin(np.arange(n_res, dtype=np.float64)) * 2.0,
            np.cos(np.arange(n_res, dtype=np.float64)) * 1.5,
        ]
    )
    holo_coords = apo_coords @ rot.T + shift
    comps = ["ALA", "GLY", "VAL", "LEU", "ILE", "SER", "THR", "ASP", "GLU", "LYS", "ARG", "PHE"]
    apo_res = [(i, SimpleNamespace(comp=comps[i], auth_seq_id=i + 1, ins_code="")) for i in range(n_res)]
    holo_res = [(i, SimpleNamespace(comp=comps[i], auth_seq_id=i + 101, ins_code="")) for i in range(n_res)]
    res = pta._align_chain_pair(apo_res, holo_res, apo_coords, holo_coords)
    assert res is not None
    sid, rmsd, a_ids, h_ids = res
    assert sid == pytest.approx(1.0)
    assert rmsd == pytest.approx(0.0, abs=1e-10)
    assert a_ids == list(range(n_res))
    assert h_ids == list(range(n_res))


def test_round_payload_floats_precision_types_and_nonfinite_guard() -> None:
    sample = {
        "flag_true": True,
        "flag_false": False,
        "count": 27,
        "np_count": np.int64(9),
        "missing": None,
        "label": "tier1_dev",
        "regular": 1.23456789,
        "np_regular": np.float64(3.14159265),
        "neg_zero": -0.0,
        "tiny_p": 1.4901161193847656e-08,
        "nested": [{"x": 0.0001234567, "vals": (2.718281828, True, 4)}],
    }
    rounded = pta._round_payload_floats(sample, digits=6)
    assert rounded["flag_true"] is True
    assert rounded["flag_false"] is False
    assert type(rounded["count"]) is int and rounded["count"] == 27
    assert type(rounded["np_count"]) is int and rounded["np_count"] == 9
    assert rounded["missing"] is None
    assert rounded["label"] == "tier1_dev"
    assert rounded["regular"] == 1.234568
    assert rounded["np_regular"] == 3.141593
    assert rounded["neg_zero"] == 0.0 and not math.copysign(1.0, rounded["neg_zero"]) < 0.0
    assert rounded["tiny_p"] == pytest.approx(1.49012e-08, rel=1e-6)
    assert rounded["tiny_p"] > 0.0
    assert rounded["nested"] == [{"x": 0.000123, "vals": [2.718282, True, 4]}]

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Non-finite float"):
            pta._round_payload_floats({"bad": bad})


def test_unpaired_strata_comparison_filters_nonfinite_and_bool_values() -> None:
    cryptic_rows = [
        {"regions": {"allosteric_distal": {"m_ok": 2.0, "m_sparse": float("nan"), "m_const": 1.0}}},
        {"regions": {"allosteric_distal": {"m_ok": 3.0, "m_sparse": float("inf"), "m_const": 1.0}}},
        {"regions": {"allosteric_distal": {"m_ok": float("nan"), "m_sparse": 1.0, "m_const": 1.0}}},
        {"regions": {"allosteric_distal": {"m_ok": float("-inf"), "m_sparse": True, "m_const": 1.0}}},
        {"regions": {"allosteric_distal": {"m_ok": True, "m_sparse": None, "m_const": 1.0}}},
    ]
    preformed_rows = [
        {"regions": {"allosteric_distal": {"m_ok": 0.2, "m_sparse": 0.5, "m_const": 1.0}}},
        {"regions": {"allosteric_distal": {"m_ok": 0.4, "m_sparse": 0.6, "m_const": 1.0}}},
        {"regions": {"allosteric_distal": {"m_ok": float("inf"), "m_sparse": float("-inf"), "m_const": 1.0}}},
    ]

    res = pta._unpaired_strata_comparison(
        cryptic_rows,
        preformed_rows,
        "allosteric_distal",
        ["m_ok", "m_sparse", "m_const"],
    )

    assert res["m_ok"]["n_cryptic"] == 2
    assert res["m_ok"]["n_preformed"] == 2
    for key in (
        "cryptic_mean",
        "cryptic_median",
        "preformed_mean",
        "preformed_median",
        "mwu_p",
        "cliffs_delta",
        "bh_fdr_q",
    ):
        val = res["m_ok"][key]
        assert val is not None and math.isfinite(float(val))
    assert res["m_ok"]["cliffs_delta"] == pytest.approx(1.0)

    # Filtered below n=2 in cryptic -> omitted from MWU / BH-FDR without NaN leakage
    assert res["m_sparse"] == {"n_cryptic": 1, "n_preformed": 2}

    # Identical constant strata produce finite p=1.0 and Cliff's delta=0.0
    assert res["m_const"]["mwu_p"] == pytest.approx(1.0)
    assert res["m_const"]["cliffs_delta"] == pytest.approx(0.0)
    assert math.isfinite(float(res["m_const"]["bh_fdr_q"]))


def test_cli_parser_help_and_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    parser = pta.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "--output" in help_out
    assert "--offline" in help_out

    args = parser.parse_args([])
    assert args.output == pta.OUTPUT_JSON
    assert args.offline is False


def test_kirchhoff_empty_orthosteric_yields_finite_zero_sp_dist() -> None:
    w = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    eps = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
    struct = SimpleNamespace(
        residues=[SimpleNamespace(key="A:1"), SimpleNamespace(key="A:2")],
        ca_dmat=np.array([[0.0, 3.8], [3.8, 0.0]], dtype=np.float64),
    )
    gb = SimpleNamespace(weight_matrix=w, eps_matrix=eps)
    out = pta._compute_kirchhoff_and_coupling(struct, gb, gb, gb, ortho_indices=[])  # type: ignore[arg-type]
    assert np.all(np.isfinite(out["shortest_path_ortho"]))
    assert np.all(out["shortest_path_ortho"] == 0.0)


def test_committed_atlas_schema_v13_and_all_r1() -> None:
    atlas_path = ROOT / "data" / "structures" / "tier1_allostery_atlas.json"
    assert atlas_path.is_file()
    raw_text = atlas_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    assert data["schema_version"] == "tier1_allostery_atlas_v1.3"
    assert data["dataset_version"] == DATASET_VERSION
    assert isinstance(data["generated_utc"], str) and data["generated_utc"].endswith("Z")
    # Strict RFC-8259 check: zero NaN/Inf anywhere in payload
    json.dumps(data, allow_nan=False)

    cs = data["cohort_summary"]
    assert cs["n_total"] == 27
    assert cs["stratum_counts"] == {"cryptic": 10, "preformed": 17}
    assert cs["resolution_tier_counts"] == {"R1": 27}
    assert cs["xray_count"] == 23
    assert cs["cryoem_count"] == 4
    assert cs["b_factor_valid_count"] == 23
    assert cs["alphafold_coverage_count"] == 26

    # All 39 metrics (including alphafold_plddt on 26/27 targets) carry valid MWU p & BH-FDR q
    n_plddt = sum(
        1 for row in data["targets"] if row["regions"]["allosteric_distal"].get("alphafold_plddt") is not None
    )
    assert n_plddt == 26
    comp = data["group_comparisons"]["cryptic_vs_preformed_on_allosteric"]
    valid_metrics = [k for k, v in comp.items() if v.get("mwu_p") is not None]
    assert len(valid_metrics) == 39
    assert "alphafold_plddt" in valid_metrics
    assert comp["contact_loss_per_res"]["bh_fdr_q"] == pytest.approx(0.0886, abs=1e-4)
    assert comp["delta_rmsd_A"]["bh_fdr_q"] == pytest.approx(0.1091, abs=1e-4)


def test_offline_cache_preserves_alphafold_plddt_and_bh_fdr(tmp_path: Path) -> None:
    """Offline cache loader retains per-region alphafold_plddt so offline runs stay idempotent (m=39)."""
    sample = {
        "targets": [
            {
                "target_id": "T_CRY_1",
                "uniprot_id": "P11111",
                "stratum": "cryptic",
                "annotations": {"protein_name": "Cry1", "alphafold_available": True},
                "regions": {
                    "allosteric_distal": {"alphafold_plddt": 88.5, "contact_loss_per_res": 1.6},
                    "orthosteric": {"alphafold_plddt": 92.1, "contact_loss_per_res": 0.5},
                },
            },
            {
                "target_id": "T_CRY_2",
                "uniprot_id": "P22222",
                "stratum": "cryptic",
                "annotations": {"protein_name": "Cry2", "alphafold_available": True},
                "regions": {
                    "allosteric_distal": {"alphafold_plddt": 84.0, "contact_loss_per_res": 1.4},
                    "orthosteric": {"alphafold_plddt": 90.0, "contact_loss_per_res": 0.4},
                },
            },
            {
                "target_id": "T_PRE_1",
                "uniprot_id": "P33333",
                "stratum": "preformed",
                "annotations": {"protein_name": "Pre1", "alphafold_available": True},
                "regions": {
                    "allosteric_distal": {"alphafold_plddt": 91.2, "contact_loss_per_res": 0.3},
                    "orthosteric": {"alphafold_plddt": 94.0, "contact_loss_per_res": 0.2},
                },
            },
            {
                "target_id": "T_PRE_2",
                "uniprot_id": "P44444",
                "stratum": "preformed",
                "annotations": {"protein_name": "Pre2", "alphafold_available": False},
                "regions": {
                    "allosteric_distal": {"alphafold_plddt": None, "contact_loss_per_res": 0.2},
                    "orthosteric": {"alphafold_plddt": None, "contact_loss_per_res": 0.1},
                },
            },
        ]
    }
    atlas_file = tmp_path / "atlas.json"
    atlas_file.write_text(json.dumps(sample), encoding="utf-8")

    live_cache, region_plddt = pta._load_offline_cache(atlas_file)
    assert set(live_cache) == {"P11111", "P22222", "P33333", "P44444"}
    assert region_plddt["T_CRY_1"]["allosteric_distal"] == pytest.approx(88.5)
    assert region_plddt["T_CRY_1"]["orthosteric"] == pytest.approx(92.1)
    assert region_plddt["T_PRE_1"]["allosteric_distal"] == pytest.approx(91.2)
    assert "allosteric_distal" not in region_plddt["T_PRE_2"]

    # Verify _unpaired_strata_comparison computes bh_fdr_q across all valid metrics
    cry = [r for r in sample["targets"] if r["stratum"] == "cryptic"]
    pre = [r for r in sample["targets"] if r["stratum"] == "preformed"]
    res = pta._unpaired_strata_comparison(cry, pre, "allosteric_distal", ["alphafold_plddt", "contact_loss_per_res"])
    assert res["contact_loss_per_res"]["bh_fdr_q"] is not None
    assert "mwu_p" not in res["alphafold_plddt"]  # n_preformed=1 < 2 here

    # Also test offline cache on committed atlas retains all 26/27 targets across all 5 regions
    committed_live, committed_plddt = pta._load_offline_cache(
        ROOT / "data" / "structures" / "tier1_allostery_atlas.json"
    )
    assert len(committed_live) == 27
    assert sum(1 for r in committed_plddt.values() if r.get("allosteric_distal") is not None) == 26


def test_offline_new_output_falls_back_to_default_atlas_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running --offline --output <new_path> falls back to default OUTPUT_JSON so AF pLDDT is preserved."""
    default_atlas = tmp_path / "default_atlas.json"
    existing_out = tmp_path / "existing_out.json"
    fresh_out = tmp_path / "fresh_out.json"
    missing_default = tmp_path / "does_not_exist.json"

    default_atlas.write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "target_id": "T_PRE_1",
                        "uniprot_id": "P10001",
                        "annotations": {"protein_name": "Pre1", "organism": "Human", "alphafold_available": True},
                        "regions": {
                            "allosteric_distal": {"alphafold_plddt": 91.5},
                            "orthosteric": {"alphafold_plddt": 93.0},
                            "control2a_decoys": {"alphafold_plddt": 89.0},
                            "buried_core": {"alphafold_plddt": 95.0},
                            "background": {"alphafold_plddt": 90.0},
                        },
                    },
                    {
                        "target_id": "T_PRE_2",
                        "uniprot_id": "P10002",
                        "annotations": {"protein_name": "Pre2", "organism": "Human", "alphafold_available": True},
                        "regions": {
                            "allosteric_distal": {"alphafold_plddt": 90.0},
                            "orthosteric": {"alphafold_plddt": 92.0},
                            "control2a_decoys": {"alphafold_plddt": 88.0},
                            "buried_core": {"alphafold_plddt": 94.0},
                            "background": {"alphafold_plddt": 89.0},
                        },
                    },
                    {
                        "target_id": "T_CRY_1",
                        "uniprot_id": "P20001",
                        "annotations": {"protein_name": "Cry1", "organism": "Human", "alphafold_available": True},
                        "regions": {
                            "allosteric_distal": {"alphafold_plddt": 78.0},
                            "orthosteric": {"alphafold_plddt": 85.0},
                            "control2a_decoys": {"alphafold_plddt": 80.0},
                            "buried_core": {"alphafold_plddt": 88.0},
                            "background": {"alphafold_plddt": 81.0},
                        },
                    },
                    {
                        "target_id": "T_CRY_2",
                        "uniprot_id": "P20002",
                        "annotations": {"protein_name": "Cry2", "organism": "Human", "alphafold_available": True},
                        "regions": {
                            "allosteric_distal": {"alphafold_plddt": 76.0},
                            "orthosteric": {"alphafold_plddt": 84.0},
                            "control2a_decoys": {"alphafold_plddt": 79.0},
                            "buried_core": {"alphafold_plddt": 87.0},
                            "background": {"alphafold_plddt": 80.0},
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    existing_out.write_text('{"targets": []}\n', encoding="utf-8")

    # 1. Direct resolver contract: prefers existing output, falls back to OUTPUT_JSON, None when absent
    assert pta._resolve_offline_cache_path(existing_out, fallback_json=default_atlas) == existing_out
    assert pta._resolve_offline_cache_path(fresh_out, fallback_json=default_atlas) == default_atlas
    assert pta._resolve_offline_cache_path(fresh_out, fallback_json=missing_default) is None

    # 2. End-to-end main(["--offline", "--output", fresh_out]) falls back to OUTPUT_JSON & emits header
    def _mk_entry(tid: str, uid: str, stratum: str) -> dict[str, object]:
        return {
            "target_id": tid,
            "tier": "tier1_dev",
            "stratum": stratum,
            "archetype": "compact_globular",
            "modulator_class": "synthetic_drug_like",
            "homolog_cluster": f"C_{tid}",
            "uniprot_id": uid,
            "apo_pdb": "1AAA",
            "apo_chains": ["A"],
            "apo_cif_path": "fake_apo.cif",
            "apo_resolution_A": 1.8,
            "holo_pdb": "1BBB",
            "holo_chains": ["A"],
            "holo_cif_path": "fake_holo.cif",
            "holo_resolution_A": 1.8,
            "allosteric_ligand_comp": "LIG",
            "n_residues_apo": 3,
            "pocket_rmsd_A": 0.5 if stratum == "preformed" else 3.0,
            "orthosteric_residues": ["A:1"],
            "allosteric_residues": ["A:2"],
            "allosteric_residues_distal": ["A:2"],
            "allosteric_sites": [["A:2"]],
            "known_secondary_allosteric_residues": [],
        }

    manifest_path = tmp_path / "tier1_dev.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": "1.3",
                "tier": "tier1_dev",
                "entries": [
                    _mk_entry("T_PRE_1", "P10001", "preformed"),
                    _mk_entry("T_PRE_2", "P10002", "preformed"),
                    _mk_entry("T_CRY_1", "P20001", "cryptic"),
                    _mk_entry("T_CRY_2", "P20002", "cryptic"),
                ],
            }
        ),
        encoding="utf-8",
    )

    dummy_struct = type(
        "_Struct",
        (),
        {
            "residues": [type("_R", (), {"key": k})() for k in ("A:1", "A:2", "A:3")],
            "key_to_idx": {"A:1": 0, "A:2": 1, "A:3": 2},
            "ca_coords": np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64),
            "ca_neighbors_10a_array": np.array([5, 5, 5], dtype=np.int32),
            "ca_dmat": np.array([[0.0, 10.0, 20.0], [10.0, 0.0, 10.0], [20.0, 10.0, 0.0]], dtype=np.float64),
            "rsasa_array": np.array([0.4, 0.4, 0.05], dtype=np.float64),
            "resolution_tier": type("_RT", (), {"value": "R1"})(),
            "b_factor_valid": True,
        },
    )()

    monkeypatch.setattr(pta, "TIER1_MANIFEST", manifest_path)
    monkeypatch.setattr(pta, "OUTPUT_JSON", default_atlas)
    monkeypatch.setattr(pta, "load_and_clean_structure", lambda *a, **k: dummy_struct)
    monkeypatch.setattr(pta, "build_structural_graph", lambda *a, **k: object())
    monkeypatch.setattr(
        pta,
        "negative_control_2a_matched_surface_patches",
        lambda **k: {
            "bank_patches": [[2]],
            "n_bank_patches": 1,
            "tolerance_level_used": "exact",
            "target_burial": 5.0,
            "target_dist_to_ortho_A": 10.0,
        },
    )
    monkeypatch.setattr(pta, "_classify_residue_bonds", lambda *a, **k: {})
    monkeypatch.setattr(pta, "_compute_contact_order_and_frustration", lambda *a, **k: {})
    monkeypatch.setattr(pta, "_compute_kirchhoff_and_coupling", lambda *a, **k: {})
    monkeypatch.setattr(
        pta,
        "_compute_apo_holo_remodeling",
        lambda *a, **k: {"global_ca_rmsd_A": 0.412345678, "n_matched_residues": 3},
    )
    monkeypatch.setattr(
        pta,
        "_region_metrics",
        lambda *a, **k: {"alphafold_plddt": None, "contact_loss_per_res": 1.123456789},
    )

    rc = pta.main(["--offline", "--output", str(fresh_out)])
    assert rc == 0
    assert fresh_out.is_file()
    out_data = json.loads(fresh_out.read_text(encoding="utf-8"))
    assert out_data["schema_version"] == "tier1_allostery_atlas_v1.3"
    assert out_data["dataset_version"] == DATASET_VERSION
    assert isinstance(out_data["generated_utc"], str) and out_data["generated_utc"].endswith("Z")
    assert out_data["targets"][0]["global_apo_holo_rmsd_A"] == 0.412346
    assert out_data["targets"][0]["regions"]["allosteric_distal"]["contact_loss_per_res"] == 1.123457
    assert out_data["cohort_summary"]["alphafold_coverage_count"] == 4
    plddt_vals = [t["regions"]["allosteric_distal"]["alphafold_plddt"] for t in out_data["targets"]]
    assert plddt_vals == pytest.approx([91.5, 90.0, 78.0, 76.0])
    comp = out_data["group_comparisons"]["cryptic_vs_preformed_on_allosteric"]
    assert comp["alphafold_plddt"].get("mwu_p") is not None
    assert comp["alphafold_plddt"].get("bh_fdr_q") is not None
    captured = capsys.readouterr()
    assert "Offline cache fallback" in captured.out

    # 3. Missing both output_json and default OUTPUT_JSON warns clearly on stderr
    fresh_out_2 = tmp_path / "fresh_out_2.json"
    monkeypatch.setattr(pta, "OUTPUT_JSON", missing_default)
    rc2 = pta.main(["--offline", "--output", str(fresh_out_2)])
    assert rc2 == 0
    captured2 = capsys.readouterr()
    assert "Warning: --offline requested" in captured2.err


def test_committed_atlas_orthosteric_and_allosteric_comparisons_match_targets_with_zero_drift() -> None:
    """Committed tier1_allostery_atlas.json group_comparisons reproduce cleanly from its targets."""
    atlas_path = ROOT / "data" / "structures" / "tier1_allostery_atlas.json"
    data = json.loads(atlas_path.read_text(encoding="utf-8"))
    targets = data["targets"]
    cryptic_rows = [r for r in targets if r["stratum"] == "cryptic"]
    preformed_rows = [r for r in targets if r["stratum"] == "preformed"]

    summary_float_keys = {"cryptic_mean", "cryptic_median", "preformed_mean", "preformed_median"}
    for comp_key, region in (
        ("cryptic_vs_preformed_on_allosteric", "allosteric_distal"),
        ("cryptic_vs_preformed_on_orthosteric", "orthosteric"),
    ):
        committed = data["group_comparisons"][comp_key]
        metrics = list(committed.keys())
        recomputed = pta._round_payload_floats(
            pta._unpaired_strata_comparison(cryptic_rows, preformed_rows, region, metrics),
            digits=6,
        )
        assert set(committed.keys()) == set(recomputed.keys())
        for metric, committed_entry in committed.items():
            recomputed_entry = recomputed[metric]
            assert set(committed_entry.keys()) == set(recomputed_entry.keys())
            for field, committed_val in committed_entry.items():
                recomputed_val = recomputed_entry[field]
                if field in summary_float_keys and committed_val is not None:
                    # Targets are serialized rounded to 6 decimals; recomputing means/medians
                    # from rounded inputs can differ by at most 1 ULP (1e-6).
                    assert recomputed_val == pytest.approx(committed_val, abs=2e-6), (
                        f"Drift in {comp_key}.{metric}.{field}: {committed_val} vs {recomputed_val}"
                    )
                else:
                    assert committed_val == recomputed_val, (
                        f"Stale statistic in {comp_key}.{metric}.{field}: {committed_val} vs {recomputed_val}"
                    )

    ortho_comp = data["group_comparisons"]["cryptic_vs_preformed_on_orthosteric"]
    for const_metric in ("min_ca_dist_ortho", "shortest_path_ortho"):
        assert ortho_comp[const_metric]["mwu_p"] == pytest.approx(1.0)
        assert ortho_comp[const_metric]["bh_fdr_q"] == pytest.approx(1.0)
    assert len([k for k, v in ortho_comp.items() if v.get("mwu_p") is not None]) == 39


def test_control2a_propagates_oligomer_sites_surface_mask_heavy_atoms_and_excludes_secondary_sites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Profiler passes allo_sites_indices, surface_mask, heavy_atoms_by_idx, and excludes secondary sites."""
    manifest_path = tmp_path / "tier1_dev.json"
    out_json = tmp_path / "atlas_out.json"
    # 10-residue synthetic homodimer: ortho A:1, primary sites [A:2,A:3,A:4] and [B:2,B:3,B:4],
    # secondary allosteric residues A:5 (buried) and A:6 (surface), plus background A:7..A:8.
    keys = ["A:1", "A:2", "A:3", "A:4", "B:2", "B:3", "B:4", "A:5", "A:6", "A:7", "A:8"]
    manifest_path.write_text(
        json.dumps(
            {
                "version": "1.3",
                "tier": "tier1_dev",
                "entries": [
                    {
                        "target_id": "SYN_DIMER",
                        "tier": "tier1_dev",
                        "stratum": "preformed",
                        "archetype": "obligate_dimer_ppi",
                        "modulator_class": "synthetic_drug_like",
                        "homolog_cluster": "C_SYN",
                        "uniprot_id": "P99999",
                        "apo_pdb": "1SYN",
                        "apo_chains": ["A", "B"],
                        "apo_cif_path": "fake_apo.cif",
                        "apo_resolution_A": 1.8,
                        "holo_pdb": "2SYN",
                        "holo_chains": ["A", "B"],
                        "holo_cif_path": "fake_holo.cif",
                        "holo_resolution_A": 1.8,
                        "allosteric_ligand_comp": "LIG",
                        "n_residues_apo": len(keys),
                        "pocket_rmsd_A": 0.6,
                        "orthosteric_residues": ["A:1"],
                        "allosteric_residues": ["A:2", "A:3", "A:4", "B:2", "B:3", "B:4"],
                        "allosteric_residues_distal": ["A:2", "A:3", "A:4", "B:2", "B:3", "B:4"],
                        "allosteric_sites": [["A:2", "A:3", "A:4"], ["B:2", "B:3", "B:4"]],
                        "known_secondary_allosteric_residues": ["A:5", "A:6", "A:2"],
                    },
                    {
                        "target_id": "SYN_CRY",
                        "tier": "tier1_dev",
                        "stratum": "cryptic",
                        "archetype": "cryptic_rearranged",
                        "modulator_class": "synthetic_drug_like",
                        "homolog_cluster": "C_SYN2",
                        "uniprot_id": "P99998",
                        "apo_pdb": "1CRY",
                        "apo_chains": ["A"],
                        "apo_cif_path": "fake_apo.cif",
                        "apo_resolution_A": 1.8,
                        "holo_pdb": "2CRY",
                        "holo_chains": ["A"],
                        "holo_cif_path": "fake_holo.cif",
                        "holo_resolution_A": 1.8,
                        "allosteric_ligand_comp": "LIG",
                        "n_residues_apo": len(keys),
                        "pocket_rmsd_A": 2.5,
                        "orthosteric_residues": ["A:1"],
                        "allosteric_residues": ["A:2", "A:3", "A:4"],
                        "allosteric_residues_distal": ["A:2", "A:3", "A:4"],
                        "allosteric_sites": [["A:2", "A:3", "A:4"]],
                        "known_secondary_allosteric_residues": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    n = len(keys)
    coords = np.column_stack([np.arange(n, dtype=np.float64) * 5.0, np.zeros(n), np.zeros(n)])
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    heavy = [[("CA", "C", coords[i])] for i in range(n)]
    rsasa = np.array([0.4, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.02, 0.45, 0.03, 0.50], dtype=np.float64)
    dummy_struct = SimpleNamespace(
        residues=[SimpleNamespace(key=k) for k in keys],
        key_to_idx={k: i for i, k in enumerate(keys)},
        ca_coords=coords,
        ca_neighbors_10a_array=np.full(n, 4, dtype=np.int32),
        ca_dmat=dmat,
        heavy_atoms_by_idx=heavy,
        rsasa_array=rsasa,
        resolution_tier=SimpleNamespace(value="R1"),
        b_factor_valid=True,
        method="X-RAY DIFFRACTION",
    )

    captured_ctrl2a_calls: list[dict[str, object]] = []
    captured_region_indices: list[list[int]] = []

    def _fake_ctrl2a(**kwargs: object) -> dict[str, object]:
        captured_ctrl2a_calls.append(dict(kwargs))
        return {
            "bank_patches": [[9, 10]],
            "n_bank_patches": 1,
            "tolerance_level_used": "exact",
            "target_burial": 4.0,
            "target_dist_to_ortho_A": 15.0,
        }

    def _fake_region_metrics(indices: list[int], *args: object, **kwargs: object) -> dict[str, object]:
        captured_region_indices.append(list(indices))
        return {"alphafold_plddt": None}

    monkeypatch.setattr(pta, "TIER1_MANIFEST", manifest_path)
    monkeypatch.setattr(pta, "OUTPUT_JSON", out_json)
    monkeypatch.setattr(pta, "load_and_clean_structure", lambda *a, **k: dummy_struct)
    monkeypatch.setattr(pta, "build_structural_graph", lambda *a, **k: object())
    monkeypatch.setattr(pta, "negative_control_2a_matched_surface_patches", _fake_ctrl2a)
    monkeypatch.setattr(pta, "_classify_residue_bonds", lambda *a, **k: {})
    monkeypatch.setattr(pta, "_compute_contact_order_and_frustration", lambda *a, **k: {})
    monkeypatch.setattr(pta, "_compute_kirchhoff_and_coupling", lambda *a, **k: {})
    monkeypatch.setattr(
        pta,
        "_compute_apo_holo_remodeling",
        lambda *a, **k: {"global_ca_rmsd_A": 0.5, "n_matched_residues": n},
    )
    monkeypatch.setattr(pta, "_region_metrics", _fake_region_metrics)

    rc = pta.main(["--offline", "--output", str(out_json)])
    assert rc == 0

    dimer_kwargs = captured_ctrl2a_calls[0]
    # Oligomer single-site patch sizes propagated (not unioned 6-res patch)
    assert dimer_kwargs["allo_sites_indices"] == [[1, 2, 3], [4, 5, 6]]
    assert dimer_kwargs["heavy_atoms_by_idx"] is heavy
    assert isinstance(dimer_kwargs["surface_mask"], np.ndarray)
    assert dimer_kwargs["surface_mask"].shape == (n,)
    # Secondary allosteric sites excluded (A:5 -> 7, A:6 -> 8), primary overlap A:2 -> 1 preserved
    assert dimer_kwargs["exclude_indices"] == [7, 8]

    # First target region calls order: allosteric_distal, orthosteric, control2a_decoys, buried_core, background
    buried_core_idx = captured_region_indices[3]
    bg_idx = captured_region_indices[4]
    assert 7 not in buried_core_idx and 8 not in buried_core_idx
    assert 7 not in bg_idx and 8 not in bg_idx
    assert buried_core_idx == [9]
    assert bg_idx == [9, 10]


def test_committed_atlas_control2a_strict_matching_and_secondary_site_purity() -> None:
    """Committed atlas reflects single-site oligomer Control 2A matching and secondary-site exclusion."""
    atlas = json.loads((ROOT / "data" / "structures" / "tier1_allostery_atlas.json").read_text(encoding="utf-8"))
    tier1 = json.loads((ROOT / "data" / "benchmarks" / "tier1_dev.json").read_text(encoding="utf-8"))
    sec_by_tid = {
        e["target_id"]: set(e.get("known_secondary_allosteric_residues") or []) - set(e["allosteric_residues_distal"])
        for e in tier1["entries"]
    }
    tol_counts = atlas["cohort_summary"]["control2a_tolerance_counts"]
    strict_n = (
        tol_counts.get("exact", 0)
        + tol_counts.get("dist_strict_overlap_rel", 0)
        + tol_counts.get("dist_strict_burial_rel", 0)
    )
    assert strict_n == 21
    for t in atlas["targets"]:
        sec = sec_by_tid[t["target_id"]]
        rep_patch = set(t["control2a_meta"]["representative_decoy_patch_residues"])
        assert not (rep_patch & sec), f"Secondary allosteric leakage in {t['target_id']}: {rep_patch & sec}"

    all27 = atlas["group_comparisons"]["all_n27"]
    assert all27["allo_vs_control2a_decoys"]["bond_propensity"]["wilcoxon_p"] > 0.05
    assert all27["allo_vs_background"]["bond_propensity"]["wilcoxon_p"] < 1e-6
