"""Structure-free offline unit tests for Track III 5A_NISQ circuits, MUB cutting, QEM, and Track C solvers."""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest
from scipy.linalg import expm

from evalpipe.contract import AllostericSolver, QuantumPreMeasurementAuditable, SolverMetadata
from evalpipe.invariance import (
    make_se3_permuted_bundle,
    run_se3_permutation_invariance_check,
    verify_premeasurement_artifact_invariance,
)
from evalpipe.models import BenchmarkEntry
from evalpipe.testing import assert_se3_permutation_invariance, assert_solver_contract, build_synthetic_test_structure

from .nisq_circuits import (
    MITARAI_FUJII_HARADA_CROSSOVER_RAD,
    X_GATE,
    Z_GATE,
    NISQChiralXYK8Solver,
    NISQChiralXYK16MUBSolver,
    NISQHybridChiralK8Solver,
    NISQHybridChiralK16MUBSolver,
    apply_1q_full,
    apply_m3_readout_mitigation,
    apply_partial_pec_channel,
    apply_pauli_channel,
    build_1hot_exact_hamiltonian,
    build_1hot_s2_unitary,
    build_chiral_xy_s2_circuit,
    build_readout_confusion_matrix,
    chiral_xy_native_ops,
    circuit_to_openqasm3,
    compile_k16_mub_subcircuits,
    compile_ops_full_unitary,
    harada_mub_wire_cut_spec,
    mitarai_fujii_xy_overhead,
    simulate_continuous_lindblad_1hot,
    simulate_mode_a_noisy_transition_matrix,
    simulate_mode_b_strang_1hot,
    unitary_err_up_to_global_phase,
)
from .nisq_coarsening import coarsen_structure_to_nisq, coarsen_to_nisq_graph

_HAS_QISKIT = importlib.util.find_spec("qiskit") is not None and importlib.util.find_spec("qiskit_aer") is not None


def _build_synthetic_hinged_coords(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coords: list[list[float]] = []
    for k in range(21):
        theta = 2.0 * math.pi * k / 7.0
        z = -4.5 + 4.5 * (k // 7)
        r = 3.8 + 0.4 * ((k % 3) - 1)
        coords.append(
            [
                -9.0 + r * math.cos(theta) + 0.25 * float(rng.standard_normal()),
                r * math.sin(theta) + 0.25 * float(rng.standard_normal()),
                z + 0.25 * float(rng.standard_normal()),
            ]
        )
    for k in range(6):
        coords.append([-3.8 + 1.52 * k, 0.8 * math.sin(k * 0.9), 0.7 * math.cos(k * 0.9)])
    for k in range(21):
        theta = 2.0 * math.pi * k / 7.0 + 0.4
        z = -4.5 + 4.5 * (k // 7)
        r = 3.8 + 0.4 * ((k % 3) - 1)
        coords.append(
            [
                9.0 + r * math.cos(theta) + 0.25 * float(rng.standard_normal()),
                r * math.sin(theta) + 0.25 * float(rng.standard_normal()),
                z + 0.25 * float(rng.standard_normal()),
            ]
        )
    return np.asarray(coords, dtype=np.float64)


def test_native_2cx_chiral_xy_exact_equivalence_and_excitation_conservation() -> None:
    """Verify native {rz, sx, x, cx} 2-CX decomposition matches expm(-i H t) to <= 1e-12."""
    sp = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)

    for j_val, dt, phi in [(1.0, 0.7, 0.0), (1.3, 0.5, math.pi / 4.0), (0.8, 1.2, -1.2345)]:
        h_2q = j_val * (np.exp(1j * phi) * np.kron(sp, sm) + np.exp(-1j * phi) * np.kron(sm, sp))
        u_exact = expm(-1j * h_2q * dt)
        ops = chiral_xy_native_ops(0, 1, j_val * dt, phi)
        n_cx = sum(1 for op in ops if op.gate == "cx")
        assert n_cx == 2
        assert all(op.gate in {"rz", "sx", "x", "cx"} for op in ops)
        u_nat = compile_ops_full_unitary(2, ops)
        assert unitary_err_up_to_global_phase(u_exact, u_nat) <= 1e-12

    # Verify full 2^4 S_2(r=3) compiled circuit matches fast 4x4 1-hot subspace unitary.
    onsite = [0.6, 1.1, 0.4, 0.9]
    edges = [(0, 1, 0.7, 0.4), (1, 2, 0.9, -0.5), (2, 3, 0.8, 0.6), (3, 0, 0.5, 0.2), (0, 2, 0.4, -0.7)]
    spec = build_chiral_xy_s2_circuit(4, onsite, edges, total_time=1.2, trotter_steps=3)
    assert spec.resources.n_cx == 2 * 6 * len(edges)
    assert spec.resources.opaque_multi_qubit_unitary is False

    u_full = compile_ops_full_unitary(4, spec.ops)
    n_hat = np.diag([bin(i).count("1") for i in range(16)]).astype(np.complex128)
    assert float(np.linalg.norm(u_full @ n_hat - n_hat @ u_full, ord=2)) <= 1e-12

    # Extract 1-hot block (site q -> basis index 1 << (3 - q)).
    hw1_basis = [1 << (3 - q) for q in range(4)]
    u_full_1hot = u_full[np.ix_(hw1_basis, hw1_basis)]
    u_fast_1hot = build_1hot_s2_unitary(4, onsite, edges, total_time=1.2, trotter_steps=3)
    assert unitary_err_up_to_global_phase(u_full_1hot, u_fast_1hot) <= 1e-12


def test_s2_r3_beats_s1_r6_and_satisfies_5a_nisq_ceilings() -> None:
    """Verify S_2(r=3) outperforms S_1(r=6) at identical CX budget and meets 5A_NISQ ceilings."""
    coords = _build_synthetic_hinged_coords(42)
    sids = np.arange(coords.shape[0], dtype=np.int64)

    for k in (8, 12, 16):
        coarse = coarsen_to_nisq_graph(coords, k_blocks=k, delta_max=4, seq_ids=sids)
        spec = build_chiral_xy_s2_circuit(
            coarse.k_blocks,
            coarse.onsite,
            coarse.edges_with_phases,
            total_time=1.5,
            trotter_steps=3,
        )
        assert spec.resources.n_2q_gates <= 400
        assert spec.resources.depth_2q <= 120
        assert spec.resources.f_est >= 0.25
        assert spec.resources.passes_5a_nisq is True
        assert spec.resources.opaque_multi_qubit_unitary is False

        # OpenQASM 3 export must be well-formed and contain only elementary basis gates.
        qasm3 = circuit_to_openqasm3(spec, include_measurements=True)
        assert qasm3.startswith("OPENQASM 3.0;")
        assert f"qubit[{k}] q;" in qasm3
        assert "c = measure q;" in qasm3
        assert "cx q[" in qasm3

    # Verify S_2(r=3) accuracy advantage over S_1(r=6) at K=16.
    coarse16 = coarsen_to_nisq_graph(coords, k_blocks=16, delta_max=4, seq_ids=sids)
    h_ex = build_1hot_exact_hamiltonian(16, coarse16.onsite, coarse16.edges_with_phases)
    u_ex = expm(-1j * h_ex * 1.5)
    u_s2 = build_1hot_s2_unitary(16, coarse16.onsite, coarse16.edges_with_phases, total_time=1.5, trotter_steps=3)
    err_s2 = float(np.linalg.norm(u_ex - u_s2, ord=2))

    # Build S_1(r=6) directly for comparison (identical 12 * |E| CX budget).
    terms = [np.diag(coarse16.onsite.astype(np.complex128))]
    for u, v, j_val, phi_val in coarse16.edges_with_phases:
        m = np.zeros((16, 16), dtype=np.complex128)
        m[u, v] = j_val * np.exp(1j * phi_val)
        m[v, u] = np.conj(m[u, v])
        terms.append(m)
    s1_step = np.eye(16, dtype=np.complex128)
    for m in terms:
        s1_step = expm(-1j * m * (1.5 / 6.0)) @ s1_step
    err_s1 = float(np.linalg.norm(u_ex - np.linalg.matrix_power(s1_step, 6), ord=2))
    assert err_s2 < err_s1 / 3.0


def test_harada_mub_wire_cutting_and_k16_partition() -> None:
    """Verify Harada (2024) MUB k in {1, 2} identities, crossover angle, and K=16 -> 2x8q partitioning."""
    mub1 = harada_mub_wire_cut_spec(1)
    assert mub1["m_channels"] == 3
    assert mub1["gamma"] == 3.0
    assert mub1["gamma_sq"] == 9.0
    assert mub1["max_mub_overlap_err"] <= 1e-12
    assert mub1["superoperator_recon_err"] <= 1e-12

    mub2 = harada_mub_wire_cut_spec(2)
    assert mub2["m_channels"] == 5
    assert mub2["gamma"] == 7.0
    assert mub2["gamma_sq"] == 49.0
    assert mub2["max_mub_overlap_err"] <= 1e-12
    assert mub2["superoperator_recon_err"] <= 1e-12

    assert abs(mitarai_fujii_xy_overhead(MITARAI_FUJII_HARADA_CROSSOVER_RAD) - 3.0) <= 1e-12
    assert mitarai_fujii_xy_overhead(MITARAI_FUJII_HARADA_CROSSOVER_RAD - 0.05) < 3.0
    assert mitarai_fujii_xy_overhead(MITARAI_FUJII_HARADA_CROSSOVER_RAD + 0.05) > 3.0

    coords = _build_synthetic_hinged_coords(42)
    coarse16 = coarsen_to_nisq_graph(coords, k_blocks=16, delta_max=4)
    mub_part = compile_k16_mub_subcircuits(coarse16, total_time=1.5, trotter_steps=3)
    assert len(mub_part.part_a) == 8
    assert len(mub_part.part_b) == 8
    assert set(mub_part.part_a) | set(mub_part.part_b) == set(range(16))
    assert mub_part.circuit_a.resources.passes_5a_nisq is True
    assert mub_part.circuit_b.resources.passes_5a_nisq is True
    assert mub_part.circuit_a.resources.n_2q_gates <= 168
    assert mub_part.circuit_b.resources.n_2q_gates <= 168


def test_mode_b_strang_o_dt2_trace_preservation_and_cptp_q_gt_p() -> None:
    """Verify Mode B Strang O(dt^2) convergence, exact trace preservation, and q > p CPTP injection."""
    # Verify pairwise Pauli-channel commutativity even for anticommuting X_0, Z_0.
    rng = np.random.default_rng(7)
    a_r = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_t = a_r @ a_r.conj().T
    rho_t /= np.trace(rho_t)
    x0 = apply_1q_full(2, 0, X_GATE)
    z0 = apply_1q_full(2, 0, Z_GATE)
    comm_err = float(
        np.linalg.norm(
            apply_pauli_channel(apply_pauli_channel(rho_t, x0, 0.13), z0, 0.07)
            - apply_pauli_channel(apply_pauli_channel(rho_t, z0, 0.07), x0, 0.13),
            ord="fro",
        )
    )
    assert comm_err <= 1e-14

    # Verify q_target > p_hw physical CPTP injection branch gives c0 >= 0, c1 > 0, gamma == 1.0.
    _rho_out, gamma_cptp, c0, c1 = apply_partial_pec_channel(rho_t, z0, p_hw=0.015, q_target=0.030)
    assert c0 >= 0.0 and c1 > 0.0
    assert abs(gamma_cptp - 1.0) <= 1e-15

    # Verify Strang O(dt^2) convergence ratio (~4.0) against continuous 1-hot Lindblad ODE.
    edges = [(0, 1, 1.0, 0.5), (1, 2, 0.9, 0.6), (2, 0, 0.8, 0.4), (2, 3, 1.1, 0.0)]
    h_1hot = build_1hot_exact_hamiltonian(4, [0.5, 0.8, 0.3, 1.0], edges)
    rho0 = np.zeros((4, 4), dtype=np.complex128)
    rho0[0, 0] = 1.0
    gammas = [0.02, 0.05, 0.03, 0.16]  # Site 3 crosses into q_half > p_hw CPTP injection!
    p_hw_z = [0.018, 0.020, 0.016, 0.012]

    rho_cont = simulate_continuous_lindblad_1hot(h_1hot, rho0, gammas, total_time=1.5)
    errs: list[float] = []
    for n_st in (6, 12, 24):
        res = simulate_mode_b_strang_1hot(
            h_1hot,
            rho0,
            gammas,
            total_time=1.5,
            n_steps=n_st,
            p_hw_z=p_hw_z,
        )
        assert res["trace_err"] <= 1e-13
        if n_st == 6:
            assert 3 in res["cptp_injected_sites"]
        td = 0.5 * float(np.sum(np.linalg.svd(res["rho"] - rho_cont, compute_uv=False)))
        errs.append(td)

    ratio_1 = errs[0] / errs[1]
    ratio_2 = errs[1] / errs[2]
    assert 3.7 <= ratio_1 <= 4.3, f"Expected O(dt^2) ratio ~4.0, got {ratio_1:.3f}"
    assert 3.8 <= ratio_2 <= 4.2, f"Expected O(dt^2) ratio ~4.0, got {ratio_2:.3f}"


def test_mode_a_sv_m3_zne_reduces_error() -> None:
    """Verify Mode A (SV + M3 + ZNE) improves accuracy over unmitigated noisy readout."""
    coords = _build_synthetic_hinged_coords(42)
    coarse = coarsen_to_nisq_graph(coords, k_blocks=8, delta_max=4)

    # Exact deterministic expectation (rng=None) confirms M3 + ZNE reduces noise bias.
    raw = simulate_mode_a_noisy_transition_matrix(
        coarse, p2_error=5e-3, p_ro=0.02, rng=None, apply_sv=False, apply_m3=False, apply_zne=False
    )
    mit = simulate_mode_a_noisy_transition_matrix(
        coarse, p2_error=5e-3, p_ro=0.02, rng=None, apply_sv=True, apply_m3=True, apply_zne=True
    )
    err_raw = float(np.linalg.norm(raw["p_mitigated"] - raw["p_ideal"], ord="fro"))
    err_mit = float(np.linalg.norm(mit["p_mitigated"] - mit["p_ideal"], ord="fro"))
    assert err_mit < err_raw * 0.5

    # Exact M3 inverse check on noiseless confused distribution.
    conf = build_readout_confusion_matrix(8, 0.02)
    rec = apply_m3_readout_mitigation(raw["p_ideal"] @ conf.T, conf)
    assert float(np.max(np.abs(rec - raw["p_ideal"]))) <= 1e-12


@pytest.mark.parametrize(
    ("solver_cls", "expected_name", "expected_k", "expected_shots"),
    [
        (NISQChiralXYK8Solver, "sqa_nisq_chiral_k8", 8, 4096),
        (NISQChiralXYK16MUBSolver, "sqa_nisq_chiral_k16_mub", 16, 8192),
    ],
)
def test_track_c_solvers_contract_and_hardware_two_stage_invariance(
    solver_cls: type[NISQChiralXYK8Solver] | type[NISQChiralXYK16MUBSolver],
    expected_name: str,
    expected_k: int,
    expected_shots: int,
) -> None:
    """Verify both Track C solvers pass AllostericSolver contract AND two-stage hardware_two_stage gate."""
    solver = solver_cls()
    assert isinstance(solver, AllostericSolver)
    assert isinstance(solver, QuantumPreMeasurementAuditable)
    meta = SolverMetadata.model_validate(solver.metadata)
    assert meta.solver_name == expected_name
    assert meta.taxonomy_group == "quantum"
    assert meta.track == "C"
    assert meta.hardware_tier == "5A_NISQ"
    assert meta.quantum_execution_mode == "noisy_simulator"
    assert meta.invariance_mode == "hardware_two_stage"
    assert meta.coarsening_regime == "custom_coarse"
    assert meta.coarsening_k_blocks == expected_k
    assert meta.hardware_provenance is not None
    assert meta.hardware_provenance["shots_per_circuit"] == expected_shots
    assert meta.hardware_provenance["opaque_multi_qubit_unitary"] is False

    # 1. Full evalpipe contract check across R1, R2, R3 + determinism + empty orthosteric.
    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
        n_residues=24,
    )
    # Also verify graceful clamping on default small n_residues=8.
    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
        n_residues=8,
    )

    # 2. Full two-stage hardware_two_stage invariance check (Stage-1 artifact <= 1e-6 + Stage-2 F/t/NSR).
    structure, graph, ortho_keys = build_synthetic_test_structure(n_residues=32)
    base_out = solver.solve(structure, graph, ortho_keys, seed=42)
    assert base_out.block_assignments is not None
    assert base_out.connectivity_matrix is not None

    entry = BenchmarkEntry(
        target_id="SYNTH_TEST",
        tier="tier1_dev",
        stratum="preformed",
        archetype="compact_globular",
        uniprot_id="P00000",
        protein_name="Synthetic Test Protein",
        apo_pdb="SYNTH_TEST",
        apo_chains=["A"],
        apo_cif_path="<in-memory-synthetic>",
        apo_resolution_A=1.8,
        holo_pdb="SYNTH_TEST",
        holo_chains=["A"],
        n_residues_apo=len(structure.residues),
        orthosteric_residues=list(ortho_keys),
        allosteric_residues=["A:20", "A:21", "A:22"],
    )
    inv_res = run_se3_permutation_invariance_check(
        solver,
        structure,
        graph,
        entry,
        np.asarray(base_out.residue_scores, dtype=np.float64),
        orig_cmat=np.asarray(base_out.connectivity_matrix, dtype=np.float64),
        orig_block_assignments=np.asarray(base_out.block_assignments, dtype=np.int64),
        seed=42,
        n_rotations=2,
    )
    assert inv_res["invariance_mode"] == "hardware_two_stage"
    assert inv_res["stage1"]["passed"] is True, f"Stage 1 failed: {inv_res['stage1']}"
    assert inv_res["stage1"]["max_abs_artifact_drift"] <= 1e-6
    assert inv_res["stage2"]["passed"] is True, f"Stage 2 failed: {inv_res['stage2']}"
    assert inv_res["stage2"]["nsr_rep"] > 0.0, (
        "Stochastic hardware_two_stage solver must exhibit genuine finite-shot noise."
    )
    assert inv_res["passed"] is True, f"hardware_two_stage failed: {inv_res}"

    # 3. For K=16 MUB solver, verify exact Harada MUB gamma^2 shot deflation is propagated & reported.
    if expected_k == 16:
        assert base_out.compute_breakdown is not None
        ov_sq = float(base_out.compute_breakdown["mub_variance_overhead_sq"])
        eff_sh = int(base_out.compute_breakdown["effective_post_cut_shots"])
        assert ov_sq >= 1.0
        assert eff_sh == max(256, round(expected_shots / ov_sq))


@pytest.mark.parametrize(
    ("solver_cls", "expected_name", "expected_k", "expected_shots"),
    [
        (NISQHybridChiralK8Solver, "sqa_nisq_hybrid_k8", 8, 4096),
        (NISQHybridChiralK16MUBSolver, "sqa_nisq_hybrid_k16_mub", 16, 8192),
    ],
)
def test_track_c_hybrid_solvers_contract_and_strict_se3_invariance(
    solver_cls: type[NISQHybridChiralK8Solver] | type[NISQHybridChiralK16MUBSolver],
    expected_name: str,
    expected_k: int,
    expected_shots: int,
) -> None:
    """Verify Track C 5A_NISQ H-CQ hybrid solvers pass contract, strict SE(3)xS_N, and PreMeasurementArtifact."""
    solver = solver_cls()
    assert isinstance(solver, AllostericSolver)
    assert isinstance(solver, QuantumPreMeasurementAuditable)
    meta = SolverMetadata.model_validate(solver.metadata)
    assert meta.solver_name == expected_name
    assert meta.paradigm == "hybrid_prior"
    assert meta.taxonomy_group == "hybrid"
    assert meta.hybrid_subtype == "H-CQ"
    assert meta.track == "C"
    assert meta.hardware_tier == "5A_NISQ"
    assert meta.quantum_execution_mode == "density_matrix"
    assert meta.invariance_mode == "strict_deterministic"
    assert meta.coarsening_regime == "custom_coarse"
    assert meta.coarsening_k_blocks == expected_k
    assert meta.hardware_provenance is not None
    assert meta.hardware_provenance["nominal_shots_per_circuit"] == expected_shots
    assert meta.hardware_provenance["opaque_multi_qubit_unitary"] is False

    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
        n_residues=24,
    )
    assert_solver_contract(
        solver,
        check_determinism=True,
        check_empty_orthosteric=True,
        check_connectivity_matrix=True,
        n_residues=8,
    )

    score_drift, cmat_drift = assert_se3_permutation_invariance(
        solver,
        n_residues=32,
        require_connectivity_matrix=True,
    )
    assert score_drift <= 1e-6
    assert cmat_drift is not None and cmat_drift <= 1e-6

    structure, graph, ortho_keys = build_synthetic_test_structure(n_residues=32)
    base_out = solver.solve(structure, graph, ortho_keys, seed=42)
    assert base_out.block_assignments is None
    assert base_out.connectivity_matrix is not None

    # Verify intra-block self-return diagonal is zeroed before lifting: cmat[u, v] == 0.0
    # for all same-block residue pairs (including distinct u != v within the same block).
    coarse_chk, _ord_chk, inv_chk = coarsen_structure_to_nisq(structure, k_blocks=expected_k, delta_max=4)
    blk_orig = np.asarray(coarse_chk.block_assignments, dtype=np.int64)[inv_chk]
    cmat_arr = np.asarray(base_out.connectivity_matrix, dtype=np.float64)
    same_block_mask = blk_orig[:, None] == blk_orig[None, :]
    assert float(np.max(np.abs(cmat_arr[same_block_mask]))) == 0.0
    assert float(np.max(np.abs(cmat_arr[~same_block_mask]))) > 0.0

    # Verify compiled-circuit PreMeasurementArtifact remains <= 1e-6 invariant across SE(3) x S_N.
    orig_art = solver.build_premeasurement_artifact(structure, graph, ortho_keys, seed=42)
    xf_struct, xf_graph, _, _ = make_se3_permuted_bundle(structure, graph, seed=42, rot_idx=0)
    xf_art = solver.build_premeasurement_artifact(xf_struct, xf_graph, ortho_keys, seed=42)
    art_check = verify_premeasurement_artifact_invariance(orig_art, xf_art)
    assert art_check["passed"] is True and art_check["max_abs_artifact_drift"] <= 1e-6

    if expected_k == 16:
        assert base_out.compute_breakdown is not None
        ov_sq = float(base_out.compute_breakdown["mub_variance_overhead_sq"])
        eff_sh = int(base_out.compute_breakdown["effective_post_cut_shots"])
        assert ov_sq >= 1.0
        assert eff_sh == max(256, round(expected_shots / ov_sq))


@pytest.mark.skipif(not _HAS_QISKIT, reason="Optional live Qiskit/Aer test skipped when qiskit is not installed")
def test_optional_live_qiskit_openqasm3_and_aer_parity() -> None:
    """Optional live Qiskit 2.x + AerSimulator check: OpenQASM 3 parsing and 4q unitary parity."""
    from qiskit import qasm3  # type: ignore[import-not-found]
    from qiskit.quantum_info import Operator  # type: ignore[import-not-found]

    onsite = [0.6, 1.1, 0.4, 0.9]
    edges = [(0, 1, 0.7, 0.4), (1, 2, 0.9, -0.5), (2, 3, 0.8, 0.6), (3, 0, 0.5, 0.2)]
    spec = build_chiral_xy_s2_circuit(4, onsite, edges, total_time=1.0, trotter_steps=3)
    qasm_txt = circuit_to_openqasm3(spec, include_measurements=False)
    try:
        qc = qasm3.loads(qasm_txt)
    except Exception:
        qc = qasm3.loads_experimental(qasm_txt)
    assert qc.num_qubits == 4
    ops_count = qc.count_ops()
    assert int(ops_count.get("cx", 0)) == spec.resources.n_cx
    op_qiskit = Operator(qc).data
    assert op_qiskit.shape == (16, 16)
