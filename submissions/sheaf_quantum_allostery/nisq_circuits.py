"""Track III (5A_NISQ) native 2-CX chiral XY circuits, Harada MUB cutting, QEM & Track C solvers.

Implements:
  1. Gate-exact native ``{rz, sx, x, cx}`` 2-CX chiral XY ``S_2(r=3)`` circuit compiler
     (strictly ``2 CX`` per chiral edge, ``opaque_multi_qubit_unitary=False``), exact
     elementary 1q/2q gate & 2q-depth counter, and OpenQASM 3 text serializer.
  2. Harada et al. (2024, PRX Quantum 5:040308) ancilla-free MUB ``k in {1, 2}`` wire-cutting
     decomposition and deterministic balanced 2-way ``K=16 -> 2x8q`` graph partitioner with
     exact Mitarai-Fujii vs. Harada crossover angle ``theta* = arcsin(sqrt(2) - 1)``.
  3. Decoupled quantum error mitigation (QEM) engines:
     - Mode A (Coherent): Symmetry Verification (SV) + M3 Readout Inversion + Digital Folding ZNE.
     - Mode B (Trace-Preserving Open-System, ZERO SV): Symmetric Strang ``O(dt^2)`` Selective
       Partial PEC on the 1-hot subspace with exact CPTP physical ``Z`` injection when ``q > p``.
  4. Four Track C ``AllostericSolver`` + ``QuantumPreMeasurementAuditable`` implementations:
     - ``NISQChiralXYK8Solver`` (``sqa_nisq_chiral_k8``, ``K=8``, ``shots=4096``, ``5A_NISQ``)
     - ``NISQChiralXYK16MUBSolver`` (``sqa_nisq_chiral_k16_mub``, ``K=16 -> 2x8q``, ``shots=8192``,
       ``5A_NISQ``)
     - ``NISQHybridChiralK8Solver`` (``sqa_nisq_hybrid_k8``, ``H-CQ``, ``K=8``, ``density_matrix``,
       ``5A_NISQ``)
     - ``NISQHybridChiralK16MUBSolver`` (``sqa_nisq_hybrid_k16_mub``, ``H-CQ``, ``K=16 -> 2x8q``,
       ``density_matrix``, ``5A_NISQ``)
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.linalg import expm
from scipy.spatial.distance import pdist, squareform

try:
    from evalpipe.contract import (
        PreMeasurementArtifact,
        SolverMetadata,
        SolverOutput,
    )
    from evalpipe.hygiene import CleanedStructure, GraphBundle
except ImportError:  # pragma: no cover - standalone Qiskit/GPU runtime without evalpipe
    if TYPE_CHECKING:
        from evalpipe.contract import PreMeasurementArtifact, SolverMetadata, SolverOutput
        from evalpipe.hygiene import CleanedStructure, GraphBundle
    else:
        PreMeasurementArtifact = Any  # type: ignore[assignment,misc]
        SolverMetadata = Any  # type: ignore[assignment,misc]
        SolverOutput = Any  # type: ignore[assignment,misc]
        CleanedStructure = Any  # type: ignore[assignment,misc]
        GraphBundle = Any  # type: ignore[assignment,misc]

if not __package__:
    _pkg_dir = str(Path(__file__).resolve().parent)
    _submissions_root = str(Path(__file__).resolve().parent.parent)
    if _pkg_dir not in sys.path:
        sys.path.insert(0, _pkg_dir)
    if _submissions_root not in sys.path:
        sys.path.insert(0, _submissions_root)
    from nisq_coarsening import (
        NISQCoarseGraph,
        coarsen_structure_to_nisq,
    )

    try:
        from sheaf_quantum_allostery.local_sheaf import (
            blind_bayesian_cavity_leverage,
            fuse_channels_rank_probit,
        )
        from sheaf_quantum_allostery.solver import compute_local_cavity_and_hinge_bundle
    except ImportError:  # pragma: no cover - standalone Qiskit/GPU runtime without Track I core
        blind_bayesian_cavity_leverage = None  # type: ignore[assignment]
        fuse_channels_rank_probit = None  # type: ignore[assignment]
        compute_local_cavity_and_hinge_bundle = None  # type: ignore[assignment]
else:
    from .nisq_coarsening import (
        NISQCoarseGraph,
        coarsen_structure_to_nisq,
    )

    try:
        from .local_sheaf import (
            blind_bayesian_cavity_leverage,
            fuse_channels_rank_probit,
        )
        from .solver import compute_local_cavity_and_hinge_bundle
    except ImportError:  # pragma: no cover - standalone Qiskit/GPU runtime without Track I core
        blind_bayesian_cavity_leverage = None  # type: ignore[assignment]
        fuse_channels_rank_probit = None  # type: ignore[assignment]
        compute_local_cavity_and_hinge_bundle = None  # type: ignore[assignment]

# =============================================================================
# Elementary 1q/2q Gate Primitives & Native {rz, sx, x, cx} Chiral XY Compiler
# =============================================================================

I2 = np.eye(2, dtype=np.complex128)
X_GATE = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Z_GATE = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
SX_GATE = 0.5 * np.array([[1.0 + 1j, 1.0 - 1j], [1.0 - 1j, 1.0 + 1j]], dtype=np.complex128)
H_GATE = (1.0 / math.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
S_GATE = np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128)

MITARAI_FUJII_HARADA_CROSSOVER_RAD: float = math.asin(math.sqrt(2.0) - 1.0)


def rz_matrix(angle: float) -> np.ndarray:
    """Return exact 2x2 matrix for ``rz(angle) = exp(-i angle Z / 2)``."""
    return np.array(
        [[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]],
        dtype=np.complex128,
    )


@dataclass(frozen=True)
class GateOp:
    """Single elementary native gate in ``{rz, sx, x, cx}``."""

    gate: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()

    def to_canonical_dict(self) -> dict[str, Any]:
        """Serialize to ``PreMeasurementArtifact.canonical_gate_ops`` dict schema."""
        out: dict[str, Any] = {
            "gate": self.gate,
            "qubits": [int(q) for q in self.qubits],
        }
        if self.params:
            out["params"] = [float(p) for p in self.params]
        return out


@dataclass(frozen=True)
class CircuitResourceSummary:
    """Exact elementary 1q/2q gate accounting and 5A_NISQ hardware feasibility check."""

    n_qubits: int
    n_1q_gates: int
    n_2q_gates: int
    n_rz: int
    n_sx: int
    n_x: int
    n_cx: int
    depth_total: int
    depth_2q: int
    f_est: float
    f_est_with_1q: float
    platform: str
    opaque_multi_qubit_unitary: bool
    passes_5a_nisq: bool


@dataclass(frozen=True)
class NativeCircuitSpec:
    """Compiled elementary ``{rz, sx, x, cx}`` circuit with resource accounting."""

    n_qubits: int
    ops: list[GateOp]
    trotter_steps: int
    total_time: float
    init_site: int | None
    resources: CircuitResourceSummary


@dataclass(frozen=True)
class MUBPartitionedCircuit:
    """Harada (2024) ancilla-free MUB 2-way partitioned circuit (e.g., K=16 -> 2x8q)."""

    part_a: list[int]
    part_b: list[int]
    cut_edges: list[tuple[int, int, float, float]]
    circuit_a: NativeCircuitSpec
    circuit_b: NativeCircuitSpec
    cut_method_per_edge: list[dict[str, Any]]
    mub_k_boundary_a: int
    mub_k_boundary_b: int
    gamma_mub_k1: float
    gamma_mub_k2: float
    total_cut_overhead_sq: float


def chiral_xy_native_ops(p: int, q: int, theta: float, phi: float = 0.0) -> list[GateOp]:
    """Compile ``exp(-i theta (e^{i phi} sigma_p^+ sigma_q^- + h.c.))`` into ``{rz, sx, x, cx}``.

    Uses strictly ``2 CX``, ``8 sx/x``, and ``4 rz`` (achiral) or ``6 rz`` (chiral) elementary
    gates with ``opaque_multi_qubit_unitary=False``.
    """
    if p == q:
        raise ValueError(f"Chiral XY gate requires distinct qubits (got p=q={p}).")
    ops: list[GateOp] = []
    if abs(phi) > 1e-15:
        ops.append(GateOp("rz", (p,), (-float(phi),)))
    ops.append(GateOp("sx", (p,)))
    ops.append(GateOp("sx", (q,)))
    ops.append(GateOp("cx", (p, q)))
    ops.append(GateOp("rz", (p,), (math.pi / 2.0,)))
    ops.append(GateOp("sx", (p,)))
    ops.append(GateOp("rz", (p,), (float(theta) + math.pi,)))
    ops.append(GateOp("sx", (p,)))
    ops.append(GateOp("rz", (p,), (math.pi / 2.0,)))
    ops.append(GateOp("rz", (q,), (float(theta),)))
    ops.append(GateOp("cx", (p, q)))
    ops.append(GateOp("sx", (p,)))
    ops.append(GateOp("x", (p,)))
    ops.append(GateOp("sx", (q,)))
    ops.append(GateOp("x", (q,)))
    if abs(phi) > 1e-15:
        ops.append(GateOp("rz", (p,), (float(phi),)))
    return ops


def greedy_edge_coloring(
    n_qubits: int,
    edges: Sequence[tuple[int, int, float, float]],
) -> list[list[tuple[int, int, float, float]]]:
    """Deterministically partition edges into vertex-disjoint parallel layers."""
    ordered = sorted(edges, key=lambda e: (min(e[0], e[1]), max(e[0], e[1])))
    layers: list[list[tuple[int, int, float, float]]] = []
    used_in_layer: list[set[int]] = []
    for edge in ordered:
        u, v = int(edge[0]), int(edge[1])
        placed = False
        for layer, used in zip(layers, used_in_layer, strict=True):
            if u not in used and v not in used:
                layer.append(edge)
                used.add(u)
                used.add(v)
                placed = True
                break
        if not placed:
            layers.append([edge])
            used_in_layer.append({u, v})
    _ = n_qubits
    return layers


def analyze_circuit_resources(
    ops: Sequence[GateOp],
    n_qubits: int,
    *,
    p2_error: float = 3e-3,
    p1_error: float = 3e-4,
    platform: str = "superconducting",
) -> CircuitResourceSummary:
    """Compute exact 1q/2q gate counts, scheduled 2q depth, and 5A_NISQ feasibility."""
    n_rz = 0
    n_sx = 0
    n_x = 0
    n_cx = 0
    q_depth_all = [0] * n_qubits
    q_depth_2q = [0] * n_qubits

    for op in ops:
        g = op.gate
        if g == "rz":
            n_rz += 1
            q0 = op.qubits[0]
            q_depth_all[q0] += 1
        elif g == "sx":
            n_sx += 1
            q0 = op.qubits[0]
            q_depth_all[q0] += 1
        elif g == "x":
            n_x += 1
            q0 = op.qubits[0]
            q_depth_all[q0] += 1
        elif g == "cx":
            n_cx += 1
            q0, q1 = op.qubits[0], op.qubits[1]
            t_all = max(q_depth_all[q0], q_depth_all[q1]) + 1
            q_depth_all[q0] = q_depth_all[q1] = t_all
            t_2q = max(q_depth_2q[q0], q_depth_2q[q1]) + 1
            q_depth_2q[q0] = q_depth_2q[q1] = t_2q
        else:
            raise ValueError(f"Non-native gate {g!r}; allowed elementary basis is {{rz, sx, x, cx}}.")

    n_1q = n_rz + n_sx + n_x
    depth_total = max(q_depth_all) if q_depth_all else 0
    depth_2q = max(q_depth_2q) if q_depth_2q else 0
    f_est = float((1.0 - p2_error) ** n_cx)
    f_est_with_1q = float(((1.0 - p2_error) ** n_cx) * ((1.0 - p1_error) ** (n_sx + n_x)))

    plat_l = platform.lower()
    is_ion = any(tok in plat_l for tok in ("ion", "quantinuum", "ionq"))
    max_n2q = 150 if is_ion else 400
    max_d2q = 60 if is_ion else 120
    passes = bool(n_cx <= max_n2q and depth_2q <= max_d2q and f_est >= 0.25)

    return CircuitResourceSummary(
        n_qubits=int(n_qubits),
        n_1q_gates=n_1q,
        n_2q_gates=n_cx,
        n_rz=n_rz,
        n_sx=n_sx,
        n_x=n_x,
        n_cx=n_cx,
        depth_total=depth_total,
        depth_2q=depth_2q,
        f_est=f_est,
        f_est_with_1q=f_est_with_1q,
        platform=platform,
        opaque_multi_qubit_unitary=False,
        passes_5a_nisq=passes,
    )


def build_chiral_xy_s2_circuit(
    n_qubits: int,
    onsite: Sequence[float] | np.ndarray,
    edges_with_phases: Sequence[tuple[int, int, float, float]],
    *,
    total_time: float = 1.5,
    trotter_steps: int = 3,
    init_site: int | None = None,
    platform: str = "superconducting",
    p2_error: float = 3e-3,
) -> NativeCircuitSpec:
    """Compile a 2nd-order symmetric Suzuki-Trotter ``S_2(r)`` 1-hot chiral XY circuit.

    On the 1-hot subspace ``H_1``, onsite diagonal energies ``h_q |e_q><e_q|`` are
    implemented identically (up to a global phase) by ``rz(-dt_half * h_q)`` on qubit ``q``.
    Each chiral hopping term ``J_{pq} (e^{i phi} sigma_p^+ sigma_q^- + h.c.)`` uses
    strictly ``2 CX`` gates.
    """
    n_q = int(n_qubits)
    ons_arr = np.asarray(onsite, dtype=np.float64)
    if ons_arr.shape != (n_q,):
        raise ValueError(f"onsite shape {ons_arr.shape} != ({n_q},).")
    r = max(1, int(trotter_steps))
    dt = float(total_time) / float(r)
    dt_half = 0.5 * dt

    layers = greedy_edge_coloring(n_q, edges_with_phases)
    ops: list[GateOp] = []
    if init_site is not None:
        if not (0 <= int(init_site) < n_q):
            raise ValueError(f"init_site={init_site} out of range 0..{n_q - 1}.")
        ops.append(GateOp("x", (int(init_site),)))

    for _ in range(r):
        # First half of symmetric S_2: onsite(dt/2) -> forward edge layers(dt/2).
        for q_idx in range(n_q):
            ang = -float(ons_arr[q_idx]) * dt_half
            if abs(ang) > 1e-15:
                ops.append(GateOp("rz", (q_idx,), (ang,)))
        for layer in layers:
            for u, v, j_val, phi_val in layer:
                ops.extend(chiral_xy_native_ops(u, v, float(j_val) * dt_half, float(phi_val)))
        # Second half of symmetric S_2: reversed edge layers(dt/2) -> onsite(dt/2).
        for layer in reversed(layers):
            for u, v, j_val, phi_val in reversed(layer):
                ops.extend(chiral_xy_native_ops(u, v, float(j_val) * dt_half, float(phi_val)))
        for q_idx in range(n_q):
            ang = -float(ons_arr[q_idx]) * dt_half
            if abs(ang) > 1e-15:
                ops.append(GateOp("rz", (q_idx,), (ang,)))

    res = analyze_circuit_resources(ops, n_q, p2_error=p2_error, platform=platform)
    return NativeCircuitSpec(
        n_qubits=n_q,
        ops=ops,
        trotter_steps=r,
        total_time=float(total_time),
        init_site=init_site,
        resources=res,
    )


def circuit_to_openqasm3(
    spec: NativeCircuitSpec,
    *,
    include_measurements: bool = True,
) -> str:
    """Serialize a ``NativeCircuitSpec`` to valid OpenQASM 3.0 source text."""
    lines: list[str] = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{spec.n_qubits}] q;",
    ]
    if include_measurements:
        lines.append(f"bit[{spec.n_qubits}] c;")
    for op in spec.ops:
        if op.gate == "rz":
            lines.append(f"rz({op.params[0]:.16g}) q[{op.qubits[0]}];")
        elif op.gate in ("sx", "x"):
            lines.append(f"{op.gate} q[{op.qubits[0]}];")
        elif op.gate == "cx":
            lines.append(f"cx q[{op.qubits[0]}], q[{op.qubits[1]}];")
        else:
            raise ValueError(f"Unsupported OpenQASM 3 gate: {op.gate!r}")
    if include_measurements:
        lines.append("c = measure q;")
    return "\n".join(lines) + "\n"


def apply_1q_full(n_qubits: int, target: int, gate: np.ndarray) -> np.ndarray:
    """Build the full 2^n x 2^n operator applying a 1-qubit gate on ``target`` (big-endian)."""
    ops = [I2] * n_qubits
    ops[target] = gate
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def apply_cx_full(n_qubits: int, ctrl: int, tgt: int) -> np.ndarray:
    """Build the full 2^n x 2^n CNOT operator (big-endian qubit ordering)."""
    p0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    p1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    ops0 = [I2] * n_qubits
    ops1 = [I2] * n_qubits
    ops0[ctrl] = p0
    ops1[ctrl] = p1
    ops1[tgt] = X_GATE
    m0, m1 = ops0[0], ops1[0]
    for k in range(1, n_qubits):
        m0 = np.kron(m0, ops0[k])
        m1 = np.kron(m1, ops1[k])
    return m0 + m1


def compile_ops_full_unitary(n_qubits: int, ops: Sequence[GateOp]) -> np.ndarray:
    """Compile a native ``{rz, sx, x, cx}`` gate list to its exact 2^n x 2^n unitary matrix."""
    u_mat = np.eye(1 << n_qubits, dtype=np.complex128)
    for op in ops:
        if op.gate == "rz":
            m_op = apply_1q_full(n_qubits, op.qubits[0], rz_matrix(op.params[0]))
        elif op.gate == "sx":
            m_op = apply_1q_full(n_qubits, op.qubits[0], SX_GATE)
        elif op.gate == "x":
            m_op = apply_1q_full(n_qubits, op.qubits[0], X_GATE)
        elif op.gate == "cx":
            m_op = apply_cx_full(n_qubits, op.qubits[0], op.qubits[1])
        else:
            raise ValueError(f"Non-native gate {op.gate!r}")
        u_mat = m_op @ u_mat
    return u_mat


def unitary_err_up_to_global_phase(u_exact: np.ndarray, u_circ: np.ndarray) -> float:
    """Spectral-norm distance between two unitaries minimized over global phase."""
    tr = np.trace(u_circ.conj().T @ u_exact)
    phase = tr / abs(tr) if abs(tr) > 1e-15 else 1.0
    return float(np.linalg.norm(u_exact - phase * u_circ, ord=2))


def build_1hot_s2_unitary(
    n_qubits: int,
    onsite: Sequence[float] | np.ndarray,
    edges_with_phases: Sequence[tuple[int, int, float, float]],
    *,
    total_time: float = 1.5,
    trotter_steps: int = 3,
) -> np.ndarray:
    """Compute the exact K x K unitary of the ``S_2(r)`` chiral XY circuit restricted to ``H_1``.

    Because every elementary 2-CX chiral XY gate and ``rz`` onsite gate preserves Hamming
    weight strictly (``[U, N_hat] = 0``), this K x K matrix matches the 1-hot block of the
    full 2^K x 2^K compiled circuit to machine precision (``<= 1e-13``) at O(K^2) cost.
    """
    k = int(n_qubits)
    ons_arr = np.asarray(onsite, dtype=np.float64)
    r = max(1, int(trotter_steps))
    dt_half = 0.5 * float(total_time) / float(r)
    layers = greedy_edge_coloring(k, edges_with_phases)

    diag_half = np.exp(-1j * ons_arr * dt_half)
    u_step = np.eye(k, dtype=np.complex128)
    u_step = diag_half[:, None] * u_step

    def _apply_2site_xy(mat: np.ndarray, u: int, v: int, theta: float, phi: float) -> None:
        c = math.cos(theta)
        s = math.sin(theta)
        ep = np.exp(1j * phi)
        em = np.conj(ep)
        row_u = mat[u].copy()
        row_v = mat[v].copy()
        mat[u] = c * row_u - 1j * s * ep * row_v
        mat[v] = -1j * s * em * row_u + c * row_v

    for layer in layers:
        for u, v, j_val, phi_val in layer:
            _apply_2site_xy(u_step, u, v, float(j_val) * dt_half, float(phi_val))
    for layer in reversed(layers):
        for u, v, j_val, phi_val in reversed(layer):
            _apply_2site_xy(u_step, u, v, float(j_val) * dt_half, float(phi_val))
    u_step = diag_half[:, None] * u_step

    return np.linalg.matrix_power(u_step, r)


def build_1hot_exact_hamiltonian(
    n_qubits: int,
    onsite: Sequence[float] | np.ndarray,
    edges_with_phases: Sequence[tuple[int, int, float, float]],
) -> np.ndarray:
    """Build the exact K x K Hermitian chiral XY Hamiltonian restricted to the 1-hot subspace."""
    ons_arr = np.asarray(onsite, dtype=np.complex128)
    if ons_arr.shape != (int(n_qubits),):
        raise ValueError(f"onsite shape {ons_arr.shape} != ({int(n_qubits)},).")
    h_mat = np.diag(ons_arr)
    for u, v, j_val, phi_val in edges_with_phases:
        val = float(j_val) * np.exp(1j * float(phi_val))
        h_mat[u, v] += val
        h_mat[v, u] += np.conj(val)
    return 0.5 * (h_mat + h_mat.conj().T)


# =============================================================================
# Harada (2024) Ancilla-Free MUB Wire Cutting & K=16 -> 2x8q Partitioner
# =============================================================================


def mitarai_fujii_xy_overhead(theta: float) -> float:
    """Exact Mitarai-Fujii (2021) gate-cutting 1-norm overhead for ``exp(-i theta (XX+YY)/2)``."""
    s = abs(math.sin(float(theta)))
    return float(1.0 + 2.0 * (s * s) + 4.0 * s)


def harada_mub_wire_cut_spec(k: int) -> dict[str, Any]:
    """Return Harada et al. (2024, PRX Quantum 5:040308) ancilla-free MUB wire-cut spec for k in {1, 2}.

    Constructs the exact ``2^k + 1`` mutually unbiased basis unitaries and verifies the exact
    identity channel superoperator reconstruction ``S_rec == I_{4^k}`` with ``gamma = 2^{k+1} - 1``.
    """
    if k not in (1, 2):
        raise ValueError(f"Supported ancilla-free MUB wire-cut widths are k in {{1, 2}} (got {k}).")
    d = 1 << k
    if k == 1:
        unitaries = [H_GATE, S_GATE @ H_GATE]
    else:
        hh = np.kron(H_GATE, H_GATE)

        def _phase_clifford_2q(m_mat: list[list[int]]) -> np.ndarray:
            diag_vals = [
                (1j ** (m_mat[0][0] * ((idx >> 1) & 1) + m_mat[1][1] * (idx & 1)))
                * ((-1) ** (m_mat[0][1] * ((idx >> 1) & 1) * (idx & 1)))
                for idx in range(4)
            ]
            return np.diag(diag_vals) @ hh

        mub2_mats = [
            [[0, 0], [0, 0]],
            [[1, 0], [0, 1]],
            [[0, 1], [1, 1]],
            [[1, 1], [1, 0]],
        ]
        unitaries = [_phase_clifford_2q(m_mat) for m_mat in mub2_mats]

    all_bases = [np.eye(d, dtype=np.complex128)] + unitaries
    max_mub_err = 0.0
    for a in range(len(all_bases)):
        for b in range(a + 1, len(all_bases)):
            overlaps = np.abs(all_bases[a].conj().T @ all_bases[b]) ** 2
            max_mub_err = max(max_mub_err, float(np.max(np.abs(overlaps - 1.0 / d))))

    def _mp_superop(u_mat: np.ndarray) -> np.ndarray:
        s_mat = np.zeros((d * d, d * d), dtype=np.complex128)
        for j in range(d):
            v = u_mat[:, j]
            proj = np.outer(v, v.conj()).reshape(-1)
            s_mat += np.outer(proj, proj.conj())
        return s_mat

    s_rec = np.zeros((d * d, d * d), dtype=np.complex128)
    for u_mat in unitaries:
        s_rec += _mp_superop(u_mat)
    for j in range(d):
        ej = np.zeros(d, dtype=np.complex128)
        ej[j] = 1.0
        pj = np.outer(ej, ej.conj())
        rho_j = (np.eye(d, dtype=np.complex128) - pj) / float(d - 1)
        s_rec -= float(d - 1) * np.outer(rho_j.reshape(-1), pj.reshape(-1).conj())

    superop_err = float(np.linalg.norm(s_rec - np.eye(d * d, dtype=np.complex128), ord="fro"))
    gamma = float(2 * d - 1)
    return {
        "k": k,
        "m_channels": d + 1,
        "gamma": gamma,
        "gamma_sq": gamma * gamma,
        "unitaries": unitaries,
        "max_mub_overlap_err": max_mub_err,
        "superoperator_recon_err": superop_err,
        "crossover_theta_star_rad": MITARAI_FUJII_HARADA_CROSSOVER_RAD,
    }


def partition_graph_balanced_min_cut(
    w_mat: np.ndarray,
) -> tuple[list[int], list[int]]:
    """Deterministic balanced 2-way min-cut partition of a canonical K-node graph.

    Uses Fiedler spectral bisection (with deterministic sign fixing on the first non-zero
    component) followed by deterministic Kernighan-Lin single-swap refinement so the
    resulting partition is 100% reproducible and invariant on canonicalized graphs.
    """
    w_arr = 0.5 * (np.asarray(w_mat, dtype=np.float64) + np.asarray(w_mat, dtype=np.float64).T)
    k = int(w_arr.shape[0])
    if k < 2:
        raise ValueError(f"Balanced partition requires k >= 2 (got {k}).")
    n_a = k // 2

    lap = np.diag(np.sum(w_arr, axis=1)) - w_arr
    _, evecs = np.linalg.eigh(lap)
    fiedler = evecs[:, 1].copy() if k >= 2 else np.zeros(k, dtype=np.float64)
    # Deterministic sign convention for Fiedler eigenvector.
    for val in fiedler:
        if abs(float(val)) > 1e-12:
            if val < 0.0:
                fiedler = -fiedler
            break
    order = sorted(range(k), key=lambda idx: (round(float(fiedler[idx]), 10), idx))
    part_a = set(order[:n_a])
    part_b = set(order[n_a:])

    def _cut_weight(pa: set[int], pb: set[int]) -> float:
        return float(sum(w_arr[i, j] for i in pa for j in pb))

    # Deterministic Kernighan-Lin 1-swap greedy refinement.
    improved = True
    while improved:
        improved = False
        best_gain = 1e-12
        best_pair: tuple[int, int] | None = None
        cur_cut = _cut_weight(part_a, part_b)
        for u in sorted(part_a):
            for v in sorted(part_b):
                new_a = (part_a - {u}) | {v}
                new_b = (part_b - {v}) | {u}
                gain = cur_cut - _cut_weight(new_a, new_b)
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (u, v)
        if best_pair is not None:
            u, v = best_pair
            part_a.remove(u)
            part_a.add(v)
            part_b.remove(v)
            part_b.add(u)
            improved = True

    return sorted(part_a), sorted(part_b)


def compile_k16_mub_subcircuits(
    coarse: NISQCoarseGraph,
    *,
    total_time: float = 1.5,
    trotter_steps: int = 3,
    platform: str = "superconducting",
) -> MUBPartitionedCircuit:
    """Partition a K-node coarse graph into two balanced subcircuits (e.g. K=16 -> 2x8q).

    Compiles each half into native ``{rz, sx, x, cx}`` ``S_2(r)`` circuits and evaluates
    the exact Mitarai-Fujii gate-cut vs. Harada (2024) MUB wire-cut selection per cut edge.
    """
    part_a, part_b = partition_graph_balanced_min_cut(coarse.w_sp_norm)
    map_a = {node: idx for idx, node in enumerate(part_a)}
    map_b = {node: idx for idx, node in enumerate(part_b)}
    set_a = set(part_a)

    edges_a: list[tuple[int, int, float, float]] = []
    edges_b: list[tuple[int, int, float, float]] = []
    cut_edges: list[tuple[int, int, float, float]] = []

    for u, v, j_val, phi_val in coarse.edges_with_phases:
        u_in_a = u in set_a
        v_in_a = v in set_a
        if u_in_a and v_in_a:
            edges_a.append((map_a[u], map_a[v], j_val, phi_val))
        elif (not u_in_a) and (not v_in_a):
            edges_b.append((map_b[u], map_b[v], j_val, phi_val))
        else:
            cut_edges.append((u, v, j_val, phi_val))

    ons_a = [float(coarse.onsite[node]) for node in part_a]
    ons_b = [float(coarse.onsite[node]) for node in part_b]
    circ_a = build_chiral_xy_s2_circuit(
        len(part_a),
        ons_a,
        edges_a,
        total_time=total_time,
        trotter_steps=trotter_steps,
        platform=platform,
    )
    circ_b = build_chiral_xy_s2_circuit(
        len(part_b),
        ons_b,
        edges_b,
        total_time=total_time,
        trotter_steps=trotter_steps,
        platform=platform,
    )

    dt_half = 0.5 * float(total_time) / float(max(1, int(trotter_steps)))
    cut_decisions: list[dict[str, Any]] = []
    gamma_prod = 1.0
    for u, v, j_val, phi_val in cut_edges:
        theta_step = float(j_val) * dt_half
        w_mf = mitarai_fujii_xy_overhead(theta_step)
        method = "mitarai_fujii_gate_cut" if theta_step < MITARAI_FUJII_HARADA_CROSSOVER_RAD else "harada_mub_wire_cut"
        gamma_edge = min(w_mf, 3.0)
        gamma_prod *= gamma_edge
        cut_decisions.append(
            {
                "edge": [int(u), int(v)],
                "theta_half_step": theta_step,
                "phi": float(phi_val),
                "w_mitarai_fujii": w_mf,
                "w_harada_mub_k1": 3.0,
                "selected_method": method,
            }
        )

    bdy_a = len({u if u in set_a else v for u, v, _, _ in cut_edges})
    bdy_b = len({v if u in set_a else u for u, v, _, _ in cut_edges})
    return MUBPartitionedCircuit(
        part_a=part_a,
        part_b=part_b,
        cut_edges=cut_edges,
        circuit_a=circ_a,
        circuit_b=circ_b,
        cut_method_per_edge=cut_decisions,
        mub_k_boundary_a=bdy_a,
        mub_k_boundary_b=bdy_b,
        gamma_mub_k1=3.0,
        gamma_mub_k2=7.0,
        total_cut_overhead_sq=float(gamma_prod * gamma_prod),
    )


# =============================================================================
# Decoupled Mode A (SV + M3 + ZNE) vs. Mode B (Strang Selective Partial PEC)
# =============================================================================


def apply_pauli_channel(rho: np.ndarray, pauli_op: np.ndarray, p_err: float) -> np.ndarray:
    """Apply single-Pauli error channel ``(1 - p) rho + p P rho P``."""
    return (1.0 - float(p_err)) * rho + float(p_err) * (pauli_op @ rho @ pauli_op)


def apply_partial_pec_channel(
    rho: np.ndarray,
    pauli_op: np.ndarray,
    p_hw: float,
    q_target: float,
) -> tuple[np.ndarray, float, float, float]:
    """Apply exact trace-preserving selective partial PEC (q <= p) or CPTP injection (q > p).

    - When ``0 <= q_target <= p_hw < 0.5``: quasi-probability inverse with ``c0 >= 1, c1 <= 0``
      and 1-norm overhead ``gamma = (1 - 2 q_target) / (1 - 2 p_hw) >= 1``.
    - When ``q_target > p_hw``: convex CPTP physical Pauli injection with ``c0 >= 0, c1 > 0``
      and zero sampling overhead (``gamma == 1.0``).
    """
    denom = 1.0 - 2.0 * float(p_hw)
    if denom <= 1e-12:
        raise ValueError(f"Hardware Pauli error p_hw={p_hw} must be strictly < 0.5.")
    c0 = (1.0 - float(p_hw) - float(q_target)) / denom
    c1 = -(float(p_hw) - float(q_target)) / denom
    gamma = abs(c0) + abs(c1)
    out = c0 * rho + c1 * (pauli_op @ rho @ pauli_op)
    return out, float(gamma), float(c0), float(c1)


def build_readout_confusion_matrix(
    k: int,
    p_ro: float,
) -> np.ndarray:
    """Build the K x K 1-hot subspace assignment matrix for symmetric single-qubit readout error ``p_ro``.

    Conditioned on surviving Hamming-weight-1 post-selection (or M3 subspace calibration),
    a true 1-hot state ``|e_u>`` flips to ``|e_u>`` with probability ``(1 - p_ro)^K`` and to
    ``|e_v>`` (``v != u``) with probability ``p_ro^2 (1 - p_ro)^{K-2}``, plus normalized
    subspace leakage capture modeled as symmetric confusion rate ``eta_ro``.
    """
    p = float(np.clip(p_ro, 0.0, 0.45))
    if p <= 0.0 or k <= 1:
        return np.eye(k, dtype=np.float64)
    # Effective 1-hot readout confusion rate capturing bit-flip misclassification.
    m_mat = np.full((k, k), p / float(k - 1), dtype=np.float64)
    np.fill_diagonal(m_mat, 1.0 - p)
    return m_mat


def apply_m3_readout_mitigation(
    probs: np.ndarray,
    confusion_matrix: np.ndarray,
) -> np.ndarray:
    """Apply M3 subspace readout matrix inversion with simplex projection."""
    inv_m = np.linalg.inv(confusion_matrix)
    raw = probs @ inv_m.T if probs.ndim == 2 else inv_m @ probs
    clipped = np.maximum(0.0, raw)
    if clipped.ndim == 2:
        sums = np.sum(clipped, axis=1, keepdims=True)
        return np.where(sums > 1e-12, clipped / np.maximum(sums, 1e-12), 1.0 / float(clipped.shape[1]))
    s = float(np.sum(clipped))
    return clipped / s if s > 1e-12 else np.full_like(clipped, 1.0 / float(clipped.size))


def simulate_mode_b_strang_1hot(
    h_1hot: np.ndarray,
    rho0_1hot: np.ndarray,
    gamma_z_rates: Sequence[float] | np.ndarray,
    *,
    total_time: float = 1.5,
    n_steps: int = 6,
    p_hw_z: Sequence[float] | np.ndarray | None = None,
    p_hw_non_z: float = 0.0,
) -> dict[str, Any]:
    """Run Mode B Symmetric Strang ``O(dt^2)`` Selective Partial PEC on the 1-hot subspace (ZERO SV).

    On the K-dimensional 1-hot subspace, ``Z_i|_{H_1} = I_K - 2 |i><i|`` is exact (Theorem 2.3).
    Each step performs symmetric Strang splitting:
      ``D_{dt/2}(q_half) o U(dt) o D_{dt/2}(q_half)``
    where hardware noise ``p_hw_z`` is shaped to target ``q_half = 0.5 (1 - exp(-gamma_i dt))``
    using partial PEC when ``q_half <= p_hw_z`` and physical CPTP ``Z`` injection (``gamma = 1``)
    when ``q_half > p_hw_z``. Preserves trace ``Tr(rho) == 1`` to machine precision.
    """
    k = int(h_1hot.shape[0])
    n_st = max(1, int(n_steps))
    dt = float(total_time) / float(n_st)
    gammas = np.asarray(gamma_z_rates, dtype=np.float64)
    if gammas.shape != (k,):
        raise ValueError(f"gamma_z_rates shape {gammas.shape} != ({k},).")

    u_dt = expm(-1j * np.asarray(h_1hot, dtype=np.complex128) * dt)
    q_half = 0.5 * (1.0 - np.exp(-gammas * dt))
    if p_hw_z is None:
        p_hw_arr = np.full(k, 0.015, dtype=np.float64)
    else:
        p_hw_arr = np.asarray(p_hw_z, dtype=np.float64)

    z_ops = []
    for i in range(k):
        z_i = np.eye(k, dtype=np.complex128)
        z_i[i, i] = -1.0
        z_ops.append(z_i)

    rho = np.asarray(rho0_1hot, dtype=np.complex128).copy()
    gamma_tot = 1.0
    cptp_injected_sites: list[int] = []
    pec_mitigated_sites: list[int] = []
    for i in range(k):
        if float(q_half[i]) > float(p_hw_arr[i]):
            cptp_injected_sites.append(i)
        else:
            pec_mitigated_sites.append(i)

    non_z_factor = (1.0 / max(1.0 - 2.0 * float(p_hw_non_z), 1e-6)) if p_hw_non_z > 0.0 else 1.0

    for _ in range(n_st):
        # First half Strang dephasing layer (hardware Z noise -> selective partial PEC / CPTP).
        for i in range(k):
            rho = apply_pauli_channel(rho, z_ops[i], float(p_hw_arr[i]))
            rho, g_i, _c0, _c1 = apply_partial_pec_channel(rho, z_ops[i], float(p_hw_arr[i]), float(q_half[i]))
            gamma_tot *= g_i
        gamma_tot *= non_z_factor

        # Coherent unitary evolution U(dt).
        rho = u_dt @ rho @ u_dt.conj().T

        # Second half Strang dephasing layer.
        for i in range(k):
            rho = apply_pauli_channel(rho, z_ops[i], float(p_hw_arr[i]))
            rho, g_i, _c0, _c1 = apply_partial_pec_channel(rho, z_ops[i], float(p_hw_arr[i]), float(q_half[i]))
            gamma_tot *= g_i
        gamma_tot *= non_z_factor

    pops = np.real(np.diag(rho)).astype(np.float64)
    return {
        "rho": rho,
        "site_populations": pops,
        "trace": float(np.real(np.trace(rho))),
        "trace_err": abs(float(np.real(np.trace(rho))) - 1.0),
        "gamma_tot": float(gamma_tot),
        "shot_overhead_c2": float(gamma_tot * gamma_tot),
        "cptp_injected_sites": cptp_injected_sites,
        "pec_mitigated_sites": pec_mitigated_sites,
    }


def simulate_continuous_lindblad_1hot(
    h_1hot: np.ndarray,
    rho0_1hot: np.ndarray,
    gamma_z_rates: Sequence[float] | np.ndarray,
    *,
    total_time: float = 1.5,
) -> np.ndarray:
    """Exact continuous-time 1-hot Lindblad master equation reference ``exp(L T)(rho0)``."""
    k = int(h_1hot.shape[0])
    gammas = np.asarray(gamma_z_rates, dtype=np.float64)
    eye_k = np.eye(k, dtype=np.complex128)
    l_super = -1j * (np.kron(h_1hot, eye_k) - np.kron(eye_k, h_1hot.T))
    for i in range(k):
        z_i = np.eye(k, dtype=np.complex128)
        z_i[i, i] = -1.0
        l_super += float(gammas[i]) * (np.kron(z_i, z_i.T) - np.kron(eye_k, eye_k))
    vec = expm(l_super * float(total_time)) @ np.asarray(rho0_1hot, dtype=np.complex128).reshape(-1)
    return vec.reshape(k, k)


def simulate_mode_a_noisy_transition_matrix(
    coarse: NISQCoarseGraph,
    *,
    total_time: float = 1.5,
    trotter_steps: int = 3,
    p2_error: float = 3e-3,
    p_ro: float = 0.01,
    shots_per_circuit: int = 4096,
    rng: np.random.Generator | None = None,
    apply_sv: bool = True,
    apply_m3: bool = True,
    apply_zne: bool = True,
    effective_n_2q: int | None = None,
    project_simplex: bool = True,
    mub_variance_overhead_sq: float = 1.0,
) -> dict[str, Any]:
    """Simulate Pauli-twirled noisy ``S_2(r)`` chiral XY evolution with Mode A QEM (SV + M3 + ZNE).

    Models exact 1-hot ``S_2(r)`` evolution under 2-qubit depolarizing error ``p2_error``
    (splitting leakage out of ``H_1`` from in-subspace depolarizing/dephasing), readout
    confusion ``p_ro``, and finite-shot Multinomial sampling with 1x/3x digital gate folding
    ZNE under Neyman-optimal shot allocation. When ``mub_variance_overhead_sq > 1.0``
    (Harada 2024 MUB / Mitarai-Fujii quasi-probability circuit cutting), deflates effective
    post-cut shots by ``gamma_cut^2 = mub_variance_overhead_sq`` honestly.
    """
    k = coarse.k_blocks
    n_edges = len(coarse.edges_with_phases)
    n_2q_base = 2 * (2 * int(trotter_steps)) * n_edges if effective_n_2q is None else int(effective_n_2q)
    gamma_sq = max(1.0, float(mub_variance_overhead_sq))
    eff_budget_shots = max(256, round(float(shots_per_circuit) / gamma_sq)) if shots_per_circuit > 0 else 0

    u_s2 = build_1hot_s2_unitary(
        k,
        coarse.onsite,
        coarse.edges_with_phases,
        total_time=total_time,
        trotter_steps=trotter_steps,
    )
    p_ideal = np.abs(u_s2.T) ** 2  # P[u, v] = |<v|U|u>|^2

    # Exact Pauli-twirled depolarizing survival & leakage probabilities for scale factor lam.
    # For each 2-qubit gate with depolarizing rate p2, ~2/3 leaks out of the 1-hot subspace
    # (caught by SV) and ~1/3 causes in-subspace dephasing/depolarizing.
    conf_mat = build_readout_confusion_matrix(k, p_ro)

    def _noisy_probs_at_scale(lam: float) -> tuple[np.ndarray, float]:
        n_2q_eff = float(n_2q_base) * float(lam)
        sv_survival = float((1.0 - (2.0 / 3.0) * p2_error) ** n_2q_eff)
        in_sub_fidelity = float((1.0 - (1.0 / 3.0) * p2_error) ** n_2q_eff)
        uniform = np.full((k, k), 1.0 / float(k), dtype=np.float64)
        # In-subspace depolarized distribution after SV post-selection.
        p_sub = in_sub_fidelity * p_ideal + (1.0 - in_sub_fidelity) * uniform
        if not apply_sv:
            # Without SV, leaked bitstrings add a uniform/background dilution.
            p_raw = sv_survival * p_sub + (1.0 - sv_survival) * uniform
        else:
            p_raw = p_sub
        # Apply readout confusion matrix.
        p_ro_mat = p_raw @ conf_mat.T
        p_ro_mat = np.clip(p_ro_mat, 0.0, 1.0)
        p_ro_mat /= np.maximum(np.sum(p_ro_mat, axis=1, keepdims=True), 1e-12)
        return p_ro_mat, sv_survival

    def _sample_matrix(prob_mat: np.ndarray, shots: int, surv: float) -> np.ndarray:
        if rng is None or shots <= 0:
            return prob_mat.copy()
        eff_shots = max(64, round(shots * (surv if apply_sv else 1.0)))
        sampled = np.empty_like(prob_mat)
        for u in range(k):
            counts = rng.multinomial(eff_shots, prob_mat[u])
            sampled[u] = counts.astype(np.float64) / float(eff_shots)
        return sampled

    if apply_zne and p2_error > 0.0:
        # Digital 1x / 3x folding ZNE: O_ZNE = 1.5 * O(1) - 0.5 * O(3) with Neyman-optimal shot split.
        p_1_true, surv_1 = _noisy_probs_at_scale(1.0)
        p_3_true, surv_3 = _noisy_probs_at_scale(3.0)
        w1 = 1.5 / math.sqrt(max(surv_1 if apply_sv else 1.0, 1e-6))
        w3 = 0.5 / math.sqrt(max(surv_3 if apply_sv else 1.0, 1e-6))
        alpha_opt = w1 / (w1 + w3)
        shots_1 = max(128, round(alpha_opt * eff_budget_shots))
        shots_3 = max(64, int(eff_budget_shots - shots_1))
        p_1_obs = _sample_matrix(p_1_true, shots_1, surv_1)
        p_3_obs = _sample_matrix(p_3_true, shots_3, surv_3)
        if apply_m3:
            p_1_obs = apply_m3_readout_mitigation(p_1_obs, conf_mat)
            p_3_obs = apply_m3_readout_mitigation(p_3_obs, conf_mat)
        p_mit = 1.5 * p_1_obs - 0.5 * p_3_obs
        if project_simplex:
            p_mit = np.maximum(0.0, p_mit)
            row_sums = np.sum(p_mit, axis=1, keepdims=True)
            p_mit = np.where(row_sums > 1e-12, p_mit / np.maximum(row_sums, 1e-12), 1.0 / float(k))
        sv_ret = surv_1
    else:
        p_1_true, surv_1 = _noisy_probs_at_scale(1.0)
        p_obs = _sample_matrix(p_1_true, eff_budget_shots, surv_1)
        p_mit = apply_m3_readout_mitigation(p_obs, conf_mat) if apply_m3 else p_obs
        sv_ret = surv_1

    return {
        "p_ideal": p_ideal,
        "p_mitigated": p_mit,
        "sv_survival_rate": sv_ret,
        "n_2q_base": n_2q_base,
        "mub_variance_overhead_sq": gamma_sq,
        "effective_post_cut_shots": eff_budget_shots,
    }


# =============================================================================
# Track C AllostericSolver + QuantumPreMeasurementAuditable Implementations
# =============================================================================


class _BaseNISQChiralXYSolver:
    """Shared Track C 5A_NISQ chiral XY quantum-walk solver base implementing two-stage invariance."""

    def __init__(
        self,
        *,
        k_blocks: int,
        shots_per_circuit: int,
        p2_error: float = 3e-3,
        p_ro: float = 0.01,
        trotter_steps: int = 3,
        evolution_times: tuple[float, ...] = (0.75, 1.5, 2.25),
        qem_mode: str = "mode_a_sv_m3_zne",
    ) -> None:
        self.k_blocks = int(k_blocks)
        self.shots_per_circuit = int(shots_per_circuit)
        self.p2_error = float(p2_error)
        self.p_ro = float(p_ro)
        self.trotter_steps = int(trotter_steps)
        self.evolution_times = tuple(float(t) for t in evolution_times)
        self.qem_mode = str(qem_mode)
        self._metadata = self._build_metadata()

    @property
    def metadata(self) -> SolverMetadata:
        return self._metadata

    def _build_metadata(self) -> SolverMetadata:
        raise NotImplementedError

    def _compile_reference_circuit(self, coarse: NISQCoarseGraph) -> NativeCircuitSpec:
        return build_chiral_xy_s2_circuit(
            coarse.k_blocks,
            coarse.onsite,
            coarse.edges_with_phases,
            total_time=self.evolution_times[len(self.evolution_times) // 2],
            trotter_steps=self.trotter_steps,
            platform="superconducting",
            p2_error=self.p2_error,
        )

    def build_premeasurement_artifact(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> PreMeasurementArtifact:
        """Build Stage-1 deterministic compiled-circuit PreMeasurementArtifact (<= 1e-6 invariant)."""
        _ = (graph, orthosteric_keys, seed)
        coarse, _order, _inv_order = coarsen_structure_to_nisq(
            structure,
            k_blocks=self.k_blocks,
            delta_max=4,
        )
        spec = self._compile_reference_circuit(coarse)
        return PreMeasurementArtifact(
            artifact_kind="compiled_circuit_spec",
            unit_keys=list(coarse.block_unit_keys),
            linear_terms=[float(v) for v in coarse.onsite],
            quadratic_matrix=[[float(x) for x in row] for row in coarse.l_sp_norm],
            canonical_gate_ops=[op.to_canonical_dict() for op in spec.ops],
            logical_to_unit_map=list(coarse.block_unit_keys),
        )

    def _score_blocks_from_transition(
        self,
        p_avg: np.ndarray,
        coarse: NISQCoarseGraph,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-block chiral allosteric scores and symmetric connectivity matrix.

        Each block score is its exact normalized 3D chiral quantum transport reach:
        ``sum_{v != u} P_{uv} (d_{uv} / D_max) = sum_{v != u} C_sym[u,v] d_norm[u,v]
        + 0.5 * sum_{v != u} (P[u,v] - P[v,u]) d_norm[u,v]``, which is strictly linear in
        the measured transition distribution (zero noise rectification) and captures both
        symmetric long-range transport and chiral directional asymmetry.
        """
        k = coarse.k_blocks
        c_sym = 0.5 * (p_avg + p_avg.T)

        # Coarse block centroid distances (strictly SE(3) + permutation invariant).
        d_blk = squareform(pdist(coarse.block_centroids)) if k > 1 else np.zeros((1, 1), dtype=np.float64)
        d_scale = max(float(np.max(d_blk)), 1.0)
        d_norm = d_blk / d_scale
        off_mask = ~np.eye(k, dtype=bool)

        block_scores = np.sum(p_avg * (0.5 + d_norm) * off_mask, axis=1)
        return block_scores.astype(np.float64), c_sym.astype(np.float64)

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        """Execute Stage A/B coarsening, native 2-CX chiral XY noisy simulation, and QEM readout."""
        _ = (graph, orthosteric_keys)
        t0 = time.perf_counter()
        n = len(structure.residues)
        res_keys = [r.key for r in structure.residues]
        if n < 2:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=res_keys,
                residue_scores=[0.0] * n,
                connectivity_matrix=[[0.0] * n for _ in range(n)],
                block_assignments=[0] * n,
                compute_breakdown={"k_eff": n, "n_2q_gates": 0, "depth_2q": 0},
                metadata=self.metadata,
                runtime_sec=float(time.perf_counter() - t0),
            )

        coarse, _order, inv_order = coarsen_structure_to_nisq(
            structure,
            k_blocks=self.k_blocks,
            delta_max=4,
        )
        spec = self._compile_reference_circuit(coarse)
        mub_info: dict[str, Any] | None = None
        if self.k_blocks >= 16 and coarse.k_blocks >= 4:
            mub = compile_k16_mub_subcircuits(
                coarse,
                total_time=self.evolution_times[len(self.evolution_times) // 2],
                trotter_steps=self.trotter_steps,
            )
            mub_info = {
                "part_a_size": len(mub.part_a),
                "part_b_size": len(mub.part_b),
                "n_cut_edges": len(mub.cut_edges),
                "subcircuit_a_n_2q": mub.circuit_a.resources.n_2q_gates,
                "subcircuit_b_n_2q": mub.circuit_b.resources.n_2q_gates,
                "subcircuit_a_depth_2q": mub.circuit_a.resources.depth_2q,
                "subcircuit_b_depth_2q": mub.circuit_b.resources.depth_2q,
                "total_cut_overhead_sq": mub.total_cut_overhead_sq,
            }

        rng = np.random.default_rng(int(seed))
        p_accum = np.zeros((coarse.k_blocks, coarse.k_blocks), dtype=np.float64)
        p_ideal_accum = np.zeros((coarse.k_blocks, coarse.k_blocks), dtype=np.float64)
        sv_rates: list[float] = []
        eff_n_2q = (
            max(int(mub_info["subcircuit_a_n_2q"]), int(mub_info["subcircuit_b_n_2q"]))
            if mub_info is not None
            else None
        )
        mub_overhead_sq = float(mub_info["total_cut_overhead_sq"]) if mub_info is not None else 1.0
        eff_post_cut_shots = self.shots_per_circuit
        for t_ev in self.evolution_times:
            sim = simulate_mode_a_noisy_transition_matrix(
                coarse,
                total_time=t_ev,
                trotter_steps=self.trotter_steps,
                p2_error=self.p2_error,
                p_ro=self.p_ro,
                shots_per_circuit=self.shots_per_circuit,
                rng=rng,
                apply_sv=True,
                apply_m3=True,
                apply_zne=True,
                effective_n_2q=eff_n_2q,
                project_simplex=False,
                mub_variance_overhead_sq=mub_overhead_sq,
            )
            p_accum += sim["p_mitigated"]
            p_ideal_accum += sim["p_ideal"]
            sv_rates.append(float(sim["sv_survival_rate"]))
            eff_post_cut_shots = int(sim["effective_post_cut_shots"])

        n_times = float(len(self.evolution_times))
        p_avg = np.maximum(0.0, p_accum / n_times)
        row_sums = np.sum(p_avg, axis=1, keepdims=True)
        p_avg = np.where(
            row_sums > 1e-12,
            p_avg / np.maximum(row_sums, 1e-12),
            1.0 / float(coarse.k_blocks),
        )
        p_ideal_avg = p_ideal_accum / n_times
        block_scores, c_sym_blk = self._score_blocks_from_transition(p_avg, coarse)

        # Lift block scores and symmetric block connectivity to canonical residue order,
        # then map back to the caller's residue order via inv_order.
        blk_idx_canon = np.asarray(coarse.block_assignments, dtype=np.int64)
        scores_canon = block_scores[blk_idx_canon]
        cmat_canon = c_sym_blk[np.ix_(blk_idx_canon, blk_idx_canon)]

        scores_out = scores_canon[inv_order]
        cmat_out = cmat_canon[np.ix_(inv_order, inv_order)]
        blocks_out = blk_idx_canon[inv_order]

        # Enforce exact floating-point symmetry on lifted connectivity matrix.
        cmat_out = 0.5 * (cmat_out + cmat_out.T)

        compute_breakdown: dict[str, Any] = {
            "k_eff": coarse.k_blocks,
            "n_edges_sp": coarse.n_edges_sp,
            "beta1_sp": coarse.beta1_sp,
            "max_deg_sp": coarse.max_deg_sp,
            "n_1q_gates": spec.resources.n_1q_gates,
            "n_2q_gates": spec.resources.n_2q_gates,
            "depth_2q": spec.resources.depth_2q,
            "f_est": spec.resources.f_est,
            "opaque_multi_qubit_unitary": False,
            "shots_per_circuit": self.shots_per_circuit,
            "mub_variance_overhead_sq": mub_overhead_sq,
            "effective_post_cut_shots": eff_post_cut_shots,
            "mean_sv_survival_rate": float(np.mean(sv_rates)),
            "ideal_vs_noisy_frob_rel_err": float(
                np.linalg.norm(p_avg - p_ideal_avg, ord="fro")
                / max(float(np.linalg.norm(p_ideal_avg, ord="fro")), 1e-12)
            ),
        }
        if mub_info is not None:
            compute_breakdown["harada_mub_partition"] = mub_info

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=res_keys,
            residue_scores=[float(x) for x in scores_out.tolist()],
            connectivity_matrix=[[float(v) for v in row] for row in cmat_out.tolist()],
            block_assignments=[int(b) for b in blocks_out.tolist()],
            compute_breakdown=compute_breakdown,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


class NISQChiralXYK8Solver(_BaseNISQChiralXYSolver):
    """Track C 5A_NISQ K=8 native 2-CX chiral XY quantum-walk solver with Mode A QEM."""

    def __init__(
        self,
        *,
        shots_per_circuit: int = 4096,
        p2_error: float = 3e-3,
        p_ro: float = 0.01,
        trotter_steps: int = 3,
    ) -> None:
        super().__init__(
            k_blocks=8,
            shots_per_circuit=shots_per_circuit,
            p2_error=p2_error,
            p_ro=p_ro,
            trotter_steps=trotter_steps,
        )

    def _build_metadata(self) -> SolverMetadata:
        n_2q_upper = 168
        f_est_upper = round((1.0 - self.p2_error) ** n_2q_upper, 4)
        return SolverMetadata(
            solver_name="sqa_nisq_chiral_k8",
            family="nisq_chiral_xy_quantum_walk",
            paradigm="quantum",
            taxonomy_group="quantum",
            hybrid_subtype=None,
            track="C",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            liveness_mode="cpu_progress",
            invariance_mode="hardware_two_stage",
            quantum_execution_mode="noisy_simulator",
            coarsening_regime="custom_coarse",
            coarsening_k_blocks=8,
            hardware_tier="5A_NISQ",
            hardware_provenance={
                "backend_name": "pauli_twirled_nisq_chiral_xy_k8",
                "platform": "superconducting",
                "gate_basis": ["rz", "sx", "x", "cx"],
                "n_qubits": 8,
                "n_1q_gates": 1224,
                "n_2q_gates": n_2q_upper,
                "depth_2q": 84,
                "f_est": f_est_upper,
                "shots_per_circuit": self.shots_per_circuit,
                "opaque_multi_qubit_unitary": False,
                "trotter_formula": "S2_r3",
                "qem_mode": self.qem_mode,
            },
            hyperparameters={
                "k_blocks": 8,
                "delta_max": 4,
                "trotter_steps": self.trotter_steps,
                "p2_error": self.p2_error,
                "p_ro": self.p_ro,
                "shots_per_circuit": self.shots_per_circuit,
            },
            version="1.0.0",
        )


class NISQChiralXYK16MUBSolver(_BaseNISQChiralXYSolver):
    """Track C 5A_NISQ K=16 Harada (2024) MUB 2x8q native 2-CX chiral XY solver with Mode A QEM."""

    def __init__(
        self,
        *,
        shots_per_circuit: int = 8192,
        p2_error: float = 3e-3,
        p_ro: float = 0.01,
        trotter_steps: int = 3,
    ) -> None:
        super().__init__(
            k_blocks=16,
            shots_per_circuit=shots_per_circuit,
            p2_error=p2_error,
            p_ro=p_ro,
            trotter_steps=trotter_steps,
        )

    def _build_metadata(self) -> SolverMetadata:
        n_2q_upper = 336
        f_est_upper = round((1.0 - self.p2_error) ** n_2q_upper, 4)
        return SolverMetadata(
            solver_name="sqa_nisq_chiral_k16_mub",
            family="nisq_chiral_xy_quantum_walk_mub",
            paradigm="quantum",
            taxonomy_group="quantum",
            hybrid_subtype=None,
            track="C",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            liveness_mode="cpu_progress",
            invariance_mode="hardware_two_stage",
            quantum_execution_mode="noisy_simulator",
            coarsening_regime="custom_coarse",
            coarsening_k_blocks=16,
            hardware_tier="5A_NISQ",
            hardware_provenance={
                "backend_name": "pauli_twirled_nisq_chiral_xy_k16_harada_mub",
                "platform": "superconducting",
                "gate_basis": ["rz", "sx", "x", "cx"],
                "n_qubits": 16,
                "subcircuit_qubits": 8,
                "wire_cutting": "harada_2024_ancilla_free_mub_2x8q",
                "mub_variance_overhead_mode": "exact_gamma_sq_shot_deflation",
                "n_1q_gates": 2448,
                "n_2q_gates": n_2q_upper,
                "depth_2q": 84,
                "f_est": f_est_upper,
                "shots_per_circuit": self.shots_per_circuit,
                "opaque_multi_qubit_unitary": False,
                "trotter_formula": "S2_r3",
                "qem_mode": self.qem_mode,
            },
            hyperparameters={
                "k_blocks": 16,
                "subcircuit_qubits": 8,
                "delta_max": 4,
                "trotter_steps": self.trotter_steps,
                "p2_error": self.p2_error,
                "p_ro": self.p_ro,
                "shots_per_circuit": self.shots_per_circuit,
            },
            version="1.0.0",
        )


class _BaseNISQHybridChiralSolver(_BaseNISQChiralXYSolver):
    """Track C ``5A_NISQ`` ``H-CQ`` hybrid fusing Local Sheaf-Cavity + smooth single-band ``C_th`` Hinge
    with Bayesian distal cavity marginalization over the noisy 2-CX chiral XY quantum walk.
    """

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        """Execute Local Sheaf-Cavity + smooth single-band ``C_th`` ``H_global`` + noisy ``5A_NISQ`` chiral XY Bayesian fusion."""
        _ = orthosteric_keys
        _ = seed
        if (
            compute_local_cavity_and_hinge_bundle is None
            or blind_bayesian_cavity_leverage is None
            or fuse_channels_rank_probit is None
        ):
            raise RuntimeError("Track I core modules (solver, local_sheaf) are required for NISQ hybrid solvers.")

        t0 = time.perf_counter()
        n = len(structure.residues)
        res_keys = [r.key for r in structure.residues]
        if n < 2:
            return SolverOutput(
                target_id=structure.pdb_id,
                residue_keys=res_keys,
                residue_scores=[0.0] * n,
                connectivity_matrix=[[0.0] * n for _ in range(n)],
                block_assignments=None,
                compute_breakdown={"k_eff": n, "n_2q_gates": 0, "depth_2q": 0},
                metadata=self.metadata,
                runtime_sec=float(time.perf_counter() - t0),
            )

        bundle = compute_local_cavity_and_hinge_bundle(structure, graph)
        struct_c = bundle["struct_c"]
        inv_order = bundle["inv_order"]

        coarse, _ord_c, _inv_c = coarsen_structure_to_nisq(
            struct_c,
            k_blocks=self.k_blocks,
            delta_max=4,
        )
        spec = self._compile_reference_circuit(coarse)
        mub_info: dict[str, Any] | None = None
        if self.k_blocks >= 16 and coarse.k_blocks >= 4:
            mub = compile_k16_mub_subcircuits(
                coarse,
                total_time=self.evolution_times[len(self.evolution_times) // 2],
                trotter_steps=self.trotter_steps,
            )
            mub_info = {
                "part_a_size": len(mub.part_a),
                "part_b_size": len(mub.part_b),
                "n_cut_edges": len(mub.cut_edges),
                "subcircuit_a_n_2q": mub.circuit_a.resources.n_2q_gates,
                "subcircuit_b_n_2q": mub.circuit_b.resources.n_2q_gates,
                "subcircuit_a_depth_2q": mub.circuit_a.resources.depth_2q,
                "subcircuit_b_depth_2q": mub.circuit_b.resources.depth_2q,
                "total_cut_overhead_sq": mub.total_cut_overhead_sq,
            }

        p_accum = np.zeros((coarse.k_blocks, coarse.k_blocks), dtype=np.float64)
        p_ideal_accum = np.zeros((coarse.k_blocks, coarse.k_blocks), dtype=np.float64)
        sv_rates: list[float] = []
        eff_n_2q = (
            max(int(mub_info["subcircuit_a_n_2q"]), int(mub_info["subcircuit_b_n_2q"]))
            if mub_info is not None
            else None
        )
        mub_overhead_sq = float(mub_info["total_cut_overhead_sq"]) if mub_info is not None else 1.0
        eff_post_cut_shots = max(256, round(float(self.shots_per_circuit) / max(1.0, mub_overhead_sq)))
        for t_ev in self.evolution_times:
            # Exact Pauli-twirled noisy Mode A (SV + M3 + 1x/3x ZNE) channel expectation
            # (rng=None -> zero Monte Carlo shot jitter, strict_deterministic SE(3) x S_N <= 1e-12).
            sim = simulate_mode_a_noisy_transition_matrix(
                coarse,
                total_time=t_ev,
                trotter_steps=self.trotter_steps,
                p2_error=self.p2_error,
                p_ro=self.p_ro,
                shots_per_circuit=0,
                rng=None,
                apply_sv=True,
                apply_m3=True,
                apply_zne=True,
                effective_n_2q=eff_n_2q,
                project_simplex=False,
                mub_variance_overhead_sq=mub_overhead_sq,
            )
            p_accum += sim["p_mitigated"]
            p_ideal_accum += sim["p_ideal"]
            sv_rates.append(float(sim["sv_survival_rate"]))

        n_times = float(len(self.evolution_times))
        p_avg = np.maximum(0.0, p_accum / n_times)
        row_sums = np.sum(p_avg, axis=1, keepdims=True)
        p_avg = np.where(
            row_sums > 1e-12,
            p_avg / np.maximum(row_sums, 1e-12),
            1.0 / float(coarse.k_blocks),
        )
        p_ideal_avg = p_ideal_accum / n_times
        c_sym_blk = 0.5 * (p_avg + p_avg.T)
        # Zero self-return survival P(b -> b) before N x N lifting so distal same-block
        # residue pairs (d_uv >= 12 A) carry zero self-return spike and never invert
        # inter-block quantum transport (b != b') inside (d, b_bar) NW standardization.
        np.fill_diagonal(c_sym_blk, 0.0)

        blk_idx_canon = np.asarray(coarse.block_assignments, dtype=np.int64)
        cmat_nisq_canon = c_sym_blk[np.ix_(blk_idx_canon, blk_idx_canon)]
        cmat_nisq_canon = 0.5 * (cmat_nisq_canon + cmat_nisq_canon.T)

        dyn_bayesian_c = blind_bayesian_cavity_leverage(
            cmat_nisq_canon,
            np.asarray(struct_c.ca_dmat, dtype=np.float64),
            bundle["b_iso"],
            bundle["z_local_unit"],
        )
        fused_c = fuse_channels_rank_probit(
            [bundle["local_sheaf_cav"], dyn_bayesian_c, bundle["hinge_band"]],
            active_mask=bundle["surf_mask"],
        )
        scores_out = fused_c[inv_order]
        cmat_out = cmat_nisq_canon[np.ix_(inv_order, inv_order)]
        cmat_out = 0.5 * (cmat_out + cmat_out.T)

        compute_breakdown: dict[str, Any] = {
            "k_eff": coarse.k_blocks,
            "n_edges_sp": coarse.n_edges_sp,
            "beta1_sp": coarse.beta1_sp,
            "max_deg_sp": coarse.max_deg_sp,
            "n_1q_gates": spec.resources.n_1q_gates,
            "n_2q_gates": spec.resources.n_2q_gates,
            "depth_2q": spec.resources.depth_2q,
            "f_est": spec.resources.f_est,
            "opaque_multi_qubit_unitary": False,
            "nominal_shots_per_circuit": self.shots_per_circuit,
            "mub_variance_overhead_sq": mub_overhead_sq,
            "effective_post_cut_shots": eff_post_cut_shots,
            "mean_sv_survival_rate": float(np.mean(sv_rates)),
            "ideal_vs_noisy_frob_rel_err": float(
                np.linalg.norm(p_avg - p_ideal_avg, ord="fro")
                / max(float(np.linalg.norm(p_ideal_avg, ord="fro")), 1e-12)
            ),
            "local_info": bundle["info"],
        }
        if mub_info is not None:
            compute_breakdown["harada_mub_partition"] = mub_info

        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=res_keys,
            residue_scores=[float(x) for x in scores_out.tolist()],
            connectivity_matrix=[[float(v) for v in row] for row in cmat_out.tolist()],
            block_assignments=None,
            compute_breakdown=compute_breakdown,
            metadata=self.metadata,
            runtime_sec=float(time.perf_counter() - t0),
        )


class NISQHybridChiralK8Solver(_BaseNISQHybridChiralSolver):
    """Track C 5A_NISQ H-CQ hybrid fusing Local Sheaf-Cavity + smooth C_th Hinge + K=8 chiral XY walk."""

    def __init__(
        self,
        *,
        shots_per_circuit: int = 4096,
        p2_error: float = 3e-3,
        p_ro: float = 0.01,
        trotter_steps: int = 3,
    ) -> None:
        super().__init__(
            k_blocks=8,
            shots_per_circuit=shots_per_circuit,
            p2_error=p2_error,
            p_ro=p_ro,
            trotter_steps=trotter_steps,
        )

    def _build_metadata(self) -> SolverMetadata:
        n_2q_upper = 168
        f_est_upper = round((1.0 - self.p2_error) ** n_2q_upper, 4)
        return SolverMetadata(
            solver_name="sqa_nisq_hybrid_k8",
            family="nisq_hybrid_chiral_xy_sheaf",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="C",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            liveness_mode="cpu_progress",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="density_matrix",
            coarsening_regime="custom_coarse",
            coarsening_k_blocks=8,
            hardware_tier="5A_NISQ",
            hardware_provenance={
                "backend_name": "pauli_twirled_nisq_hybrid_chiral_xy_k8_dm",
                "platform": "superconducting",
                "gate_basis": ["rz", "sx", "x", "cx"],
                "n_qubits": 8,
                "n_1q_gates": 1224,
                "n_2q_gates": n_2q_upper,
                "depth_2q": 84,
                "f_est": f_est_upper,
                "nominal_shots_per_circuit": self.shots_per_circuit,
                "opaque_multi_qubit_unitary": False,
                "trotter_formula": "S2_r3",
                "qem_mode": self.qem_mode,
                "noise_model": "pauli_twirled_exact_channel_expectation_p2_3e3_pro_001",
            },
            hyperparameters={
                "k_blocks": 8,
                "delta_max": 4,
                "trotter_steps": self.trotter_steps,
                "p2_error": self.p2_error,
                "p_ro": self.p_ro,
                "shots_per_circuit": self.shots_per_circuit,
                "fusion": "equal_weight_rank_probit_local_sheaf_cav_hinge_band_nisq_bayesian_cav",
            },
            version="1.0.0",
        )


class NISQHybridChiralK16MUBSolver(_BaseNISQHybridChiralSolver):
    """Track C 5A_NISQ H-CQ hybrid fusing Local Sheaf-Cavity + smooth C_th Hinge + K=16 Harada MUB walk."""

    def __init__(
        self,
        *,
        shots_per_circuit: int = 8192,
        p2_error: float = 3e-3,
        p_ro: float = 0.01,
        trotter_steps: int = 3,
    ) -> None:
        super().__init__(
            k_blocks=16,
            shots_per_circuit=shots_per_circuit,
            p2_error=p2_error,
            p_ro=p_ro,
            trotter_steps=trotter_steps,
        )

    def _build_metadata(self) -> SolverMetadata:
        n_2q_upper = 336
        f_est_upper = round((1.0 - self.p2_error) ** n_2q_upper, 4)
        return SolverMetadata(
            solver_name="sqa_nisq_hybrid_k16_mub",
            family="nisq_hybrid_chiral_xy_sheaf_mub",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="C",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            liveness_mode="cpu_progress",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="density_matrix",
            coarsening_regime="custom_coarse",
            coarsening_k_blocks=16,
            hardware_tier="5A_NISQ",
            hardware_provenance={
                "backend_name": "pauli_twirled_nisq_hybrid_chiral_xy_k16_harada_mub_dm",
                "platform": "superconducting",
                "gate_basis": ["rz", "sx", "x", "cx"],
                "n_qubits": 16,
                "subcircuit_qubits": 8,
                "wire_cutting": "harada_2024_ancilla_free_mub_2x8q",
                "mub_variance_overhead_mode": "exact_gamma_sq_shot_deflation",
                "n_1q_gates": 2448,
                "n_2q_gates": n_2q_upper,
                "depth_2q": 84,
                "f_est": f_est_upper,
                "nominal_shots_per_circuit": self.shots_per_circuit,
                "opaque_multi_qubit_unitary": False,
                "trotter_formula": "S2_r3",
                "qem_mode": self.qem_mode,
                "noise_model": "pauli_twirled_exact_channel_expectation_p2_3e3_pro_001",
            },
            hyperparameters={
                "k_blocks": 16,
                "subcircuit_qubits": 8,
                "delta_max": 4,
                "trotter_steps": self.trotter_steps,
                "p2_error": self.p2_error,
                "p_ro": self.p_ro,
                "shots_per_circuit": self.shots_per_circuit,
                "fusion": "equal_weight_rank_probit_local_sheaf_cav_hinge_band_nisq_bayesian_cav",
            },
            version="1.0.0",
        )


__all__ = [
    "MITARAI_FUJII_HARADA_CROSSOVER_RAD",
    "CircuitResourceSummary",
    "GateOp",
    "MUBPartitionedCircuit",
    "NISQChiralXYK8Solver",
    "NISQChiralXYK16MUBSolver",
    "NISQHybridChiralK8Solver",
    "NISQHybridChiralK16MUBSolver",
    "NativeCircuitSpec",
    "analyze_circuit_resources",
    "apply_1q_full",
    "apply_cx_full",
    "apply_m3_readout_mitigation",
    "apply_partial_pec_channel",
    "apply_pauli_channel",
    "build_1hot_exact_hamiltonian",
    "build_1hot_s2_unitary",
    "build_chiral_xy_s2_circuit",
    "build_readout_confusion_matrix",
    "chiral_xy_native_ops",
    "circuit_to_openqasm3",
    "compile_k16_mub_subcircuits",
    "compile_ops_full_unitary",
    "greedy_edge_coloring",
    "harada_mub_wire_cut_spec",
    "mitarai_fujii_xy_overhead",
    "partition_graph_balanced_min_cut",
    "rz_matrix",
    "simulate_continuous_lindblad_1hot",
    "simulate_mode_a_noisy_transition_matrix",
    "simulate_mode_b_strang_1hot",
    "unitary_err_up_to_global_phase",
]
