# Quantum-Walk Dynamic Cavity Allostery (`submissions/quantum_cavity_allostery`)

Strictly `SE(3)`- and residue-permutation-invariant (`<= 1.1e-12`), resolution-native (`R1` / `R2` / `R3`, `r3_policy="native_ca"`) blind allosteric site discovery solvers adhering to the `evalpipe 0.6.1` (Protocol `v3.5`) [`AllostericSolver`](../../src/evalpipe/contract.py) contract.

## Method Summary

All seven consolidated solvers share a self-contained watertight Delaunay cavity engine (`pocket_cavity.py`), sequence-continuous damped Kirchhoff distal mechanical coupling, degree-bounded sparse 2-local hypercube quantum walks (`opaque_multi_qubit_unitary = False` in executed code), and damped covalent-preserving 3D push-open re-scanning (`solver.py`), paired with either fixed analytical schedules (`p = 12`) or an unsupervised MPNN quantum schedule meta-controller (`meta_qw.py`, `AI-1`, cutting 2-qubit gate count by `33%` to `p = 8`):

1. **Watertight Delaunay Dual-Graph Cavities (`pocket_cavity.py`):**
   - Resolution-compensated alpha-sphere envelopes (`R1` heavy atoms `+0.0 A`, `R2` `C-beta + 1.54 A`, `R3` strictly `C-alpha + 1.54 A` with zero heavy-atom or `C-beta` reads), coplanar Qhull `Qz` vertex guards, and connected dual-graph components weighted by Wimley–Creamer–White (1996) thermodynamic receptivity (`A_bal`) and `sqrt(v_share / V_total)` projection.
2. **Sequence-Continuous Damped Kirchhoff Mechanical Coupling & Local Covalent Relaxation:**
   - Smooth Hinsen-like + polymer-sequence-verified 1–2 / 1–3 covalent springs (`abs(Δauth_seq_id) <= 1` and `d_ca <= 4.8 A`) across both global Kirchhoff and distance-sorted local 64-residue patches, with contractive damped relaxation (`k12=0.20, k13=0.08, knb=0.15`) and strictly `SO(3)`-equivariant radial L2 `0.5 A` step clipping.
3. **Sparse 2-Local Hypercube Quantum-Walk Push-Open & Unsupervised AI-1 Meta-Controller (`solver.py`, `meta_qw.py`):**
   - **Zero-ML Fixed-Schedule Solvers (`p = 12`, `5A_Mid_NISQ`, `{h, rz, rx, cx}`):**
     - `QuantumCavityBackboneSolver` (`qca_qw_backbone`, `H-CQ`, `12q`, `E<=24, Δ<=4`, `588` 1q / `576` 2q / Vizing `depth_2q <= 120`): sparse 2-local backbone normal-mode hypercube QW + covalent-preserving 3D push-open (`1.65 A`) & re-scan `Delta A_opened`.
     - `QuantumCavityCoupledSolver` (`qca_qw_coupled`, `H-CQ`, `14q`, `E<=36, Δ<=6`, `782` 1q / `864` 2q / Vizing `depth_2q <= 168`): Stein-Lemma variance-scaled 2-local coupled (`8` modes x `<= 6` inward bulky gatekeepers) hypercube QW with coordinated outward gatekeeper clearing.
   - **Unsupervised AI-1 MPNN Meta-QW Solvers (`meta_qw.py`, zero allosteric labels, `corpus_audit_pending`):**
     - `QuantumCavityAI1BackboneSolver` (`qca_ai1_qw_backbone`, `H-CDQ`, **`5A_NISQ`**, `12q`, `p = 8`, `E<=24, Δ<=4`, `396` 1q / `384` 2q / Vizing `depth_2q <= 80`, `f_est = 0.3155`): 33% shallower near-term NISQ circuit via target-specific spin-graph schedule prediction.
     - `QuantumCavityAI1CoupledSolver` (`qca_ai1_qw_coupled`, `H-CDQ`, `5A_Mid_NISQ`, `14q`, `p = 8`, `E<=36, Δ<=6`, `526` 1q / `576` 2q / Vizing `depth_2q <= 112`): AI-1 schedule optimization for the sparse Stein-Lemma 2-local `14q` coupled QW.
   - **Multi-Resolution GVP-GNN Hybrid Solvers (`multires_gnn.py`, `L2/L3 27/27` + 5-mer `< 0.08` screened; `Strict-L0` `pending_audit`):**
     - `QuantumCavityAI3CoupledSolver` (`qca_qw_ai3_coupled`, `H-CDQ`, `14q`, `p = 12`): watertight static + dynamically opened cavity field fused with multi-res `O(3)`-equivariant GVP-GNN.
     - `QuantumCavityAI1AI3CoupledSolver` (`qca_ai1_ai3_coupled`, `H-CDQ`, `14q`, `p = 8`, `576` 2q gates): combined AI-1 schedule compression + AI-3 GVP-GNN.
     - `QuantumCavityStaticAI3Solver` (`qca_static_ai3`, `H-CD`, `liveness_mode="cpu_progress"`): identical static ablation control without dynamic push-open.

Optional learned checkpoints live strictly inside gitignored `.tools/quantum_cavity_allostery/` (`ai1_meta_qw.pt` and `ai3_multires_strict_l0.pt`); when PyTorch or weights are absent (offline CI), solvers emit a `UserWarning`, record explicit `ai1_checkpoint_loaded` / `ai1_fallback_used` / `ai3_checkpoint_loaded` / `ai3_fallback_used` telemetry in `compute_breakdown`, and fall back deterministically to the analytical linear ramp and geometric crevice prior.

## Hardware Compilation Alignment

Both `Q1` (`12q`, `max_2q_edges=24, max_degree=4`) and `Q2` (`14q`, Stein-Lemma 2-local `alpha_j = (1 + sigma_j^2)^(-1/2)`, `max_2q_edges=36, max_degree=6`) now execute exact degree-bounded sparse 2-local Pauli-`Z` Hamiltonians directly in code (aligned bit-for-bit with PR #4's hardware IR and `opaque_multi_qubit_unitary = False`); see Section 5.1 and Section 5.2 of [experiments/research/quantum_cavity_allostery.md](../../experiments/research/quantum_cavity_allostery.md) for compiled `{h, rz, rx, cx}` gate counts and platform projections.

## Quickstart & Verification

Run offline structure-free contract, `SE(3)`+permutation invariance, covalent topology, gate-budget, fallback telemetry, and strict `R2`/`R3` zero-heavy-atom tests:

```bash
uv run pytest -v -W error::RuntimeWarning submissions/quantum_cavity_allostery
```

Run `evalpipe evaluate` on `tier1_dev` with `--verify-invariance` and `--mode full`:

```bash
uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityBackboneSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/qca_qw_backbone_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityAI1BackboneSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/qca_ai1_qw_backbone_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityAI1CoupledSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/qca_ai1_qw_coupled_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityAI1AI3CoupledSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/qca_ai1_ai3_coupled_tier1_full.json
```

See [experiments/research/quantum_cavity_allostery.md](../../experiments/research/quantum_cavity_allostery.md), [submissions/README.md](../README.md), and [Protocol v3.5](../../docs/protocol/evaluation_protocol.md) for full benchmark results, classical-swap controls, and governance rules.
