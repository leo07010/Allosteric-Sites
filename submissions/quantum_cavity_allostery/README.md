# Quantum-Walk Dynamic Cavity Allostery (`submissions/quantum_cavity_allostery`)

Strictly `SE(3)`- and residue-permutation-invariant (`<= 1e-12`), resolution-native (`R1` / `R2` / `R3`, `r3_policy="native_ca"`) blind allosteric site discovery solvers adhering to the `evalpipe 0.6.1` (Protocol `v3.5`) [`AllostericSolver`](../../src/evalpipe/contract.py) contract.

## Method Summary

All seven consolidated solvers share a self-contained watertight Delaunay cavity engine (`pocket_cavity.py`), smooth damped Kirchhoff distal mechanical coupling, and deterministic covalent-preserving 3D push-open re-scanning (`solver.py`), paired with either fixed analytical schedules (`p = 12`) or an unsupervised MPNN quantum schedule meta-controller (`meta_qw.py`, `AI-1`, cutting 2-qubit gate count by `33%` to `p = 8`):

1. **Watertight Delaunay Dual-Graph Cavities (`pocket_cavity.py`):**
   - Resolution-compensated alpha-sphere envelopes (`R1` heavy atoms `+0.0 A`, `R2` `C-beta + 1.54 A`, `R3` strictly `C-alpha + 1.54 A` with zero heavy-atom or `C-beta` reads) and connected dual-graph components (`Delaunay.neighbors`), weighted by Wimley–Creamer–White (1996) thermodynamic receptivity (`A_bal`) and `sqrt(v_share / V_total)` projection.
2. **Damped Kirchhoff Distal Mechanical Coupling:**
   - Smooth Hinsen-like + 1–2 / 1–3 covalent chord Laplacian with finite-rate damped resolvent Green's function at the zero-parameter low-frequency median clock `gamma_d`, weighting each static cavity by its distal (`>= 12 A`) mechanical escape fraction while emitting the exact coupled `N x N` connectivity matrix.
3. **Hypercube Quantum-Walk Push-Open & Unsupervised AI-1 Meta-Controller (`solver.py`, `meta_qw.py`):**
   - **Zero-ML Fixed-Schedule Solvers (`p = 12`, `5A_Mid_NISQ`):**
     - `QuantumCavityBackboneSolver` (`qca_qw_backbone`, `H-CQ`, `12q`, `576` 2q gates): backbone normal-mode hypercube QW + covalent-preserving 3D push-open (`1.65 A`) & post-opening Delaunay re-scan `Delta A_opened`.
     - `QuantumCavityCoupledSolver` (`qca_qw_coupled`, `H-CQ`, `14q`, `864` 2q gates): coupled (`8` modes x `<= 6` inward bulky gatekeepers) hypercube QW with coordinated outward gatekeeper clearing.
   - **Unsupervised AI-1 MPNN Meta-QW Solvers (`meta_qw.py`, zero protein allosteric labels):**
     - `QuantumCavityAI1BackboneSolver` (`qca_ai1_qw_backbone`, `H-CDQ`, **`5A_NISQ`**, `12q`, `p = 8`, `384` 2q gates, `depth_2q = 96`): 33% shallower near-term NISQ circuit via target-specific spin-graph schedule prediction.
     - `QuantumCavityAI1CoupledSolver` (`qca_ai1_qw_coupled`, `H-CDQ`, `5A_Mid_NISQ`, `14q`, `p = 8`, `576` 2q gates): AI-1 schedule optimization for the 14-qubit coupled mode-gatekeeper QW.
   - **Strict-L0 Multi-Resolution GVP-GNN Hybrid Solvers (`multires_gnn.py`, `27/27` zero-leakage):**
     - `QuantumCavityAI3CoupledSolver` (`qca_qw_ai3_coupled`, `H-CDQ`, `14q`, `p = 12`): watertight static + dynamically opened cavity field fused with multi-res `O(3)`-equivariant GVP-GNN.
     - `QuantumCavityAI1AI3CoupledSolver` (`qca_ai1_ai3_coupled`, `H-CDQ`, `14q`, `p = 8`, `576` 2q gates): combined AI-1 quantum schedule compression (`-33%` 2q gates) + Strict-L0 AI-3 GVP-GNN.
     - `QuantumCavityStaticAI3Solver` (`qca_static_ai3`, `H-CD`): identical static ablation control without dynamic push-open.

Optional learned checkpoints live strictly inside gitignored `.tools/quantum_cavity_allostery/` (`ai1_meta_qw.pt` and `ai3_multires_strict_l0.pt`); when PyTorch or weights are absent (offline CI), all solvers fall back deterministically to analytical schedules and geometric priors.

## Hardware Compilation Note

The certified statevector reference implementations preserve exact Slurm-verified equations (dense `g_flank` coupling and nonlinear `tanh(syn)` readout in the 14-qubit coupled Hamiltonian). For direct Amazon Braket / Qiskit native 2-local QPU execution under `opaque_multi_qubit_unitary = False` with zero ancillas, see Section 5 of [experiments/research/quantum_cavity_allostery.md](../../experiments/research/quantum_cavity_allostery.md) for the planned variance-scaled linear 2-body coupling and edge-colored `g_flank` sparsification (`<= 24` / `<= 36` edges) compiler pass.

## Quickstart & Verification

Run offline structure-free contract, `SE(3)`+permutation invariance, and strict `R3` zero-heavy-atom tests:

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
