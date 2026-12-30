# Quantum-Walk Dynamic Cavity Allostery (`submissions/quantum_cavity_allostery`)

Strictly `SE(3)`- and residue-permutation-invariant (`<= 1e-12`), resolution-native (`R1` / `R2` / `R3`, `r3_policy="native_ca"`) allosteric site discovery solvers adhering to the `evalpipe 0.6.1` (Protocol `v3.5`) [`AllostericSolver`](../../src/evalpipe/contract.py) contract.

## Method Summary

All four solvers share a self-contained watertight Delaunay cavity engine (`pocket_cavity.py`), smooth damped Kirchhoff distal mechanical coupling, and deterministic covalent-preserving 3D push-open re-scanning (`solver.py`):

1. **Watertight Delaunay Dual-Graph Cavities (`pocket_cavity.py`):**
   - Uses resolution-compensated alpha-sphere envelopes (`R1` heavy atoms `+0.0 A`, `R2` `C-beta + 1.54 A`, `R3` strictly `C-alpha + 1.54 A` with zero heavy-atom or `C-beta` reads) and connected dual-graph components (`Delaunay.neighbors`), weighted by Wimley–Creamer–White (1996) thermodynamic receptivity (`A_bal`) and `sqrt(v_share / V_total)` projection.
2. **Damped Kirchhoff Distal Mechanical Coupling:**
   - Assembles a smooth Hinsen-like + 1–2 / 1–3 covalent chord Laplacian and computes the finite-rate damped resolvent Green's function at the zero-parameter low-frequency median clock `gamma_d`, weighting each static cavity by its distal (`>= 12 A`) mechanical escape fraction while emitting the exact coupled `N x N` connectivity matrix.
3. **Hypercube Quantum-Walk Push-Open & Post-Opening Delaunay Re-Scan (`solver.py`):**
   - **`QuantumCavityBackboneSolver` (`qca_qw_backbone`, `H-CQ`, zero-ML, `5A_Mid_NISQ`):** 12-qubit backbone normal-mode hypercube quantum walk (`p = 12`) selects coherent outward-opening combinations, physically pushes local 3D coordinates (`1.65 A`), restores covalent peptide bonds via deterministic `SE(3)`-equivariant relaxation, and re-scans the pushed-open local patch with watertight Delaunay to measure newly emerged cryptic cavity receptivity `Delta A_opened`.
   - **`QuantumCavityCoupledSolver` (`qca_qw_coupled`, `H-CQ`, zero-ML, `5A_Mid_NISQ`):** 14-qubit coupled (`8` backbone modes x `<= 6` inward-pointing bulky gatekeeper residues) hypercube quantum walk with coordinated outward gatekeeper clearing during push-open re-scanning.
   - **`QuantumCavityAI3CoupledSolver` (`qca_qw_ai3_coupled`, `H-CDQ`, `Strict-L0` zero-leakage):** Fuses the watertight static + dynamically opened cavity field with an optional multi-resolution `O(3)`-equivariant GVP-GNN prior (`multires_gnn.py`, trained strictly on non-homologous AlloBench proteins with zero UniProt/PDB/5-mer overlap against `v1.3` benchmarks). Optional checkpoint lives in gitignored `.tools/quantum_cavity_allostery/ai3_multires_strict_l0.pt` (falls back deterministically to a geometric crevice prior when absent in offline CI).
   - **`QuantumCavityStaticAI3Solver` (`qca_static_ai3`, `H-CD`, `Strict-L0`):** Identical static ablation control without quantum dynamic push-open.

## Quickstart & Verification

Run offline structure-free contract, `SE(3)`+permutation invariance, and strict `R3` zero-heavy-atom tests:

```bash
uv run pytest -v -W error::RuntimeWarning submissions/quantum_cavity_allostery
```

Run `evalpipe evaluate` on `tier1_dev` with `--verify-invariance` and `--mode full`:

```bash
uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityBackboneSolver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/qca_qw_backbone_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityCoupledSolver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/qca_qw_coupled_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityAI3CoupledSolver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/qca_qw_ai3_coupled_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/quantum_cavity_allostery/solver.py:QuantumCavityStaticAI3Solver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/qca_static_ai3_tier1_full.json
```

See [experiments/research/quantum_cavity_allostery.md](../../experiments/research/quantum_cavity_allostery.md), [submissions/README.md](../README.md), and [Protocol v3.5](../../docs/protocol/evaluation_protocol.md) for full benchmark results and governance rules.
