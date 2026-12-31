# Sheaf–Quantum Allostery (`sheaf_quantum_allostery`)

> **Status:** `ACTIVE_PROPOSAL` — Experimental 4-Track biophysical, zero-leakage hybrid, NISQ hardware-physics, and 3D actionability sandbox evaluated exclusively on locked `v1.3` `tier1_dev` (`n = 27`), `aux_rigid_negatives` (`n = 11`), `aux_kinase_allostery` (`n = 18`), synthetic `R1 -> R2 -> R3` ablations, and pre-registered blind `PDB 1NKP` (holdout panels 100% untouched).
>
> **Research Dossier:** [experiments/research/sheaf_quantum_allostery.md](../../experiments/research/sheaf_quantum_allostery.md) | **Negative Results:** [`NR-012` & `NR-013`](../../experiments/negative_results.md)

## Overview

`sheaf_quantum_allostery` implements a unified, zero-free-parameter, four-track architecture designed from first principles under the locked `evalpipe 0.6.1` (`Protocol v3.5`) contract:

1. **Track I — Pure Zero-ML Sheaf–Elastic–Quantum Core (`19` solvers in [solver.py](./solver.py)):**
   - **Rigid-body-projected series-compliant elastic backbone & Smooth `H_global` Hinge ([elastic_backbone.py](./elastic_backbone.py)):** Calibrated Hinsen/anisotropic stiffness hierarchy (`R1 -> R2 -> R3` consistent) with exact 6-DOF rigid-body zero-mode projection (`U_0`) and smooth single-band thermal hinge leverage (`C_th`).
   - **Local Sheaf–Cavity + Directional Half-Space Enclosure & Rank-Probit Fusion ([local_sheaf.py](./local_sheaf.py)):** Persistent Sheaf Laplacian (`PSL`) local cavity receptivity fused with `O(3) x S_N`-invariant directional half-space enclosure (`HSE-Overhang`) via unit-variance rank-probit free-energy fusion (zero variance drowning).
   - **Distinct Non-Redundant Dynamical & Quantum Propagators ([propagators.py](./propagators.py)):** Exact Schur-complement classical lever (`Vossel`), underdamped resolved-mode quantum mechanical susceptibility (`Q1 ROQAM`), gauge-covariant chiral 1-cochain quantum walk (`Q2 Chiral`), and scalar 2-complex Dirac–Hodge operator (`Q4 Dirac–Hodge`). All 6 dynamical/quantum/NISQ engines achieve **`27/27` (`100%`) Axis-5 non-redundancy** vs. overdamped classical diffusion (`ClDiff`).
2. **Track II — Conditional Zero-Leakage Quantum+AI Dual-Track Fusion (`5` `H-CDQ` solvers in [learned_fusion.py](./learned_fusion.py)):**
   - Zero-free-parameter equal-weight `(0.5, 0.5)` unit-variance rank-probit log-odds fusion pairing frozen `AF2BIND` priors (AlphaFold2 `model_1_ptm` backbone temporal cutoff `PDB <= 2018-04-30`) with frozen Track I/III quantum-sheaf cores (plus an auxiliary `ESM-IF1` frustration ablation), enforcing mandatory triple-slice co-reporting (`Full n=27`, `L2/L3 n=24`, `Strict-L0 n=14`) and exact `r3_policy="native_ca"` graceful fallback (`|ΔPR| <= 1e-12`).
   - **Flagship Seeded Breakthrough (`sqa_af2bind_q1_seeded`):** `PR-AUC = 0.2006` (Full) | `0.1941` (`L2/L3`) | **`0.2097` (`Strict-L0`)**, passing strict `1 + 1 >= 2` across all 3 leakage tiers and beating `N4` random-seed nulls by `+0.0548` (`p = 2e-6`).
3. **Track III — `5A_NISQ` Shear-Lock-Free Coarsening, Native 2-CX Circuits & QEM (`4` solvers in [nisq_coarsening.py](./nisq_coarsening.py) & [nisq_circuits.py](./nisq_circuits.py)):**
   - Two-stage shear-lock-free coarsening (`Stage A` 3D distance-fluctuation compliance -> `Stage B` mass-orthonormal Loukas + bounded-degree `Delta_c <= 4` Kruskal + Spielman–Srivastava cycle augmentation), native `{rz, sx, x, cx}` 2-CX chiral XY `S_2(r=3)` OpenQASM 3 compilation (`opaque_multi_qubit_unitary = False`), Harada (2024) ancilla-free MUB `2x8q` circuit cutting for IBM Heavy-Hex, and decoupled Mode A (`SV + M3 + ZNE`) / Mode B (`O(dt^2)` Strang 1-hot Selective Partial PEC) error mitigation.
4. **Track IV — 3D Mechanistic Actionability, Spatial Block-Bootstrap UQ & Blind `1NKP` ([actionability.py](./actionability.py)):**
   - Pole-free exact $2^C$ Shapley sum-to-`1.0` attribution (`max_err <= 2.2e-16`), `SE(3) x S_N`-invariant Lahiri spatial block-bootstrap 95% CIs, medicinal-chemist Top-5 site cards with Kozakov (2015) FTMap druggability disclosures, Mol* / UCSF ChimeraX / PyMOL 3D exporters, and pre-registered 3-assembly blind c-Myc/Max (`PDB 1NKP`) validation.

## Package Layout

| Module | Test Suite | Purpose |
| :--- | :--- | :--- |
| [constants.py](./constants.py) | [test_constants.py](./test_constants.py) | Physical constants, `300K`/`310K` parameters, canonical amino-acid tables |
| [elastic_backbone.py](./elastic_backbone.py) | [test_elastic_backbone.py](./test_elastic_backbone.py) | Series-compliant `H_aniso` Hessian, `U_0` rigid-body projection, smooth `C_th` `H_global`, canonical residue ordering |
| [local_sheaf.py](./local_sheaf.py) | [test_local_sheaf.py](./test_local_sheaf.py) | `PSL` cavity receptivity, `HSE-Overhang` directional enclosure, unit-variance rank-probit fusion, CGF & Bayesian blind/seeded readouts |
| [propagators.py](./propagators.py) | [test_propagators.py](./test_propagators.py) | `Vossel` Schur lever, `Q1 ROQAM`, `Q2 Chiral`, `Q4 Dirac–Hodge`, and `5B_Early_FTQC` gate accounting |
| [solver.py](./solver.py) | [test_solver.py](./test_solver.py) | `19` Track I `AllostericSolver` classes (`ALL_TRACK1_SOLVER_CLASSES`) |
| [learned_fusion.py](./learned_fusion.py) | [test_learned_fusion.py](./test_learned_fusion.py) | `5` Track II `H-CDQ` solvers (`ALL_TRACK2_SOLVER_CLASSES`) with frozen prior cache & `R3` fallback |
| [nisq_coarsening.py](./nisq_coarsening.py) | [test_nisq_coarsening.py](./test_nisq_coarsening.py) | Stage A/B shear-lock-free coarsening, 6-DOF RTB reference, chiral 1-cochain phases |
| [nisq_circuits.py](./nisq_circuits.py) | [test_nisq_circuits.py](./test_nisq_circuits.py) | Native 2-CX chiral XY compiler, OpenQASM 3, Harada MUB `2x8q`, Mode A/B QEM, `4` Track III solvers |
| [actionability.py](./actionability.py) | [test_actionability.py](./test_actionability.py) | Exact Shapley attribution, Lahiri spatial block-bootstrap UQ, 3D exporters, blind `1NKP` 3-assembly validator |

## Solver Catalog (`28` Registered Solvers)

### Track I — Pure Zero-ML Core (`19` Solvers, `submissions/sheaf_quantum_allostery/solver.py`)

| Solver ID | Class Name | Paradigm / Subtype | Hardware Tier | Seeded | Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `sqa_psl_cavity` | `PSLCavityOnlySolver` | `classical_physics` | `classical_cpu_gpu` | No | Local Persistent Sheaf Laplacian cavity component |
| `sqa_cav_enclosure` | `CavityEnclosureOnlySolver` | `classical_physics` | `classical_cpu_gpu` | No | `HSE-Overhang` directional half-space enclosure component |
| `sqa_hinge_global` | `HingeGlobalOnlySolver` | `classical_physics` | `classical_cpu_gpu` | No | Smooth single-band `C_th` global hinge component |
| `sqa_hinge_logdet` | `HingeLogdetOnlySolver` | `classical_physics` | `classical_cpu_gpu` | No | Log-determinant stiffness perturbation hinge control |
| `sqa_vossel_dyn_only` | `VosselDynOnlyBlindSolver` | `classical_physics` | `classical_cpu_gpu` | No | Pure `Vossel` Schur-complement CGF readout |
| `sqa_q1_dyn_only` | `Q1RoqamDynOnlyBlindSolver` | `quantum` | `5B_Early_FTQC` | No | Pure `Q1 ROQAM` underdamped susceptibility readout |
| `sqa_q2_dyn_only` | `Q2ChiralDynOnlyBlindSolver` | `quantum` | `5B_Early_FTQC` | No | Pure `Q2 Chiral` gauge-covariant 1-cochain walk readout |
| `sqa_q2a_dyn_only` | `Q2ChiralConstADynOnlyBlindSolver` | `quantum` | `5B_Early_FTQC` | No | `O(3) x S_N` Construction A scalar non-exact `Q2` chiral walk control |
| `sqa_q4_dyn_only` | `Q4DiracDynOnlyBlindSolver` | `quantum` | `5B_Early_FTQC` | No | Pure `Q4` scalar 2-complex Dirac–Hodge readout |
| `sqa_local_sheaf_cav` | `LocalSheafCavitySolver` | `hybrid_prior` / `H-CC` | `classical_cpu_gpu` | No | `PSL` + `HSE-Overhang` (`1+1>2` local pocket core) |
| `sqa_psl_hinge_blind` | `PSLHingeBlindSolver` | `hybrid_prior` / `H-CC` | `classical_cpu_gpu` | No | `PSL` + `H_global` 2-channel ablation |
| `sqa_local_hinge_blind` | `LocalHingeBlindSolver` | `hybrid_prior` / `H-CC` | `classical_cpu_gpu` | No | Best Zero-ML blind fusion (`PR-AUC = 0.1042`, `1+1>2`) |
| `sqa_vossel_blind` | `VosselLeverBlindSolver` | `hybrid_prior` / `H-CC` | `classical_cpu_gpu` | No | 3-channel blind `Vossel` fusion (Kinase `0.1497`) |
| `sqa_vossel_seeded` | `VosselLeverSeededSolver` | `hybrid_prior` / `H-CC` | `classical_cpu_gpu` | Yes | Orthosteric-seeded `Vossel` lever (`PR-AUC = 0.1119`, `1+1>2`) |
| `sqa_q1_roqam_blind` | `Q1RoqamBlindSolver` | `hybrid_prior` / `H-CQ` | `5B_Early_FTQC` | No | 3-channel blind `Q1 ROQAM` (`H*_ann = 0.7205`, `FAR_ann = 9.1%`) |
| `sqa_q1_roqam_seeded` | `Q1RoqamSeededSolver` | `hybrid_prior` / `H-CQ` | `5B_Early_FTQC` | Yes | Best Zero-ML seeded solver (`PR-AUC = 0.1291`, `N4 p = 4.8e-5`) |
| `sqa_q2_chiral_blind` | `Q2ChiralQiiBlindSolver` | `hybrid_prior` / `H-CQ` | `5B_Early_FTQC` | No | 3-channel blind `Q2 Chiral` fusion (`PR-AUC = 0.0921`) |
| `sqa_q2_chiral_seeded` | `Q2ChiralQiiSeededSolver` | `hybrid_prior` / `H-CQ` | `5B_Early_FTQC` | Yes | Orthosteric-seeded `Q2 Chiral` fusion (`PR-AUC = 0.1104`, `1+1>2`) |
| `sqa_q4_dirac_blind` | `Q4DiracHodgeBlindSolver` | `hybrid_prior` / `H-CQ` | `5B_Early_FTQC` | No | 3-channel blind `Q4 Dirac–Hodge` (`Z_res = 0.6970`, `H*_ann = 0.7811`) |

### Track II — Zero-Leakage Quantum+AI Dual-Track Fusion (`5` Solvers, `submissions/sheaf_quantum_allostery/learned_fusion.py`)

| Solver ID | Class Name | Paradigm / Subtype | Hardware Tier | Seeded | Leakage Profile (`Full / L2L3 / Strict-L0`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `sqa_af2bind_q1_seeded` | `AF2BindQ1SeededSolver` | `hybrid_prior` / `H-CDQ` | `5B_Early_FTQC` | Yes | **`0.2006 / 0.1941 / 0.2097`** (`1+1>=2` on ALL 3 slices) |
| `sqa_af2bind_q1_blind` | `AF2BindQ1BlindSolver` | `hybrid_prior` / `H-CDQ` | `5B_Early_FTQC` | No | `0.1512 / 0.1426 / 0.1561` (`1+1>=2` on `Strict-L0` & Kinase `0.1992`) |
| `sqa_af2bind_q4_blind` | `AF2BindQ4BlindSolver` | `hybrid_prior` / `H-CDQ` | `5B_Early_FTQC` | No | `0.1449 / 0.1390 / 0.1259` (`H*_ann = 0.6195`) |
| `sqa_af2bind_nisq_k8_blind` | `AF2BindNISQK8BlindSolver` | `hybrid_prior` / `H-CDQ` | `5A_NISQ` | No | `0.1479 / 0.1343 / 0.1292` (`FAR_Z = 18.2%`, `FAR_ann = 45.5%`) |
| `sqa_esmif1_q1_blind` | `ESMIF1Q1BlindSolver` | `hybrid_prior` / `H-CDQ` | `5B_Early_FTQC` | No | Auxiliary frustration ablation ONLY (`0/27 Strict-L0`; logged in `NR-013`) |

### Track III — `5A_NISQ` Circuits & Hybrids (`4` Solvers, `submissions/sheaf_quantum_allostery/nisq_circuits.py`)

| Solver ID | Class Name | Paradigm / Subtype | Hardware Tier | QMode | Description |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `sqa_nisq_chiral_k8` | `NISQChiralXYK8Solver` | `quantum` | `5A_NISQ` | `noisy_simulator` | `K = 8` native 2-CX chiral XY (`4096` shots, Mode A QEM, `hardware_two_stage` verified) |
| `sqa_nisq_chiral_k16_mub` | `NISQChiralXYK16MUBSolver` | `quantum` | `5A_NISQ` | `noisy_simulator` | `K = 16 -> 2x8q` Harada MUB cut (`8192 / gamma_cut^2` effective shots, `hardware_two_stage` verified) |
| `sqa_nisq_hybrid_k8` | `NISQHybridChiralK8Solver` | `hybrid_prior` / `H-CQ` | `5A_NISQ` | `density_matrix` | 3-channel blind fusion with `K = 8` NISQ chiral XY lift (`PR-AUC = 0.0946`) |
| `sqa_nisq_hybrid_k16_mub` | `NISQHybridChiralK16MUBSolver` | `hybrid_prior` / `H-CQ` | `5A_NISQ` | `density_matrix` | 3-channel blind fusion with `K = 16` Harada MUB lift (`PR-AUC = 0.0853`, `Top-5 = 14.8%`) |

## Quickstart (`evalpipe 0.6.1` CLI)

Run unit tests (offline + structure-independent checks):

```bash
uv run pytest -v submissions/sheaf_quantum_allostery
```

Evaluate representative solvers via native `evalpipe 0.6.1` on `tier1_dev` with invariance certification:

```bash
# Track I best Zero-ML blind solver
uv run evalpipe evaluate \
  --solver submissions/sheaf_quantum_allostery/solver.py:LocalHingeBlindSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/sheaf_quantum_allostery/sqa_local_hinge_blind.json

# Track I best Zero-ML seeded solver
uv run evalpipe evaluate \
  --solver submissions/sheaf_quantum_allostery/solver.py:Q1RoqamSeededSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/sheaf_quantum_allostery/sqa_q1_roqam_seeded.json

# Track II flagship Zero-Leakage H-CDQ solver (uses frozen AF2BIND prior cache)
uv run evalpipe evaluate \
  --solver submissions/sheaf_quantum_allostery/learned_fusion.py:AF2BindQ1SeededSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/sheaf_quantum_allostery/sqa_af2bind_q1_seeded.json

# Track III 5A_NISQ circuit solver with hardware_two_stage invariance check
uv run evalpipe evaluate \
  --solver submissions/sheaf_quantum_allostery/nisq_circuits.py:NISQChiralXYK16MUBSolver \
  --tier tier1_dev --mode full --seed 42 --verify-invariance \
  --output outputs/runs/sheaf_quantum_allostery/sqa_nisq_chiral_k16_mub.json
```

## Resolution & Governance Guardrails (`R1`–`R3`)

- **All `28` solvers declare `r3_policy = "native_ca"`:** Track I/III operate natively across `R1` (all-atom), `R2` (backbone), and `R3` (Cα-only) without degenerate collapse; Track II `H-CDQ` solvers fuse frozen priors cleanly at `R1` and `R2` and gracefully fall back (`|ΔPR| <= 1e-12`) to their frozen Track I/III quantum-sheaf core at `R3` or on cache miss.
- **Strict invariance:** All `18` Track I+C and `5` Track II solvers pass `--verify-invariance` (`SE(3) x S_N` drift `0.00e+00 <= 1e-6`), and both standalone Track III `5A_NISQ` solvers pass repaired `evalpipe 0.6.1` `hardware_two_stage` invariance (`3/3` targets, Stage-1 drift `<= 1.52e-13`, `min_xf_rho >= 0.9982`).
- **Zero holdout contamination:** Holdout panels remain completely untouched; see [submissions/README.md](../README.md) for sandbox promotion rules.
