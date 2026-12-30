# Quantum-Walk Dynamic Cavity Allostery: Resolution-Native Watertight Cavities, Damped Mechanical Coupling & Hypercube Push-Open Re-Scanning

> **Status:** `ACTIVE_PROPOSAL`  
> **Target Stage:** Stages 2–4 | **Hypotheses:** `H1`–`H7` (Full-Protein Watertight Delaunay Cavity Masking across `R1`/`R2`/`R3` + Damped Kirchhoff Distal Mechanical Filtering + 12/14-Qubit Hypercube Quantum-Walk 3D Coordinate Push-Open & Post-Opening Cavity Re-Scan `Delta A_opened` + Optional `Strict-L0` Multi-Resolution `O(3)`-Equivariant GVP-GNN) | **Active Submission:** [submissions/quantum_cavity_allostery/](../../submissions/quantum_cavity_allostery/README.md)  
> **Linked Reports:** [experiments/README.md](../README.md), [coherent_damped_allostery.md](coherent_damped_allostery.md), [quantum_solution_roadmap.md](quantum_solution_roadmap.md), [negative_results.md](../negative_results.md), [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md)

---

## 1. Scientific Motivation

Static-apo allosteric pocket discovery faces two coupled challenges across resolution tiers (`R1` atomistic, `R2` `C-beta`, and `R3` low-resolution `C-alpha`-only):

1. **Cavity-Sparsity & Non-Cavity Dilution:** Whole-protein residue scoring without explicit 3D watertight cavity masking dilutes `PR-AUC` across solid non-cavity surface residues—especially on large oligomeric assemblies where true allosteric sites occupy only `3–6%` of distal residues.
2. **Closed & Half-Open Cryptic Pockets:** Purely static cavity detectors excel on giant pre-existing cavities (`DelVol >= 1,000 A^3`), yet struggle on half-open or sealed cryptic crevices (`DelVol < 1,000 A^3`) and lose substantial accuracy under `R1 -> R3` low-resolution degradation.

**Quantum-Walk Dynamic Cavity Allostery (`QCA`)** in [submissions/quantum_cavity_allostery/](../../submissions/quantum_cavity_allostery/README.md) tests whether pairing:
- full-protein resolution-compensated watertight Delaunay cavities (`R1`/`R2`/`R3`),
- finite-rate damped Kirchhoff distal mechanical coupling (suppressing isolated soft loops while preserving low-resolution `C-alpha` stability), and
- **physical 3D coordinate push-open** driven by a `12`- or `14`-qubit hypercube quantum walk (`p = 12` exact statevector FWHT) plus deterministic covalent-preserving relaxation and **post-opening Delaunay re-scanning (`Delta A_opened`)**

improves blind cross-resolution (`R1` / `R2` / `R3`) and kinome (`aux_kinase_allostery`) allosteric discovery under `evalpipe 0.6.1` (`Protocol v3.5`, locked `v1.3` manifests), with an exact static ablation control isolating the marginal gain of dynamic push-open.

---

## 2. Architecture & Four Certified Solvers

All four solvers live self-contained inside [submissions/quantum_cavity_allostery/](../../submissions/quantum_cavity_allostery/README.md), enforce strict `ResolutionTier.R3` purity (`max_heavy_atom_edge_count == 0`, zero accesses to `heavy_atoms_by_idx`, `cb_coords`, or `rsasa_array`), and satisfy `SE(3)` + residue-permutation invariance (`max_abs_score_drift <= 3.7e-13 << 1e-6`).

| Solver (`submissions/quantum_cavity_allostery/`) | Taxonomy & Hardware Tier | External ML (`Strict-L0`) | Mechanism Summary |
| :--- | :---: | :---: | :--- |
| **`qca_qw_backbone`** (`QuantumCavityBackboneSolver`) | `H-CQ` · `5A_Mid_NISQ` (`12q`, `576` 2q gates, `opaque=False`) | **No** (Zero-ML) | Watertight Delaunay (`R1`/`R2`/`R3`) + damped Kirchhoff distal escape + 12-qubit backbone mode hypercube QW + covalent relaxation (`1.65 A`) + post-opening Delaunay re-scan `Delta A_opened`. |
| **`qca_qw_coupled`** (`QuantumCavityCoupledSolver`) | `H-CQ` · `5A_Mid_NISQ` (`14q`, `864` 2q gates, `opaque=False`) | **No** (Zero-ML) | Same watertight + distal foundation with 14-qubit coupled (`8` backbone modes x `<= 6` bulky inward gatekeepers) hypercube QW and coordinated outward gatekeeper clearing before Delaunay re-scan. |
| **`qca_qw_ai3_coupled`** (`QuantumCavityAI3CoupledSolver`) | `H-CDQ` · `5A_Mid_NISQ` (`14q`, `864` 2q gates, `opaque=False`) | **Yes** (`27/27` `Strict-L0`) | Watertight static + dynamically opened cavity field modulated by a multi-resolution (`R1`/`R2`/`R3`) `O(3)`-equivariant GVP-GNN (`multires_gnn.py`) trained on 548 strictly non-homologous AlloBench proteins (excluding all `tier1_dev`, `aux_rigid_negatives`, and `aux_kinase_allostery` UniProts, PDBs, and 5-mer homologs with Jaccard `>= 0.08`). |
| **`qca_static_ai3`** (`QuantumCavityStaticAI3Solver`) | `H-CD` · `classical_cpu_gpu` | **Yes** (`27/27` `Strict-L0`) | Strict static ablation control identical to `qca_qw_ai3_coupled` with dynamic quantum push-open disabled (`push_amp_A = 0.0`). |

---

## 3. Evaluation Results (`evalpipe 0.6.1 / Protocol v3.5`, Locked `v1.3` Manifests)

All runs below were executed on locked `v1.3` development and auxiliary manifests (`tier1_dev` `n = 27`, `aux_kinase_allostery` `n = 18`, `aux_rigid_negatives` `n = 11`; `seed = 42`, `beta = 0.5`, `0` failed targets, fixed denominators, zero inspection of sealed `tier2_holdout` or `tier3_challenge`).

### 3.1 Cross-Resolution `tier1_dev` (`n = 27`), Kinome Transfer (`n = 18`) & Rigid Specificity (`n = 11`)

| Solver | Paradigm / ML | `R1 PR-AUC` | `R2 (Cβ) PR-AUC` | **`R3 (Cα) PR-AUC`** | `R1->R3` Ret. | `R1 / R3 AUROC` | `R1 / R3 Top-5` | `Kinase R1 / R3` | Rigid `Z_res` (`FAR_Z`) | `SE(3)` Drift |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`qca_qw_backbone`** | `H-CQ` (Zero-ML) | **`0.1783`** | `0.1537` | **`0.1487`** | `83.4%` | `0.701 / 0.682` | `29.6% / 14.8%` | `0.201 / 0.166` | `0.394` (`45.5%`) | `2.1e-13` |
| **`qca_qw_coupled`** | `H-CQ` (Zero-ML) | `0.1747` | **`0.1543`** | `0.1485` | **`85.0%`** | `0.702 / 0.682` | `29.6% / 14.8%` | `0.200 / 0.166` | `0.414` (`54.5%`) | `1.5e-13` |
| **`qca_qw_ai3_coupled`** | `H-CDQ` (`Strict-L0`) | `0.1711` | `0.1522` | `0.1306` | `76.3%` | **`0.713 / 0.684`** | **`37.0% / 18.5%`** | **`0.220 / 0.172`** | `0.424` (`72.7%`) | `3.7e-13` |
| `qca_static_ai3` *(Abl.)* | `H-CD` (`Strict-L0`) | `0.1688` | `0.1501` | `0.1306` | `77.4%` | `0.708 / 0.685` | `37.0% / 18.5%` | `0.216 / 0.172` | `0.428` (`72.7%`) | `3.7e-13` |
| *Ref: `cda_gw_rsasa_blind`* | `H-CQ` (Zero-ML) | `0.1657` | `0.1432` | `0.1133` | `68.4%` | `0.691 / 0.654` | `22.2% / 11.1%` | `0.201 / 0.113` | `0.512` (`27.3%`) | `9.0e-14` |
| *Ref: `cda_cldiff_blind`* | `H-CC` (Zero-ML) | `0.1650` | `0.1443` | `0.1130` | `68.5%` | `0.687 / 0.656` | `25.9% / 18.5%` | `0.201 / 0.124` | `0.492` (`45.5%`) | `4.0e-13` |
| *Ref: `cda_hinge_clstat_blind`* | `H-CC` (Zero-ML) | `0.1526` | `0.1423` | `0.1226` | `80.4%` | `0.675 / 0.667` | `22.2% / 18.5%` | `0.199 / 0.145` | **`0.734`** (`18.2%`) | `2.4e-17` |
| *Ref: `cda_gw_rsasa_seeded`* | `H-CQ` (Seeded) | `0.1285` | `0.1203` | `0.1350` | `105.1%` | `0.652 / —` | `22.2% / —` | `0.197 / —` | *N/A* | — |

### 3.2 Preformed vs. Cryptic & Static Cavity-Openness Stratification (`tier1_dev`, `n = 27`)

| Solver | Preformed `R1 / R3` (`n=17`) | Cryptic `R1 / R3` (`n=10`) | Closed / Shallow `DelVol < 100 A^3` (`n=10`) | Half-Open `100–1000 A^3` (`n=9`) | Giant `>= 1000 A^3` (`n=8`) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **`qca_qw_backbone`** | **`0.1756 / 0.1499`** | `0.1828 /` **`0.1467`** | **`0.1260`** `/ 0.1449` | `0.0957 / 0.0792` | `0.3366 /` **`0.2317`** |
| **`qca_qw_coupled`** | `0.1706 / 0.1498` | `0.1819 / 0.1464` | `0.1187 /` **`0.1451`** | `0.0945 / 0.0792` | `0.3350 / 0.2308` |
| **`qca_qw_ai3_coupled`** | `0.1730 / 0.1250` | `0.1680 / 0.1401` | `0.1191 / 0.1274` | **`0.1056 / 0.0879`** | `0.3099 / 0.1826` |
| `qca_static_ai3` *(Abl.)* | `0.1727 / 0.1246` | `0.1622 / 0.1408` | `0.1191 / 0.1272` | `0.0985 / 0.0879` | `0.3099 / 0.1828` |
| *Ref: `cda_gw_rsasa_blind`* | `0.1311 / 0.1110` | **`0.2244`** `/ 0.1173` | `0.1063 / 0.0981` | `0.1051 / 0.0707` | `0.3080 / 0.1803` |

### 3.3 Paired Two-Sided Wilcoxon Diagnostics (`tier1_dev`, `n = 27`)

- **Dynamic Push-Open Pure Ablation (`qca_qw_ai3_coupled` vs. `qca_static_ai3`):** Consistent positive mean lifts on `R1` (`+0.0024`, `0.1688 -> 0.1711`, $p = 0.551$; Cryptic stratum `+0.0058`, Half-Open stratum `+0.0071`, largest target gains on `4AVA` `+0.049`, `2BTZ` `+0.015`, `4M5X` `+0.009`), `R2` (`+0.0021`, $p = 0.313$), and `Kinase R1` (`+0.0033`), with neutral `R3` delta (`0.1306 vs 0.1306`).
- **Head-to-Head vs. Blind CDA (`n = 27`):**
  - `qca_qw_coupled` vs. `cda_gw_rsasa_blind`: `R1` `+0.0091` (`18/9` wins, $p = 0.455$), `R2` `+0.0111` (`14/13`, $p = 0.804$), **`R3` `+0.0352` (`19/8` wins, $p = 0.073$)**.
  - `qca_qw_ai3_coupled` vs. `cda_gw_rsasa_blind`: `R1` `+0.0055` (`16/11` wins, $p = 0.562$), `R2` `+0.0090` (`18/9` wins, $p = 0.400$), `R3` `+0.0172` (`17/10` wins, $p = 0.290$).
  - `qca_qw_ai3_coupled` vs. `cda_hinge_clstat_blind`: `R1` `+0.0185` (`19/8` wins, $p = 0.095$).
- **Effect of Adding Full-Protein Watertight Cavities + Dynamic Re-Scan vs. Non-Cavity Local-Patch Baseline:** Statistically significant across all tiers (`R1` `+0.0834` to `+0.1128`, $p = 0.0010$ to $0.0262$; `R3` `+0.0421` to `+0.0806`, $p = 0.0112$ to $0.0151$).

---

## 4. Honest Scientific Limitations & Next Milestone Gates

1. **Rigid-Negative Specificity Gap (`aux_rigid_negatives`, `n = 11`):** Because rigid non-allosteric proteins also possess static geometric surface cavities, `QCA` currently yields `Z_res = 0.394–0.428` (`FAR_Z = 45.5%–72.7%`), substantially below `cda_hinge_clstat_blind` (`Z_res = 0.7374`, `FAR_Z = 18.2%`). Integrating a whole-protein hinge-contrast suppression gate is the primary Stage 3 priority before any promotion into `src/allostery/`.
2. **Modest Marginal Push-Open Effect Size on Static `tier1_dev`:** While dynamic push-open consistently improves Cryptic (`+0.0058`) and Half-Open (`+0.0071`) targets and produces large local `Delta A_opened` gains, the overall 27-target paired difference against `qca_static_ai3` does not yet reach statistical significance ($p = 0.551$). Expanding push-open coverage beyond `2–6` local centers and calibrating adaptive push amplitudes remain open Stage 3 hypotheses.
3. **No Holm-Corrected Superiority Claim vs. Certified Ceilings:** None of the four `QCA` solvers yet achieves Holm-corrected statistical `SUPERIOR` against CDA or Track B classical ceilings on `n = 27`; sealed `tier2_holdout` and `tier3_challenge` remain strictly untouched.
