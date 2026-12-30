# Quantum-Walk Dynamic Cavity Allostery: Resolution-Native Watertight Cavities, Damped Mechanical Coupling, Unsupervised AI-1 Meta-QW & Hypercube Push-Open Re-Scanning

> **Status:** `ACTIVE_PROPOSAL`  
> **Target Stage:** Stages 2–4 | **Hypotheses:** `H1`–`H7` (Full-Protein Watertight Delaunay Cavity Masking across `R1`/`R2`/`R3` + Damped Kirchhoff Distal Mechanical Filtering + 12/14-Qubit Hypercube Quantum-Walk 3D Coordinate Push-Open & Post-Opening Cavity Re-Scan `Delta A_opened` + Unsupervised MPNN Meta-QW Schedule Compression `AI-1` [`5A_NISQ`, `-33%` 2q gates] + Optional `Strict-L0` Multi-Resolution `O(3)`-Equivariant GVP-GNN `AI-3`) | **Active Submission:** [submissions/quantum_cavity_allostery/](../../submissions/quantum_cavity_allostery/README.md)  
> **Linked Reports:** [experiments/README.md](../README.md), [coherent_damped_allostery.md](coherent_damped_allostery.md), [quantum_solution_roadmap.md](quantum_solution_roadmap.md), [negative_results.md](../negative_results.md), [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md)

---

## 1. Scientific Motivation

Static-apo allosteric pocket discovery faces three coupled challenges across resolution tiers (`R1` atomistic, `R2` `C-beta`, and `R3` low-resolution `C-alpha`-only):

1. **Cavity-Sparsity & Non-Cavity Dilution:** Whole-protein residue scoring without explicit 3D watertight cavity masking dilutes `PR-AUC` across solid non-cavity surface residues—especially on large oligomeric assemblies where true allosteric sites occupy only `3–6%` of distal residues.
2. **Closed & Half-Open Cryptic Pockets:** Purely static cavity detectors excel on giant pre-existing cavities (`DelVol >= 1,000 A^3`), yet struggle on half-open or sealed cryptic crevices (`DelVol < 1,000 A^3`) and lose substantial accuracy under `R1 -> R3` low-resolution degradation.
3. **NISQ Two-Qubit Gate Depth Overhead:** Fixed linear-ramp quantum-walk schedules require deeper circuits (`p = 12`, `576–864` two-qubit `CX` gates) to concentrate probability mass onto frustrated spin-glass ground states. An unsupervised classical edge-conditioned MPNN controller (`AI-1`, `meta_qw.py`) reads the blind cavity spin-coupling graph `G_spin` and predicts target-specific phase/mixer angles `(gamma_t, beta_t)`, compressing circuit depth by **33.3%** (`p = 12 -> p = 8`, zero additional quantum gates) so the 12-qubit backbone solver qualifies directly for near-term **`5A_NISQ`** (`384` 2q gates, `depth_2q = 96`).

---

## 2. Architecture & Eight Certified Solvers

All eight solvers live self-contained inside [submissions/quantum_cavity_allostery/](../../submissions/quantum_cavity_allostery/README.md), enforce strict `ResolutionTier.R3` purity (`max_heavy_atom_edge_count == 0`, zero accesses to `heavy_atoms_by_idx`, `cb_coords`, or `rsasa_array`), and satisfy `SE(3)` + residue-permutation invariance (`max_abs_score_drift <= 3.7e-13 << 1e-6`).

| Solver (`submissions/quantum_cavity_allostery/`) | Taxonomy & Hardware Tier | `p` / 2q Gates | External ML (`Strict-L0`) | Mechanism Summary |
| :--- | :---: | :-: | :---: | :--- |
| **`qca_qw_backbone`** (`QuantumCavityBackboneSolver`) | `H-CQ` · `5A_Mid_NISQ` (`12q`) | `12` / `576` | **No** (Zero-ML) | Watertight Delaunay (`R1`/`R2`/`R3`) + damped Kirchhoff distal escape + 12q backbone QW + covalent relaxation (`1.65 A`) + re-scan `Delta A_opened`. |
| **`qca_qw_coupled`** (`QuantumCavityCoupledSolver`) | `H-CQ` · `5A_Mid_NISQ` (`14q`) | `12` / `864` | **No** (Zero-ML) | Same foundation with 14q coupled (`8` modes x `<= 6` bulky inward gatekeepers) QW and coordinated outward gatekeeper clearing. |
| **`qca_ai1_qw_backbone`** (`QuantumCavityAI1BackboneSolver`) | `H-CDQ` · **`5A_NISQ`** (`12q`) | **`8` / `384`** | Unsupervised Ising `AI-1` | `AI-1` MPNN predicts target-specific `p = 8` angles (`-33%` 2q gates, `depth_2q = 96`, zero protein allosteric labels). |
| **`qca_ai1_p12_qw_backbone`** (`QuantumCavityAI1BackboneDeepSolver`) | `H-CDQ` · `5A_Mid_NISQ` (`12q`) | `12` / `576` | Unsupervised Ising `AI-1` | Depth-matched `p = 12` control isolating `AI-1` schedule vs. fixed analytical ramp. |
| **`qca_ai1_qw_coupled`** (`QuantumCavityAI1CoupledSolver`) | `H-CDQ` · `5A_Mid_NISQ` (`14q`) | **`8` / `576`** | Unsupervised Ising `AI-1` | `AI-1` schedule optimization for the 14q coupled mode-gatekeeper QW (`-33%` 2q gates). |
| **`qca_qw_ai3_coupled`** (`QuantumCavityAI3CoupledSolver`) | `H-CDQ` · `5A_Mid_NISQ` (`14q`) | `12` / `864` | `AI-3` (`27/27` `Strict-L0`) | Watertight static + dynamically opened cavity field modulated by multi-res `O(3)`-equivariant GVP-GNN trained on 548 strictly non-homologous AlloBench proteins. |
| **`qca_ai1_ai3_coupled`** (`QuantumCavityAI1AI3CoupledSolver`) | `H-CDQ` · `5A_Mid_NISQ` (`14q`) | **`8` / `576`** | `AI-1` + `AI-3` (`Strict-L0`) | Combined `AI-1` (`p = 8` circuit compression) + `Strict-L0` `AI-3` cavity targeting & re-ranking. |
| `qca_static_ai3` (`QuantumCavityStaticAI3Solver`) | `H-CD` · `classical_cpu_gpu` | `0` / `0` | `AI-3` (`27/27` `Strict-L0`) | Strict static ablation control identical to `qca_qw_ai3_coupled` with dynamic push-open disabled. |

---

## 3. Evaluation Results (`evalpipe 0.6.1 / Protocol v3.5`, Locked `v1.3` Manifests)

All runs below were executed on locked `v1.3` development and auxiliary manifests (`tier1_dev` `n = 27`, `aux_kinase_allostery` `n = 18`, `aux_rigid_negatives` `n = 11`; `seed = 42`, `beta = 0.5`, `0` failed targets, fixed denominators, zero inspection of sealed `tier2_holdout` or `tier3_challenge`).

### 3.1 Cross-Resolution `tier1_dev` (`n = 27`), Kinome Transfer (`n = 18`) & Rigid Specificity (`n = 11`)

| Solver | Tier / 2q Gates | `R1 PR-AUC` | `R2 (Cβ) PR-AUC` | **`R3 (Cα) PR-AUC`** | `R1->R3` Ret. | `R1 / R3 AUROC` | `R1 JI@5` / `Top-5` | `Kinase R1 / R3` | Rigid `Z_res` (`FAR_Z`) | `SE(3)` Drift |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`qca_qw_backbone`** | `5A_Mid` (`576`) | **`0.1783`** | `0.1537` | `0.1487` | `83.4%` | `0.701 / 0.682` | `0.155 / 29.6%` | `0.201 / 0.166` | `0.394` (`45.5%`) | `2.1e-13` |
| **`qca_qw_coupled`** | `5A_Mid` (`864`) | `0.1747` | `0.1543` | `0.1485` | `85.0%` | `0.702 / 0.682` | `0.154 / 29.6%` | `0.200 / 0.166` | `0.414` (`54.5%`) | `1.5e-13` |
| **`qca_ai1_qw_backbone`** | **`5A_NISQ` (`384`)** | `0.1767` | `0.1543` | `0.1487` | `84.2%` | `0.701 / 0.682` | `0.156 / 29.6%` | `0.200 / 0.165` | `0.407` (`54.5%`) | `1.4e-13` |
| **`qca_ai1_p12_qw_backbone`** | `5A_Mid` (`576`) | `0.1758` | `0.1545` | **`0.1488`** | `84.6%` | `0.701 / 0.682` | `0.156 / 29.6%` | `0.200 / 0.166` | `0.401` (`54.5%`) | `1.5e-13` |
| **`qca_ai1_qw_coupled`** | `5A_Mid` (`576`) | `0.1747` | **`0.1555`** | **`0.1488`** | **`85.2%`** | `0.702 / 0.682` | `0.156 / 29.6%` | `0.201 / 0.166` | `0.407` (`54.5%`) | `1.4e-13` |
| **`qca_qw_ai3_coupled`** | `5A_Mid` (`864`) | `0.1711` | `0.1522` | `0.1306` | `76.3%` | `0.713 / 0.684` | `0.154 /` **`37.0%`** | `0.220 /` **`0.172`** | `0.424` (`72.7%`) | `3.7e-13` |
| **`qca_ai1_ai3_coupled`** | `5A_Mid` (`576`) | `0.1715` | `0.1521` | `0.1302` | `75.9%` | **`0.713 / 0.684`** | **`0.159 / 37.0%`** | **`0.220 / 0.172`** | `0.424` (`72.7%`) | `3.7e-13` |
| `qca_static_ai3` *(Abl.)* | `CPU/GPU` (`0`) | `0.1688` | `0.1501` | `0.1306` | `77.4%` | `0.708 / 0.685` | `0.162 / 37.0%` | `0.216 / 0.172` | `0.428` (`72.7%`) | `3.7e-13` |
| *Ref: `cda_gw_rsasa_blind`* | `5B_FTQC` (`16.5M`) | `0.1657` | `0.1432` | `0.1133` | `68.4%` | `0.691 / 0.654` | `0.139 / 22.2%` | `0.201 / 0.113` | `0.512` (`27.3%`) | `9.0e-14` |
| *Ref: `cda_cldiff_blind`* | `CPU` (`0`) | `0.1650` | `0.1443` | `0.1130` | `68.5%` | `0.687 / 0.656` | `0.142 / 25.9%` | `0.201 / 0.124` | `0.492` (`45.5%`) | `4.0e-13` |
| *Ref: `cda_hinge_clstat_blind`* | `CPU` (`0`) | `0.1526` | `0.1423` | `0.1226` | `80.4%` | `0.675 / 0.667` | `0.123 / 22.2%` | `0.199 / 0.145` | **`0.734`** (`18.2%`) | `2.4e-17` |
| *Ref: `cda_gw_rsasa_seeded`* | `5B_FTQC` (Seed) | `0.1285` | `0.1203` | `0.1350` | `105.1%` | `0.652 / —` | `0.123 / 22.2%` | `0.197 / —` | *N/A* | — |

### 3.2 Preformed vs. Cryptic & Static Cavity-Openness Stratification (`tier1_dev`, `n = 27`)

| Solver | Preformed `R1 / R3` (`n=17`) | Cryptic `R1 / R3` (`n=10`) | Closed / Shallow `DelVol < 100 A^3` (`n=10`) | Half-Open `100–1000 A^3` (`n=9`) | Giant `>= 1000 A^3` (`n=8`) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **`qca_qw_backbone`** | **`0.1756`** `/ 0.1499` | `0.1828 / 0.1467` | **`0.1260`** `/ 0.1449` | `0.0957 / 0.0792` | `0.3366 /` **`0.2317`** |
| **`qca_ai1_qw_backbone`** (`5A_NISQ`) | `0.1730 /` **`0.1502`** | **`0.1831`** `/ 0.1462` | — | — | — |
| **`qca_ai1_qw_coupled`** (`p=8`) | `0.1702 / 0.1498` | `0.1824 /` **`0.1470`** | — | — | — |
| **`qca_qw_ai3_coupled`** | `0.1730 / 0.1250` | `0.1680 / 0.1401` | `0.1191 / 0.1274` | **`0.1056 / 0.0879`** | `0.3099 / 0.1826` |
| **`qca_ai1_ai3_coupled`** (`p=8`) | `0.1729 / 0.1245` | `0.1692 / 0.1399` | — | — | — |
| `qca_static_ai3` *(Abl.)* | `0.1727 / 0.1246` | `0.1622 / 0.1408` | `0.1191 / 0.1272` | `0.0985 / 0.0879` | `0.3099 / 0.1828` |
| *Ref: `cda_gw_rsasa_blind`* | `0.1311 / 0.1110` | **`0.2244`** `/ 0.1173` | `0.1063 / 0.0981` | `0.1051 / 0.0707` | `0.3080 / 0.1803` |

### 3.3 Paired Two-Sided Wilcoxon Diagnostics (`tier1_dev`, `n = 27`)

- **AI-1 Circuit Compression (`p = 8`, `-33%` 2q gates) vs. Fixed `p = 12`:**
  - `qca_ai1_qw_coupled` (`p = 8`, `576` 2q gates) vs. `qca_qw_coupled` (`p = 12`, `864` 2q gates): `R1` `-0.0001` (`13/11` wins, $p = 0.668$), **`R2` `+0.0012`** (`0.1555 vs 0.1543`), **`R3` `+0.0003`** (`14/8` wins, $p = 0.178$, `0.1488 vs 0.1485`).
  - `qca_ai1_qw_backbone` (`5A_NISQ`, `p = 8`, `384` 2q gates) vs. `qca_qw_backbone` (`p = 12`, `576` 2q gates): `R1` `-0.0016` (`12/12` wins, $p = 0.954$; Cryptic `0.1831 vs 0.1828`), **`R2` `+0.0006`** (`13/12`, $p = 0.545$), **`R3` `0.0000`** (`0.1487 vs 0.1487`).
  - `qca_ai1_ai3_coupled` (`p = 8`) vs. `qca_qw_ai3_coupled` (`p = 12`): **`R1` `+0.0004`** (`0.1715 vs 0.1711`, `AUROC 0.7131`, `JI@5 0.1594 vs 0.1538`, Cryptic `0.1692 vs 0.1680`), `R2` `-0.0001` (`AUROC 0.6676 vs 0.6656`), `Kinase R1` `0.2198 vs 0.2197`.
- **Head-to-Head vs. Blind CDA (`n = 27`):**
  - **`qca_ai1_qw_coupled` (`p = 8`) vs. `cda_gw_rsasa_blind`:** `R1` `+0.0090` (`18/9`, $p = 0.413$), `R2` `+0.0123` (`16/11`, $p = 0.400$), **`R3` `+0.0355` (`20/7` wins, two-sided Wilcoxon $p = 0.0463$)**.
  - `qca_qw_ai3_coupled` vs. `cda_gw_rsasa_blind`: `R1` `+0.0055` (`16/11`, $p = 0.562$), `R2` `+0.0090` (`18/9`, $p = 0.400$), `R3` `+0.0172` (`17/10`, $p = 0.290$).
- **Dynamic Push-Open Pure Ablation (`qca_qw_ai3_coupled` vs. `qca_static_ai3`):** Consistent positive mean lifts on `R1` (`+0.0024`, $p = 0.551$; Cryptic `+0.0058`, Half-Open `+0.0071`; `qca_ai1_ai3_coupled` lifts `R1` `+0.0027`, Cryptic `+0.0070`), `R2` (`+0.0021`), and `Kinase R1` (`+0.0033`).

---

## 4. Honest Scientific Limitations & Next Milestone Gates

1. **Rigid-Negative Specificity Gap (`aux_rigid_negatives`, `n = 11`):** Because rigid non-allosteric proteins also possess static geometric surface cavities, `QCA` currently yields `Z_res = 0.394–0.428` (`FAR_Z = 45.5%–72.7%`), substantially below `cda_hinge_clstat_blind` (`Z_res = 0.7374`, `FAR_Z = 18.2%`). Integrating a whole-protein hinge-contrast suppression gate is the primary Stage 3 priority before any promotion into `src/allostery/`.
2. **Modest Marginal Push-Open Effect Size on Static `tier1_dev`:** While dynamic push-open consistently improves Cryptic (`+0.0058` to `+0.0070`) and Half-Open (`+0.0071`) targets and `AI-1` successfully compresses 2-qubit circuit depth by 33% (`5A_NISQ`) while matching or exceeding `p = 12` performance, the overall 27-target paired push-open difference against `qca_static_ai3` does not yet reach statistical significance ($p = 0.551$).
3. **No Holm-Corrected Superiority Claim vs. Certified Ceilings:** None of the eight `QCA` solvers yet achieves Holm-corrected statistical `SUPERIOR` against Track B classical ceilings on `R1` (`n = 27`); sealed `tier2_holdout` and `tier3_challenge` remain strictly untouched.
