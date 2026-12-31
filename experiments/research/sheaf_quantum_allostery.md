# Sheaf–Quantum Allostery: Four-Track First-Principles Research Proposal & Experimental Ledger

> **Status:** `ACTIVE_PROPOSAL`
> **Harness & Benchmark Contract:** `allostery v1.0.0` / `evalpipe 0.6.1` / `Protocol v3.5` / `v1.3` locked manifests (`5/5` SHA-256 verified; holdout panels strictly untouched)
> **Sandbox Package:** [`submissions/sheaf_quantum_allostery/`](../../submissions/sheaf_quantum_allostery/README.md) (`28` registered solvers + Track IV actionability suite)
> **Related Records:** [experiments/README.md](../README.md), [experiments/research/README.md](README.md), and [`NR-011`–`NR-013`](../negative_results.md)

---

## 1. Scientific Motivation & Architectural Pivot

Following the mechanistic falsification of `coherent_damped_allostery` (`NR-011`: unprojected rigid-body zero modes masking overdamped collapse onto `ClDiff`, `3.87x` variance drowning in multiplicative `A_bal * e_dist`, `19.8%` hard `chi <= 0` allosteric blindness, and force-field/resource accounting drift), `sheaf_quantum_allostery` was designed from first principles around four coupled pillars:

1. **Exact Rigid-Body Projection, Series-Compliant Elasticity & Smooth Global Hinge (`elastic_backbone.py`):** Every elastic operator projects strictly onto the $3N - 6$ internal subspace orthogonal to `U_0`, using physically conditioned Hinsen + backbone-angle + H-bond series stiffness so atomistic `R1` detail never over-stiffens intra-domain collective modes relative to `R2`/`R3`, paired with smooth single-band thermal hinge leverage (`C_th`).
2. **Coverage-Complete Local Sheaf–Cavity & Unit-Variance Rank-Probit Fusion (`local_sheaf.py`):** Eliminates hard `chi <= 0` truncation and `90th`-percentile deep-pocket clipping by combining Persistent Sheaf Laplacian (`PSL`) cavity receptivity with `O(3) x S_N`-invariant directional half-space enclosure (`HSE-Overhang`) and fusing local, hinge (`elastic_backbone.py`), and dynamical channels via unit-variance rank-probit free-energy fusion (zero free parameters, zero variance drowning).
3. **Genuine Dynamical & Quantum Non-Redundancy (`propagators.py`):** Replaces overdamped harmonic relaxation with four mathematically distinct coupling engines—exact Schur-complement classical lever (`Vossel`), underdamped resolved-mode quantum susceptibility (`Q1 ROQAM`), gauge-covariant chiral 1-cochain quantum walk (`Q2 Chiral`), and scalar 2-complex Dirac–Hodge operator (`Q4 Dirac–Hodge`)—achieving **`27/27` (`100%`) Axis-5 non-redundancy** against classical overdamped diffusion (`ClDiff`).
4. **Conditional Zero-Leakage Quantum+AI Fusion, `5A_NISQ` Hardware Realization & 3D Actionability (`learned_fusion.py`, `nisq_coarsening.py`, `nisq_circuits.py`, `actionability.py`):** Unifies zero-free-parameter `(0.5, 0.5)` rank-probit `AF2BIND + Quantum-Sheaf` fusion (`H-CDQ`), shear-lock-free `K in {8, 12, 16}` native 2-CX chiral XY circuits with Harada (2024) MUB cutting and Mode A/B QEM, and pole-free exact Shapley + Lahiri spatial block-bootstrap 3D exports validated blindly on `PDB 1NKP`.

---

## 2. Track I — Pure Zero-ML First-Principles Self-Learning Trajectory (Iteration 0 -> Iteration 1)

### 2.1 Iteration 0 Diagnostic Findings & Six First-Principles Cures (`H1`–`H6`)

The initial Iteration 0 prototype (`16` solvers on `v1.3` `tier1_dev`) established clean seeded `1 + 1 >= 2` synergy (`3/3`: `sqa_q1_roqam_seeded = 0.1068`, `sqa_vossel_seeded = 0.1000`, `sqa_q2_chiral_seeded = 0.0996`), while exposing six exact structural/numerical failure modes that were systematically diagnosed and fixed in Iteration 1:

| Root Cause | Iteration 0 Observation | First-Principles Fix (Iteration 1) | Empirical Verification |
| :--- | :--- | :--- | :--- |
| **`RC-1` (`H_global` Lanczos collapse)** | `sqa_hinge_global = 0.0639` with `6/27` `failed_degenerate` on `N > 1000` (`79.1%` raw `<= 0`) | **`H1`:** Smooth single-band thermal hinge `C_th` over resolved low-frequency modes | **`0/27` failures**, `100.0%` non-zero coverage, `PR-AUC 0.0639 -> 0.0837` (`+0.0198`), `Z_res 0.3838 -> 0.7441` |
| **`RC-2` (Blind distal anti-correlation)** | Uniform-mean blind distal readout anti-correlated with cryptic sites (`Vossel -0.21`, `Q2 -0.29`, `Q4_distlev -0.36`) | **`H2`:** CGF selective `DynOnly` + Bayesian distal cavity-marginalized blind readout | All 4 `DynOnly` engines lifted to `AUROC > 0.51` (`Q4 PR 0.0602 -> 0.0712`, beating `ctqw_rin_mohtashim 0.0606`); 3-channel blind still constrained by $s_2/s_1 < 0.4142$ (`NR-012`) |
| **`RC-3` (`90th`-percentile deep-pocket clipping)** | `BURIAL_SURFACE_PERCENTILE = 90.0` amputated `15–35%` of allosteric sites on 6 monomers (`4AVA 0.65`, `2QXF 0.70`, `9FSK 0.73`, `1NB4 0.81`, `7PZR 0.82`, `3V55 0.85`) | **`H3` + `HSE-Overhang`:** Cα-native directional half-space enclosure distinguishing isotropic core burial from concave pockets | Mean `inSurf` jumped to **`98.4%`** (`min 85.0%`; `4AVA`/`2QXF`/`7PZR` -> `1.00`); `sqa_cav_enclosure = 0.0979` (`AUROC 0.6408`), `sqa_local_sheaf_cav = 0.1016` (`1+1>2`) |
| **`RC-4` (`R1 < R2 < R3` over-stiffening)** | `8/8` `H_aniso` solvers inverted `R1 < R2 < R3` due to extreme backbone/H-bond stiffness contrast | **`H4`:** Series-compliant `H_aniso` spectral conditioning | Eliminated `R1 < R3` inversion across blind/seeded fusions (`sqa_q1_roqam_seeded 0.1291 -> 0.1315 -> 0.1260`, `0` R2/R3 failures) |
| **`RC-5` (`Q4` dangling-tree floor)** | `sqa_q4_dyn_only` (`0.679`) & `sqa_q4_dirac_blind` (`0.457`) failed `SE(3)` invariance on `2HIG` via `1e-30` denominator noise | **`H5`:** Relative-scale self-return floor (`1e-12 * max(diag)`) & tree-vertex mask | **`0.00e+00`** invariance drift across all `Q4` solvers |
| **`RC-6` (`Vossel` homo-tetramer tie swap)** | `sqa_vossel_dyn_only` (`7.99e-4`) & `sqa_vossel_blind` (`2.66e-4`) broke tie symmetry on `2HIG` | **`H6`:** Symmetry-stable mid-rank snapping in `rank_probit_unit_var` | **`18/18` Track I+C solvers PASS `--verify-invariance` at `0.00e+00` drift** |

### 2.2 Iteration 1 Master Benchmark Table (`18` Solvers: Track I + Track C `5A_NISQ`)

Evaluated via native `evalpipe 0.6.1 --mode full --seed 42 --verify-invariance` on locked `v1.3` panels (`n_failed == 0` and `max_abs_score_drift == 0.00e+00` for all `18/18` solvers):

| Solver | Tax / Sub | Seed | `tier1_dev` PR-AUC (`ΔIter0`) | Pre (17) | Cry (10) | AUROC | EF@5% | Top-5 | max-JI@5 | Ctrl 2A (`n`; Z) | `Z_res` / `H*_ann` | `FAR_Z` / `FAR_ann` | Kinase PR (18) | `R1->R2->R3` PR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sqa_psl_cavity` | `classical` | No | `0.0881` (`-0.0032`) | `0.0831` | `0.0967` | `0.5791` | `1.81` | `0.074` | `0.0823` | `1/27` (`0.31`) | `0.5522 / 0.4512` | `0.364 / 0.818` | `0.0860` | `0.0881->0.0921->0.0893` |
| `sqa_cav_enclosure` | `classical` | No | `0.0979` (new) | `0.0901` | `0.1112` | `0.6408` | `2.27` | `0.000` | `0.0974` | `5/27` (`1.00`) | `0.3805 / 0.5320` | `0.727 / 0.545` | `0.1307` | `0.0979->0.0982->0.0940` |
| `sqa_local_sheaf_cav` | `H-CC` | No | **`0.1016`** (new) | `0.0888` | `0.1232` | `0.6388` | `2.35` | `0.037` | `0.0958` | `4/27` (`0.80`) | `0.4949 / 0.4141` | `0.091 / 0.909` | `0.1043` | `0.1016->0.1034->0.0977` |
| `sqa_hinge_global` | `classical` | No | `0.0837` (`+0.0198`) | `0.0930` | `0.0679` | `0.5496` | `1.38` | `0.074` | `0.0713` | `2/27` (`0.30`) | `0.7441 / 0.4646` | `0.545 / 0.182` | `0.0968` | `0.0837->0.0811->0.0836` |
| `sqa_vossel_dyn_only` | `classical` | No | `0.0620` (`+0.0007`) | `0.0611` | `0.0635` | `0.5101` | `1.16` | `0.037` | `0.0727` | `0/27` (`0.06`) | `0.6195 / 0.7845` | `0.000 / 0.727` | `0.0982` | — |
| `sqa_q1_dyn_only` | `quantum` | No | `0.0580` (`+0.0003`) | `0.0546` | `0.0639` | `0.5310` | `0.94` | `0.000` | `0.0629` | `0/27` (`-0.16`) | `0.6465 / 0.5219` | `0.182 / 0.364` | — | — |
| `sqa_q2_dyn_only` | `quantum` | No | `0.0560` (`+0.0073`) | `0.0561` | `0.0559` | `0.5415` | `1.07` | `0.037` | `0.0537` | `0/27` (`0.19`) | `0.7407 / 0.6027` | `0.636 / 0.364` | — | — |
| `sqa_q4_dyn_only` | `quantum` | No | `0.0712` (`+0.0109`) | `0.0695` | `0.0741` | `0.5134` | `1.14` | `0.000` | `0.0655` | `0/27` (`-0.14`) | `0.5421 / 0.4478` | `0.364 / 0.455` | `0.0592` | — |
| **`sqa_local_hinge_blind`** | `H-CC` | No | **`0.1042`** (new) | `0.1020` | `0.1080` | `0.6248` | `2.43` | `0.074` | `0.1019` | `6/27` (`0.62`) | `0.4781 / 0.5522` | `0.545 / 0.000` | `0.1354` | `0.1042->0.1040->0.1094` |
| `sqa_vossel_blind` | `H-CC` | No | `0.0803` (`+0.0005`) | `0.0802` | `0.0803` | `0.6071` | `1.81` | `0.111` | `0.0901` | `4/27` (`0.47`) | `0.5051 / 0.6128` | `0.182 / 0.545` | **`0.1497`** | `0.0803->0.0808->0.0801` |
| `sqa_vossel_seeded` | `H-CC` | Yes | **`0.1119`** (`+0.0119`) | `0.1048` | `0.1238` | `0.6822` | `2.48` | `0.074` | `0.1164` | `4/27` (`0.58`) | `0.3704* / 0.6094*` | `0.909* / 0.273*` | `0.1042` | `0.1119->0.1135->0.1081` |
| `sqa_q1_roqam_blind` | `H-CQ` | No | `0.0945` (`+0.0078`) | `0.0888` | `0.1040` | `0.6346` | `1.99` | `0.037` | `0.0987` | `3/27` (`0.43`) | `0.5219 / 0.7205` | `0.455 / 0.091` | `0.1209` | `0.0945->0.0937->0.1047` |
| **`sqa_q1_roqam_seeded`** | `H-CQ` | Yes | **`0.1291`** (`+0.0223`) | `0.1233` | `0.1389` | `0.6805` | `3.04` | `0.148` | `0.1238` | `6/27` (`0.51`) | `0.6027* / 0.5051*` | `0.182* / 0.727*` | `0.0925` | `0.1291->0.1315->0.1260` |
| `sqa_q2_chiral_blind` | `H-CQ` | No | `0.0921` (`+0.0140`) | `0.0938` | `0.0893` | `0.6060` | `2.23` | `0.111` | `0.1002` | `3/27` (`0.50`) | `0.4714 / 0.6566` | `0.455 / 0.273` | `0.1146` | `0.0921->0.0909->0.0910` |
| `sqa_q2_chiral_seeded` | `H-CQ` | Yes | **`0.1104`** (`+0.0108`) | `0.0922` | `0.1413` | `0.6820` | `2.52` | `0.148` | `0.1223` | `3/27` (`0.60`) | `0.4815* / 0.5993*` | `0.727* / 0.455*` | `0.0899` | `0.1104->0.1108->0.1069` |
| `sqa_q4_dirac_blind` | `H-CQ` | No | `0.0884` (`+0.0077`) | `0.0872` | `0.0903` | `0.6161` | `2.29` | `0.074` | `0.1030` | `2/27` (`0.47`) | **`0.6970 / 0.7811`** | **`0.091`** `/ 0.545` | `0.1150` | `0.0884->0.0912->0.0839` |
| `sqa_nisq_hybrid_k8` | `H-CQ` | No | `0.0946` (new) | `0.0903` | `0.1019` | `0.6035` | `2.59` | `0.111` | `0.1001` | `4/27` (`0.44`) | `0.4377 / 0.5926` | `0.545 / 0.364` | `0.1095` | `0.0946->0.0953->0.0967` |
| `sqa_nisq_hybrid_k16_mub` | `H-CQ` | No | `0.0853` (new) | `0.0823` | `0.0905` | `0.6112` | `2.22` | `0.148` | `0.1139` | `4/27` (`0.51`) | `0.5892 / 0.6061` | `0.455 / 0.182` | `0.1236` | `0.0853->0.0845->0.0903` |

_*Seeded rigid-negative metrics come from `evalpipe specificity` `pseudo_seed_diagnostic` (`not_applicable_seed_required`)._

- **Strict `1 + 1 >= 2` & `N4` Null Survival:**
  - **Seeded (`3/3` PASS `1 + 1 >= 2`):** `sqa_q1_roqam_seeded` (`0.1291`, `+0.0249` vs `sqa_local_hinge_blind`, `p = 0.0065`) beats `N4` random-seed null by **`+0.0396` PR-AUC (`p = 4.80e-5`)** and **`+0.0725` AUROC (`p = 2.00e-6`)**; `sqa_vossel_seeded` (`0.1119`) beats `N4` by `+0.0206` PR (`p = 0.0081`) / `+0.0791` AU (`p = 1.00e-6`); `sqa_q2_chiral_seeded` (`0.1104`) beats `N4` by `+0.0220` PR (`p = 0.0030`) / `+0.0852` AU (`p = 9.00e-6`). All three crush `naive_proximity` (`26/1/0` to `27/0/0`, `p = 0.0`).
  - **Blind (`2/8` PASS `1 + 1 >= 2`):** `sqa_local_sheaf_cav` (`0.1016`) and `sqa_local_hinge_blind` (`0.1042`, `FAR_ann = 0.000`) pass strict `1 + 1 > 2`. Equal-weight `1/3` blind dynamics (`s_2/s_1 < 0.4142` vs `local_sheaf_cav` $s = +0.4573$) dilute `tier1_dev` PR-AUC (logged permanently in `NR-012`) yet deliver strong Pareto gains in rigid-negative specificity (`sqa_q4_dirac_blind`: `Z_res = 0.6970, H*_ann = 0.7811, FAR_Z = 9.1%`; `sqa_q1_roqam_blind`: `H*_ann = 0.7205, FAR_ann = 9.1%`) and Kinase `1+1>2` (`sqa_vossel_blind = 0.1497`).
- **Axis-5 Non-Redundancy vs. `ClDiff` (`6/6` Engines, `27/27 = 100%` Non-Redundant):**
  - `sqa_vossel_dyn_only` (raw Mantel `0.4105`, detrended Sp `0.0939`), `sqa_q1_dyn_only` (`0.4271`, `0.3722`), `sqa_q2_dyn_only` (`0.4805`, `0.1978`), `sqa_q4_dyn_only` (`0.4280`, `0.1435`), `sqa_nisq_hybrid_k8` (`-0.0721`, `0.0189`), `sqa_nisq_hybrid_k16_mub` (`0.1329`, `0.1105`) — **all `< 0.75` on `27/27` targets**.

---

## 3. Track II — Zero-Leakage Quantum+AI (`H-CDQ`) Dual-Track Fusion

All `5` Track II solvers (`learned_fusion.py`) use exact zero-free-parameter `(0.5, 0.5)` unit-variance rank-probit fusion over frozen `AF2BIND` (AlphaFold2 `model_1_ptm` backbone temporal training cutoff `PDB <= 2018-04-30`, yielding `24/27` `L2/L3`-clean and `14/27` post-cutoff `Strict-L0` targets) or auxiliary `ESM-IF1` priors and frozen Track I/III quantum-sheaf cores. All `5/5` achieve `invariance_passed == True` (`0.0e+00` drift), `n_failed == 0`, `27/27` (`tier1_dev`) and `18/18` (`aux_kinase_allostery`) live cache hits, `27/27` `R1->R2` fusion parity, and `27/27` exact `R1->R3` graceful fallback (`|ΔPR| <= 1e-12`).

### 3.1 Mandatory Triple-Slice Co-Reporting (`Full 27` | `L2/L3 24` | `Strict-L0 14`)

| Solver | Track / Tier | Mode | Full PR-AUC (`27`) | Pre (17) / Cry (10) | Full AUROC | EF@5% | Top-5 | max-JI@5 | `L2/L3` PR (`n`) | `Strict-L0` PR (`n`) | `Z_res` / `H*_ann` | `FAR_Z` / `FAR_ann` | Kinase PR (`18`) | `R1->R2->R3` PR |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `af2bind` (DL ref) | ref | — | `0.1669` | `0.1380 / 0.2161` | `0.7194` | `3.42` | `0.259` | `0.1456` | `0.1534` (`24`) | `0.1452` (`14`) | `0.6532 / 0.5387` | `0.2727 / 1.0000` | `0.1950` | — |
| `apop` (Zero-ML ref) | ref | — | `0.1553` | `0.1637 / 0.1409` | `0.6634` | `3.29` | `0.222` | `0.1334` | `0.1431` (`24`) | `0.1685` (`14`) | — | — | — | — |
| `deepallo` (Hybrid ref) | ref | — | `0.2087` | `0.1764 / 0.2635` | `0.6807` | `4.96` | `0.407` | `0.1799` | `0.2157` (`24`) | `0.1703` (`14`) | — | — | — | — |
| `grasp` (DL ref) | ref | — | `0.2158` | `0.1656 / 0.3012` | `0.6699` | `4.12` | `0.296` | `0.1455` | `0.1837` (`24`) | `0.1544` (`14`) | — | — | — | — |
| **`sqa_af2bind_q1_seeded`** | B / `5B_Early_FTQC` | seeded | **`0.2006`** | `0.1872 / 0.2234` | **`0.7444`** | `4.29` | `0.296` | `0.1747` | **`0.1941`** (`24`) | **`0.2097`** (`14`) | `0.4747* / 0.4680*` | `0.4545* / 0.7273*` | `0.1802` | `0.2006->0.1945->0.1260` |
| **`sqa_af2bind_q1_blind`** | B / `5B_Early_FTQC` | blind | `0.1512` | `0.1308 / 0.1858` | `0.7166` | `3.09` | `0.296` | `0.1424` | `0.1426` (`24`) | **`0.1561`** (`14`) | `0.5017 / 0.6162` | `0.5455 / 0.6364` | **`0.1992`** | `0.1512->0.1454->0.1047` |
| `sqa_af2bind_nisq_k8_blind` | C / `5A_NISQ` | blind | `0.1479` | `0.1315 / 0.1759` | `0.6980` | `3.31` | `0.185` | `0.1460` | `0.1343` (`24`) | `0.1292` (`14`) | `0.4343 / 0.5690` | `0.1818 / 0.4545` | `0.1586` | `0.1479->0.1466->0.0967` |
| `sqa_af2bind_q4_blind` | B / `5B_Early_FTQC` | blind | `0.1449` | `0.1354 / 0.1610` | `0.6965` | `3.48` | `0.185` | `0.1202` | `0.1390` (`24`) | `0.1259` (`14`) | `0.4411 / 0.6195` | `0.9091 / 0.7273` | `0.1934` | `0.1449->0.1399->0.0839` |
| `sqa_esmif1_q1_blind` *(aux)* | B / `5B_Early_FTQC` | blind | `0.0892` | `0.0801 / 0.1048` | `0.6106` | `2.76` | `0.111` | `0.1037` | `0.0960` (CATH 10) / `0.1180` (Cons 1) | N/A (`0/27`) | `0.4848 / 0.6566` | `0.5455 / 0.1818` | `0.0801` | `0.0892->0.0879->0.1047` |

_*Seeded rigid-negative values report `pseudo_seed_diagnostic`. Reference rows (`apop`, `deepallo`, `grasp`) report `L2/L3` and `Strict-L0` columns on `AF2BIND`'s matched `n = 24` and `n = 14` slices for apples-to-apples pairing (each baseline's own leakage slices live in `experiments/benchmarks/*.md`)._

### 3.2 Key Track II Scientific Findings

- **Triple-Slice `1 + 1 >= 2` Breakthrough (`sqa_af2bind_q1_seeded`):** Beats BOTH standalone `AF2BIND` (`+0.0337` Full `17/10 p=0.0741`; `+0.0407` L2/L3 `15/9 p=0.0758`; **`+0.0645` Strict-L0 `9/5 p=0.0676, Bayes P=0.8965`**) AND `sqa_q1_roqam_seeded` (`+0.0715 p=0.0048` Full; `+0.0645 p=0.0170` L2/L3; `+0.0512 p=0.0209` Strict-L0), crushes `N4` random-seed null (`+0.0548` PR `p = 2e-6`, `+0.0435` AU `p = 2e-6`), beats `apop` (`p = 0.0327` Full, `p = 0.0302` L2/L3), `ctqw_rin_mohtashim` (`+0.1400 p = 0.0002`), and `naive_proximity` (`27/0/0 p = 0.0`), and **outperforms all 44 repository baselines on `Strict-L0` under both definitions**: on `AF2BIND`'s matched `n = 14` slice (`0.2097` vs. `deepallo 0.1703`, `apop 0.1685`, `unisite_3d 0.1655`, `grasp 0.1544`, `fpocket_drug_score 0.1521`, `af2bind 0.1452`, `pykvfinder 0.1166`) and against every powered baseline's own `Strict-L0` slice (next best: `fpocket_drug_score 0.2002 [n=12]`, `grasp 0.1581 [n=4]`, `apop 0.1553 [n=27]`, `pykvfinder 0.1472 [n=27]`, `af2bind 0.1452 [n=14]`, `deepallo 0.0653 [n=8]`; `pesto n=1` unpowered).
- **Leakage Inversion & Specificity Gains:** As homology overlap is stripped (`Full -> L2/L3 -> Strict-L0`), standalone `AF2BIND` decays monotonically (`0.1669 -> 0.1534 -> 0.1452`), whereas `sqa_af2bind_q1_seeded` rises to `0.2097` and blind `sqa_af2bind_q1_blind` flips from `-0.0158` to **`+0.0109` (`0.1561`, PASS `1+1 >= 2` on `Strict-L0`)**, also beating standalone `AF2BIND` on out-of-distribution kinases (`0.1992` vs. `0.1950`) and slashing annular false alarms on rigid negatives (`FAR_ann: 1.0000 -> 0.6364`, and `0.4545` for `sqa_af2bind_nisq_k8_blind`).
- **Exact Quantitative Verification of the Equal-Weight Fusion Condition:** `AF2BIND` + `sqa_q1_roqam_seeded` satisfies $s_2/s_1 = 0.7842$, $\rho = +0.2325 \ll \rho^*_{\text{eq,marg}} = +0.5909$ (`eq_pred = True` on all 3 slices), whereas blind `AF2BIND` + `sqa_q1_roqam_blind` sits in the unequal-SNR regime ($s_2/s_1 = 0.5666$, $\rho = +0.3054 > \rho^*_{\text{eq,marg}} = +0.2247$, $\alpha^*_{\text{LDA}} = 0.3159$).
- **Auxiliary `ESM-IF1` Negative Result:** `sqa_esmif1_q1_blind` has `0/27 Strict-L0` coverage and near-zero allosteric separation ($s = +0.0885$, cryptic $-0.0582$, Full `PR-AUC = 0.0892`, Kinase `0.0801`), permanently excluded from zero-leakage claims (`NR-013`).

---

## 4. Track III — `5A_NISQ` Hardware-Physics & Remote Qiskit / GPU Certification

1. **Shear-Lock-Free Stage A/B Coarsening (`27/27` `tier1_dev`, up to `N = 2,108`):** Stage-A median Mantel `0.8381`; Stage-B median Mantel `K=8: 0.8415 (18/27 >= 0.75)`, `K=12: 0.8371 (21/27)`, `K=16: 0.8733 (20/27)`; `Delta_c <= 4`, median cycle rank `beta_1 = 6 / 10 / 13`. On `N <= 400` (`n = 6`), 6-DOF RTB (`5B_Early_FTQC`) passes **`6/6`** (median Mantel `0.9037`) vs. 3-DOF translational shear-locked control **`0/6`** (`0.3621` / `0.2312`).
2. **Remote Qiskit `2.6.3` / Aer `0.18.4` & OpenQASM 3 Certification:** **`81/81`** native `{rz, sx, x, cx}` OpenQASM 3 circuits parsed cleanly (`opaque_multi_qubit_unitary = False`); Aer full `2^8` SV vs. NumPy 1-hot parity `3.11e-15..4.55e-15`. All-to-All passes `5A_NISQ` (`<= 400 CX, <= 120 d_2q, >= 0.25 F_est`) on **`27/27`** across `K = 8, 12, 16`. On IBM Heavy-Hex, uncut `K = 16` hits a SWAP routing wall (`716 CX, d_2q = 259, F_est = 0.1163, 1/27`), cured by **Harada (2024) MUB `2x8q` cutting** (`<= 231 CX, d_2q <= 135, F_est >= 0.4996, 25/27` strict pass; `3.1x` fewer CX & `4.3x` higher `F_est`).
3. **Remote Blackwell RTX PRO 6000 GPU Mode A/B QEM (`2.04 s` across all 27):** Mode B Strang 1-hot Selective Partial PEC (`ZERO SV`) verified exact `O(dt^2)` halving (`K=8: 4.0086, 4.0021`, `|Tr-1| <= 2.89e-14`; `K=12: 4.0080, 4.0020`, `<= 3.47e-14`). At nominal `p_2 = 3e-3, p_ro = 0.01`, Mode A (`SV + M3 + ZNE`) achieves **`27/27` Spearman `>= 0.85`** across `K = 8, 12, 16` even after exact Harada MUB shot deflation (`gamma_cut^2 in [1.29x, 18.63x]`, median `4.24x`: `min 0.862, med 0.971`). Live Aer `1SUG` Mode A slashes Frobenius error **`22.0x`** (`0.5636 -> 0.0256`, Spearman `1.0000`).
4. **Native `evalpipe 0.6.1` `hardware_two_stage` Verification (`3/3` Targets: `1SUG`, `1XTT`, `2HIG`):** Both `sqa_nisq_chiral_k8` (`PR 0.0731, AU 0.5226, Stage-1 <= 4.61e-14, NSR 0.0988..0.1388`) and `sqa_nisq_chiral_k16_mub` (`PR 0.0736, AU 0.5235, Stage-1 <= 1.52e-13, NSR 0.0895..0.2139`) **PASS `3/3`** with `0` failures and explicit `gamma_cut^2` shot-deflation logging.

---

## 5. Track IV — Pre-Registered Blind c-Myc/Max (`PDB 1NKP`) & 3D Actionability

Evaluated blindly across `10` frozen Track I–III solvers on three crystallographic assemblies parsed from `pdb_00001nkp.cif` (`1.8 Å` `R1`; E-box DNA, solvent, and terminal cloning tags `GH`/`GGC` stripped): `heterodimer_AB` (`163` WT aa, `M_b = 8`), `heterotetramer_ABDE` (`324` WT aa, `M_b = 12`), and `monomer_A_control` (`83` WT aa, `M_b = 8`, interface-exposure control with explicit solution-state IDP caveat). Exact Shapley attribution achieved `max_shapley_err <= 2.2e-16` across all `30` solver × assembly runs, and `48` 3D viewer exports (Mol*, ChimeraX, PyMOL) were generated across `12` representative champion bundles.

- **Folded Heterodimer (`A+B`):** Site A (`Myc 366–378`) ranked in the top quintile across both Zero-ML (`sqa_local_hinge_blind = 0.822`, `sqa_nisq_hybrid_k8 = 0.797`) and `H-CDQ` (`sqa_af2bind_nisq_k8_blind = 0.831` Rank-1 `JI = 0.47`, `sqa_af2bind_q1_blind = 0.813`). E-box DNA-anchor seeded `sqa_q1_roqam_seeded` transmitted long-range mechanical coupling directly to Site B (`Myc 402–409`, `0.786`) and the zipper specificity tetrad (`Arg423–Arg424 / Max Gln91–Asn92`, `0.866`, Rank-1 `JI = 0.29`).
- **Physiological Heterotetramer (`A+B+D+E`):** Quaternary assembly shifted leverage decisively onto the antiparallel tetramer salt-bridge interface (`sqa_q1_roqam_blind 0.417 -> 0.709`, `sqa_q1_roqam_seeded 0.518 -> 0.755`, `sqa_af2bind_q1_blind 0.383 -> 0.847`, `sqa_af2bind_nisq_k8_blind 0.574 -> 0.813`, `sqa_af2bind_q1_seeded 0.425 -> 0.874` Rank-1 & Rank-2), collapsing to `0.202–0.485` in dissociated `monomer_A_control`.
- **Honest Druggability Disclosure:** External FTMap consensus strength `S` is not yet computed (`druggability_tier = unverified_requires_ftmap`; Kozakov et al. 2015 requires `S > 16` and `< 8 Å` secondary consensus site). Folded `1NKP` coiled-coil hits are therefore reported strictly as cryptic PPI-disruption / quaternary-interface mechanical vulnerability rather than preformed druggable pockets.

---

## 6. Governance, Limitations & Next-Stage Graduation Criteria

- **Honest Limitations:** (1) Pure Zero-ML blind `sqa_local_hinge_blind` (`0.1042`) remains below `pykvfinder` (`0.1472`) and `apop` (`0.1553`) on `tier1_dev` because Cα-native local geometry lacks full-atom alpha-sphere cleft resolution and blind 3-channel dynamical fusion suffers unequal-SNR dilution ($s_2/s_1 < 0.4142$); (2) no solver claims exponential quantum speedup (all `5B_Early_FTQC` and `5A_NISQ` solvers respect polynomial complexity bounds and disclose exact resource/MUB shot overhead); (3) `tier1_dev` remains the exclusive development panel (`m_explore` discipline strictly enforced; holdout panels remain 100% locked until formal graduation).
- **Recommended Graduation Path:** Advance `sqa_af2bind_q1_seeded` (seeded `H-CDQ` champion), `sqa_q1_roqam_seeded` (Zero-ML seeded champion), `sqa_local_hinge_blind` / `sqa_q4_dirac_blind` (Zero-ML blind & specificity Pareto leaders), and `sqa_nisq_chiral_k8` / `sqa_nisq_chiral_k16_mub` (`5A_NISQ` hardware-physics verifiers) after pre-registered full-atom local-receptivity refinement if blind Zero-ML parity with `apop`/`pykvfinder` is targeted before any single-shot holdout evaluation.
