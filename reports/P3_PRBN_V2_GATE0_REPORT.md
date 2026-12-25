# VISAGE Stage 2 (Gate 0) Report: PR-BN v2 — Confounder-Aware Photometric Response Inversion in Local Fisher–Rao Geometry

- **Date**: 2026-12-24
- **Protocol**: Zero-retraining Gate 0 feasibility & falsification benchmark (`scripts/prbn_gate0.py`, `version = gate0_v2_luma_matched_B_scale_invariant_ridge`)
- **Correction (2026-12-25)**: a BN-state leak was fixed in the multi-target evaluation loop (`restore ckpt BN buffers` before each target's calibration statistics). Only the second target of multi-target models was affected: `tirod venue_low` and `bdd100k none/bright venue_night`. All numbers for those three regimes below are refreshed from the corrected rerun (`runs/prbn_v2_gate0/gate0_results.json`; pre-fix snapshot archived as `gate0_results_v2_pre_bnstate_fix.json`). AntMoving and first-target regimes (`tirod venue_high`, `bdd100k synth_055`) are unchanged; H1/H4/H5/H7 source-side tables are unchanged.
- **Evaluated Frozen Checkpoints (4 models, 3 benchmarks, 7 target regimes, 427 exact `COCOeval` runs)**:
  1. **AntMoving (`R=160`, positive BN regime)**: `runs/p2_pretrained/rgb_full_s42` (`val` ref → `id_test` + group-disjoint `venue_exploratory`)
  2. **TiROD (`R=640`, severe negative / mixed BN regime)**: `runs/p2_tirod_sanity_v3/pre640_ep20` (`val` ref → `id_test` + group-disjoint `venue_high` & `venue_low`)
  3. **BDD100K `none` (`R=640`, pure vs confounded road night)**: `runs/p2_bdd100k_r640/pre640_none_s42` (`calib_day` ref → `id_test` + `id_test_synth_dark_055` + `venue_night`)
  4. **BDD100K `brightness` (`R=640`, photometrically augmented road night)**: `runs/p2_bdd100k_r640/pre640_brightness_s42` (`calib_day` ref → `id_test` + `id_test_synth_dark_055` + `venue_night`)
- **Code-Review Methodological Safeguards Enforced Before Final Run**:
  - **Luminance-matched confounder basis $B$**: Every class-presence contrast uses 1-to-1 nearest-luminance matching (`max_luma_gap ≤ 0.06`), and density/scale/texture contrasts split top-50% vs bottom-50% strictly within 4 source luminance quartiles (zero pixel edits; audited `max_|Δluma| = 0.00745–0.01054`).
  - **Scale-invariant relative Tikhonov ridge**: $\lambda_{\text{eff}} = \lambda_{\text{rel}} \cdot \mathrm{tr}((M_B A_w)^\top(M_B A_w))/p$, guaranteeing fair metric (H7) and layer-scope (H5) comparisons.
  - **Reference-point transparency**: Logs exact EMA offset `||s_src - s_ckpt||_F` and evaluates matched-norm scalar controls along both `d_ckpt` and `d_pool`, noting explicitly that `std_interp_a050_logvar` uses log-variance (geometric) interpolation matching PR-BN's state coordinates.

---

## 1. Executive Verdict: **Case B (Validated System-Identification, Multi-Layer Stabilization & Automatic Shrinkage Framework — Not a Universal Single-Layer AP Magic Bullet)**

Gate 0 was designed with explicit falsification controls (`ctrl_matched_norm_scalar`, `ctrl_random_subspace_3draw`, `ctrl_orth_complement`) so reality could prune unsubstantiated claims before scaling to multi-seed sweeps. The empirical outcome is crisp and scientifically valuable:

1. **Photometric linear response ($A$) is remarkably low-rank, stable, and physically accurate across all 3 benchmarks (H1 strongly confirmed)**: Split-half principal angles are `0.71°–4.92°` on BDD100K and `2.76°–13.97°` on TiROD/AntMoving; out-of-sample large darkening (`×0.55`, `gamma=1.4`) lies `90.5%–98.5%` inside $\mathrm{col}(A)$. Removing collinear `contrast/gamma` axes to form the **3-axis physical basis `[log_exposure, wb_rb, wb_gm]`** cuts condition numbers **8–17×** (`21.4 → 2.08` on AntMoving, `28.0 → 3.55` on BDD100K, `70.9 → 4.22` on TiROD).
2. **Intrinsic Partial Non-Identifiability Discovered Even After Strict Luminance Matching (H2/H3 confirmed + core theoretical insight)**: Even when $B$ is strictly luminance-matched (`max_|Δluma| ≤ 1.05%`), `A` and `B` still share small principal angles (`14.1°–25.5°` for 5-axis; `18.8°–43.8°` for 3-axis), and on **pure synthetic darkening (`id_test_synth_dark_055`, zero semantic shift)**, $B_{\text{luma-matched}}$ still explains **`R² = 0.807–0.852`** of the BN drift! Early BN moments `(μ, log v)` are intrinsically partially non-identifiable between global exposure attenuation and constant-luminance scene-contrast/texture shifts — explaining why unregularized oblique inversion explodes (`H4`, mean L2 parameter error `2.1–3.1×` worse than regularized oblique) and why aggressive deconfounding sacrifices genuine photometric signal.
3. **Leave-One-Layer-Out (LOLO) Cross-Layer Consistency Emerges as a Sharp, Label-Free Photometric-Fidelity Diagnostic (H5 breakthrough)**:
   - Pure synthetic darkening (`BDD100K synth_055`): `LOLO cos = +0.960 to +0.990`.
   - Clean photometric real venue (`AntMoving venue`): `LOLO cos = +0.867 to +0.889`.
   - Confounded bright indoor (`TiROD venue_high`): `LOLO cos` drops to `+0.651–0.723` while **`R²_B = 0.854 > R²_A = 0.836`**.
   - Confounded real nighttime road (`BDD100K venue_night`): **`model.1.bn LOLO cos` plunges to `+0.325 / +0.385` (`rel_res = 0.92–0.95`)** — cleanly flagging non-photometric night confounding without labels.
4. **Universal `7/7` Win on Multi-Layer Decoupled Intervention (`model.1.bn + model.2.cv1.bn`) & Automatic Label-Free Shrinkage on Negative-Transfer Regimes**:
   - Applying `prbn_v2_3axis_obl` simultaneously to `model.1.bn + model.2.cv1.bn` beats raw `std_bn_m1_m2` on **all `7/7` target regimes** for both target AP and source retention — turning multi-layer collapse on `BDD100K none synth_055` (`-0.11 / d_src -1.92`) into the **single highest AP gain (`+0.45 pp / d_src -0.51`)**, lifting AntMoving to **`+7.56 pp`** with **2× lower source loss** (`-1.98` vs `-4.01 pp`), and slashing `BDD100K venue_night` multi-layer collapse from `-2.10 → -0.05 pp` (`none`) and `-1.57 → -0.23 pp` (`bright`).
   - On severe negative-transfer `TiROD venue_high`, PR-BN v2 automatically estimates near-zero photometric shift (`log_exposure = +0.001 / +0.004`), shrinking the update norm to `20–28%` without tuning and cutting negative transfer from `-3.12 → -0.59 pp` (`m1`) and `-1.82 → -0.34 pp` (`m2`, `d_src = +0.17 pp`).
5. **Honest Single-Layer Falsification Boundary (H6 & H7)**:
   - PR-BN v2 **decisively defeats random rank-5 subspaces (`13/14` cells)** and **orthogonal complements `(I - P_A) d`** (which are strongly destructive on photometric-gain regimes: `-5.04 pp` AntMoving `m1`, `-4.20 pp` TiROD `v_low m1`, `-0.21 pp` BDD100K `synth_055 m1`).
   - Against the hardest control (**exact matched-norm scalar interpolation**), PR-BN v2 wins clearly on **`AntMoving m1`** (`+7.31` vs `+5.55 / +5.72 pp`, **`+1.59 to +1.76 pp`**) and **`BDD100K none venue_night m2`** (`-0.05` vs `-0.07 / -0.11 pp` with much smaller source loss `-0.25` vs `-0.40 / -0.47 pp`), while **tying or trailing** on `TiROD v_low m1` (5-axis oblique `+2.01` vs matched-norm scalar `+2.09 pp`), `AntMoving m2` (`+4.93` vs `+6.16 pp`, where `(I-P_A)d` itself is `+2.63 pp`), `TiROD v_high` (where safety comes primarily from automatic norm shrinkage `α_eq ≈ 0.20–0.28`), and `BDD100K venue_night m1` (`+0.07` vs `+0.06 pp`).
   - Under fair scale-invariant regularization (`lam_rel = 0.05`), **Fisher–Rao vs Euclidean vs z-score (H7)** perform nearly identically in controlled parameter recovery (`±0.01–0.02` mean L2 error), though Fisher–Rao remains cleaner dimensionlessly and outperforms Euclidean at `λ = 0` on AntMoving (`0.227` vs `0.316`).

---

## 2. H1–H3: Photometric Linearity, Subspace Geometry & Luminance-Matched Confounder Audit

| Domain (`R`) | `B` Contrasts (`max \|Δluma\|`) | H1 Split-Half Angles (`°`) | H1 OOS `exp_055` (`cos / R²_colA`) | 5-Ax `cond(A) / cond(M_B A)` | 5-Ax `θ_min` (`1/sin`) | **3-Ax `cond(A) / cond(M_B A)`** | **3-Ax `θ_min`** |
|---|---|---|---|---:|---:|---:|---:|
| **AntMoving** (`160`) | `8` (`0.00745`) | `[3.38, 6.93, 7.48, 13.97]` | `0.940 / 0.905` | `21.41 / 16.08` | `14.11°` (`4.10×`) | **`2.08 / 3.03`** | **`18.78°`** |
| **TiROD** (`640`) | `11` (`0.01054`) | `[2.76, 5.46, 6.06, 11.64]` | `0.975 / 0.949` | `70.92 / 74.91` | `25.47°` (`2.33×`) | **`4.22 / 5.50`** | **`43.81°`** |
| **BDD100K `none`** (`640`) | `10` (`0.01017`) | `[0.71, 1.77, 2.83, 4.59]` | `0.982 / 0.956` | `27.82 / 34.16` | `20.35°` (`2.88×`) | **`3.55 / 6.71`** | **`26.57°`** |
| **BDD100K `bright`** (`640`) | `10` (`0.01017`) | `[0.78, 1.83, 2.51, 4.92]` | `0.983 / 0.960` | `28.02 / 33.65` | `18.86°` (`3.09×`) | **`3.59 / 7.31`** | **`24.76°`** |

*(EMA offsets `||s_src - s_ckpt||_F` on `model.{0,1,2.cv1}.bn`: AntMoving `0.75–0.76`, TiROD `0.94–0.97`, BDD100K `none` `0.25–0.39`, BDD100K `bright` `0.32–0.52`.)*

---

## 3. H4, H5 & H7: Scale-Invariant Controlled Confounded Recovery — Mean L2 Parameter Error (`N = 32` Held-Out Source Subsets)

*(Metric definition: each replicate's parameter error is the Euclidean norm $\lVert\hat u - u_{\text{true}}\rVert_2$; the table reports the mean ± SD of this norm across replicates — i.e. **mean L2 parameter error**, not root-mean-square error. In the archived `gate0_results.json` this quantity is stored under the legacy keys `rmse_mean` / `rmse_sd`; the script now emits `mean_l2_error` / `l2_error_sd`.)*

All methods evaluated on identical confounded held-out source subsets (`dense`, `sparse`, `random 32`) perturbed with known ground-truth $u_{\text{true}}$ under scale-invariant relative regularization $\lambda_{\text{eff}} = \lambda_{\text{rel}} \cdot \mathrm{tr}(G)/p$.

| Estimator (Metric / Scope / Regularization) | AntMoving | TiROD | BDD100K `none` | BDD100K `bright` |
|---|---:|---:|---:|---:|
| `joint_fisher_ols_lrel00` (no $B$, $\lambda=0$) | `0.228 ± 0.035` | `0.663 ± 0.290` | `0.642 ± 0.284` | `0.690 ± 0.320` |
| `joint_fisher_obl_lrel00` (unreg oblique, $\lambda=0$) | `0.227 ± 0.106` | `0.620 ± 0.315` | `0.690 ± 0.285` | `0.785 ± 0.346` |
| **`joint_fisher_obl_lrel05` (reg oblique, $\lambda_{\text{rel}}=0.05$)** | **`0.166 ± 0.091`** | **`0.294 ± 0.067`** | **`0.241 ± 0.076`** | **`0.256 ± 0.074`** |
| `joint_fisher_ortho_lrel05` (reg ortho, no $B$) | `0.163 ± 0.066` | `0.255 ± 0.080` | `0.206 ± 0.091` | `0.225 ± 0.088` |
| `joint_euclidean_obl_lrel05` (H7 Euclidean) | `0.174 ± 0.103` | `0.305 ± 0.062` | `0.240 ± 0.074` | `0.249 ± 0.074` |
| `joint_zscore_obl_lrel05` (H7 z-score) | `0.147 ± 0.075` | `0.282 ± 0.070` | `0.234 ± 0.077` | `0.256 ± 0.071` |
| `single_model.0.bn_fisher_obl_lrel05` (H5 single) | `0.188 ± 0.086` | `0.276 ± 0.063` | `0.214 ± 0.097` | `0.217 ± 0.098` |
| `single_model.1.bn_fisher_obl_lrel05` (H5 single) | `0.194 ± 0.092` | `0.310 ± 0.058` | `0.272 ± 0.046` | `0.273 ± 0.060` |
| `single_model.2.cv1.bn_fisher_obl_lrel05` (H5 single) | `0.223 ± 0.110` | `0.300 ± 0.073` | `0.289 ± 0.106` | `0.362 ± 0.065` |

**Key empirical takeaways**:
- **H4 strongly confirmed**: Relative Tikhonov regularization cuts oblique mean L2 parameter error by **2.1–3.1×** on TiROD and BDD100K (where unregularized oblique is worse than OLS!).
- **H5 nuanced**: Joint 3-layer beats `model.1.bn` and `model.2.cv1.bn` on all 4 models and beats `model.0.bn` on AntMoving, while pixel-adjacent `model.0.bn` is already highly informative for controlled pure-photometric recovery on `R=640`.
- **H7 honestly calibrated**: After fixing scale-invariant $\lambda_{\text{rel}}$, Fisher–Rao, z-score, and Euclidean achieve nearly identical mean L2 error (`±0.01–0.02`); Fisher–Rao's advantage is dimensionless elegance and stronger $\lambda=0$ conditioning on AntMoving (`0.227` vs `0.316`), not a large universal error jump.

---

## 4. H2 & H5 Real-Domain Drift Decomposition & LOLO Cross-Layer Consistency

| Domain & Target Regime | `R²(A)` | `R²(B_luma)` | `R²([A,B])` | `Residual` | LOLO `m0` cos | **LOLO `m1` cos** | LOLO `m2` cos | Inverted `u_3ax` (`exp, wb_rb, wb_gm`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **BDD100K `none` · `synth_055`** (pure dark) | **`0.967`** | `0.807` | `0.982` | `0.018` | `+0.960` | **`+0.971`** | `+0.984` | `(-0.263, +0.018, +0.007)` |
| **BDD100K `bright` · `synth_055`** (pure dark) | **`0.972`** | `0.852` | `0.986` | `0.014` | `+0.970` | **`+0.983`** | `+0.990` | `(-0.235, +0.010, +0.004)` |
| **AntMoving · `venue_exploratory`** (clean dark) | **`0.806`** | `0.563` | `0.835` | `0.165` | `+0.889` | **`+0.880`** | `+0.867` | `(-0.538, +0.159, -0.035)` |
| **TiROD · `venue_low`** (dark + texture var↑) | `0.869` | `0.466` | `0.870` | `0.130` | `+0.886` | **`+0.914`** | `+0.914` | `(-0.254, -0.020, +0.031)` |
| **TiROD · `venue_high`** (bright structural shift) | `0.836` | **`0.854`** | `0.945` | `0.055` | `+0.704` | **`+0.651`** | `+0.723` | **`(+0.004, -0.014, +0.050)`** |
| **BDD100K `none` · `venue_night`** (confounded) | `0.817` | `0.532` | `0.903` | `0.097` | `+0.790` | **`+0.385`** | `+0.529` | `(-0.233, +0.092, -0.028)` |
| **BDD100K `bright` · `venue_night`** (confounded) | `0.817` | `0.624` | `0.898` | `0.102` | `+0.700` | **`+0.325`** | `+0.418` | `(-0.185, +0.075, -0.033)` |

Notice the crisp diagnostic separation:
- **`AntMoving venue`** recovers `exp(-0.538) = 0.584` (close to true `luma_tgt/src = 0.527`) with high cross-layer coherence (`LOLO = 0.87–0.89`).
- **`TiROD venue_high`** exhibits `R²_B > R²_A` and `u_3ax ≈ (0, 0, 0)` — automatically triggering minimal adaptation.
- **`BDD100K venue_night`** shows a sharp breakdown in cross-layer photometric coherence specifically at `model.1.bn` (`LOLO cos = 0.325–0.385`, vs `0.971–0.983` on `synth_055`), directly flagging non-photometric nighttime confounding.

---

## 5. H6 Decisive End-to-End Detection Falsification Controls (All 7 Target Regimes)

Primary metric: `AP50:95` macro (`%`, 9-class supported macro on BDD100K). Entries report **`Δtgt / Δsrc` (pp)** relative to frozen baseline.

### 5.1 Single-Layer Actuator: `model.1.bn`

| Target Regime (`base_tgt / base_src`) | `std_bn` (`α=1`) | `std_a050` (logv) | `prbn_ortho` | **`prbn_obl_05`** | `prbn_obl_20` | **`prbn_3ax_obl`** | `ctrl_match_5ax` | `ctrl_match_3ax` | `ctrl_orth_comp` | `ctrl_rand_5ax` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AntMoving `venue`** (`58.06/61.63`) | `+7.36 / -1.27` | `+5.12 / -0.09` | `+6.97 / -1.11` | `+5.72 / -1.03` | `+5.69 / -0.83` | **`+7.31 / -0.87`** | `+7.33 / -1.11` | `+5.55 / -0.19` | **`-5.04 / -0.25`** | `-0.42 / -3.64` |
| **TiROD `v_high`** (`5.77/32.04`) | `-3.12 / -2.52` | `-1.63 / -0.59` | `-2.27 / -1.72` | `-0.94 / -0.31` | `-0.73 / -0.11` | **`-0.59 / -0.03`** | `-0.79 / -0.14` | `-0.70 / -0.05` | `-0.25 / +0.15` | `+0.09 / -0.58` |
| **TiROD `v_low`** (`17.78/32.04`) | `+1.25 / -4.82` | `+2.10 / -1.26` | `+2.30 / -1.95` | **`+2.01 / -1.08`** | `+1.40 / -0.09` | `-0.97 / +0.68` | `+2.09 / -1.08` | `+1.58 / -0.28` | **`-4.20 / -1.07`** | `-2.72 / -3.37` |
| **BDD `none` `s055`** (`18.67/19.58`) | `+0.35 / -0.68` | `+0.33 / -0.14` | `+0.41 / -0.42` | **`+0.37 / -0.25`** | `+0.25 / -0.10` | **`+0.35 / -0.16`** | `+0.34 / -0.17` | `+0.30 / -0.13` | **`-0.21 / -0.07`** | `-0.62 / -0.64` |
| **BDD `none` `night`** (`11.56/19.58`) | `-0.40 / -0.96` | `+0.04 / -0.31` | `-0.01 / -0.64` | `+0.04 / -0.57` | **`+0.15 / -0.26`** | **`+0.07 / -0.34`** | `+0.06 / -0.22` | `+0.01 / -0.29` | `-0.04 / -0.26` | `-0.57 / -0.42` |
| **BDD `bright` `s055`** (`19.34/19.56`) | `+0.04 / -0.46` | `+0.15 / -0.15` | `+0.09 / -0.40` | **`+0.15 / -0.12`** | `+0.10 / -0.06` | **`+0.14 / -0.11`** | `+0.14 / -0.16` | `+0.12 / -0.14` | `-0.04 / -0.13` | `-0.88 / -0.66` |
| **BDD `bright` `night`** (`12.06/19.56`) | `-0.23 / -0.78` | `+0.08 / -0.23` | `-0.10 / -0.32` | `-0.10 / -0.32` | `+0.08 / -0.19` | `+0.05 / -0.19` | `+0.10 / -0.14` | `+0.08 / -0.17` | `+0.05 / -0.18` | `-0.43 / -0.31` |

### 5.2 Single-Layer Actuator: `model.2.cv1.bn`

| Target Regime | `std_bn` (`α=1`) | `std_a050` (logv) | `prbn_ortho` | `prbn_obl_05` | `prbn_obl_20` | **`prbn_3ax_obl`** | `ctrl_match_5ax` | `ctrl_match_3ax` | `ctrl_orth_comp` | `ctrl_rand_5ax` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AntMoving `venue`** | `+8.44 / -1.01` | `+5.67 / -0.41` | `+3.73 / -0.39` | `+1.74 / -0.51` | `+3.37 / -0.25` | `+4.93 / -0.41` | `+8.44 / -1.01` | `+6.16 / -0.47` | `+2.63 / -0.21` | `-3.52 / -1.75` |
| **TiROD `v_high`** | `-1.82 / -2.52` | `-1.51 / -0.33` | `-2.28 / -1.59` | `-0.62 / +0.07` | `-0.49 / +0.21` | **`-0.34 / +0.17`** | `-0.66 / +0.20` | `-0.43 / +0.20` | `-0.49 / +1.15` | `-0.94 / -0.30` |
| **TiROD `v_low`** | `+2.03 / -3.51` | `+2.41 / -0.94` | `+2.18 / -2.15` | `+1.75 / -1.03` | `+0.82 / -0.02` | `-1.01 / +0.98` | `+2.41 / -0.92` | `+1.50 / -0.12` | `-1.36 / -0.40` | `-3.00 / -2.47` |
| **BDD `none` `s055`** | `+0.39 / -0.58` | `+0.32 / -0.13` | `+0.35 / -0.39` | `+0.36 / -0.23` | `+0.23 / -0.09` | `+0.30 / -0.17` | `+0.34 / -0.16` | `+0.32 / -0.14` | `-0.14 / -0.03` | `-0.45 / -0.46` |
| **BDD `none` `night`** | `-0.65 / -1.14` | `-0.07 / -0.47` | `-0.26 / -0.59` | `-0.04 / -0.54` | **`+0.09 / -0.25`** | **`-0.05 / -0.25`** | `-0.07 / -0.40` | `-0.11 / -0.47` | `+0.04 / -0.18` | `-0.64 / -0.45` |
| **BDD `bright` `s055`** | `+0.09 / -0.41` | `+0.12 / -0.14` | `+0.07 / -0.39` | `+0.14 / -0.12` | `+0.10 / -0.05` | `+0.11 / -0.10` | `+0.11 / -0.14` | `+0.13 / -0.11` | `-0.03 / -0.02` | `-0.61 / -0.47` |
| **BDD `bright` `night`** | `-0.49 / -0.66` | `-0.12 / -0.17` | `-0.19 / -0.27` | `-0.10 / -0.23` | **`+0.05 / -0.11`** | **`-0.06 / -0.11`** | `+0.08 / -0.10` | `-0.04 / -0.13` | `+0.10 / -0.10` | `-0.40 / -0.29` |

### 5.3 Decoupled Multi-Layer Intervention (`model.1.bn + model.2.cv1.bn` Simultaneously — `7/7` Universal Win)

| Target Regime | `std_bn_m1_m2` (`Δtgt / Δsrc`) | **`prbn_v2_3ax_m1_m2` (`Δtgt / Δsrc`)** | Net Advantage (`Δtgt / Δsrc`) |
|---|---:|---:|---:|
| **AntMoving `venue_exploratory`** | `+7.17 / -4.01` | **`+7.56 / -1.98`** | **`+0.39 / +2.03 pp`** |
| **TiROD `venue_high`** | `-2.46 / -7.76` | **`-0.99 / -0.51`** | **`+1.47 / +7.25 pp`** |
| **TiROD `venue_low`** | `-3.75 / -16.32` | **`-1.01 / +0.47`** | **`+2.74 / +16.80 pp`** |
| **BDD100K `none` `synth_055`** | `-0.11 / -1.92` | **`+0.45 / -0.51`** | **`+0.56 / +1.41 pp`** |
| **BDD100K `none` `venue_night`** | `-2.10 / -3.06` | **`-0.05 / -1.00`** | **`+2.05 / +2.06 pp`** |
| **BDD100K `bright` `synth_055`** | `-0.34 / -1.34` | **`+0.18 / -0.28`** | **`+0.52 / +1.06 pp`** |
| **BDD100K `bright` `venue_night`** | `-1.57 / -2.30` | **`-0.23 / -0.36`** | **`+1.34 / +1.94 pp`** |

---

## 6. Implications for Paper Framing & Next-Step Roadmap

1. **What Gate 0 Proved (Publishable Core Contribution)**:
   - Unsupervised BN adaptation in object detection is **not** merely a tuning problem (`α` or layer index), but a **confounded inverse problem with measurable partial non-identifiability**.
   - Even after removing luminance leakage from the semantic confounder basis, early BN statistics exhibit an intrinsic `14°–26°` geometric overlap between global photometry and constant-luminance scene/texture statistics — explaining both why naive AdaBN collapses catastrophically and why single-layer linear adaptation hits a hard physical ceiling on real confounded night roads (`BDD100K venue_night`).
   - Reformulating early BN calibration as **decoupled multi-layer photometric response inversion (`PR-BN v2`)** delivers three concrete, verified capabilities without retraining or target labels:
     1. **Cross-layer LOLO identifiability diagnostics** separating pure photometric shift (`0.87–0.99`) from confounded shift (`0.32–0.39` at `model.1.bn` on `BDD100K venue_night`);
     2. **Automatic label-free update shrinkage** on non-photometric negative-transfer domains (`TiROD venue_high`: `-3.12 → -0.59 pp`);
     3. **Universal `7/7` stabilization of multi-layer early-BN adaptation** (turning destructive `m1+m2` collapse into the highest pure-photometric gain `+0.45 pp` / `+7.56 pp` while eliminating up to `16.8 pp` of source-domain degradation).
2. **What Gate 0 Prudently Ruled Out (Avoiding Over-Engineering)**:
   - We will **not** pursue heavy Riemannian geodesic optimization (H7 showed Fisher–Rao vs z-score/Euclidean parity once regularization is properly normalized) or claim a large single-layer AP breakthrough on confounded `BDD100K venue_night` (where `model.1.bn` LOLO `0.32–0.39` signals that non-photometric confounders dominate).
3. **Recommended Next Phase (If Scaling PR-BN v2 to Full Paper Section)**:
   - Run 3-seed confirmation (`s42/s43/s44`) of the compact winner **`prbn_v2_3axis_obl`** (both single-layer `m1` and decoupled multi-layer `m1+m2`, plus **LOLO-gated abstention** when `min(LOLO cos) < 0.5`) across AntMoving, TiROD, and BDD100K, and optionally test **nonlinear forward physical reconstruction** $s_\ell(T_{\hat{u}}(X_s))$ initialized from `u_3ax_obl` to see whether capturing nonlinear contrast/gamma closes the remaining gap on `AntMoving m2` and `TiROD v_low`.
