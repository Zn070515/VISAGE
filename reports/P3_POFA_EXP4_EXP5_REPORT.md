# VISAGE Stage 2 Final Report (Exp 4 & Exp 5): Physics-Guided Constrained Output-Feedback Adaptation (`POFA-v1`)

- **Date**: 2026-12-25
- **Scripts & Tests**:
  - Exp 4: `scripts/exp4_output_feedback.py` (`exp4_output_feedback_v1`), `tests/test_exp4_output_feedback.py` (`6/6` passed)
  - Exp 5: `scripts/exp5_blind_validation.py` (`exp5_pofa_v1_frozen_blind_v1`), `tests/test_exp5_blind_validation.py` (`2/2` passed)
  - Independent adversarial code reviews completed and all Critical/Major findings fixed prior to GPU runs.
- **Raw Artifacts**:
  - `runs/exp4_output_feedback/exp4_results.json` (`162.6s`, 12 models × 7 regimes = 21 instances; bit-exact parity verified on `min_lolo_cos`, `u_3ax_obl`, and all 11 action Fisher norms against `confirm_p0_results.json`).
  - `runs/exp5_blind_validation/exp5_results.json` (4 suites: **41 completely unseen blind instances** across YOLOv8n cross-architecture, TiROD 4 unseen weather conditions, BDD100K 4 unseen stress/weather regimes + **21 equal-budget `N=64` controls** on the original 7 regimes).
- **Zero retraining** across all 62 model-target instances.

---

## 1. Executive Verdict

Following the falsification of four structured BN/logit operator alternatives (`PR-BN v2` vs matched scalar, global/local logit CFAR, foreground/robust BN + GT Oracle, and A/B/N channel-wise purity weighting), we shifted focus from designing complex actuators to **Physics-Guided Constrained Output-Feedback Adaptation (`POFA-v1`)** — deciding *when, where, and how strongly* to apply or abstain from a compact pool of simple frozen-weight BN actuators ($\mathcal{A}_5 = \{\text{keep}, \alpha=0.25, \alpha=0.50, \text{std\_seq}, \text{prbn\_3ax}\}$).

1. **Label-free output feedback strongly ranks candidate interventions (Exp 4, 21 instances)**:
   - After eliminating survivorship bias (`uncond_score_delta`: median confidence change over all baseline `≥0.10` boxes, assigning `0.0` to suppressed boxes), a single unlabeled output-feedback observable achieves mean **Spearman $\rho = +0.614$ (`Kendall τ = +0.513`)** with true target AP gain across all 21 instances — while simultaneously correlating positively with source retention (`+0.493`) and worst-class safety (`+0.512`).
   - Unlabeled baseline detection retention (`tgt_ret_010` and `src_ret_025` on 32 unlabeled images) predicts true source-domain AP retention with **$\rho = +0.928$ / $+0.918$** and worst-class safety with **$\rho = +0.737$ / $+0.740$**.
2. **True 3-Fold Leave-One-Domain-Out (LODO) converges unanimously and dominates all fixed baselines on the original 21 instances (including Equal-Budget `N=64`)**:
   - All 3 held-out domain folds (`antmoving`, `tirod`, `bdd100k`) independently select `max_uncond_score` with nearly identical thresholds (`lolo_thr=0.45, lvr_max=0.10, u_exp_min=0.05, tret_min=0.80, det05_max=1.35, sret_min=0.92` [2/3 majority]).
   - On the original 21 instances, frozen `POFA-v1` (`N=32+32=64`) achieves **`+1.088 / -0.253 / wc +0.014 pp` (`0/21` negative target instances)**, simultaneously beating **every fixed baseline even at equal total budget `N=64`** (`n64_a025: +0.936/-0.314/wc -1.046`, `n64_a050: +1.061/-1.532/wc -2.181`, `n64_std_seq: +0.931/-1.623`, `n64_prbn: +0.777/-0.613`, `n64_std_bn: -0.313/-6.524`).
3. **Frozen `POFA-v1` achieves `0/41` negative target instances (`0/62` overall!) across ALL blind unseen suites (Exp 5, zero tuning)**:
   - **Cross-architecture YOLOv8n (Suite A, 5 seeds)**: activates `5/5` (`+3.774 / -1.232 pp`), outperforming `n64_a025` (`+2.863 pp`) by `+0.91 pp`.
   - **BDD100K unseen stress & weather regimes (Suite C, 24 instances)**: `0/24` negative instances, `0/24` safety violations, **positive mean worst-class delta (`+0.015 pp`)**, and **4× lower source loss than `phys_only_a050`** (`-0.122` vs `-0.487 pp`) while actively adapting on `synth_dark035_warm` (`+1.13 pp` `none`; `+0.73 pp` `bright`, beating both `n64_a025 +0.58` and `n64_a050 +0.67`) and blocking destructive `prbn/std` on `synth_dark055_blur_noise`.
   - **Honest conservatism trade-off (Suite B TiROD unseen weather & overall 41 blind instances)**: Strict zero-regression gating abstains on `12/12` TiROD unseen weather instances (`High_Fog`, `High_Rain`, `Low_Fog`, `Low_Rain`) and `6/6` BDD100K `night_rainy` instances. While this prevents severe AdaBN collapses (`-5.67 / -10.74 pp`), unconditional `n64_a025` harvests higher raw average AP across the 41 blind instances (`+0.930` vs `POFA-v1 +0.622`, `phys_only_a050 +0.731`) at the cost of `5/41` (`9/62` overall) negative target regressions (`min_t = -2.24 pp`, `min_wc = -6.06 pp`).
4. **Ablation confirms complementary roles of both loops**:
   - Removing the physics gate (`out_only_uncond`) leaks `7/41` blind regressions (`min_t = -1.59`, `min_wc = -4.90`, `9` violations).
   - Removing output feedback (`phys_only_a050`) keeps `0/41` target regressions (`+0.731 pp`), but incurs **2×–4× higher source degradation** (`-0.405` vs `-0.222 pp` overall; `-0.487` vs `-0.122 pp` on BDD100K) and worse worst-class drop (`min_wc = -2.67` vs `-1.48 pp`).

---

## 2. Exp 4: Label-Free Observable Correlations & 3-Fold LODO (21 Instances)

### 2.1 Mean Per-Instance Rank Correlations (Across 11 Actions × 21 Instances)

| Observable (Label-Free) | Mean Spearman $\rho$ (`Δtgt`) | Mean Kendall $\tau$ (`Δtgt`) | Mean Spearman $\rho$ (`Δsrc`) | Mean Spearman $\rho$ (`worst_cls`) |
|---|---:|---:|---:|---:|
| **`uncond_score_delta`** (all base `≥0.10`, killed→`0`) | **`+0.614`** | **`+0.513`** | **`+0.493`** | **`+0.512`** |
| `matched_score_delta` (survivorship-biased) | `+0.315` | `+0.266` | `-0.146` | `-0.037` |
| **`src_ret_025`** (unlabeled source retention) | `+0.328` | `+0.283` | **`+0.918`** | **`+0.740`** |
| **`tgt_ret_010`** (target `≥0.10` retention) | `+0.309` | `+0.270` | **`+0.928`** | **`+0.737`** |
| `tgt_ret_eff` (low-support safe retention) | `+0.305` | `+0.269` | `+0.874` | `+0.700` |
| `hflip_f1_gain` (HFlip equivariance F1 gain) | `+0.319` | `+0.266` | `+0.413` | `+0.390` |
| `hflip_tp_gain_smooth` | `+0.296` | `+0.233` | `-0.079` | `-0.007` |
| `snr_exp_ratio` (`det25 / det05`) | `+0.183` | `+0.120` | `+0.225` | `+0.269` |
| `fisher_norm` ($\|\Delta s\|_F$) | `-0.288` | `-0.248` | `-0.921` | `-0.727` |

### 2.2 Original 21 Instances: Selectors vs Fixed Baselines at `N=32` & Equal-Budget `N=64` (Suite D)

| Policy (`N_total` unlabeled target imgs) | Mean `Δtgt` | Mean `Δsrc` | Mean `worst_cls` | `min Δtgt` | `min Δsrc` | Neg `Δtgt` | Safety Viol (`src<-1.5 ∨ wc<-1.5`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed__keep` (`0`) | `+0.000` | `+0.000` | `+0.000` | `+0.00` | `+0.00` | `0/21` | `0` |
| `n32__std_bn` / `n64__std_bn` | `-0.291` / `-0.313` | `-6.338` / `-6.524` | `-4.574` / `-4.777` | `-5.05` / `-5.12` | `-21.02` / `-21.25` | `16/21` | `18` / `18` |
| `n32__std_seq` / `n64__std_seq` | `+0.922` / `+0.931` | `-1.589` / `-1.623` | `-2.341` / `-2.372` | `-3.78` / `-3.91` | `-3.96` / `-3.98` | `10/21` | `13` / `14` |
| `n32__prbn_3ax` / `n64__prbn_3ax` | `+0.771` / `+0.777` | `-0.603` / `-0.613` | `-1.225` / `-1.159` | `-1.94` / `-1.91` | `-1.98` / `-2.12` | `10/21` | `6` / `5` |
| `n32__interp_a050` / `n64__interp_a050` | `+1.055` / `+1.061` | `-1.465` / `-1.532` | `-2.145` / `-2.181` | `-4.06` / `-4.25` | `-4.75` / `-4.90` | `8/21` | `8` / `11` |
| `n32__interp_a025` / `n64__interp_a025` | `+0.916` / `+0.936` | `-0.302` / `-0.314` | `-1.016` / `-1.046` | `-2.21` / `-2.24` | `-1.08` / `-1.13` | `4/21` | `3` / `3` |
| Ablation: `out_only_uncond` (`64`) | `+1.003` | `-0.314` | `-0.390` | `-1.50` | `-1.62` | `4/21` | `2` |
| Ablation: `phys_only_a050` (`32`) | `+1.076` | `-0.295` | `+0.031` | `+0.00` | `-1.49` | `0/21` | `0` |
| **True 3-Fold LODO (`lodo_cv`) (`64`)** | **`+1.095`** | **`-0.284`** | **`-0.010`** | **`+0.00`** | **`-1.62`** | **`0/21`** | **`1`** |
| **Frozen `POFA-v1` (`sret=0.92`, `64`)** | **`+1.088`** | **`-0.253`** | **`+0.014`** | **`+0.00`** | **`-1.62`** | **`0/21`** | **`1`** |
| *Oracle (safe: `src≥-1.5, wc≥-1.5`)* | *`+1.560`* | *`-0.436`* | *`+0.010`* | *`+0.00`* | *`-1.49`* | *`0/21`* | *`0`* |

---

## 3. Exp 5: Frozen `POFA-v1` Blind Validation Across 41 Unseen Instances (Suites A, B, C)

Locked hyperparameters (zero tuning on Exp 5): `lolo_thr=0.45, lvr_max=0.10, u_exp_min=0.05, tret_min=0.80, sret_min=0.92, det05_max=1.35, score_key=max_uncond_score` over $\mathcal{A}_5$.

### 3.1 Per-Suite Summary (`POFA-v1` vs Ablations vs Equal-Budget `N=64` Baselines)

| Suite (`n` instances) | Policy | Mean `Δtgt` | Mean `Δsrc` | Mean `worst_cls` | `min Δtgt` | `min Δsrc` | Neg `Δtgt` | Safety Viol |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Suite A: YOLOv8n** (`n=5`) | **`POFA-v1`** | **`+3.774`** | `-1.232` | `-0.686` | **`+1.91`** | `-2.70` | **`0/5`** | `2` |
| *(Cross-Arch, AntMoving)* | `phys_only_a050` | `+4.069` | `-0.986` | `-0.811` | `+2.73` | `-1.39` | `0/5` | `1` |
| | `n64__interp_a025` | `+2.863` | `-0.165` | `-0.136` | `+1.73` | `-0.35` | `0/5` | `0` |
| | `n64__interp_a050` | `+4.141` | `-0.976` | `-0.800` | `+2.88` | `-1.39` | `0/5` | `1` |
| | `n64__std_bn` | `+3.443` | `-6.395` | `-3.319` | `+0.86` | `-7.38` | `0/5` | `5` |
| **Suite B: TiROD Weather** (`n=12`) | **`POFA-v1`** | `+0.000` | `+0.000` | `+0.000` | **`+0.00`** | **`+0.00`** | **`0/12`** | **`0`** |
| *(High/Low × Fog/Rain)* | `out_only_uncond` | `-0.184` | `-0.027` | `-0.563` | `-1.59` | `-0.36` | `2/12` | `2` |
| | `n64__interp_a025` | `+1.181` | `+0.143` | `-0.277` | `-0.40` | `-0.64` | `1/12` | `0` |
| | `n64__interp_a050` | `+1.846` | `-0.942` | `-0.758` | `-1.18` | `-2.11` | `2/12` | `6` |
| | `n64__std_bn` | `+1.488` | `-8.005` | `-2.694` | `-5.67` | `-10.74` | `2/12` | `12` |
| **Suite C: BDD100K Unseen** (`n=24`) | **`POFA-v1`** | `+0.276` | **`-0.122`** | **`+0.015`** | **`+0.00`** | **`-0.50`** | **`0/24`** | **`0`** |
| *(day/night rainy + 2 stress)* | `phys_only_a050` | `+0.401` | `-0.487` | `-0.140` | `+0.00` | `-1.38` | `0/24` | `0` |
| | `out_only_uncond` | `+0.239` | `-0.202` | `-0.582` | `-0.64` | `-0.50` | `5/24` | `5` |
| | `n64__interp_a025` | `+0.403` | `-0.196` | `-0.605` | `-0.45` | `-0.44` | `4/24` | `4` |
| | `n64__interp_a050` | `+0.462` | `-0.695` | `-0.923` | `-0.56` | `-1.35` | `5/24` | `5` |
| | `n64__std_bn` | `-0.479` | `-2.872` | `-2.739` | `-1.56` | `-6.11` | `17/24` | `22` |
| **ALL BLIND A+B+C** (`n=41`) | **`POFA-v1`** | `+0.622` | `-0.222` | **`-0.075`** | **`+0.00`** | `-2.70` | **`0/41`** | **`2`** |
| | `phys_only_a050` | `+0.731` | `-0.405` | `-0.181` | **`+0.00`** | **`-1.39`** | **`0/41`** | **`1`** |
| | `out_only_uncond` | `+0.546` | `-0.276` | `-0.589` | `-1.59` | `-2.70` | `7/41` | `9` |
| | `n64__interp_a025` | `+0.930` | `-0.093` | `-0.452` | `-0.45` | `-0.64` | `5/41` | `4` |
| | `n64__interp_a050` | `+1.316` | `-0.802` | `-0.860` | `-1.18` | `-2.11` | `7/41` | `12` |
| | `n64__std_seq` | `+1.108` | `-1.464` | `-1.284` | `-1.30` | `-3.05` | `11/41` | `27` |
| | `n64__std_bn` | `+0.575` | `-4.804` | `-2.797` | `-5.67` | `-10.74` | `19/41` | `39` |
| | `n64__prbn_3ax` | `+0.625` | `-0.517` | `-1.202` | `-1.61` | `-2.85` | `16/41` | `15` |

### 3.2 Suite C Per-Regime Behavior (Showing Selective Adaptation vs Abstention)

| Regime (3-seed mean `Δtgt / Δsrc`, pp) | `POFA-v1` (chosen actions) | `phys_only_a050` | `n64__a025` | `n64__a050` | `n64__std_bn` |
|---|---|---:|---:|---:|---:|
| `bdd_none` · `day_rainy` | `+0.00 / +0.00` (`keep ×3`) | `+0.00 / +0.00` | `+0.12 / -0.05` | `+0.14 / -0.14` | `-0.15 / -0.70` |
| `bdd_bright` · `day_rainy` | **`+0.00 / +0.00`** (`keep ×3`) | `+0.00 / +0.00` | `-0.37 / -0.09` | `-0.51 / -0.23` | `-1.23 / -0.90` |
| `bdd_none` · `night_rainy` | `+0.00 / +0.00` (`keep ×3`) | `+0.00 / +0.00` | `+0.85 / -0.22` | `+0.69 / -0.73` | `-0.94 / -2.80` |
| `bdd_bright` · `night_rainy` | `+0.00 / +0.00` (`keep ×3`) | `+0.00 / +0.00` | `+0.16 / -0.19` | `+0.14 / -0.59` | `-1.08 / -2.06` |
| `bdd_none` · `synth_dark035_warm` | **`+1.13 / -0.38`** (`a025 ×3`) | `+1.60 / -1.28` | `+1.12 / -0.37` | `+1.61 / -1.25` | `+0.25 / -5.87` |
| `bdd_bright` · `synth_dark035_warm` | **`+0.73 / -0.41`** (`prbn, a025, prbn`) | `+0.66 / -0.91` | `+0.58 / -0.25` | `+0.67 / -0.90` | `-0.55 / -3.78` |
| `bdd_none` · `synth_dark055_blur_noise` | `+0.09 / -0.08` (`a025, keep, keep`) | `+0.40 / -0.90` | `+0.34 / -0.21` | `+0.41 / -0.90` | `-0.09 / -3.64` |
| `bdd_bright` · `synth_dark055_blur_noise` | `+0.26 / -0.11` (`a025, keep, a025`) | `+0.54 / -0.80` | `+0.43 / -0.18` | `+0.55 / -0.81` | `-0.04 / -3.24` |

---

## 4. Honest Scientific Caveats & Scope Boundaries

1. **Zero-regression safety vs opportunistic gain trade-off**: Across all **62 total instances** (`21` Exp 4 + `41` Exp 5), both `POFA-v1` and `phys_only_a050` achieve **`0/62` negative target AP instances** (vs `9/62` for `n64_a025`, `15/62` for `n64_a050`, `26/62` for `n64_prbn`, `35/62` for `n64_std_bn`). However, this strict zero-regression safety incurs opportunity cost on mixed/weather regimes (`TiROD High_Fog/Low_Rain`, `BDD none night_rainy`) where unconditional `a025` gains positively despite risking negative transfer elsewhere (`TiROD High -1.81 / wc -6.06`, `BDD bright day_rainy -0.37`).
2. **Protocol disclosures**:
   - TiROD `High_Fog/High_Rain/Low_Fog/Low_Rain` share underlying scene frame lineage with `High`/`Low` (controlled synthetic weather degradations on Domain5); their calibration/feedback split shares temporal groups (`7–8` groups) due to TiROD's 7–9 large 30-frame calibration blocks (while evaluation remains 100% group-disjoint).
   - BDD100K `day_rainy` / `night_rainy` are stratified weather subsets of `id_test` / `venue_night` (`day_rainy` calibration pool has `6/32` images overlapping `src_ref`, `0` overlapping eval); `synth_dark035_warm` and `synth_dark055_blur_noise` are synthetic stress transforms on `id_test`.
3. **Why this closes the experimental phase cleanly**: Together with Exp 1–3, VISAGE now establishes a complete, falsification-driven arc from mechanism discovery → geometric partial non-identifiability → identification-vs-control mismatch → frozen zero-regression physics-guided output-feedback adaptation verified across 62 model-target instances and 2 detector architectures.

---

## 5. Exact 2,000-Replicate Paired Group-Level COCO AP Bootstrap CIs (Original 7 Regimes)

Computed via `scripts/prbn_p0_group_bootstrap.py` (`--n_reps 2000 --seed 20261225`, unit-tested in `tests/test_prbn_p0_group_bootstrap.py`) directly on the archived per-image detection arrays (`runs/prbn_v2_confirm/preds/`), saving full JSON output to `runs/prbn_v2_confirm/p0_pofa_group_bootstrap_2000.json`.

- **Numerical Verification**: Maximum exactness error vs `pycocotools.COCOeval` is **`2.22e-16`** (IEEE-754 machine epsilon) across all 7 regimes × 2 views × 27 models (`378` evaluations), and maximum point-estimate difference vs `confirm_p0_results.json` is **`5.0e-5 pp`** (rounding limit of 4-decimal JSON storage).
- **Paired Design**: Identical group-level bootstrap draws are shared across all 3 model seeds (`s42/s43/s44`) and all compared methods within each regime (`*` = 95% percentile CI excludes 0; `p` = two-sided bootstrap p-value).

### 5.1 Target-Domain & Source-Domain 95% Paired Group Bootstrap CIs (`POFA-v1`, 3-Seed Mean, pp)

| Regime (`n_grp_tgt / n_grp_src`) | `POFA-v1 − keep` (`TGT` / `SRC`) | `POFA-v1 − std_bn` (`TGT` / `SRC`) | `POFA-v1 − a050` (`TGT` / `SRC`) | `POFA-v1 − a025` (`TGT` / `SRC`) | `POFA-v1 − prbn_3ax` (`TGT` / `SRC`) |
|---|---|---|---|---|---|
| **AntMoving** `venue` (`121 / 302`) | **`+7.16 [+6.17,+8.18]*`** / `-1.26 [-1.59,-0.79]*` | `+0.73 [-0.43,+1.47]` / **`+6.85 [+5.75,+7.47]*`** | `+0.09 [-0.11,+0.27]` / `-0.04 [-0.13,+0.08]` | **`+2.47 [+2.19,+2.95]*`** / `-0.99 [-1.26,-0.66]*` | **`+0.83 [+0.51,+1.16]*`** / **`+0.39 [+0.05,+0.60]*`** |
| **TiROD** `venue_high` (`9 / 15`) | `+0.00 [0,0]` / `+0.00 [0,0]` | **`+4.03 [+1.57,+7.08]*`** / **`+9.49 [+7.34,+12.38]*`** | **`+3.24 [+2.09,+4.65]*`** / **`+2.30 [+1.43,+3.29]*`** | **`+1.82 [+1.20,+2.61]*`** / `+0.30 [-0.30,+0.99]` | **`+0.66 [+0.31,+1.38]*`** / `+0.34 [-0.41,+1.03]` |
| **TiROD** `venue_low` (`7 / 15`) | `+0.00 [0,0]` / `+0.00 [0,0]` | `+0.43 [-3.58,+2.44]` / **`+18.17 [+14.28,+23.01]*`** | `-3.65 [-6.07,-1.88]*` / **`+4.39 [+2.93,+5.65]*`** | `-3.02 [-4.23,-1.90]*` / **`+0.79 [+0.06,+1.30]*`** | `+0.47 [-1.38,+2.55]` / `+0.19 [-0.96,+1.23]` |
| **BDD none** `synth_055` (`3451 / 3451`) | **`+0.32 [+0.25,+0.39]*`** / `-0.27 [-0.35,-0.19]*` | **`+0.46 [+0.32,+0.60]*`** / **`+1.66 [+1.53,+1.84]*`** | `-0.06 [-0.10,-0.00]*` / **`+0.22 [+0.18,+0.28]*`** | `+0.03 [-0.00,+0.05]` / `-0.13 [-0.16,-0.09]*` | `-0.04 [-0.10,+0.01]` / **`+0.20 [+0.14,+0.27]*`** |
| **BDD none** `venue_night` (`2349 / 3451`) | `+0.00 [0,0]` / `+0.00 [0,0]` | **`+1.89 [+1.56,+2.25]*`** / **`+3.22 [+2.98,+3.50]*`** | **`+0.23 [+0.00,+0.46]*`** / **`+0.85 [+0.72,+1.02]*`** | `-0.11 [-0.24,+0.04]` / **`+0.27 [+0.19,+0.36]*`** | `+0.03 [-0.15,+0.21]` / **`+0.88 [+0.75,+1.02]*`** |
| **BDD bright** `synth_055` (`3451 / 3451`) | **`+0.13 [+0.06,+0.20]*`** / `-0.24 [-0.33,-0.18]*` | **`+0.49 [+0.39,+0.59]*`** / **`+0.98 [+0.87,+1.09]*`** | **`+0.05 [+0.01,+0.10]*`** / **`+0.12 [+0.08,+0.16]*`** | `+0.03 [-0.02,+0.08]` / `-0.12 [-0.17,-0.07]*` | `+0.00 [0,0]` / `+0.00 [0,0]` |
| **BDD bright** `venue_night` (`2349 / 3451`) | `+0.00 [0,0]` / `+0.00 [0,0]` | **`+1.61 [+1.27,+1.98]*`** / **`+2.23 [+2.03,+2.47]*`** | **`+0.32 [+0.09,+0.57]*`** / **`+0.65 [+0.53,+0.78]*`** | `-0.02 [-0.15,+0.16]` / **`+0.21 [+0.14,+0.29]*`** | **`+0.26 [+0.09,+0.41]*`** / **`+0.45 [+0.36,+0.55]*`** |

### 5.2 Key Statistical Takeaways

1. **Every active `POFA-v1` gain is strictly significant (`p < 0.0005`)**: AntMoving `+7.16 [+6.17,+8.18]`, BDD none `synth_055` `+0.32 [+0.25,+0.39]`, and BDD bright `synth_055` `+0.13 [+0.06,+0.20]`.
2. **Real-night abstention is statistically justified**: On both BDD100K `venue_night` regimes, unconditional `a025` offers **no statistically significant target gain** over `POFA-v1` (`-0.11 [-0.24,+0.04], p=0.169` for `none`; `-0.02 [-0.15,+0.16], p=0.927` for `bright`), while `POFA-v1` significantly preserves source AP (`+0.27 [+0.19,+0.36]` and `+0.21 [+0.14,+0.29]`, both `p < 0.0005`) and significantly outperforms `a050`, `std_seq`, and `std_bn` on both target and source.
3. **Statistically quantified conservatism trade-off**: On `TiROD venue_high`, `POFA-v1` significantly beats `a025` (`+1.82 [+1.20,+2.61], p<0.0005`) and `prbn_3ax` (`+0.66 [+0.31,+1.38], p=0.001`); on `TiROD venue_low`, abstention significantly forgoes `a025` target gain (`-3.02 [-4.23,-1.90], p<0.0005`) while significantly preserving source AP (`+0.79 [+0.06,+1.30], p=0.033`). Note TiROD's eval splits contain `7–9` temporal groups, so its bootstrap CIs reflect coarse sequence-level uncertainty.
