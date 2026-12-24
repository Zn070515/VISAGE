# VISAGE P2 External Confirmatory Study: Complete Consolidated Report (BDD100K Day → Night, 18 Models + 2,000-Rep Paired Group Bootstrap + 3-Domain Disjoint Safety Observables)

- **Date**: 2026-12-24
- **Dataset & Version Lock**: `bdd100k_v1_day2night_2026-12-23` (`split_sha256 = 6286638140827a41c44a5209ec974533a5885c0d895d99b6fab0e179907710f3`, `synth_transform_order = letterbox_then_content_scale_uint8_round`)
- **Status**: **Stage 1 Complete & Frozen** — All 18 BDD100K models trained (`R=320 20ep` × 6, `R=640 20ep` × 6, `R=640 40ep` convergence control × 6), full 6-model `R=640 (20 ep)` Phase C evaluation (21 interventions × 4 views + 3-view Pre-NMS + `N ∈ {8, 32, 128}` calibration-size sensitivity + disjoint label-free safety observables), exact 2,000-replicate paired group-level COCO AP bootstrap (`max exactness err ≤ 5.55e-17` vs `pycocotools.COCOeval`), and 3-domain cross-benchmark disjoint safety observables (AntMoving / BDD100K-640 / TiROD-640).
- **Primary Code & Reproducibility Scripts**:
  - `src/visage/external.py` (BDD100K adapter, blind-by-default `default_eval_splits = "val"`)
  - `scripts/prepare_bdd100k.py`, `scripts/bdd100k_eval_suite.py`, `scripts/prenms_diagnostics.py`, `scripts/bn_safety_observables.py`, `scripts/bdd100k_group_bootstrap.py`
  - Unit tests: `pytest tests -q` (**36 passed**).

---

## 1. Executive Summary & Confirmatory Verdict

This study serves as an **independent, public external confirmatory validation** of the VISAGE mechanisms previously observed on AntMoving (private 5-class robotic benchmark, positive early-BN response) and TiROD (public 13-class robotic benchmark, negative BN boundary). Every training run, floor check, intervention grid, and diagnostic view was pre-registered prior to inspecting `id_test` or `venue_night`.

### Core Confirmatory Findings (Empirical, Verified by 2,000-Rep Paired Group Bootstrap)

1. **Zero-Cost Training-Time Photometric Augmentation Generalizes to Real Nighttime Roads (`3/3` seeds, statistically significant)**:
   - On `R=640 (20 ep)` (9-class supported `AP50:95` macro, `n_gt ≥ 30` in both splits), `brightness` (`Uniform[0.6, 1.4]`) vs `none` achieves:
     - `id_test` (daytime): `19.55 ± 0.36% → 19.59 ± 0.13%` (**`+0.05 pp`**, 95% CI `[-0.16, +0.27]`, `p = 0.605`, no source-domain degradation).
     - `id_test_synth_dark_055` (`×0.55`): `18.68 ± 0.26% → 19.31 ± 0.19%` (**`+0.63 pp`**, 95% CI `[+0.41, +0.87]`, `p < 0.0005`, `3/3` positive).
     - `id_test_synth_dark_unlab` (`×0.3022`, unlabeled night/day luma ratio): `16.06 ± 0.54% → 18.07 ± 0.12%` (**`+2.00 ± 0.42 pp`**, `3/3` positive).
     - `venue_night` (real night): `11.59 ± 0.23% → 12.04 ± 0.25%` (**`+0.45 pp`**, 95% CI `[+0.13, +0.74]`, `p = 0.005`, `3/3` positive: `[+0.50, +0.44, +0.40]`).
2. **Pre-NMS Class-Score Suppression & Mechanistic `Brightness × BN` Overlap Replicate Directly at the Raw Detection Head**:
   - Moving from daytime `id_test` to real `venue_night` on `none` preserves raw localization (`raw IoU≥0.5: 80.14% → 76.69%`, `rank1@0.5: 92.39% → 91.73%`), while median target class confidence drops `-38.2%` (`0.5080 → 0.3139`, `joint_pass: 56.70% → 43.13%`).
   - Single-layer night BN recalibration on `none` genuinely rescues raw-head target scores (`model.1.bn: 0.3139 → 0.3255`, `joint +1.49 pp`; `model.2.cv1.bn: 0.3139 → 0.3297`, `joint +0.90 pp`), **yet simultaneously inflates unlabeled false-positive detections (`det@0.05 = 1.228×` / `1.106×`, `det@0.25 = 1.161×` / `1.072×`)**, driving net Post-NMS `venue_night` AP negative (`-0.37 pp`, `p = 0.004`; `-0.39 pp`, `p < 0.0005`).
   - Crucially, `brightness` baseline **already sits at that exact raw-head ceiling** (`score_med = 0.3286`, `joint = 44.11%`) without FP inflation — so applying BN to `brightness` produces zero raw-head rescue (`score_med: 0.3221 / 0.3288`, `joint: -0.36 / -0.17 pp`).
3. **Pure Photometric Shift vs. Confounded Real-Night Shift Dissociate Cleanly (Statistically Significant `Brightness × BN` Interaction)**:
   - Under pure controlled darkening (`id_test_synth_dark_055`), `none` gains significantly from gentle early BN interpolation (`night_interp_model1_a050: +0.23 pp` `[+0.16, +0.34]`, `p < 0.0005`; `night_interp_model2_cv1_a050: +0.22 pp` `[+0.14, +0.30]`, `p < 0.0005`) and target-free synthetic dark calibration (`synth055_single_model1: +0.28 pp` `[+0.19, +0.40]`, `p < 0.0005`; `synth055_single_model0: +0.50 ± 0.04 pp`, `3/3` positive).
   - On `brightness`, all three photometric BN gains collapse to zero (`+0.01`, `+0.01`, `-0.02 pp`, `p ≥ 0.697`), yielding **5/5 statistically significant negative `brightness × BN` interactions** (`-0.20 pp` to `-0.43 pp`, `p ≤ 0.022`, four with `p < 0.0005`).
   - On real confounded `venue_night` (which combines darkening with glare, wet/clear weather shift, scene shift, and 2.5× pedestrian class-prior shift), scalar interpolation (`α = 0.25–0.50`) is **statistically neutral** (`+0.08 pp` `[-0.07, +0.23]`, `p = 0.281` on `none`; `+0.02 pp` `[-0.14, +0.14]`, `p = 0.854` on `brightness`), while full sequential **AdaBN collapses catastrophically** (`-3.18 pp` `[-3.63, -2.74]` on `none`, `-3.03 pp` `[-3.51, -2.60]` on `brightness`, `p < 0.0005`; `id_test` `-5.09 pp` / `-4.33 pp`). Thus conservative early interpolation outperforms full AdaBN by **`+3.26 pp` (`[+2.83, +3.70]`)** on `venue_night` and **`+4.85 pp` (`[+4.59, +5.14]`)** on `id_test` (`p < 0.0005`).
4. **Addendum A Convergence Control (`40 ep`) Disproves Under-Convergence**:
   - Extending training from `20 ep` to `40 ep` (`6` matched `R=640` models, `linear decay + warmup`) caused **all `6/6` models to peak at epochs 26–35 below `20 ep`** (`none 9-cls val: 19.13% → 18.26%`, `brightness: 19.24% → 18.45%`), ruling out under-convergence as an explanation for the `venue_night` BN boundary.
5. **Sample-Size Sensitivity (`N ∈ {8, 32, 128}`) Disproves Small-Sample Noise as the Cause of `α = 1.0` Negative Transfer**:
   - Increasing calibration set size 16× (`N = 8 → 128`) leaves `α = 1.0` negative transfer virtually unchanged (`none model.1.bn: -0.29 / -0.37 / -0.35 pp`; `brightness: -0.38 / -0.48 / -0.43 pp`), confirming systematic structural/confounder bias rather than finite-sample variance.
6. **Exploratory 3-Domain Disjoint Safety Observables Separate Positive, Mixed, and Destructive Regimes**:
   - Strictly separating calibration images (`N = 32`) from prediction-consistency evaluation images (`N = 224`), label-free observables cleanly separate AntMoving (`+`: `lvr = -0.50/-0.40`, `stab_lv = 0.015–0.017`, `tgt_ret = 96.6–96.9%`), BDD100K-640 (`mixed/neutral`: `lvr = -0.65 to -0.49`, `stab_lv = 0.037–0.050`, `tgt_ret = 88.1–90.3%`), and TiROD-640 (`-`: **opposite-sign variance explosion** `lvr = +0.93 to +1.08` even in dark `venue_low`, **`tgt_ret = 42.3–49.9%`**). Because only 3 domains are represented, these observables are framed strictly as **exploratory diagnostic signatures** rather than a fitted threshold classifier.

---

## 2. Phase A Data Audit & Confounder Lock Summary

Full provenance and SHA-256 verification are archived in `reports/P2_BDD100K_PHASE_A_REPORT.md`. Key frozen dataset parameters:

- **Canonical split lock (`bdd100k_v1_day2night_2026-12-23`)**: `split_sha256 = 6286638140827a41c44a5209ec974533a5885c0d895d99b6fab0e179907710f3` (verified exact match between checkpoint metadata and evaluator on all 6 `R=640` models).
- **Split sizes & prefix disjointness**:
  - `train` (day, 10,003 imgs, 6,653 prefixes, 199,411 boxes), `val` / `val_day_dev` (day, 1,507 imgs, 988 prefixes, 29,657 boxes), `calib_day` (day, 1,000 imgs, 657 prefixes), `calib_night` (night, 1,003 imgs, 617 prefixes; 908 prefix-overlapping official-train night images excluded so all 4 train-derived splits are 100% prefix-disjoint).
  - Isolated official `val` test splits: `id_test` (day, 5,258 imgs, 3,451 groups, 105,388 boxes) and `venue_night` (night, 3,929 imgs, 2,349 groups, 64,951 boxes). Official `train` vs official `val` shares 1 prefix (`fe189115`), disclosed transparently.
- **Metric denominator audit (10-class vs 9-class supported)**:
  - The 10th class `train` has only 30 boxes in `train`, 7 in `val`, 8 in `id_test`, and 6 in `venue_night` (`AP = 0.00%` across all models). Hence `10-class macro AP50:95 = 0.9 × 9-class supported (n_gt ≥ 30) macro AP50:95`. Both metrics are reported throughout.
- **Canonical synthetic dark transform**: `letterbox_then_content_scale_uint8_round` (exact symmetric letterbox `1280×720 → 640×360` with `140 px` top/bottom gray-128 padding, content-only multiplicative scaling with `uint8` rounding; bit-identical across calibration, evaluation, and Pre-NMS, verified by unit test). Unlabeled night/day luminance ratio on `calib_night` / `calib_day` content pixels is `gamma_unlabeled = 0.3022`.

---

## 3. Phase B Training Summary & Addendum A Convergence Control (18 Models)

All models use YOLO11n with partial COCO pretrained initialization (`scripts/train_pilot.py`, **linear decay + warmup** LR schedule, `batch = 64`, `FP32`, checkpoint selected strictly on `val_day_dev` without touching `id_test` or `venue_night`).

| Track | Resolution & Schedule | Photometric Aug | `val_day_dev` 10-cls AP50:95 | `val_day_dev` 9-cls Sup AP50:95 | `val_day_dev` AP50 | Best Epochs (`s42/s43/s44`) | Decision / Role |
|---|---|---|---:|---:|---:|---|---|
| **Phase B-1** (`R=320`) | `320`, 20 ep | `none` | `8.70 ± 0.13%` | `9.66 ± 0.15%` | `16.11 ± 0.21%` | `18, 18, 19` | `< 18.0%` pre-reg floor → triggered `R=640` |
| **Phase B-1** (`R=320`) | `320`, 20 ep | `brightness` | `8.93 ± 0.17%` | `9.92 ± 0.19%` | `16.64 ± 0.10%` | `18, 19, 19` | `< 18.0%` floor (55% boxes `<8px` at `R=320`) |
| **Phase B-2 (Primary)** | `640`, 20 ep | `none` | **`17.22 ± 0.22%`** | **`19.13 ± 0.24%`** | `31.23 ± 0.31%` | `19, 18, 19` | **Passed floor (`> 18.0%`); primary confirmatory set** |
| **Phase B-2 (Primary)** | `640`, 20 ep | `brightness` | **`17.32 ± 0.03%`** | **`19.24 ± 0.04%`** | `31.26 ± 0.14%` | `18, 19, 19` | **Passed floor (`> 18.0%`); primary confirmatory set** |
| **Addendum A Control** | `640`, 40 ep | `none` | `16.43 ± 0.25%` | `18.26 ± 0.28%` | `30.75 ± 0.21%` | `27, 27, 27` | Overfit (`-0.87 pp` vs 20ep); 20ep is well-converged |
| **Addendum A Control** | `640`, 40 ep | `brightness` | `16.60 ± 0.37%` | `18.45 ± 0.41%` | `30.71 ± 0.54%` | `30, 35, 26` | Overfit (`-0.79 pp` vs 20ep); 20ep is well-converged |

> **Why `40 ep` underperformed `20 ep`**: Under linear LR decay, stretching the horizon from 20 to 40 epochs keeps the learning rate elevated longer during mid-training (`epochs 10–25`), allowing memorization of daytime training backgrounds before the final low-LR refinement phase. All 6/6 `40 ep` runs peaked between epochs 26 and 35 below every single `20 ep` counterpart, confirming that the `20 ep` primary models are **not** under-converged.

---

## 4. Phase C Complete `R=640 (20 ep)` Confirmatory Evaluation (6 Models × 21 Interventions × 4 Views)

### 4.1 Baseline Photometric Augmentation Main Effect (`brightness − none`, 3-Seed Paired)

| View | `none` 9-cls Sup (10-cls) | `brightness` 9-cls Sup (10-cls) | Paired Diff `bright − none` (9-cls) | Per-Seed Diff (`s42/s43/s44`) | 2,000-Rep Group Bootstrap 95% CI & `p` |
|---|---:|---:|---:|---|---|
| `id_test` (day) | `19.55 ± 0.36%` (`17.59%`) | `19.59 ± 0.13%` (`17.63%`) | `+0.05 ± 0.23 pp` | `[-0.02, -0.15, +0.31]` | `[-0.16, +0.27]`, `p = 0.605` |
| `id_test_synth_dark_055` (`×0.55`) | `18.68 ± 0.26%` (`16.81%`) | `19.31 ± 0.19%` (`17.38%`) | **`+0.63 ± 0.09 pp`** | `[+0.67, +0.53, +0.68]` | **`[+0.41, +0.87]`, `p < 0.0005`*** |
| `id_test_synth_dark_unlab` (`×0.302`) | `16.06 ± 0.54%` (`14.46%`) | `18.07 ± 0.12%` (`16.26%`) | **`+2.00 ± 0.42 pp`** | `[+2.24, +1.52, +2.25]` | *(preds not stored; `3/3` pos)* |
| `venue_night` (real night) | `11.59 ± 0.23%` (`10.43%`) | `12.04 ± 0.25%` (`10.83%`) | **`+0.45 ± 0.05 pp`** | `[+0.50, +0.44, +0.40]` | **`[+0.13, +0.74]`, `p = 0.005`*** |

### 4.2 Full 21-Intervention Grid (`R=640`, 9-Class Supported AP50:95 %, Mean ± SD Across 3 Seeds, Δ vs Baseline)

#### A. Models Trained Without Brightness Augmentation (`none`, baseline: `id=19.55`, `s055=18.68`, `sunlab=16.06`, `night=11.59`)

| Intervention (`N = 32` primary) | Δ `id_test` | Δ `synth_055` | Δ `synth_unlab` | Δ `venue_night` |
|---|---:|---:|---:|---:|
| `night_single_model0` (`α=1.0`) | `-1.13 ± 0.08` (0/3) | `-0.25 ± 0.11` (0/3) | `+1.13 ± 0.42` (3/3) | `-1.11 ± 0.20` (0/3) |
| `night_single_model1` (`α=1.0`) | `-1.13 ± 0.08` (0/3) | `-0.14 ± 0.07` (0/3) | `+1.18 ± 0.42` (3/3) | `-0.37 ± 0.39` (1/3) |
| `night_single_model2_cv1` (`α=1.0`) | `-1.32 ± 0.23` (0/3) | `-0.19 ± 0.16` (0/3) | `+0.88 ± 0.41` (3/3) | `-0.39 ± 0.27` (0/3) |
| **`night_interp_model1_a025`** (`α=0.25`) | `-0.09 ± 0.06` (0/3) | **`+0.22 ± 0.06` (3/3)** | **`+0.59 ± 0.19` (3/3)** | `+0.08 ± 0.17` (1/3) |
| **`night_interp_model1_a050`** (`α=0.50`) | `-0.23 ± 0.08` (0/3) | **`+0.23 ± 0.05` (3/3)** | **`+1.00 ± 0.32` (3/3)** | `+0.08 ± 0.29` (2/3) |
| `night_interp_model1_a075` (`α=0.75`) | `-0.50 ± 0.11` (0/3) | `+0.18 ± 0.06` (3/3) | `+1.25 ± 0.37` (3/3) | `-0.01 ± 0.31` (1/3) |
| **`night_interp_model2_cv1_a025`** (`α=0.25`) | `-0.10 ± 0.04` (0/3) | **`+0.20 ± 0.06` (3/3)** | **`+0.49 ± 0.17` (3/3)** | `+0.09 ± 0.12` (2/3) |
| `night_interp_model2_cv1_a050` (`α=0.50`) | `-0.32 ± 0.10` (0/3) | `+0.22 ± 0.08` (3/3) | `+0.74 ± 0.28` (3/3) | `+0.03 ± 0.21` (1/3) |
| `night_interp_model2_cv1_a075` (`α=0.75`) | `-0.68 ± 0.17` (0/3) | `+0.11 ± 0.10` (3/3) | `+0.92 ± 0.38` (3/3) | `-0.14 ± 0.26` (1/3) |
| `night_early_exact` (all early `0–4`) | `-4.38 ± 0.17` (0/3) | `-2.77 ± 0.19` (0/3) | `-0.94 ± 0.49` (0/3) | `-2.82 ± 0.46` (0/3) |
| **`night_all_exact_adabn`** (full AdaBN) | **`-5.09 ± 0.17` (0/3)** | **`-3.31 ± 0.15` (0/3)** | **`-1.21 ± 0.35` (0/3)** | **`-3.18 ± 0.29` (0/3)** |
| `synth055_single_model0` (source-only) | `-0.64 ± 0.03` (0/3) | **`+0.50 ± 0.04` (3/3)** | **`+1.51 ± 0.15` (3/3)** | `-0.68 ± 0.17` (0/3) |
| `synth055_single_model1` (source-only) | `-0.51 ± 0.13` (0/3) | **`+0.28 ± 0.07` (3/3)** | `+1.17 ± 0.31` (3/3) | `-0.21 ± 0.30` (1/3) |
| `synth055_single_model2_cv1` (source-only) | `-0.49 ± 0.06` (0/3) | **`+0.28 ± 0.07` (3/3)** | `+0.92 ± 0.26` (3/3) | `-0.13 ± 0.21` (1/3) |
| `synth055_interp_model1_a050` | `-0.11 ± 0.04` (0/3) | `+0.28 ± 0.03` (3/3) | `+0.69 ± 0.18` (3/3) | `+0.04 ± 0.18` (1/3) |
| `synth055_interp_model2_cv1_a050` | `-0.12 ± 0.03` (0/3) | `+0.23 ± 0.07` (3/3) | `+0.53 ± 0.15` (3/3) | `+0.00 ± 0.09` (1/3) |
| `synthunlab_single_model1` | `-1.97 ± 0.22` (0/3) | `-0.44 ± 0.19` (0/3) | `+1.05 ± 0.41` (3/3) | `-1.46 ± 0.56` (0/3) |
| `synthunlab_single_model2_cv1` | `-1.44 ± 0.21` (0/3) | `-0.06 ± 0.09` (0/3) | `+1.17 ± 0.30` (3/3) | `-0.65 ± 0.20` (0/3) |
| `synthunlab_interp_model1_a050` | `-0.24 ± 0.08` (0/3) | `+0.31 ± 0.03` (3/3) | `+1.00 ± 0.27` (3/3) | `-0.04 ± 0.26` (1/3) |
| `synthunlab_interp_model2_cv1_a050` | `-0.30 ± 0.08` (0/3) | `+0.27 ± 0.06` (3/3) | `+0.79 ± 0.20` (3/3) | `-0.07 ± 0.18` (1/3) |

#### B. Models Trained With Brightness Augmentation (`brightness`, baseline: `id=19.59`, `s055=19.31`, `sunlab=18.07`, `night=12.04`)

| Intervention (`N = 32` primary) | Δ `id_test` | Δ `synth_055` | Δ `synth_unlab` | Δ `venue_night` |
|---|---:|---:|---:|---:|
| `night_single_model0` (`α=1.0`) | `-0.86 ± 0.07` (0/3) | `-0.79 ± 0.05` (0/3) | `-0.58 ± 0.11` (0/3) | `-1.22 ± 0.05` (0/3) |
| `night_single_model1` (`α=1.0`) | `-0.98 ± 0.04` (0/3) | `-0.57 ± 0.03` (0/3) | `-0.13 ± 0.12` (1/3) | `-0.48 ± 0.10` (0/3) |
| `night_single_model2_cv1` (`α=1.0`) | `-0.81 ± 0.07` (0/3) | `-0.39 ± 0.14` (0/3) | `-0.08 ± 0.18` (1/3) | `-0.57 ± 0.13` (0/3) |
| `night_interp_model1_a025` (`α=0.25`) | `-0.09 ± 0.01` (0/3) | `+0.04 ± 0.04` (3/3) | `+0.17 ± 0.03` (3/3) | `+0.03 ± 0.04` (2/3) |
| `night_interp_model1_a050` (`α=0.50`) | `-0.23 ± 0.05` (0/3) | `+0.01 ± 0.03` (2/3) | `+0.20 ± 0.08` (3/3) | `+0.02 ± 0.04` (2/3) |
| `night_interp_model1_a075` (`α=0.75`) | `-0.49 ± 0.01` (0/3) | `-0.17 ± 0.00` (0/3) | `+0.12 ± 0.12` (3/3) | `-0.16 ± 0.05` (0/3) |
| `night_interp_model2_cv1_a025` (`α=0.25`) | `-0.10 ± 0.01` (0/3) | `+0.03 ± 0.05` (2/3) | `+0.09 ± 0.05` (3/3) | `+0.01 ± 0.04` (1/3) |
| `night_interp_model2_cv1_a050` (`α=0.50`) | `-0.22 ± 0.01` (0/3) | `+0.01 ± 0.08` (2/3) | `+0.12 ± 0.06` (3/3) | `-0.11 ± 0.11` (0/3) |
| `night_interp_model2_cv1_a075` (`α=0.75`) | `-0.43 ± 0.02` (0/3) | `-0.14 ± 0.11` (0/3) | `+0.06 ± 0.10` (2/3) | `-0.32 ± 0.11` (0/3) |
| `night_early_exact` | `-3.52 ± 0.21` (0/3) | `-2.51 ± 0.28` (0/3) | `-1.48 ± 0.24` (0/3) | `-2.67 ± 0.43` (0/3) |
| **`night_all_exact_adabn`** | **`-4.32 ± 0.24` (0/3)** | **`-3.53 ± 0.22` (0/3)** | **`-2.47 ± 0.27` (0/3)** | **`-3.03 ± 0.39` (0/3)** |
| `synth055_single_model0` | `-0.47 ± 0.04` (0/3) | `+0.04 ± 0.03` (2/3) | `+0.54 ± 0.26` (3/3) | `-0.80 ± 0.01` (0/3) |
| `synth055_single_model1` | `-0.44 ± 0.01` (0/3) | `-0.02 ± 0.05` (2/3) | `+0.37 ± 0.15` (3/3) | `-0.39 ± 0.05` (0/3) |
| `synth055_single_model2_cv1` | `-0.30 ± 0.02` (0/3) | `+0.09 ± 0.05` (3/3) | `+0.39 ± 0.09` (3/3) | `-0.32 ± 0.04` (0/3) |
| `synth055_interp_model1_a050` | `-0.12 ± 0.03` (0/3) | `+0.08 ± 0.04` (3/3) | `+0.27 ± 0.07` (3/3) | `-0.05 ± 0.03` (0/3) |
| `synth055_interp_model2_cv1_a050` | `-0.09 ± 0.02` (0/3) | `+0.08 ± 0.05` (3/3) | `+0.24 ± 0.04` (3/3) | `-0.10 ± 0.02` (0/3) |
| `synthunlab_single_model1` | `-1.63 ± 0.04` (0/3) | `-0.77 ± 0.08` (0/3) | `-0.02 ± 0.21` (1/3) | `-1.41 ± 0.15` (0/3) |
| `synthunlab_single_model2_cv1` | `-0.96 ± 0.08` (0/3) | `-0.24 ± 0.09` (0/3) | `+0.38 ± 0.19` (3/3) | `-1.05 ± 0.06` (0/3) |
| `synthunlab_interp_model1_a050` | `-0.24 ± 0.05` (0/3) | `+0.05 ± 0.04` (3/3) | `+0.36 ± 0.13` (3/3) | `-0.14 ± 0.02` (0/3) |
| `synthunlab_interp_model2_cv1_a050` | `-0.22 ± 0.01` (0/3) | `+0.08 ± 0.05` (3/3) | `+0.32 ± 0.07` (3/3) | `-0.22 ± 0.02` (0/3) |

*(Note on `AP50` & `10-class macro`: On `none` `venue_night`, `night_interp_model1_a050` lifts 10-cls `AP50` from `20.57% → 20.91%` [`+0.34 pp`] and 9-cls supported `AP50` from `22.85% → 23.24%` [`+0.39 pp`], while 10-cls `AP50:95` shifts `10.43% → 10.51%`. Under `brightness`, `venue_night` baseline is already `21.05%` [10-cls `AP50`] / `23.39%` [9-cls `AP50`], rising slightly to `21.20%` / `23.55%` at `a050`.)*

### 4.3 Exact 2,000-Replicate Paired Group-Level Bootstrap Inference (`scripts/bdd100k_group_bootstrap.py`)

Using official BDD100K 8-hex clip prefixes as independent resampling units (`3,451` groups on `id_test` & `id_test_synth_dark_055`; `2,349` groups on `venue_night`), identical group draws were applied simultaneously across all 6 models and 7 stored prediction sets (`max exactness err = 5.55e-17` on `id_test` / `synth_055`, `2.78e-17` on `venue_night` vs `pycocotools.COCOeval`; note `a025` predictions were not archived in `save_preds_names` and are reported via 3-seed paired means above).

| Contrast (3-seed mean, 9-cls sup AP50:95, pp) | `id_test` pt `[95% CI]` (`p`) | `synth_dark_055` pt `[95% CI]` (`p`) | `venue_night` pt `[95% CI]` (`p`) |
|---|---:|---:|---:|
| **`brightness − none` (baseline)** | `+0.05` `[-0.16, +0.27]` (`0.605`) | **`+0.63`** `[+0.41, +0.87]` (`<0.0005`)* | **`+0.45`** `[+0.13, +0.74]` (`0.005`)* |
| `none`: `night_interp_model1_a050 − base` | `-0.23` `[-0.33, -0.16]` (`<0.0005`)* | **`+0.23`** `[+0.16, +0.34]` (`<0.0005`)* | `+0.08` `[-0.07, +0.23]` (`0.281`) |
| `none`: `night_interp_model2_cv1_a050 − base` | `-0.33` `[-0.43, -0.25]` (`<0.0005`)* | **`+0.22`** `[+0.14, +0.30]` (`<0.0005`)* | `+0.03` `[-0.13, +0.15]` (`0.866`) |
| `none`: `night_single_model1 − base` | `-1.13` `[-1.31, -0.97]` (`<0.0005`)* | `-0.14` `[-0.31, +0.04]` (`0.106`) | **`-0.37`** `[-0.62, -0.13]` (`0.004`)* |
| `none`: `night_single_model2_cv1 − base` | `-1.32` `[-1.51, -1.18]` (`<0.0005`)* | `-0.19` `[-0.34, -0.04]` (`0.019`)* | **`-0.39`** `[-0.65, -0.19]` (`<0.0005`)* |
| `none`: `synth055_single_model1 − base` | `-0.51` `[-0.65, -0.41]` (`<0.0005`)* | **`+0.28`** `[+0.19, +0.40]` (`<0.0005`)* | `-0.21` `[-0.40, -0.05]` (`0.010`)* |
| `none`: `night_all_exact_adabn − base` | **`-5.09`** `[-5.40, -4.81]` (`<0.0005`)* | **`-3.31`** `[-3.60, -3.05]` (`<0.0005`)* | **`-3.18`** `[-3.63, -2.74]` (`<0.0005`)* |
| `bright`: `night_interp_model1_a050 − base` | `-0.23` `[-0.31, -0.17]` (`<0.0005`)* | `+0.01` `[-0.07, +0.08]` (`0.838`) | `+0.02` `[-0.14, +0.14]` (`0.854`) |
| `bright`: `night_single_model1 − base` | `-0.98` `[-1.15, -0.85]` (`<0.0005`)* | `-0.57` `[-0.73, -0.44]` (`<0.0005`)* | `-0.48` `[-0.73, -0.26]` (`<0.0005`)* |
| `bright`: `night_all_exact_adabn − base` | `-4.33` `[-4.62, -4.07]` (`<0.0005`)* | `-3.53` `[-3.82, -3.26]` (`<0.0005`)* | `-3.03` `[-3.51, -2.60]` (`<0.0005`)* |
| **Interaction `bright × night_single_m1`** | `+0.16` `[-0.02, +0.32]` (`0.082`) | **`-0.43`** `[-0.62, -0.26]` (`<0.0005`)* | `-0.11` `[-0.36, +0.15]` (`0.430`) |
| **Interaction `bright × interp_m1_a050`** | `+0.00` `[-0.10, +0.11]` (`0.995`) | **`-0.22`** `[-0.34, -0.15]` (`<0.0005`)* | `-0.07` `[-0.24, +0.09]` (`0.411`) |
| **Interaction `bright × interp_m2_a050`** | `+0.11` `[+0.02, +0.22]` (`0.015`)* | **`-0.22`** `[-0.31, -0.12]` (`<0.0005`)* | `-0.14` `[-0.31, +0.04]` (`0.136`) |
| **Interaction `bright × synth055_single_m1`** | `+0.07` `[-0.04, +0.23]` (`0.165`) | **`-0.30`** `[-0.43, -0.20]` (`<0.0005`)* | **`-0.19`** `[-0.41, -0.00]` (`0.049`)* |
| **Safety margin `interp_m1_a050 − adabn` (`none`)** | **`+4.85`** `[+4.59, +5.14]` (`<0.0005`)* | **`+3.54`** `[+3.31, +3.84]` (`<0.0005`)* | **`+3.26`** `[+2.83, +3.70]` (`<0.0005`)* |
| **Safety margin `interp_m1_a050 − adabn` (`bright`)** | **`+4.10`** `[+3.85, +4.37]` (`<0.0005`)* | **`+3.54`** `[+3.28, +3.82]` (`<0.0005`)* | **`+3.05`** `[+2.64, +3.49]` (`<0.0005`)* |

`*` indicates 95% group-bootstrap CI excludes zero.

### 4.4 Per-Class & Scale-Bin Breakdown on `venue_night` (`R=640`, 3-Seed Mean)

- **Per-class heterogeneity (`none` `venue_night` baseline → `a025` / `a050` / `m1 α=1.0` / `adabn`)**:
  - At `a025`, **8/9** supported classes improve (`pedestrian +0.17`, `rider +0.08`, `car +0.04`, `truck +0.09`, `bus +0.04`, `bicycle +0.09`, `traffic light +0.17`, `traffic sign +0.24`), with only low-support `motorcycle` (`96` boxes) negative (`-0.20 pp`).
  - At `m1 α=1.0`, high-count vehicle classes degrade sharply (`car -1.27`, `truck -0.88`, `bus -1.36`) even while dark vulnerable classes gain (`rider +0.74`, `bicycle +0.81`). Under `adabn`, **9/9** supported classes collapse (`pedestrian -5.54`, `car -4.92`, `truck -4.82`, `bus -3.31`, `traffic sign -2.79`).
- **Scale-bin breakdown (`venue_night` 9-cls macro)**:
  - `none` baseline: `<8px = 1.02%`, `8–16px = 4.35%`, `16–32px = 11.16%`, `>=32px = 21.37%`. Under `a025 / a050`, gains concentrate in `>=32px` (`21.68% / 21.72%`, `+0.31 / +0.35 pp`), whereas `adabn` collapses all scales (`>=32px: 16.62%`, `-4.75 pp`).
  - `brightness` baseline: `>=32px` already reaches **`22.77%`** (`+1.40 pp` above `none`), while `<8px` (`1.02%`) is unchanged.

### 4.5 Calibration Sample-Size Sensitivity (`N ∈ {8, 32, 128}` on `venue_night`, 9-cls Δ pp)

| Mode | `N` | `model1 a050` | `model1 a100` | `model2_cv1 a050` | `model2_cv1 a100` |
|---|---:|---:|---:|---:|---:|
| `none` | `8` | `+0.11 ± 0.25` | `-0.29 ± 0.33` | `+0.07 ± 0.21` | `-0.25 ± 0.26` |
| `none` | `32` | `+0.08 ± 0.29` | `-0.37 ± 0.39` | `+0.03 ± 0.21` | `-0.39 ± 0.27` |
| `none` | `128` | `+0.11 ± 0.30` | `-0.35 ± 0.34` | `+0.05 ± 0.21` | `-0.33 ± 0.27` |
| `brightness` | `8` | `+0.02 ± 0.06` | `-0.38 ± 0.16` | `-0.09 ± 0.13` | `-0.47 ± 0.16` |
| `brightness` | `32` | `+0.02 ± 0.04` | `-0.48 ± 0.10` | `-0.11 ± 0.11` | `-0.57 ± 0.13` |
| `brightness` | `128` | `+0.04 ± 0.05` | `-0.43 ± 0.11` | `-0.09 ± 0.11` | `-0.51 ± 0.14` |

Increasing calibration size 16× (`8 → 128`) does **not** eliminate `α = 1.0` negative transfer, proving that the degradation arises from **structural / confounder shift in target-domain BN moments**, not small-sample estimation noise.

---

## 5. Three-View Pre-NMS Raw Detection-Head Mechanism (`R=640`, 3-Seed Mean, `ALL` Classes)

| Mode & View | Intervention | `raw IoU≥0.5` | `rank1@0.5` | `score_med \| IoU≥0.5` | `score≥0.25 \| IoU≥0.5` | `joint_pass (IoU≥0.5 ∧ s≥0.25)` |
|---|---|---:|---:|---:|---:|---:|
| `none` · `id_test` | `baseline` | `80.14%` | `92.39%` | `0.5080` | `70.75%` | `56.70%` |
| `none` · `synth_055` | `baseline` | `78.73%` | `91.77%` | `0.4897` | `67.63%` | `53.24%` |
| `none` · `synth_055` | `night_single_model1` | `79.28%` | `91.67%` | `0.4902` | `68.59%` | **`54.37% (+1.13)`** |
| `none` · `venue_night` | `baseline` | `76.69%` | `91.73%` | **`0.3139`** | `56.25%` | **`43.13%`** |
| `none` · `venue_night` | `night_single_model1` | `76.95%` | `91.52%` | **`0.3255`** | **`57.99%`** | **`44.62% (+1.49)`** |
| `none` · `venue_night` | `night_single_model2_cv1` | `75.99%` | `91.79%` | **`0.3297`** | **`57.95%`** | **`44.03% (+0.90)`** |
| `bright` · `id_test` | `baseline` | `80.30%` | `92.42%` | `0.5071` | `70.61%` | `56.70%` |
| `bright` · `synth_055` | `baseline` | `79.90%` | `92.25%` | `0.4983` | `69.31%` | `55.37%` |
| `bright` · `venue_night` | `baseline` | `76.60%` | `91.82%` | **`0.3286`** | **`57.58%`** | **`44.11%`** |
| `bright` · `venue_night` | `night_single_model1` | `76.55%` | `91.55%` | `0.3221` | `57.14%` | `43.75% (-0.36)` |
| `bright` · `venue_night` | `night_single_model2_cv1` | `76.16%` | `91.74%` | `0.3288` | `57.69%` | `43.94% (-0.17)` |

**Mechanistic interpretation**:
1. Real night shift preserves raw anchor localization (`76.69%`) and top-1 class identity (`91.73%`), confirming **class-score suppression** as a primary mechanism on BDD100K as well as AntMoving.
2. On `none`, single-layer BN recalibration (`model.1.bn` / `model.2.cv1.bn`) serves as an effective **causal modulation point** for raw TP confidence (`score_med: 0.3139 → 0.3255 / 0.3297`), yet fails to improve Post-NMS AP because target-domain confounder drift drives a large background false-positive expansion (`det@0.05 = 1.228×`, `det@0.25 = 1.161×`, Section 6).
3. Training-time `brightness` augmentation achieves the exact same raw-head TP score rescue (`0.3286`, `joint = 44.11%`) **without background FP inflation**, explaining both its `+0.45 pp` (`p = 0.005`) net `venue_night` gain and the mechanistic redundancy (`brightness × BN` negative interaction).

---

## 6. Cross-Domain Disjoint Label-Free Safety Observables (Exploratory Across 3 Domains)

All 15 JSON runs enforce `pred_consistency_disjoint_from_calib = True` (`N_calib = 32` strictly disjoint from `N_eval = 224` unlabeled target images; 3-seed means ± SD across `AntMoving R=160`, `BDD100K R=640`, and `TiROD R=640`).

| Layer | Domain & Empirical BN Regime | `luma_tgt/src` | `log_var_ratio` (signed) | `z_mean_abs` | `stab_log_var` | `tgt_ret@0.5` (disjoint) | `det@0.05` | `det@0.25` | `src_val ΔAP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `model.0.bn` | AntMoving `venue` (`+`) | `0.527` | `-0.732 ± 0.046` | `0.419` | `0.027` | `92.5 ± 1.6%` | `1.346` | `1.379` | `-4.25 pp` |
| `model.0.bn` | BDD100K-640 `none` (mixed) | `0.286` | `-0.588 ± 0.013` | `0.310` | `0.046` | `84.2 ± 0.8%` | `1.244` | `1.149` | `-0.96 pp` |
| `model.0.bn` | BDD100K-640 `bright` (neutral) | `0.286` | `-0.595 ± 0.012` | `0.277` | `0.049` | `86.4 ± 1.0%` | `1.098` | `1.045` | `-0.76 pp` |
| `model.0.bn` | TiROD-640 `v_high` (`−`) | `0.948` | **`+0.616 ± 0.011`** | `0.201` | `0.044` | **`57.0 ± 9.5%`** | `0.777` | `0.764` | `-2.30 pp` |
| `model.0.bn` | TiROD-640 `v_low` (`−`) | `0.265` | **`+0.717 ± 0.007`** | `0.588` | `0.037` | **`41.7 ± 12.1%`** | `1.428` | `1.606` | `-4.14 pp` |
| `model.1.bn` | AntMoving `venue` (`+`) | `0.527` | `-0.503 ± 0.260` | `0.328` | **`0.017`** | **`96.6 ± 0.8%`** | `1.223` | `1.257` | `-2.37 pp` |
| `model.1.bn` | BDD100K-640 `none` (mixed) | `0.286` | `-0.632 ± 0.013` | `0.128` | `0.048` | `88.7 ± 0.4%` | `1.228` | `1.161` | `-0.83 pp` |
| `model.1.bn` | BDD100K-640 `bright` (neutral) | `0.286` | `-0.652 ± 0.008` | `0.120` | `0.050` | `90.3 ± 0.7%` | `1.098` | `1.047` | `-0.67 pp` |
| `model.1.bn` | TiROD-640 `v_high` (`−`) | `0.948` | **`+0.947 ± 0.010`** | `0.213` | `0.052` | **`49.9 ± 14.7%`** | `0.742` | `0.821` | `-3.05 pp` |
| `model.1.bn` | TiROD-640 `v_low` (`−`) | `0.265` | **`+1.078 ± 0.005`** | `0.581` | `0.031` | **`45.3 ± 7.7%`** | `1.210` | `1.499` | `-4.56 pp` |
| `model.2.cv1.bn` | AntMoving `venue` (`+`) | `0.527` | `-0.400 ± 0.093` | `0.287` | **`0.015`** | **`96.9 ± 0.9%`** | `1.239` | `1.286` | `-1.50 pp` |
| `model.2.cv1.bn` | BDD100K-640 `none` (mixed) | `0.286` | `-0.494 ± 0.018` | `0.173` | `0.037` | `88.1 ± 2.2%` | `1.106` | `1.072` | `-1.12 pp` |
| `model.2.cv1.bn` | BDD100K-640 `bright` (neutral) | `0.286` | `-0.531 ± 0.012` | `0.146` | `0.037` | `90.3 ± 1.1%` | `1.051` | `1.019` | `-0.50 pp` |
| `model.2.cv1.bn` | TiROD-640 `v_high` (`−`) | `0.948` | **`+0.927 ± 0.018`** | `0.360` | `0.048` | **`46.3 ± 15.9%`** | `0.652` | `0.589` | `-3.76 pp` |
| `model.2.cv1.bn` | TiROD-640 `v_low` (`−`) | `0.265` | **`+1.049 ± 0.045`** | `0.493` | `0.028` | **`42.3 ± 11.2%`** | `1.171` | `1.399` | `-3.91 pp` |

**Three key exploratory signatures**:
1. **Sign of `log_var_ratio` separates activation-variance attenuation from scene-texture explosion**: Both AntMoving and BDD100K show negative `log_var_ratio` (`-0.40` to `-0.73`), matching dimmed-image variance contraction. TiROD shows **strongly positive `log_var_ratio` (`+0.62` to `+1.08`, i.e., 1.85–2.94× activation variance expansion)** even in dark `venue_low` (`luma = 0.265`), proving its shift is dominated by background/texture/domain-structure mismatch rather than photometric attenuation.
2. **Disjoint baseline prediction retention (`tgt_ret@0.5`) cleanly separates regime safety**: AntMoving retains `96.6–96.9%` of baseline detections (`model.1/2`), BDD100K retains `88.1–90.3%`, whereas TiROD destroys `> 50%` of baseline detections (`42.3–49.9%`).
3. **High- vs. low-confidence expansion ratio (`det@0.25` vs `det@0.05`)**: On AntMoving (`+`), BN adds more high-confidence than low-confidence detections (`det@0.25 = 1.257–1.286 > det@0.05 = 1.223–1.239`); on BDD100K `none` (mixed), low-confidence noise expands faster (`det@0.05 = 1.228 > det@0.25 = 1.161`), explaining the raw-head TP rescue vs Post-NMS AP loss.

---

## 7. Scientific Limitations & Bridge to Stage 2 (PR-BN v2)

### Explicit Limitations & Scope Discipline
- **No linear `%` attribution between `synth_dark_055` and `venue_night`**: Real nighttime shift involves simultaneous illumination attenuation, specular glare, color-temperature shift, weather-label shift, and class-prior shift; synthetic darkening isolates the pure global photometric component rather than decomposing total shift additively.
- **3-domain observables are exploratory**: With `N = 3` distinct benchmarks (AntMoving, BDD100K, TiROD), label-free safety observables are reported as mechanistic signatures rather than a threshold-fitted classifier.
- **Single detector architecture**: All 18 BDD100K models use YOLO11n (`R=320` and `R=640`). Cross-architecture generalization remains future work.
- **Unstored `a025` prediction files**: Group-level bootstrap CIs cover the 7 archived prediction sets (`baseline`, `night_single_model1`, `night_single_model2_cv1`, `night_interp_model1_a050`, `night_interp_model2_cv1_a050`, `night_all_exact_adabn`, `synth055_single_model1`), while `a025` is verified via full 3-seed paired COCO evaluations.

### Direct Motivation for Stage 2: PR-BN v2 (Confounder-Aware Photometric Response Inversion)
This confirmatory study exposes a sharp mechanistic bottleneck of **unstructured scalar BN adaptation**:
- When the domain shift is purely photometric (`id_test_synth_dark_055`, or AntMoving `venue`), early BN moments shift along a coherent photometric response direction and adaptation helps (`+0.23 to +0.50 pp`, `p < 0.0005` on BDD100K `synth_055`).
- When photometric shift is **confounded** with scene, texture, and class-prior shifts (`BDD100K venue_night`, `TiROD`), full-vector BN replacement (`α = 1.0`) imports confounder drift that inflates background FPs (`BDD100K`) or destroys >50% of baseline detections (`TiROD`), while scalar damping (`α = 0.5`) shrinks signal and confounder equally toward neutrality.

This directly motivates **Stage 2 (Gate 0)**: testing whether formulating early-layer BN adaptation as a **regularized oblique inverse problem in local Fisher–Rao geometry** — separating a source-identified photometric response subspace $A = J_{\text{photo}}$ from a source-identified semantic/scene confounder subspace $B = J_{\text{semantic}}$ using multi-layer observation and selective intervention — can outperform matched-norm scalar interpolation and random-subspace controls across AntMoving, TiROD, and BDD100K without retraining.
