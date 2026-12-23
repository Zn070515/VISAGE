# P2 Phase-3 mechanism diagnostics (pretrained pre-NMS, BN recalibration ID trade-off, BN ablations)

Date: 2026-12-18 (revised 2026-12-23) · Status: exploratory inference-only diagnostics on existing AntMoving checkpoints (no new training). All numbers are AP50:95 macro (%) unless noted; default venue = fixed group-disjoint evaluation subset of `venue_exploratory` (606 images, seed 20261218, calib pool 518 images / 121 groups) unless stated otherwise; **§3k full-venue analyses and independent calibration use all 1124 `venue_exploratory` images** (baseline venue 57.20±0.60, white 27.52±4.38; not directly comparable to the 606-subset baseline 58.01±0.30 / 28.23±4.60). ID = full `val` (849 images) / `id_test` (858 images) splits.

## 1. Pre-NMS diagnostics on pretrained checkpoints (25 checkpoints = 5 conditions × seeds 42–46; `runs/p2_pilot/diagnostics/prenms_v2_pretrained/`)

Venue, mean ± SD across 5 seeds. "raw05" = fraction of GT with raw box IoU≥0.5; score = median target-class score among IoU≥0.5 candidate anchors; joint = fraction of all GT with raw IoU≥0.5 AND target score ≥0.25.

| condition (pretrained) | white raw05 / score / joint | brown raw05 / score / joint | blue raw05 / score / joint |
|---|---|---|---|
| rgb_full | **0.976±0.018 / 0.0112 / 0.153** | 0.999±0.001 / 0.723 / 0.817 | 0.988±0.004 / 0.629 / 0.694 |
| ycc_full | 0.947±0.027 / 4.5e-4 / 0.016 | 0.999±0.001 / 0.154 / 0.307 | 0.940±0.019 / 0.276 / 0.466 |
| luma75 | 0.953±0.027 / 2.5e-4 / 0.005 | 0.998±0.002 / 0.012 / 0.127 | 0.951±0.029 / 0.179 / 0.442 |
| balanced75 | 0.884±0.047 / 6.8e-5 / 0.000 | 0.993±0.008 / 0.0032 / 0.069 | 0.930±0.040 / 0.230 / 0.451 |
| chroma75 | 0.880±0.078 / 1.1e-4 / 0.001 | 0.998±0.003 / 0.022 / 0.172 | 0.937±0.031 / 0.161 / 0.412 |
| **scratch rgb_full (20ep, comparison)** | 0.091 / 3.7e-5 / 0.000 | 0.879 / 0.0042 / 0.042 | 0.646 / 0.057 / 0.173 |
| **val reference (pretrained rgb)** | 0.982 / 0.870 / 0.954 | 0.990 / 0.887 / 0.978 | 0.967 / 0.838 / 0.747 |

Observations:
1. Pretraining restores **white raw candidate localization completely** (raw05 0.091→0.976, val-like), and breaks the joint regression+collapse seen in scratch models.
2. For pretrained **rgb_full**, white target score rises ~300× (3.7e-5→0.0112) and joint success 0→15.3%, far above scratch but still far below val (0.87/0.954) and below pretrained brown/blue (0.72/0.82, 0.63/0.69). The residual white deficit is now mainly a **class-score suppression gap** (not a geometry gap; no reliability/calibration-error metrics were computed, so "confidence miscalibration" is not claimed).
3. Pretrained non-RGB conditions restore raw candidate coverage (0.88–0.95) but their scores stay tiny (1e-4–1e-3), consistent with the RGB-pretrained channel-semantics mismatch; pretraining does not fix non-RGB score calibration.

## 2. BN recalibration: venue gain vs ID (source-domain) cost

Same group-disjoint calibration/evaluation setup as `P2_BN_RECALIBRATION_REPORT.md`; additionally evaluate full val/id_test after each variant (`runs/p2_pilot/diagnostics/bn_p3/`).

### Scratch random-init rgb_full, 20ep, 5 seeds (mean ± SD)

| variant | venue | white | val | id_test |
|---|---:|---:|---:|---:|
| baseline | 29.26±3.29 | 0.00 | 56.96±0.42 | 59.01±0.68 |
| all BN | 40.59±4.83 | 25.78±2.71 | 18.20±4.40 | 17.97±5.67 |
| early BN (model.0–4) | 41.62±3.40 | 26.94±3.05 | **20.65±4.97** | **20.76±5.83** |

### Pretrained rgb_full, 20ep, 5 seeds

| variant | venue | white | val | id_test |
|---|---:|---:|---:|---:|
| baseline | 58.01±0.30 | 28.23±4.60 | 60.32±0.15 | 61.76±0.41 |
| all BN | 63.93±1.09 | 54.81±4.86 | 53.14±1.02 | 55.47±1.24 |
| early BN (model.0–4) | 63.42±1.45 | 55.79±2.78 | 54.67±0.70 | 57.09±0.82 |
| late BN (seed 42 only) | 62.01 | 39.92 | 58.89 | 59.80 |

Observations:
1. **For scratch models, early/all BN recalibration destroys ID performance** (val 57.0→20.7, id_test 59.0→20.8; ~−36 to −38 pp) while raising venue +12.4 pp. The "venue improvement" is target-domain over-specialization of early normalization statistics, not a free gain.
2. **Pretraining strongly mitigates the ID cost**: venue +5.4 pp, white 28.2→55.8 (+27.6 pp), while ID drops only ~4–5 pp (val −5.7, id −4.7). Pretrained models therefore have a much better venue/ID trade-off under BN recalibration.
3. Late-BN recalibration on pretrained seed-42 gives a milder trade-off (venue +4.0, white +11.7, ID −1.4/−2.0).
4. **Practical implication**: BN recalibration is a domain-adaptation intervention with a clear stability-plasticity trade-off; reporting only target-domain gain is misleading without ID retention. Pretraining and layer selection are two levers to control the trade-off.

## 3. BN mechanism ablations (scratch rgb_full s42, fixed eval 606 imgs, group-disjoint calibration)

### 3a. Calibration sample size and estimation method (`bn_ablation/s42_sizes.json`; baseline AP 31.32, white 0.0)

| method | n=8 | n=16 | n=32 | n=64 | n=128 | n=256 | n=518 |
|---|---:|---:|---:|---:|---:|---:|---:|
| early_batch (cumulative AdaBN) AP | 40.03 | 41.94 | 40.52 | 41.32 | 42.09 | 41.34 | 41.36 |
| early_exact_meanvar (streaming moments) AP | 40.35 | 42.36 | 40.76 | 41.69 | **42.62** | 42.06 | 42.24 |
| early_batch white | 21.1 | 21.9 | 23.9 | 23.5 | 23.8 | 23.2 | 23.1 |
| early_exact_meanvar white | 22.3 | 23.1 | 24.6 | 24.2 | 24.2 | 23.8 | 24.0 |

- **As few as 8 unlabeled calibration images** already gives venue 40.0 AP / white ~21–22% in a single draw; repeated-draw stability (§3h) confirms 8 images give 41.6–46.0 AP / white 24–30% (scratch) and 54.9% white for pretrained model1 across 10 independent subsets with zero failures; performance saturates by ~16–32 images. Exact streaming moments are slightly better than batch cumulative averaging (e.g., 42.62 vs 42.09 at n=128; 42.24 vs 41.36 at n=518). Small-sample calibration is therefore viable and practically important.

### 3b. Mean vs variance vs both, and layer localization (calib n=128; `s42_components.json`, `s42_model0_ideval.json`)

| method | #BN | venue AP | white | brown | blue | baseball | red | val / id_test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 31.32 | 0.0 | 15.98 | 16.86 | 51.80 | 71.97 | 57.33 / 57.94 |
| early_exact_mean only | 11 | 27.06 | 2.10 | 14.61 | 15.09 | 49.56 | 53.92 | — |
| early_exact_var only | 11 | 14.83 | 0.00 | 0.00 | 2.31 | 14.78 | 57.07 | — |
| early_exact_meanvar | 11 | 42.62 | 24.21 | 51.95 | — | 49.07 | 65.59 | 15.77 / 14.51 |
| **model.0.bn only** | **1** | **46.36** | **29.76** | 52.16 | 26.63 | **54.27** | 68.98 | 18.75 / 18.53 |
| model.1.bn only | 1 | 44.37 | 10.62 | 42.03 | 42.24 | 56.61 | 70.36 | — |
| model.2 (4 BN) | 4 | 37.38 | 3.34 | 25.88 | 27.41 | 58.68 | 71.59 | — |
| model.3 (1 BN) | 1 | 34.22 | 0.02 | 16.59 | 25.45 | 55.83 | 73.19 | — |
| model.4 (4 BN) | 4 | 34.44 | 0.00 | 17.30 | 25.87 | 55.20 | 73.82 | — |

- **Both mean and variance are needed**; mean-only gives only small white recovery (2.1%) and lowers AP; variance-only is harmful. (Under the previous simple hypothesis of mean-only shift this refines the mechanism to mean+scale mismatch.)
- **Layer localization is sharp**: recalibrating only `model.0.bn` (the first BN layer, 1 layer) gives the best venue AP (46.36) and white 29.76%, slightly *improving* baseball (54.27 vs 51.80) and only mildly lowering red (68.98 vs 71.97). model.1 and model.2 give intermediate effects; model.3/4 have no white benefit. The early-group effect is therefore dominated by the earliest layers, especially model.0.
- **ID cost persists for scratch models even with model.0 only** (val 57.3→18.8, id 57.9→18.5): target BN statistics specialize the network to the target domain; the single-layer selection improves the venue/ID trade-off relative to all-early, not eliminates it.

### 3c. Pretrained rgb_full s42: layer-specific trade-off (calib n=128; `pretrained_s42_components_id.json`)

| method | #BN | venue | white | val | id_test |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 58.06 | 28.8 | 60.46 | 61.63 |
| model.0.bn only | 1 | 59.80 | 58.2 | 55.69 | 57.65 |
| **model.1.bn only** | **1** | **65.45** | **55.1** | **58.93** | **60.38** |
| early_exact_meanvar | 11 | 65.27 | 58.5 | 55.13 | 57.44 |

- For pretrained rgb_full, recalibrating only `model.1.bn` gives the best trade-off: venue +7.4 pp, white 28.8→55.1%, while ID val/id remains 58.9/60.4 (only ~1–1.5 pp below baseline). This is the most promising direction for a selective/constrained adaptation method.

### 3d. Multi-seed validation of single-layer BN recalibration (seeds 42–46, calib n=128, group-disjoint venue eval, full val/id_test)

Results (`bn_ablation/s42_model0_ideval.json`, `random_s{43..46}_model0_ideval.json`, `pretrained_s42_components_id.json`, `pretrained_s{43..46}_model1_ideval.json`):

| init | method | venue | white | val | id_test | baseball | red |
|---|---|---:|---:|---:|---:|---:|---:|
| scratch (5 seeds) | baseline | 29.26±3.29 | 0.00 | 56.96±0.42 | 59.01±0.68 | 51.84±6.87 | 65.01±6.55 |
| scratch | **model.0.bn only** | **46.98±3.02** | **32.31±2.59** | 24.52±4.67 | 24.85±5.99 | 53.96±3.87 | 65.96±3.47 |
| scratch | early (11 BN) | 41.92±3.32 | 26.62±2.49 | 20.93±4.92 | 21.02±5.73 | 48.43±4.41 | 58.47±8.54 |
| pretrained (5 seeds) | baseline | 58.01±0.30 | 28.23±4.60 | 60.32±0.15 | 61.76±0.41 | 62.64±1.95 | 71.07±3.67 |
| pretrained | model.0.bn only | 56.55±3.62 | 56.03±1.29 | 55.35±0.45 | 57.95±0.69 | 58.69±3.10 | 64.25±4.14 |
| pretrained | **model.1.bn only** | **65.06±1.09** | **55.35±3.29** | **57.76±0.86** | **59.54±0.73** | **63.73±2.31** | **71.61±1.74** |
| pretrained | early (11 BN) | 63.24±1.60 | 55.88±2.59 | 54.44±0.68 | 56.87±0.82 | 57.36±1.84 | 70.03±2.20 |

Paired per-seed deltas (5/5 seeds consistent):
- scratch model.0.bn vs baseline: venue **+15.04, +18.81, +16.96, +22.02, +15.79 pp** (mean +17.72); white +29.76..+36.57; baseball +~2.1 and red +~1.0 on average (easy classes preserved), but ID collapses by 28–39 pp.
- pretrained model.1.bn vs baseline: venue **+7.39, +6.83, +5.75, +6.64, +8.63 pp** (mean +7.05); white +19.2..+38.9; ID only −1.25..−2.86 pp; baseball +1.1 and red +0.5 on average. **This is the best venue/ID trade-off found and is consistent across all five seeds.**

### 3e. Source–target BN statistics interpolation (TTN-like diagnostic baseline; s42, calib 518)

Exact sequential target moments for selected layers; `alpha` blends running_mean/var = (1−α)·source + α·target; evaluated on venue eval subset and full val/id_test (`runs/p2_pilot/diagnostics/bn_interpolation/`).

**Pretrained rgb_full s42, `model.1.bn` only:**

| alpha | venue | white | val | id_test | baseball | red |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 58.06 | 28.75 | 60.46 | 61.63 | 64.69 | 71.50 |
| 0.25 | 61.59 | 40.00 | 60.41 | 61.53 | 66.20 | 72.07 |
| **0.5** | **64.20** | **47.71** | **60.37** | **61.35** | 67.25 | 72.39 |
| 0.75 | 65.46 | 52.79 | 59.95 | 60.95 | 67.61 | 72.29 |
| 1.0 | 65.43 | 55.04 | 58.92 | 60.33 | 66.59 | 71.42 |

- On the pretrained model, **α=0.5 recovers most of the venue gain (+6.1 pp) and white recovery (28.8→47.7%) with essentially zero ID loss** (val 60.46→60.37, id 61.63→61.35); α=0.75 gives venue 65.46 with only ~−0.5/−0.7 pp ID. This is a strong TTN-style baseline; any new adaptation method must beat this trade-off.

**Scratch rgb_full s42, `model.0.bn` only:**

| alpha | venue | white | val | id_test |
|---:|---:|---:|---:|---:|
| 0.0 | 31.32 | 0.00 | 57.33 | 57.94 |
| 0.25 | 36.65 | 0.02 | 55.77 | 57.34 |
| 0.5 | 40.54 | 2.65 | 51.14 | 54.01 |
| 0.75 | 45.58 | 13.31 | 38.72 | 43.44 |
| 1.0 | 46.18 | 29.66 | 18.76 | 18.58 |

- For scratch models the trade-off is much harsher: meaningful white recovery requires α≥0.75 with severe ID collapse; partial interpolation preserves ID but barely recovers white. Pretraining is what makes the trade-off favorable.

### 3f. 5-seed validation of source–target BN interpolation (seeds 42–46, calib 518, fixed group-disjoint venue eval subset)

**Pretrained rgb_full, `model.1.bn` only** (mean ± SD across 5 seeds):

| alpha | venue | white | val | id_test | baseball | red |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 58.01±0.30 | 28.23±4.60 | 60.32±0.15 | 61.76±0.41 | 62.64±1.95 | 71.07±3.67 |
| 0.1 | 59.33±0.57 | 32.61±3.92 | 60.25±0.14 | 61.77±0.37 | 63.01±2.27 | 71.31±3.55 |
| 0.25 | 61.05±0.71 | 39.03±2.99 | 60.27±0.17 | 61.67±0.31 | 63.43±2.45 | 71.35±3.44 |
| **0.5** | **63.47±1.46** | **47.68±2.28** | **59.88±0.35** | **61.33±0.31** | 63.72±2.88 | 71.68±3.20 |
| 0.75 | 64.73±1.51 | 52.76±3.22 | 59.14±0.57 | 60.73±0.29 | 64.06±2.67 | 71.74±2.73 |
| 1.0 | 65.05±1.09 | 55.31±3.31 | 57.73±0.88 | 59.53±0.73 | 63.74±2.29 | 71.63±1.74 |

- The near-free midpoint holds across seeds: α=0.5 gives venue +5.46 pp, white +19.45 pp with val −0.44 pp / id −0.43 pp; α=0.75 gives venue +6.72 / white +24.53 with val −1.18 / id −1.03. If the constraint is ID loss ≤1 pp, α=0.75 is the largest useful fixed fraction here. This is a strong TTN-style baseline, not a theoretical upper bound (other estimators/layers/channels could do better).

**Scratch random-init rgb_full, `model.0.bn` only** (5 seeds): α=0: venue29.26±3.29, white0.00, val56.96, id59.01; α=0.25: 35.87±2.26, white0.26, val55.74, id57.95; α=0.5: 40.22±2.43, white4.51, val51.46, id54.09; α=0.75: 45.96±2.94, white17.56, val41.54, id44.79; α=0.9: 48.20±2.84, white27.08, val32.11, id33.60; α=1.0: 46.81±2.99, white32.04, val24.53, id24.87. For scratch models the trade-off is steep; no α recovers white without major source-domain degradation.

### 3g. Independent (venue-image-free) calibration via synthetically degraded in-domain images (5 seeds, pretrained rgb_full)

Calibration images are drawn from the group-disjoint half of `val` groups (no venue images; 159 groups / 294 images with seed 20261218), transformed with brightness ×0.55 (`brightness055_val`) or the venue-like combined degradation, or kept raw as a control; exact streaming moments for selected layers; venue eval subset fixed (606), ID eval full id_test (858). Note `val` was also used for checkpoint selection; this is source-domain val-derived unlabeled calibration, not a split independent of model selection.

| calibration source / method | venue | white | id_test | venue Δ vs baseline |
|---|---:|---:|---:|---:|
| baseline | 58.01±0.30 | 28.23±4.60 | 61.76±0.41 | — |
| **brightness055_val / early_exact** | **64.70±1.22** | **53.04±3.21** | 60.26±0.40 | +6.69±1.14 |
| **brightness055_val / model0_exact** | **64.77±1.58** | **53.26±2.76** | 60.66±0.46 | +6.76±1.60 |
| brightness055_val / model1_exact | 63.53±1.34 | 47.94±2.94 | 61.07±0.17 | +5.52±1.27 |
| raw_val / early_exact | 58.57±1.41 | 30.68±6.64 | 61.72±0.30 | +0.56±1.27 |
| raw_val / model0_exact | 58.58±1.27 | 30.44±4.85 | 61.88±0.30 | +0.57±1.08 |
| raw_val / model1_exact | 57.96±0.55 | 28.58±5.29 | 61.77±0.36 | −0.04±0.32 |

- With no venue images at all, calibrating on brightness-darkened ID val images recovers nearly the full target-calibration benefit (venue 58.0→64.8; white 28.2→53.3) while losing only ~1.1–1.5 pp ID. Raw-val recalibration gives almost no venue gain, so the gain is specific to matching the target luminance shift rather than generic BN moment refresh. Combined-venue-like degradation was too strong at s42 (venue 47–62 depending on layers).
- This directly addresses the "where does deployment calibration data come from" objection: a synthetic photometric proxy on source/ID data works for pretrained models on AntMoving; however ID cost (~1–1.5 pp) is larger than the oracle venue-calibrated α=0.5 (almost 0).
- TiROD 640 s42 pilot (calibration from TiROD val half, full venue_high eval n=515): baseline venue 14.38 / id_test 32.25; raw_val model0 16.52 (+2.14) / id 32.25, raw_val early 15.23 / model1 14.35; brightness055_val early 12.32 / model0 15.52 / model1 14.05 / id ~31.3–31.7. Synthetic brightness calibration did **not** transfer to TiROD; only a small raw-val exact-moment refresh gain was seen, inconsistent across methods. This mirrors the negative TiROD BN OOF result.

### 3h. Stability of small-sample calibration: 10 independent random subsets per budget (s42; `runs/p2_pilot/diagnostics/bn_stability/`)

Each draw selects a fresh random subset from the same group-disjoint calibration pool (518 images) and recalibrates the selected layer(s) with exact moments; evaluated on the fixed 606-image venue eval subset. Values are mean ± SD over 10 draws [min, max]; failure rate defined as white AP < 5% / < 10%.

| model / method | budget | venue AP | white AP | [white min, max] | frac white<5% |
|---|---:|---:|---:|---|---:|
| scratch s42 / early_exact | 8 | 41.61 ± 1.66 | 24.30 ± 1.43 | [22.55, 26.23] | 0.00 |
| scratch s42 / model0_exact | 8 | 46.02 ± 0.55 | 29.63 ± 0.99 | [28.28, 31.21] | 0.00 |
| scratch s42 / early_exact | 16 | 41.84 ± 1.25 | 24.43 ± 1.25 | [22.63, 26.97] | 0.00 |
| scratch s42 / model0_exact | 16 | 46.02 ± 0.61 | 29.47 ± 0.72 | [28.23, 30.67] | 0.00 |
| scratch s42 / early_exact | 32 | 42.01 ± 0.78 | 24.27 ± 0.93 | [22.80, 25.87] | 0.00 |
| scratch s42 / model0_exact | 32 | 46.07 ± 0.36 | 29.53 ± 0.39 | [28.89, 30.28] | 0.00 |
| scratch s42 / early_exact | 64 | 42.11 ± 0.30 | 24.12 ± 0.48 | [23.25, 24.86] | 0.00 |
| scratch s42 / model0_exact | 64 | 46.12 ± 0.19 | 29.54 ± 0.30 | [29.26, 30.06] | 0.00 |
| pretrained s42 / model1_exact | 8 | 65.29 ± 0.28 | 54.88 ± 0.36 | [54.11, 55.35] | 0.00 |
| pretrained s42 / model0_exact | 8 | 58.83 ± 1.81 | 57.84 ± 0.75 | [56.76, 58.97] | 0.00 |
| pretrained s42 / model1_exact | 16 | 65.23 ± 0.29 | 54.84 ± 0.36 | [54.08, 55.24] | 0.00 |
| pretrained s42 / model0_exact | 16 | 59.05 ± 1.29 | 57.82 ± 0.61 | [57.22, 58.88] | 0.00 |
| pretrained s42 / model1_exact | 32 | 65.44 ± 0.18 | 55.01 ± 0.19 | [54.69, 55.29] | 0.00 |
| pretrained s42 / model0_exact | 32 | 59.72 ± 1.18 | 58.14 ± 0.52 | [57.39, 58.91] | 0.00 |
| pretrained s42 / model1_exact | 64 | 65.45 ± 0.08 | 55.11 ± 0.07 | [54.93, 55.17] | 0.00 |
| pretrained s42 / model0_exact | 64 | 59.68 ± 0.54 | 58.17 ± 0.28 | [57.84, 58.64] | 0.00 |

- The 8-image result is not a lucky draw: across 10 independent random subsets, white AP at n=8 is 24.3±1.4% (scratch early), 29.6±1.0% (scratch model0), 54.9±0.4% (pretrained model1) with zero low-failure draws among 10. SD shrinks with budget as expected.
- Caveat: draws sample images from the calibration pool without enforcing whole temporal groups per draw (all draws remain disjoint from eval groups). The stricter group-stratified draw check was completed on 2026-12-23 (see §3k): N=8–64 still show zero low-failure draws and near-zero variance.

### 3i. Uniform single-layer scan across all 81 BN layers and multi-seed validation of top layers

All 81 BN layers were individually recalibrated (exact calibration moments from 128 calibration images; fixed group-disjoint venue eval subset) on s42 pretrained and scratch rgb_full (`scripts/bn_layer_scan.py`, `runs/p2_pilot/diagnostics/bn_layer_scan/`). Layer-scan protocol note: calibration rows are the deterministic group-sorted first-128 slice (`--calib_sampling prefix`, historical default), whereas the multi-seed layer validation uses a seeded random 128-row subset (`bn_ablation.py`); the scan is exploratory layer selection on s42 and top layers are validated across 5 seeds.

| model | baseline | top layers by venue AP (venue / white) | global best single layer |
|---|---:|---|---|
| pretrained s42 | 58.06 / 28.8 | model.2.cv1.bn 66.80/53.1; model.1.bn 65.78/55.2; model.2.cv2.bn 64.52/50.0; model.3.bn 63.70/47.7; model.4.cv2.bn 63.03/42.9; model.0.bn 61.41/58.8 | **model.2.cv1.bn** |
| scratch s42 | 31.32 / 0.0 | model.0.bn 45.54/30.3; model.1.bn 44.29/9.9; model.2.cv1.bn 38.92/3.3; model.2.cv2.bn 35.09/0.1; model.3.bn 34.30/0.0 | **model.0.bn** |

- This full scan qualifies the earlier "model.1 is best for pretrained" statement: it is top-2 but **model.2.cv1.bn** has the highest single-layer venue AP in the s42 scan; scratch's global best remains model.0.bn. Most layers have small/negative effects; gains concentrate in the first few backbone BN layers.
- Multi-seed validation (5 seeds, random calib-128 subset, extra val/id_test):
  - pretrained model.2.cv1.bn: baseline venue 58.01±0.30, white 28.23±4.60, val 60.32±0.15, id 61.76±0.41, baseball 62.64±1.95, red 71.07±3.67 → venue **64.97±1.88 (+6.97 pp; per-seed +8.55,+6.23,+5.69,+5.16,+9.20)**, white **54.48±2.49**, val 58.64±0.77 (−1.68), id 60.49±0.47 (−1.27), baseball 62.76 (≈), red 72.12 (+1.05).
  - pretrained model.2.cv2.bn: venue 63.60±1.68 (+5.60 pp), white 51.05±1.88, val 58.87±0.21, id 60.78±0.47 (−0.98), baseball 62.85, red 71.11.
  - Compare validated single layers (5-seed paired): model.2.cv1 gives venue +6.97/ID −1.27, model.1 gives venue +7.05/ID −2.22, model.0 gives venue 56.55 (−1.46) / ID 57.95 (−3.81). Thus **model.2.cv1.bn offers the best validated venue/ID trade-off** (similar venue gain to model.1 with ~1 pp less ID loss), while model.0.bn is best for scratch. Layer sensitivity is distributed over the first ~4 backbone stages, not a single universal layer.

**Top-layer interpolation validation: pretrained model.2.cv1.bn (5 seeds)**:

| alpha | venue | white | val | id_test | baseball | red |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 58.01±0.30 | 28.23±4.60 | 60.32±0.15 | 61.76±0.41 | 62.64±1.95 | 71.07±3.67 |
| 0.25 | 60.71±0.51 | 37.41±4.13 | 60.25±0.20 | 61.82±0.29 | 63.39±2.45 | 71.53±3.67 |
| 0.5 | 62.84±0.98 | 45.15±2.60 | 60.04±0.29 | 61.58±0.27 | 63.55±2.96 | 71.84±3.46 |
| 0.75 | 64.25±1.54 | 50.87±1.90 | 59.54±0.45 | 61.23±0.21 | 63.53±3.29 | 71.92±3.43 |
| 1.0 | 64.99±1.89 | 54.47±2.45 | 58.64±0.77 | 60.51±0.47 | 62.75±3.43 | 72.18±3.20 |

At α=0.75, model.2.cv1 gives venue +6.24 pp/white +22.64 pp with only val −0.78/id −0.53 pp; compared with model.1 α=0.75 (venue +6.72/white +24.53/val −1.18/id −1.03). Both follow the same near-free midpoint family; the layer choice shifts position slightly along the venue/white vs ID frontier.

### 3j. Calibration budget × α Pareto sweep (pretrained rgb_full, model.1.bn, seeds 42–46, calib N = 8/16/32/64/128/518)

`bn_interpolation.py --calib_size N`; exact target moments computed from N group-pool images; fixed group-disjoint venue eval (606) and full val/id_test. Mean ± SD across 5 seeds:

| N | α | venue | white | val | id_test |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.25 | 60.99±0.73 | 38.89±3.07 | 60.27±0.17 | 61.69±0.32 |
| 8 | 0.5 | 63.37±1.45 | 47.44±2.31 | 59.91±0.35 | 61.37±0.30 |
| 8 | 0.75 | 64.63±1.57 | 52.58±3.22 | 59.20±0.57 | 60.81±0.28 |
| 8 | 1.0 | 65.03±1.13 | 55.33±3.21 | 57.90±0.81 | 59.61±0.69 |
| 16 | 0.5 / 0.75 / 1.0 | 63.41 / 64.69 / 65.12 | 47.44 / 52.58 / 55.28 | 59.91 / 59.20 / 57.90 | 61.34 / 60.80 / 59.64 |
| 32 | 0.5 / 0.75 / 1.0 | 63.48 / 64.74 / 65.07 | 47.60 / 52.70 / 55.28 | 59.89 / 59.14 / 57.78 | 61.34 / 60.74 / 59.55 |
| 64 | 0.5 / 0.75 / 1.0 | 63.51 / 64.77 / 65.15 | 47.71 / 52.71 / 55.25 | 59.90 / 59.15 / 57.79 | 61.31 / 60.70 / 59.55 |
| 128 | 0.5 / 0.75 / 1.0 | 63.46 / 64.72 / 65.06 | 47.67 / 52.79 / 55.35 | 59.89 / 59.14 / 57.76 | 61.32 / 60.72 / 59.54 |
| 518 | 0.5 / 0.75 / 1.0 | 63.47 / 64.73 / 65.05 | 47.68 / 52.76 / 55.31 | 59.88 / 59.14 / 57.73 | 61.33 / 60.73 / 59.53 |

- **Calibration budget saturates already at N=8 images**: from N=8 to N=518, venue/ID differences are <0.2 pp at every α. Under an ID-loss ≤1 pp constraint, α≈0.75 is the best fixed point (N=8: venue +6.62, white +24.35, val −1.12, id −0.95); α=0.5 gives venue +5.36/white +19.2 with ID −0.4/−0.4 (N=8: val −0.41, id −0.39). This makes the adaptation-cost frontier essentially independent of calibration image count beyond 8 in this setup (121 groups / 518-image calibration pool).
- Together with §3g, a practical deployment recipe uses **8–16 images**; with no target images, synthetic brightness-degraded ID images take ~1.1–1.5 pp more ID loss for similar venue/white gain; independent calibration and layer selection can be jointly chosen along the Pareto frontier (see paper outline).

### 3k. 2026-12-23 follow-up diagnostics (full-venue OOF, post-BN pre-NMS, group-stratified stability, full-venue independent calibration)

Protocol note: unless stated otherwise the venue numbers below use **full `venue_exploratory` (1124 images)** with baseline `57.20±0.60` venue / `27.52±4.38` white / `61.76±0.41` id_test (5 seeds, pretrained rgb_full 20ep), not the fixed 606-image subset of §3d–§3j. All reports are exploratory.

**Group-stratified small-sample stability (pretrained s42, 2026-12-23; `bn_stability/pretrained_s42_group.json`)**
Each draw selects distinct groups (one image per selected group) from the 121-group / 518-image calibration pool; 10 draws per budget; eval fixed 606-image subset.

| method | N=8 venue | N=8 white | white range | fail (<5%) |
|---|---:|---:|---:|---:|
| model0_exact | 61±1 | 59±1 | [58, 60] | 0/10 |
| model1_exact | 66±0 | 55±0 | [55, 56] | 0/10 |
| model2_cv1_exact | 67±0 | 53±0 | [53, 54] | 0/10 |

N=16/32/64 are essentially identical to N=8 (SD ≤1 pp), zero failures throughout. The stricter group-stratified protocol therefore confirms the small-sample saturation and removes the §3h caveat.

**Full-venue 5-fold group-disjoint OOF (seeds 42–46, 30 runs; `bn_oof_pretrained/`)**
Each fold scores its held-out groups with target moments calibrated on the other four folds; predictions pooled and scored on all 1124 venue images. Paired Δ is vs each seed's full-venue baseline (57.20±0.60).

| method | OOF venue | paired Δ | white |
|---|---:|---:|---:|
| model1 α=0.5 | 62.73±1.25 | +5.53±1.47 (5/5 +) | 46.16±1.87 |
| model1 α=0.75 | 64.09±1.44 | +6.89±1.66 (5/5 +) | 51.24±2.87 |
| model1 α=1.0 | 64.51±1.03 | +7.31±1.24 (5/5 +) | 53.82±3.37 |
| model2_cv1 α=0.5 | 62.32±0.91 | +5.12±1.17 (5/5 +) | 43.88±2.26 |
| model2_cv1 α=0.75 | 63.74±1.40 | +6.55±1.71 (5/5 +) | 49.39±2.03 |
| model2_cv1 α=1.0 | 64.54±1.77 | +7.34±2.09 (5/5 +) | 52.98±2.46 |

Caveat: these OOF runs evaluate venue only (no val/id_test ID cost is recorded in this output; cite §3d/§3f for ID trade-offs) and their calibration still uses target-domain venue images from other folds (leakage-controlled but not venue-free).

**Post-BN Pre-NMS diagnostics (seeds 42–46; 606 eval subset, random seeded calib-128; `bn_prenms_pretrained/`)**
Before/after exact single-layer recalibration (before → model1 / model2_cv1 after):

| metric | class | before | after model1 | after model2_cv1 |
|---|---:|---:|---:|---:|
| raw IoU≥0.5 | bear_white | 97.41±2.25% | 99.44±0.27% | 99.06±0.94% |
| raw IoU≥0.75 | bear_white | 68.52±3.91% | 79.77±2.64% | 79.11±1.66% |
| score median (IoU≥0.5) | bear_white | 0.0152±0.0162 | 0.6081±0.0830 | 0.6271±0.1250 |
| joint τ0.5/conf0.25 (over all GT) | bear_white | 16.24±9.68% | 73.18±7.76% | 73.32±9.21% |
| raw IoU≥0.5 | bear_brown | 100.0% | 100.0% | 100.0% |
| score median (IoU≥0.5) | bear_brown | 0.7428±0.0530 | 0.8153±0.0532 | 0.8216±0.0390 |
| joint τ0.5/conf0.25 (over all GT) | bear_brown | 85.55±4.83% | 94.31±3.08% | 94.60±2.87% |

This directly supports the class-score-suppression mechanism: before calibration white candidates already localize well (raw IoU≥0.5 ≈97.4%) but class scores are ~0.015; recalibration raises the candidate score median ~40× and joint success 16%→73%, while brown starts high and improves modestly.

**Full-venue independent (venue-image-free) synthetic calibration (seeds 42–46; `bn_independent/pretrained_s*_ind_full.json`)**
Calibration from the source-domain `val` group-disjoint half (159 groups / **294 images**, not N=8; no venue images), evaluated on full venue (1124) and full id_test (858):

| source / method | venue | paired Δ | white | id_test | id Δ |
|---|---:|---:|---:|---:|---:|
| baseline | 57.20±0.60 | — | 27.52±4.38 | 61.76±0.41 | — |
| raw_val / early_exact | 57.73±1.01 | +0.53±1.34 (3/5) | 29.40±5.12 | 61.72±0.30 | −0.03±0.13 |
| raw_val / model0_exact | 57.71±0.86 | +0.51±1.10 (4/5) | 29.09±3.50 | 61.88±0.30 | +0.13±0.11 |
| brightness055 / early_exact | 64.12±0.69 | **+6.92±1.07 (5/5)** | 52.54±2.16 | 60.26±0.40 | −1.50±0.18 |
| brightness055 / model0_exact | 64.17±1.46 | **+6.97±1.93 (5/5)** | 52.29±1.68 | 60.66±0.46 | −1.09±0.32 |
| brightness055 / model1_exact | 62.74±1.23 | **+5.55±1.27 (5/5)** | 46.29±3.29 | 61.07±0.17 | −0.69±0.38 |
| brightness055 / model2_cv1_exact | 62.39±0.96 | **+5.19±1.14 (5/5)** | 44.90±1.68 | 61.34±0.12 | −0.42±0.39 |
| brightness055 / model2_cv2_exact | 62.13±1.09 | **+4.93±1.03 (5/5)** | 43.59±2.39 | 61.45±0.16 | −0.30±0.51 |

Full-venue results confirm §3g: raw-val refresh is near null, while synthetic brightness-0.55 calibration recovers +4.9~+7.0 pp venue and +16~+25 pp white without any venue image, with a layer-dependent ID cost (early/model0 ≈1.1–1.5 pp; model2_cv2 ≈0.3 pp). Caveat: `val` was also used for checkpoint selection; call this source-domain val-derived synthetic calibration, not calibration independent of model selection. `--calib_size` now uses the same seeded random selector as `bn_ablation.py`; earlier results in §3g/§3k used no `--calib_size` limit (all 294 val-pool images).

### 3l. Pretrained-40ep replication and non-RGB cross-condition BN ablation (2026-12-23 diag2)

Full protocol tables are in `P2_CLEAN_BASELINE.md`; all numbers below use the fixed 606 venue eval subset (calib 128 seeded random; except interpolation calib 518), 5 seeds.

**Pretrained 40ep, 5-seed BN ablation (baseline venue 56.98±2.45 / white 27.06±8.62 / val 59.64 / id 61.06)**:

| method | venue | Δ venue | white | val Δ | id Δ |
|---|---:|---:|---:|---:|---:|
| early_exact (11 BN) | 60.52±2.91 | +3.54±1.68 (5/5 +) | 49.70±6.33 | −5.12 | −4.48 |
| model.0 only | 55.62±5.11 | −1.36±3.37 (1/5 +) | 51.58±5.48 | −4.92 | −3.93 |
| model.1 only | 62.91±1.88 | +5.93±1.23 (5/5 +) | 50.98±7.30 | −2.46 | −2.17 |
| **model.2.cv1 only** | **63.96±1.32** | **+6.98±1.78 (5/5 +)** | **51.50±6.12** | **−1.79** | **−1.61** |
| model.2.cv2 only | 62.24±1.53 | +5.26±2.42 (5/5 +) | 46.31±5.90 | −1.72 | −1.35 |

- Interpolation model2.cv1 α=0.5/0.75/1.0: venue 61.59/63.12/63.96, white 42.16/47.72/51.44, val 59.33/58.81/57.86, id 60.71/60.43/59.44; model1 α=0.75 venue 62.87, white 48.38, val 58.50, id 59.92.
- 81-layer scan (s42 baseline 58.28): top-3 `model.1.bn 65.32`, `model.2.cv1.bn 65.00`, `model.0.bn 63.77`; same earliest-backbone concentration as 20ep.
- Full-venue independent calibration (1124; baseline 55.34±2.17/white24.75±8.86/id61.06±0.52): brightness055 early +7.95 (63.30), model0 +7.78 (63.12), model1 +5.35 (60.69), model2.cv1 +5.21 (60.56), model2.cv2 +4.60 (59.94), all 5/5 positive; ID Δ −1.42/−1.06/−0.78/−0.49/−0.48.
- post-BN pre-NMS: white joint 17.84%→74.73%/72.42% (model1/model2.cv1), score median 0.0264→0.697/0.657, raw IoU≥0.5 97.65%→99.4/99.3%; brown joint 77.13→85.94/88.91%. Same class-score-suppression rescue replicates.

**Non-RGB cross-condition (prethx; fixed 606 venue eval, 4 conditions × 5 seeds; baseline venue / white / val / id)**:

| condition | baseline venue | baseline white | model2_cv1 venue Δ / white / id Δ | layer_model1 venue Δ / white / id Δ | early_exact venue Δ / white / id Δ |
|---|---:|---:|---|---|---|
| ycc_full | 45.08±3.73 | 13.30±8.12 | +14.80 / 48.19 / −1.98 | +15.47 / 50.28 / −2.83 | +15.89 / 50.98 / −6.52 |
| luma75 | 42.47±2.75 | 7.39±6.31 | +17.36 / 45.78 / −1.81 | +17.72 / 47.59 / −4.04 | +18.21 / 50.55 / −6.38 |
| balanced75 | 41.71±1.99 | 2.06±2.79 | +16.37 / 35.45 / −1.69 | +18.28 / 40.53 / −2.85 | +18.93 / 44.79 / −5.53 |
| chroma75 | 42.20±2.44 | 1.20±1.14 | +13.61 / 30.82 / −2.14 | +17.64 / 42.45 / −3.97 | +18.55 / 45.94 / −6.86 |

(White column in the last three columns is the post-recalibration white AP, not a delta.) All venue/white gains are 5/5 positive; ID deltas are 0/5 positive. The `model2.cv1 < model1 < early` ID-cost ordering replicates across channel conditions.

## 4. Pretrained vs scratch BN input-statistics drift (`scripts/domain_bn_feature_stats.py`, n=128/split)

| model | median val z | median venue z | venue/val ratio |
|---|---:|---:|---:|
| scratch rgb_full s42 | 0.0966 | 0.2239 | 2.32 |
| pretrained rgb_full s42 | 0.0831 | 0.1631 | 1.96 |

Pretraining reduces the median venue BN-statistics shift by ~27% (0.224→0.163) and the shift ratio from 2.32 to 1.96, consistent with pretraining providing more stable early-layer normalization statistics; nevertheless recalibration still yields further venue/white gains.

## 4b. Group-level paired bootstrap for early-BN recalibration (scratch rgb_full s42, 500 reps, 121 groups / 606 eval images)

Saved per-image predictions (`bn_p3_preds_s42/`) and paired group bootstrap (`scripts/bootstrap_pair_preds.py`, `runs/p2_pilot/diagnostics/bootstrap_bn_s42_n500.json`):

| quantity | baseline | early BN | paired early−baseline |
|---|---:|---:|---:|
| point AP50:95 (eval subset) | 31.32 | 41.36 | **+10.04 pp** |
| bootstrap mean (95% CI) | 31.41 (28.86, 34.00) | 41.82 (39.36, 45.05) | **+10.41 ± 2.14 pp, 95% CI [6.36, 14.41]** |

The venue gain is stable under group-level test-set resampling; this CI is conditional on seed-42 trained model (training-seed uncertainty is reported separately in §2).

## 4c. TiROD pre-NMS diagnostics (320/640, 5 seeds; `runs/p2_pilot/diagnostics/prenms_tirod_v3/`)

Venue splits; pretrained YOLO11n rgb_full; mean across seeds. Classes with training support are ball/bucket; gardening tool is unseen (0 training instances) but had raw candidates (raw05 0.51–0.89) with target scores ~5e-5–1.4e-4, joint 0 — an "unseen class" control.

| res/split | ball raw05 / score median / joint | bucket raw05 / score median / joint |
|---|---|---|
| 640 high | 0.927±0.028 / 0.0059 / 0.190±0.094 | 0.971±0.003 / 0.0010 / 0.040±0.021 |
| 640 low | 0.924±0.050 / 0.00039 / 0.026±0.026 | 0.944±0.014 / 0.0024 / 0.155±0.052 |
| 640 fog | 0.888±0.020 / 0.00043 / 0.076±0.051 | 0.941±0.007 / 0.0010 / 0.085±0.020 |
| 640 rain | 0.830±0.011 / 5.8e-5 / 0.004±0.008 | 0.810±0.026 / 4.4e-5 / 0.004±0.003 |
| 320 high | 0.799±0.078 / 0.024 / 0.265±0.070 | 0.929±0.029 / 0.00082 / 0.002±0.004 |
| 320 low | 0.792±0.029 / 0.0014 / 0.034±0.033 | 0.883±0.025 / 0.0019 / 0.044±0.022 |
| 320 fog | 0.706±0.025 / 0.0011 / 0.065±0.027 | 0.883±0.025 / 0.0015 / 0.041±0.024 |
| 320 rain | 0.620±0.034 / 0.00021 / 0.001±0.002 | 0.619±0.070 / 0.00011 / 0.001±0.001 |

Observations:
1. **External replication of class-score suppression:** raw candidate coverage for seen classes is high (0.80–0.97 at 640; 0.62–0.93 at 320) while target-class scores are tiny and joint success is low (0.000–0.265). The dominant TiROD venue failure is **classification/confidence suppression**, not absence of localized candidates — the same signature as brown/blue in AntMoving, unlike AntMoving white's raw regression collapse.
2. **Class × condition interaction:** at 640-high ball has higher score/joint than bucket (joint 0.190 vs 0.040), while at 640-low bucket is higher (0.155 vs 0.026); rain degrades both raw candidate coverage and scores (joint 0.004).
3. Resolution 320→640 raises raw coverage consistently; gardening tool (unseen) has high raw coverage but uniformly near-zero score/joint, confirming scores require supervision.

## 4d. Confidence-threshold sweep on saved venue predictions (`scripts/conf_sweep.py`, s42)

Post-NMS filtering of saved predictions at thresholds >0.001 (AP50:95 macro / white / brown / blue):

| threshold | scratch AP (white/brown/blue) | pretrained AP (white/brown/blue) |
|---:|---|---|
| 0.001 | 29.64 (0.0 / 11.4 / 16.8) | 56.24 (24.8 / 60.0 / 59.7) |
| 0.01 | 28.37 (0.0 / 8.3 / 14.4) | 54.30 (17.9 / 59.4 / 57.8) |
| 0.05 | 26.01 (0.0 / 4.4 / 12.2) | 51.68 (11.6 / 57.4 / 55.3) |
| 0.25 | 20.41 (0.0 / 2.0 / 7.9) | 45.86 (4.8 / 53.1 / 46.1) |
| 0.5 | 16.57 (0.0 / 0.8 / 4.5) | 41.41 (2.6 / 46.0 / 38.9) |

White predictions in pretrained s42 are concentrated at low confidence (AP falls from 24.8→4.8 by conf 0.25) whereas brown/blue remain comparatively robust; this is consistent with the pre-NMS score-suppression signature and matters for choosing deployment thresholds.

## 4e. Cross-architecture sanity check: YOLOv8n pretrained (seed 42)

YOLOv8n (`yolov8n.yaml`, 3,011,823 params, 319/355 pretrained tensors loaded; `--model_yaml` support added):
- AntMoving rgb_full, 20ep, 160: val 60.7, id_test 61.77, venue **58.62**; per-class venue: baseball 65.98, brown 68.54, **white 20.37**, blue 64.20, red 74.01. Same pretrained pattern as YOLO11n (venue ~58%, white lowest but far above scratch 0%).
- TiROD r3 rgb_full, 20ep, 320: val 13.71, id_test 30.14, venue_high 15.96, venue_low 9.66, venue_fog 7.64, venue_rain 3.14 (vs YOLO11n 320 seed42: 13.35 / 31.41 / 9.07 / 5.98 / 6.11 / 1.56). YOLOv8n gives notably higher venue on this single seed; single-seed exploratory.

## 4f. Cross-architecture BN layer sensitivity: YOLOv8n pretrained (AntMoving seeds 42–46, calib 128, extra val/id_test)

5-seed baseline (no recalibration): venue 61.70±1.24, white 38.82±9.69, val 61.03±0.27, id_test 62.13±0.22, baseball 63.52±1.76, red 74.35±1.27.

| method | #BN | venue | white | val | id_test | paired Δ venue | paired Δ id |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 61.70±1.24 | 38.82±9.69 | 61.03±0.27 | 62.13±0.22 | — | — |
| model0_exact | 1 | 63.92±2.26 | 57.10±4.55 | 54.81±2.70 | 56.90±2.82 | +2.22 pp (5/5+) | −5.23 pp |
| **model1_exact** | **1** | **65.26±1.55** | **53.94±5.31** | **58.56±0.19** | **60.29±0.17** | **+3.56 pp (5/5+)** | **−1.84 pp** |
| early_exact (13 BN) | 13 | 65.80±1.24 | 56.99±4.42 | 54.18±2.47 | 56.31±2.57 | +4.10 pp (5/5+) | −5.82 pp |

- YOLOv8n reproduces the qualitative layer-sensitivity/trade-off pattern across 5 seeds: single early-layer recalibration (especially `model.1`) gives large white recovery (38.8→53.9%) with much smaller ID loss than early-group or model.0 calibration; model0 gives a smaller venue gain and larger ID cost. Same qualitative ordering as YOLO11n pretrained (model1 best trade-off), supporting cross-architecture generality of layer-specific normalization sensitivity. (YOLOv8n baseline venue 61.7 higher than YOLO11n 58.0; white baseline also higher and more seed-variable.)

## 4g. TiROD external BN OOF and controlled-lineage summary
- TiROD 640 venue_high 5-fold OOF (5 seeds): early_exact −5.80 pp (5/5 negative), model1_exact −3.22 pp (5/5 negative), model0_exact +0.42 pp (mixed). BN adaptation did **not** transfer externally; see `P2_TIROD_EXTERNAL_REPORT.md` §3d–§3f. Controlled weather-lineage contrasts (640): High_Fog−High −5.38±3.45, High_Rain−High −15.15±3.20, Low_Fog−Low −1.67±2.15, Low_Rain−Low −5.66±2.35; shared-class venue_high > id_test because id_test bucket has only 11 GT boxes / AP 2.99, so no clean ID–OOD decoupling claim from TiROD 640.

## 5. Caveats
- BN layer selection (model.0/1/2) was discovered post hoc on s42's full 81-layer scan (§3i) then validated across 5 seeds for pretrained model.1.bn and model.2.cv1.bn/model.2.cv2.bn and scratch model.0.bn; model.3/model.4 and other layers have not been multi-seed validated. The 5-seed validation includes s42 (the scan seed), a mild selection-bias caveat. α=0.5/0.75 interpolation is validated across 5 pretrained seeds for model.1.bn and model.2.cv1.bn; scratch model0 interpolation also 5 seeds.
- Terminology: results measure **class-score suppression** (not statistical confidence miscalibration; no reliability/calibration-error metrics were computed); BN statistics are a **causal modulation/intervention point**, not a proven root cause; source-domain loss under adaptation is better called **source-domain degradation / source–target adaptation trade-off** rather than catastrophic forgetting (weights are unchanged and adaptation reversible).
- Calibration subsets are group-disjoint from evaluation; venue-calibrated results use the same target capture (5-fold OOF only prevents an image contributing to its own calibration). Independent calibration without venue images was tested with synthetically brightness-degraded ID val images (§3g): 5 seeds give venue 58.0→64.8, white 28.2→53.3, ID −1.1~−1.5 pp, i.e., synthetic source-side calibration recovers most of the gain; an independent real target capture remains future work.
- `model.0.bn only` / `model.1.bn only` results verified across 5 seeds (calib 128); calibration scene composition and repeated small-subset sampling stability are reported separately (see stability audit).
- Pretrained non-RGB conditions are confounded by RGB-channel pretraining mismatch.
- TiROD r3 multi-seed baselines: pretrained 320/640 (5 seeds) → id 29.2/32.7, venue_high 10.76/16.50, venue_low 7.17/11.47, fog 6.17/9.74, rain 1.70/3.06; lineage-controlled contrasts 640: fog−high −5.38±3.45, rain−high −15.15±3.20, low−high −5.03±3.54. Shared-class venue_high > id_test (id_test bucket n=11, AP 2.99) so no clean ID–OOD decoupling claim; see `P2_TIROD_EXTERNAL_REPORT.md` §3b–§3e.
- TiROD BN adaptation is a negative external boundary: 640 venue_high 5-fold OOF (5 seeds) baseline 16.50±3.14; early −5.80 pp (5/5 negative), model1 −3.22 pp (5/5 negative), model0 +0.42 pp (mixed). A small 320 pilot (9/9 temporal groups) was unstable; the OOF result supersedes it. Do not tune TiROD until positive; report as boundary result.
