# P2 Phase-3 mechanism diagnostics (pretrained pre-NMS, BN recalibration ID trade-off, BN ablations)

Date: 2026-12-18 · Status: exploratory inference-only diagnostics on existing AntMoving checkpoints (no new training). All numbers are AP50:95 macro (%) unless noted; venue = group-disjoint evaluation subset of `venue_exploratory` (606 images, seed 20261218, calib 518 images) unless stated otherwise; ID = full `val` / `id_test` splits (849 images each).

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
2. For pretrained **rgb_full**, white target score rises ~300× (3.7e-5→0.0112) and joint success 0→15.3%, far above scratch but still far below val (0.87/0.954) and below pretrained brown/blue (0.72/0.82, 0.63/0.69). The residual white deficit is now mainly a **class-score/confidence calibration gap**, not a geometry gap.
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

- **As few as 8 unlabeled calibration images** already gives venue 40.0 AP / white ~21–22%; performance saturates by ~16–32 images. Exact streaming moments are slightly better than batch cumulative averaging (e.g., 42.62 vs 42.09 at n=128; 42.24 vs 41.36 at n=518). Small-sample calibration is therefore viable and practically important.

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
| point AP50:95 (eval subset) | 31.41 | 41.36 | **+10.04 pp** |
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

## 5. Caveats
- All BN ablations above are seed-42 single-model exploratory (except the 5-seed bn_p3 and 25-checkpoint pretrained pre-NMS); layer selection was chosen post hoc and needs multi-seed confirmation before method claims.
- Calibration subsets are group-disjoint from evaluation but drawn from the same venue capture; independent unlabeled calibration capture / OOF across all groups is still needed.
- `model.0.bn only` / `model.1.bn only` results are on one calibration set/seed; verify across seeds and with different calibration scenes.
- Pretrained non-RGB conditions are confounded by RGB-channel pretraining mismatch.
- TiROD r3 protocol and sanity baselines completed: pretrained 160(40ep)/320/640(20ep) → id_test 20.3/31.4/32.0, venue_high 0.95/9.07/14.38 (see `P2_TIROD_EXTERNAL_REPORT.md` §3b); resolution dominates over epoch extension at 160; High/Low remain similar at 640 (14.38 vs 14.15), rain remains hardest (2.92).
- TiROD BN pilot (pre320_ep20, venue_high 9/9 temporal groups, group-disjoint 245 calib/270 eval): baseline eval subset macro 2.37% (ball 1.15 / bucket 5.95), early BN 1.78% (ball 4.10 / bucket 1.23); full id_test 31.41→24.23. Note eval-subset macro differs strongly from full venue_high (9.07) because venue_high has only 18 temporal 30-frame groups with uneven ball/bucket composition; TiROD BN conclusions require OOF/all-group evaluation before interpretation.
