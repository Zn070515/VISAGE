# P2 Stage-0 clean baseline & 2026-12-23 follow-up results

Date: 2026-12-23 · Status: exploratory / Stage-0 consolidation. All numbers are AP50:95 macro (%) unless noted.

Protocol definitions used throughout this report:
- AntMoving splits: train 4027 / val 849 / id_test 858 / venue_exploratory 1124 images; group-disjoint splits, 5 seeds (42–46) unless noted.
- **Venue evaluation protocol differs between tables**: fixed 606-image group-disjoint eval subset (seed 20261218, calibration pool 518 images / 121 groups) vs **full venue_exploratory (1124 images)**. Baselines differ: fixed-606 subset `58.01±0.30` venue / `28.23±4.60` white (pretrained 20ep); full-venue `57.20±0.60` venue / `27.52±4.38` white. Never mix absolute values from the two protocols; each table below states its eval set.
- BN recalibration is inference-only on frozen checkpoints; no training code changes were needed for the 2026-12-23 follow-ups.
- All AntMoving venue results are exploratory (venue_exploratory has been used repeatedly for exploration); TiROD is an exploratory external validation.

## 1. Training additions (5 seeds each)

### 1.1 AntMoving: pretrained baseline, photometric augmentation, and 40-epoch control (full venue 1124)

Sources: `runs/p2_pretrained/rgb_full_s*`, `runs/p2_pretrained_photo/{brightness,combined}_s*`, `runs/p2_pretrained40/rgb_full_s*` (`metrics_final.json`). Recipe: YOLO11n partial COCO init (448/499 tensors), 160×160, batch 64, HFlip 0.5, SGD lr0 0.01, FP32, 20 epochs (40 for the control), model selection on val only.

| config (5 seeds) | val | id_test | venue_exploratory (full 1124) | venue bear_white |
|---|---:|---:|---:|---:|
| pretrained 20ep | 60.32 ± 0.15 | 61.76 ± 0.41 | 57.20 ± 0.60 | 27.52 ± 4.38 |
| pretrained + brightness (20ep) | 60.32 ± 0.34 | 61.88 ± 0.12 | **64.49 ± 1.55** | 47.67 ± 5.21 |
| pretrained + combined (20ep) | 60.37 ± 0.29 | 61.91 ± 0.26 | **63.50 ± 1.12** | **51.71 ± 1.23** |
| pretrained 40ep | 59.64 ± 0.41 | 61.06 ± 0.52 | 55.34 ± 2.17 | 24.75 ± 8.86 |

Paired deltas (pp; same seeds):
- brightness − pretrained: venue **+7.29 ± 1.26 (5/5 positive)**; val +0.00 ± 0.47; id +0.12 ± 0.42.
- combined − pretrained: venue **+6.31 ± 0.79 (5/5 positive)**; val +0.05 ± 0.41; id +0.15 ± 0.34.
- combined − brightness: venue **−0.98 ± 0.75 (5/5 negative)**; bear_white **+4.04 pp** (51.71 vs 47.67) with much lower seed variance (SD 1.23 vs 5.21); bear_brown −6.20 pp.
- 40ep − 20ep (pretrained): venue −1.85 ± 2.39 (3/5 negative, 2/5 slightly positive); val −0.67 ± 0.29; id −0.70 ± 0.66; best epochs 26–35/40.

Interpretation:
- Pretraining and photometric augmentation are additive: random-init + brightness venue is 39.91 (random-init table in `P2_PHOTOMETRIC_BASELINE_REPORT.md`) → pretrained 57.20 → pretrained + brightness 64.49, with essentially zero ID cost.
- Brightness is the stronger macro-venue baseline; combined gives the best bear_white recovery but trades ~1 pp macro venue and ~6 pp brown. Both are simple, strong baselines that any test-time adaptation claim must acknowledge.
- Extra fine-tuning to 40 epochs gives no reliable gain on either dataset (see §1.2), addressing the "under-trained" concern.

### 1.2 TiROD 640: 20-epoch vs 40-epoch clean baseline (5 seeds, protocol r3)

Sources: `runs/p2_tirod_sanity_v3/pre640_ep20*`, `runs/p2_tirod_clean40/pre640_ep40_s*`. Both use the same partial `yolo11n.pt` init (SHA `0ebbc80d…`), data version `tirod_v1_2026-12-18_r3`, split SHA `3af75ef2…`, 640×640, batch 64, lr0 0.01, 20 or 40 epochs. Later `train_pilot.py` changes only add the `model_yaml` argument default; training math unchanged.

| split | pre640_ep20 (5 seeds) | pre640_ep40 (5 seeds) | paired Δ ep40−ep20 |
|---|---:|---:|---:|
| val | 21.33 ± 2.28 | 19.57 ± 0.92 | −1.75 ± 1.87 (1/5 +) |
| id_test | 32.71 ± 2.13 | 30.61 ± 0.84 | −2.10 ± 1.66 (0/5 +) |
| venue_high | 16.50 ± 3.14 | 14.61 ± 3.02 | −1.89 ± 5.48 (2/5 +) |
| venue_low | 11.47 ± 3.10 | 9.41 ± 1.20 | −2.06 ± 3.58 (2/5 +) |
| venue_fog (mixture) | 9.74 ± 2.19 | 8.17 ± 2.10 | −1.57 ± 3.42 (1/5 +) |
| venue_rain (mixture) | 3.06 ± 0.37 | 2.50 ± 1.06 | −0.56 ± 0.97 (2/5 +) |

- 40 epochs gives no gain and slightly lowers ID/venue means (best epochs 26–39/40). The TiROD negative BN boundary in `P2_TIROD_EXTERNAL_REPORT.md` is therefore not an under-training artifact. `venue_fog`/`venue_rain` are mixtures; use lineage-controlled contrasts for weather claims.

## 2. BN diagnostics (AntMoving, pretrained 20ep unless noted)

### 2.1 Group-stratified small-sample stability (pretrained s42; fixed 606 eval)

Source: `runs/p2_pilot/diagnostics/bn_stability/pretrained_s42_group.json`. Each draw samples distinct groups, one image per selected group, from the 121-group / 518-image pool; 10 draws per budget.

| method | N=8 venue | N=8 white | white range | fail (<5%) |
|---|---:|---:|---:|---:|
| model0_exact | 61±1 | 59±1 | [58, 60] | 0/10 |
| model1_exact | 66±0 | 55±0 | [55, 56] | 0/10 |
| model2_cv1_exact | 67±0 | 53±0 | [53, 54] | 0/10 |

N=16/32/64 are essentially identical (SD ≤1 pp), zero failures throughout. Removes the §3h caveat about non-group-stratified draws.

### 2.2 Full-venue 5-fold group-disjoint OOF (pretrained; full venue 1124)

Sources: `runs/p2_pilot/diagnostics/bn_oof_pretrained/pretrained_s{42..46}_{model1,model2_cv1}_a{05,075,10}.json` (30 runs). Fold scaling: each fold's target BN moments are estimated from the other four folds' venue images; predictions pooled and scored once over all 1124 images. Baseline: 57.20 ± 0.60 (full venue).

| method | OOF venue | paired Δ vs per-seed baseline | white |
|---|---:|---:|---:|
| model1 α=0.5 | 62.73 ± 1.25 | +5.53 ± 1.47 (5/5 +) | 46.16 ± 1.87 |
| model1 α=0.75 | 64.09 ± 1.44 | +6.89 ± 1.66 (5/5 +) | 51.24 ± 2.87 |
| model1 α=1.0 | 64.51 ± 1.03 | +7.31 ± 1.24 (5/5 +) | 53.82 ± 3.37 |
| model2_cv1 α=0.5 | 62.32 ± 0.91 | +5.12 ± 1.17 (5/5 +) | 43.88 ± 2.26 |
| model2_cv1 α=0.75 | 63.74 ± 1.40 | +6.55 ± 1.71 (5/5 +) | 49.39 ± 2.03 |
| model2_cv1 α=1.0 | 64.54 ± 1.77 | +7.34 ± 2.09 (5/5 +) | 52.98 ± 2.46 |

Caveat: OOF evaluates venue only (no val/id_test ID cost recorded); calibration still uses target-domain venue images from other folds (leakage-controlled, not venue-free).

### 2.3 Post-BN Pre-NMS diagnostics (pretrained 20ep; fixed 606 eval, seeded random calib-128)

Sources: `runs/p2_pilot/diagnostics/bn_prenms_pretrained/pretrained_s{42..46}_{model1,model2_cv1}.json`. Before → after exact single-layer recalibration:

| metric | class | before | after model1 | after model2_cv1 |
|---|---:|---:|---:|---:|
| raw IoU≥0.5 | bear_white | 97.41 ± 2.25% | 99.44 ± 0.27% | 99.06 ± 0.94% |
| raw IoU≥0.75 | bear_white | 68.52 ± 3.91% | 79.77 ± 2.64% | 79.11 ± 1.66% |
| score median (IoU≥0.5) | bear_white | 0.0152 ± 0.0162 | 0.6081 ± 0.0830 | 0.6271 ± 0.1250 |
| joint τ0.5/conf0.25 (all GT) | bear_white | 16.24 ± 9.68% | 73.18 ± 7.76% | 73.32 ± 9.21% |
| raw IoU≥0.5 | bear_brown | 100.0% | 100.0% | 100.0% |
| score median (IoU≥0.5) | bear_brown | 0.7428 ± 0.0530 | 0.8153 ± 0.0532 | 0.8216 ± 0.0390 |
| joint τ0.5/conf0.25 (all GT) | bear_brown | 85.55 ± 4.83% | 94.31 ± 3.08% | 94.60 ± 2.87% |

Direct mechanism evidence: white candidates already localize well (raw IoU≥0.5 ≈97.4%) but their class scores are suppressed (~0.015); BN recalibration lifts the candidate score median ~40× and joint success 16%→73%, whereas brown starts high and improves modestly.

### 2.4 Full-venue independent (venue-image-free) synthetic calibration (pretrained; full venue 1124 + full id_test 858)

Sources: `runs/p2_pilot/diagnostics/bn_independent/pretrained_s*_ind_full.json`. Calibration from source-domain `val` group-disjoint half (159 groups / **294 images**, not N=8; no venue images), brightness ×0.55.

| source / method | venue | paired Δ | white | id_test | id Δ |
|---|---:|---:|---:|---:|---:|
| baseline | 57.20 ± 0.60 | — | 27.52 ± 4.38 | 61.76 ± 0.41 | — |
| raw_val / early_exact | 57.73 ± 1.01 | +0.53 ± 1.34 (3/5) | 29.40 ± 5.12 | 61.72 ± 0.30 | −0.03 ± 0.13 |
| raw_val / model0_exact | 57.71 ± 0.86 | +0.51 ± 1.10 (4/5) | 29.09 ± 3.50 | 61.88 ± 0.30 | +0.13 ± 0.11 |
| brightness055 / early_exact | 64.12 ± 0.69 | **+6.92 ± 1.07 (5/5)** | 52.54 ± 2.16 | 60.26 ± 0.40 | −1.50 ± 0.18 |
| brightness055 / model0_exact | 64.17 ± 1.46 | **+6.97 ± 1.93 (5/5)** | 52.29 ± 1.68 | 60.66 ± 0.46 | −1.09 ± 0.32 |
| brightness055 / model1_exact | 62.74 ± 1.23 | **+5.55 ± 1.27 (5/5)** | 46.29 ± 3.29 | 61.07 ± 0.17 | −0.69 ± 0.38 |
| brightness055 / model2_cv1_exact | 62.39 ± 0.96 | **+5.19 ± 1.14 (5/5)** | 44.90 ± 1.68 | 61.34 ± 0.12 | −0.42 ± 0.39 |
| brightness055 / model2_cv2_exact | 62.13 ± 1.09 | **+4.93 ± 1.03 (5/5)** | 43.59 ± 2.39 | 61.45 ± 0.16 | −0.30 ± 0.51 |

Raw-val refresh is near null; synthetic brightness matches the luminance shift and recovers +4.9 to +7.0 pp venue and +16 to +25 pp white without venue images, with layer-dependent ID cost (early/model0 ≈1.1–1.5 pp; model2_cv2 ≈0.3 pp). `val` was also used for checkpoint selection; call this source-domain val-derived synthetic calibration, not calibration independent of model selection.

### 2.5 Pretrained-40ep replication of BN diagnostics

Sources: `bn_layer_scan/pretrained40_s42.json`, `bn_ablation/pretrained40_s*_id.json`, `bn_interpolation/pretrained40_s*_{model1,model2_cv1}.json`, `bn_independent/pretrained40_s*_ind_full.json`, `bn_prenms_pretrained/pretrained40_s*_*.json`. Eval: fixed 606 venue subset for layer scan/ablation/interpolation/prenms; full 1124 for ind_full.

- **81-layer scan (s42, baseline 58.28)**: top layers `model.1.bn 65.32` (white 56.43), `model.2.cv1.bn 65.00` (55.29), `model.0.bn 63.77` (59.36), `model.2.cv2.bn 61.42`, `model.3.bn 61.26`. Same concentration in the earliest backbone layers; `model1`/`model2.cv1` remain top-2 (within 0.32 pp).
- **5-seed ablation (calib-128 random; baseline 56.98±2.45 venue / 27.06±8.62 white / 59.64 val / 61.06 id)**:

| method | venue | Δ vs baseline | white | val Δ | id Δ |
|---|---:|---:|---:|---:|---:|
| early_exact (11 BN) | 60.52 ± 2.91 | +3.54 ± 1.68 (5/5 +) | 49.70 ± 6.33 | −5.12 ± 1.09 | −4.48 ± 0.93 |
| model.0 only | 55.62 ± 5.11 | −1.36 ± 3.37 (1/5 +) | 51.58 ± 5.48 | −4.92 ± 0.85 | −3.93 ± 0.54 |
| model.1 only | 62.91 ± 1.88 | +5.93 ± 1.23 (5/5 +) | 50.98 ± 7.30 | −2.46 ± 1.05 | −2.17 ± 1.00 |
| **model.2.cv1 only** | **63.96 ± 1.32** | **+6.98 ± 1.78 (5/5 +)** | **51.50 ± 6.12** | **−1.79 ± 0.85** | **−1.61 ± 0.68** |
| model.2.cv2 only | 62.24 ± 1.53 | +5.26 ± 2.42 (5/5 +) | 46.31 ± 5.90 | −1.72 ± 0.48 | −1.35 ± 0.13 |

- **5-seed interpolation (calib 518)**: model2.cv1 α=0.5 gives venue 61.59±1.58 / white 42.16±7.00 / val 59.33±0.45 / id 60.71±0.51; α=0.75 gives 63.12±1.46 / 47.72±6.75 / 58.81±0.53 / 60.43±0.54; α=1.0 gives 63.96±1.35 / 51.44±6.12 / 57.86±0.94 / 59.44±1.21. model1 α=0.75 gives 62.87±1.66 / 48.38±7.23 / 58.50±0.54 / 59.92±0.54. Near-free midpoint persists; model2.cv1 α=0.75 is within ID-loss ≈0.8–1.0 pp with +6.1 venue.
- **5-seed independent synthetic calibration (full venue 1124; baseline 55.34±2.17 / white 24.75±8.86 / id 61.06±0.52)**: brightness055 `early` +7.95±2.18 (venue 63.30, white 47.24, id −1.42); `model0` +7.78±1.87 (63.12, 47.59, id −1.06); `model1` +5.35±1.81 (60.69, 41.71, id −0.78); `model2.cv1` +5.21±2.04 (60.56, 40.79, id −0.49); `model2.cv2` +4.60±1.80 (59.94, 38.08, id −0.48); all 5/5 positive. raw_val near null.
- **5-seed post-BN pre-NMS**: white raw IoU≥0.5 97.65→99.39/99.29%; raw IoU≥0.75 64.61→77.65/77.98%; score median 0.0264→0.6971/0.6568; joint 17.84→74.73/72.42%. Brown joint 77.13→85.94/88.91%; score median 0.7039→0.7742/0.8333. The same class-score-suppression rescue replicates at 40ep.

### 2.6 Cross-condition (non-RGB) pretrained BN ablation (`bn_ablation/pretrained_{cond}_s*_crosscond.json`)

5 seeds per condition; fixed 606 venue eval; random seeded calib-128; extra val/id_test full. Baseline per condition (venue / white / val / id):

| condition | baseline venue | baseline white | model2_cv1 venue Δ / white (final) / id Δ | layer_model1 venue Δ / white (final) / id Δ | early_exact venue Δ / white (final) / id Δ |
|---|---:|---:|---|---|---|
| ycc_full | 45.08 ± 3.73 | 13.30 ± 8.12 | +14.80 / 48.19 / −1.98 | +15.47 / 50.28 / −2.83 | +15.89 / 50.98 / −6.52 |
| luma75 | 42.47 ± 2.75 | 7.39 ± 6.31 | +17.36 / 45.78 / −1.81 | +17.72 / 47.59 / −4.04 | +18.21 / 50.55 / −6.38 |
| balanced75 | 41.71 ± 1.99 | 2.06 ± 2.79 | +16.37 / 35.45 / −1.69 | +18.28 / 40.53 / −2.85 | +18.93 / 44.79 / −5.53 |
| chroma75 | 42.20 ± 2.44 | 1.20 ± 1.14 | +13.61 / 30.82 / −2.14 | +17.64 / 42.45 / −3.97 | +18.55 / 45.94 / −6.86 |

All venue/white deltas are positive across all seeds (5/5 per condition); ID deltas are consistently negative for all methods (0/5 positive). The layer trade-off ordering `model2.cv1` (smallest ID cost / still large venue gain) < `model1` < `early` (largest venue/white gain but largest ID collapse) replicates across channel conditions. This shows the BN-statistics intervention is not specific to RGB sampling semantics.

## 3. Paper-level consistency notes

- Two evaluation protocols must never be mixed in one table: fixed 606 venue subset (baseline 58.01 / white 28.23) and full venue 1124 (baseline 57.20 / white 27.52) for pretrained 20ep.
- Layer scan calibration uses deterministic group-sorted first-128 prefix (`bn_layer_scan.py --calib_sampling prefix`, historical default); multi-seed ablation/prenms use seeded random calib-128; independent calibration full-venue runs use all 294 val-pool images (not N=8). State each protocol explicitly.
- The venue-calibrated OOF/fixed-split results use target-domain venue images (transductive oracle-like calibration, group-disjoint/OOF leakage control); venue-free claims must cite only the independent synthetic calibration results (§2.4/§2.5), and those use the `val` split that was also used for checkpoint selection.
- New scripts now support TiROD via `--dataset tirod` for `domain_bn_feature_stats.py`, `bn_recalib_prenms.py`, `bn_ablation.py`, `bn_layer_scan.py`, `bn_independent_calib.py`; outputs record calibration/eval image hashes where applicable.
