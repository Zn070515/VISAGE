# P2 BatchNorm recalibration diagnostic (AdaBN-style, inference-only; exploratory)

> Update 2026-12-18: Important extension — BN recalibration has a large **ID/source-domain cost** on scratch models (val 56.96→20.65, id_test 59.01→20.76 at 20ep) while pretrained models retain much more ID performance (val 60.32→54.67, id 61.76→57.09) and single-layer `model.1.bn` on pretrained improves venue +7.4 pp with only ~−1.3/−1.5 pp ID change; see `P2_PHASE3_MECHANISM_DIAGNOSTICS.md` and `runs/p2_pilot/diagnostics/bn_p3/`.


Date: 2026-12-18 · Status: exploratory mechanism diagnostic, not a method claim (AdaBN is prior work). No retraining.
Question: Does replacing BatchNorm running statistics with statistics estimated from an **independent unlabeled calibration subset of the target domain** recover the venue failure (especially `bear_white`)?
Script: `scripts/bn_recalibration.py`; raw outputs `runs/p2_pilot/diagnostics/bn_recalib_*.json`, aggregate `runs/p2_pilot/diagnostics/bn_recalib_summary.json`.

## 1. Protocol
- Checkpoints: `rgb_full` condition, seeds 42–46, 20 epochs (5 models) and 40 epochs (5 models); best checkpoint by val AP as usual.
- Split design: `venue_exploratory` groups (242 `group_id`s) are partitioned deterministically by seeded permutation into group-disjoint calibration vs evaluation subsets (default seed 20261218, 50/50: 518 calib / 606 eval images for seed 42). Calibration images are used **forward-only, unlabeled** to update BN running statistics; evaluation uses the disjoint held-out subset. No calibration image is evaluated.
- Variants:
  - `baseline`: original running stats.
  - `early`: reset & recompute running stats (cumulative average, momentum=None) for the 11 BatchNorm2d layers in top-level backbone `model.0`–`model.4` only.
  - `all`: all 81 BatchNorm2d layers.
  - `late`: the 70 BN layers outside `model.0`–`model.4` (complement control; seed 42 only).
- Controls:
  - In-domain calibration control: calibrate on **val** images (849 images, normal illumination), evaluate on the same venue evaluation subset.
  - Group-split sensitivity: two additional group partitions (seeds 123 and 999) for 20ep rgb_full seed 42.

## 2. Results — 20 epochs, rgb_full, 5 seeds (AP50:95 macro, mean ± SD, %)

| variant | AP50:95 macro | bear_white | bear_brown | sandbag_blue | baseball | sandbag_red |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 29.26 ± 3.29 | 0.00 ± 0.00 | 13.21 ± 7.15 | 16.22 ± 1.72 | 51.84 ± 6.87 | 65.01 ± 6.55 |
| all BN | 40.59 ± 4.83 | 25.78 ± 2.71 | 49.22 ± 5.22 | 22.80 ± 10.79 | 47.26 ± 6.09 | 57.88 ± 7.15 |
| **early BN (model.0–4)** | **41.62 ± 3.40** | **26.94 ± 3.05** | **51.00 ± 3.16** | **24.64 ± 9.96** | 46.99 ± 4.46 | 58.50 ± 8.23 |
| late BN (seed 42 only) | 30.21 | 0.00 | 11.7 | 21.5 | 52.4 | 65.5 |

Paired `early − baseline` venue AP (20ep, per seed 42–46): **+10.04, +12.91, +12.20, +19.42, +7.23 pp → +12.36 ± 4.52 pp** (5/5 positive). Per-seed `early` bear_white: 23.09, 30.32, 29.78, 25.85, 25.66%.

## 3. Results — 40 epochs, rgb_full, 5 seeds

| variant | AP50:95 macro | bear_white | bear_brown | sandbag_blue | baseball | sandbag_red |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 33.54 ± 2.83 | 0.00 ± 0.01 | 19.09 ± 13.08 | 25.60 ± 5.18 | 56.58 ± 4.44 | 66.41 ± 2.84 |
| all BN | 41.31 ± 2.01 | 23.65 ± 4.45 | 47.22 ± 4.62 | 26.71 ± 5.68 | 49.80 ± 3.18 | 59.16 ± 4.73 |
| **early BN (model.0–4)** | **41.84 ± 1.72** | **22.65 ± 3.85** | **48.46 ± 5.52** | **26.84 ± 5.47** | 51.29 ± 2.28 | 59.96 ± 4.95 |

Paired `early − baseline` venue AP (40ep): **+6.20, +5.70, +9.78, +12.88, +6.96 pp → +8.30 ± 3.01 pp** (5/5 positive). `early` bear_white per seed: 20.13, 21.58, 22.29, 29.31, 19.92%.

## 4. Controls

| control | baseline AP | early AP | all AP | white baseline→early |
|---|---:|---:|---:|---:|
| seed-42 split (seed 20261218) | 31.32 | 41.36 | 38.35 | 0.0 → 23.1 |
| split seed 123 (419 calib / 705 eval) | 29.51 | 40.57 | 38.00 | 0.0 → 21.1 |
| split seed 999 (640 calib / 484 eval) | 31.38 | 41.41 | 37.07 | 0.0 → 22.6 |
| **calibrate on in-domain val** (849 imgs) | 31.32 | 31.93 | 29.08 | 0.0 → 0.0 |
| late BN (seed 42) | 31.32 | — | late 30.21 | 0.0 → 0.0 |

## 4b. Pre-NMS raw-head confirmation (early BN recalibration; `scripts/bn_recalib_prenms.py`)

Using the same group-disjoint calibration/evaluation split and `prenms_diagnostics.py` on the evaluation subset (venue_exploratory):

| model | state | white raw IoU≥0.5 | white target score among candidates (median) | brown target score among candidates (median) | brown joint τ0.5/conf0.25 (all GT) |
|---|---|---:|---:|---:|---:|
| 20ep s42 | before | 0.113 | 2.0e-5 | 0.0023 | 0.029 |
| 20ep s42 | after early BN | **0.965** | **0.687** | **0.732** | **0.861** |
| 20ep s43 | before → after | 0.099 → **0.958** | 3.9e-5 → **0.610** | 0.0053 → **0.792** | 0.032 → **0.946** |
| 20ep s44 | before → after | 0.042 → **0.965** | 8.7e-5 → **0.584** | 0.0086 → **0.701** | 0.058 → **0.866** |
| 20ep s45 | before → after | 0.064 → **0.967** | 4.7e-5 → **0.666** | 0.0001 → **0.805** | 0.000 → **0.949** |
| 20ep s46 | before → after | 0.068 → **0.967** | 2.2e-5 → **0.525** | 0.0037 → **0.603** | 0.119 → **0.830** |
| 40ep s42 | before → after | 0.388 → **0.960** | 5.7e-6 → **0.737** | 0.0237 → **0.820** | — |

After early BN recalibration, white raw candidate coverage returns to val-like levels (~96–97%, vs val 96.3%) and class scores return from ~1e-5 to ~0.5–0.7 on every seed; brown candidate-anchor scores and joint success likewise recover. This shows the BN-statistics intervention acts **before** confidence filtering/NMS and **inside the raw detection head**, on both box-regression quality and class-score branches.

## 4c. Cross-condition and augmented-model extension (20ep, seeds 42–46, mean ± SD)

| condition / model | baseline AP | early-BN AP | paired Δ (early−baseline) | white baseline → early |
|---|---:|---:|---:|---:|
| rgb_full | 29.26 ± 3.29 | 41.62 ± 3.40 | +12.36 ± 4.52 | 0.00 → 26.94 |
| ycc_full | 27.87 ± 1.10 | 41.77 ± 6.04 | +13.90 ± 5.69 | 0.00 → 31.56 |
| luma75 | 28.51 ± 2.39 | 39.02 ± 2.38 | +10.51 ± 1.99 | 0.09 → 25.64 |
| balanced75 | 29.08 ± 4.70 | 40.15 ± 5.63 | +11.07 ± 7.17 | 0.00 → 20.75 |
| chroma75 | 25.56 ± 2.97 | 40.76 ± 4.13 | +15.21 ± 3.67 | 0.00 → 28.56 |
| rgb_full + brightness aug | 40.24 ± 1.11 | 44.19 ± 2.07 | +3.96 ± 1.57 | 1.48 → 27.66 |
| rgb_full + combined aug | 40.08 ± 3.23 | 38.72 ± 3.62 | −1.36 ± 4.98 | 5.93 → 24.72 |

- Early BN recalibration benefits **every sampling condition** (+10.5 to +15.2 pp; 5/5 seeds generally positive) and restores `bear_white` to 20.8–31.6% in all conditions. After recalibration the five conditions' venue AP means cluster at 39.0–41.8 (sampling-condition differences shrink, and chroma75 no longer trails).
- For photometric-augmented checkpoints, early BN recalibration still lifts bear_white substantially (brightness 1.5→27.7%, combined 5.9→24.7%), but macro AP gains only for brightness (+4.0 pp) and is neutral/slightly negative for combined (−1.4±5.0 pp), since combined augmentation already rescues brown/blue while early BN trades off easy classes. This suggests early-BN statistics and photometric augmentation overlap/stack on the white failure but not identically on easy classes.

## 4d. 5-fold group-disjoint out-of-fold estimate on the full venue split (seed 42, 20ep rgb_full; `scripts/bn_recalibration_oof.py`)
Venue groups are split into 5 folds (seed 20261218). For each fold, early BN running stats are recomputed on the unlabeled images of the other 4 folds only; predictions on the held-out fold are pooled and scored once over all 1,124 venue images with the standard evaluator:
- baseline OOF AP50:95 = **29.64** (exactly matches stored full-venue baseline 29.64; fold predictions reassemble to baseline).
- early-BN OOF AP50:95 = **41.41** (+11.77 pp vs baseline), bear_white = **21.78%** (baseline 0.00%).
This gives a full-venue estimate in which no evaluated image contributed to its own BN calibration statistics, removing the subset-scale discrepancy of §2–§4.

## 5. Observations
1. **Early backbone BN statistics carry a large, consistent share of the venue failure.** Re-estimating running stats for only `model.0`–`model.4` (11 BN layers) on unlabeled target-domain images raises venue macro AP by **+12.4 ± 4.5 pp (20ep)** and **+8.3 ± 3.0 pp (40ep)** across 5 seeds each; `bear_white` goes from **0.0% to 26.9 ± 3.1% (20ep) / 22.7 ± 3.9% (40ep)**, and `bear_brown` from 13.2% to 51.0% (20ep). This turns the descriptive BN-shift correlation into an intervention: early normalization statistics causally modulate the class-score collapse.
2. **Late BN layers do not explain it:** recalibrating the 70 non-early BN layers changes venue AP only 31.32→30.21 and leaves bear_white at 0.0%. Early-vs-late localization is therefore informative.
3. **Target-domain specificity:** calibrating the same early BN layers on in-domain val images does not help (31.32→31.93; bear_white stays 0%), ruling out a generic "reset BN" artifact; the benefit depends on statistics from the target domain's appearance.
4. **Not a free lunch / class trade-off:** early BN recalibration reduces AP for already-well-performing classes (baseball ~51.8→47.0, red sandbag 65.0→58.5 at 20ep; baseball 56.6→51.3, red 66.4→60.0 at 40ep) while rescuing the severe-failure classes (white/brown/blue). The macro improvement is large, but deployment-oriented metrics (worst-class/min-class AP) improve even more, whereas average-of-easy-classes metrics would show a cost. This motivates adaptive/per-class normalization or calibration rather than a single global shift.
5. **Robustness:** effect exists for both 20 and 40 epoch models, across three group-split seeds and calibration sizes 419–640 images; `all` and `early` are close, with `early` slightly better and cheaper (11 layers).
6. **Pre-NMS confirmation:** after early BN recalibration, white raw IoU≥0.5 returns to ~96–97% (val-like) and target score median from ~1e-5 to 0.5–0.7; brown target score median from ~0.001–0.02 to 0.6–0.8, across all five 20ep seeds and 40ep s42.
7. **Consistency with prior mechanism evidence:** early layers had the largest BN input-statistics drift on venue (`domain_bn_feature_stats.py`), fg/bg chroma interventions showed strong low-level color/background context reliance, and brightness reduction reproduced the white score collapse. Early-layer normalization mismatch is a plausible causal link connecting these observations.

## 6. Caveats (important)
- Calibration uses unlabeled images from the **target domain split** (group-disjoint from evaluation, but the same venue capture/scenes as the broader venue split). It is a diagnostic of target-domain BN adaptation (AdaBN-style), not an independent external validation; synthetic calibration without venue images and 5-fold OOF results are in `P2_PHASE3_MECHANISM_DIAGNOSTICS.md` §3g/§3h and §4d, while a truly independent real capture remains future work.
- Evaluation subset AP scale differs from full venue (e.g., 31.32 vs 29.64 on 606/1124 images); all comparisons are paired within the same subset. Split sensitivity seeds 123/999 reproduce the effect on different subsets; full-venue 5-fold OOF gives baseline 29.64 → early-BN 41.41 (§4d).
- Other sampling conditions and photometric-augmented checkpoints were later tested (§4c: all five conditions +8.9–12.7 pp early-BN; brightness-augmented models +4.0 pp, combined −1.4 pp); calibration-size/exact-vs-cumulative sweeps and 5-seed single-layer ablations are in `P2_PHASE3_MECHANISM_DIAGNOSTICS.md` §3a–§3j. Pre-NMS checks exist for scratch early-BN (20ep seeds 42–46, 40ep s42; §4b); post-BN pre-NMS for pretrained single layers is part of the clean-baseline follow-up.
- Legacy cumulative averaging with momentum=None over finite calibration batches can depend on order; exact streaming moments are slightly better than cumulative at large N (§3a). Primary pretrained single-layer and interpolation results use exact moments.
- This is NOT a methodological novelty claim: AdaBN/BN calibration is prior work; it serves here as a causal mechanism probe and a strong diagnostic baseline.
