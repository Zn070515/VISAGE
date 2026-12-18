# P2 pretrained-init baseline experiment (YOLO11n COCO-pretrained vs random init; 5 conditions × 5 seeds; exploratory)

Date: 2026-12-18 · Status: exploratory baseline comparison.
Question (from the 2026-12-18 review): does a more mature pretrained detector still exhibit the white-class collapse? If pretraining removes white failure, the phenomenon is more attributable to limited-data from-scratch visual feature reliance; if it persists, the phenomenon is more general.
Protocol: identical data/split SHA `d6643f…6657`, explicit-tensor adapter, imgsz=160, batch=64, 20 epochs, hflip 0.5, SGD lr0=0.01/lrf=0.01/momentum=0.937/wd=5e-4/warmup 3, FP32, seeds 42–46, model selection on val only. Only difference vs the from-scratch grid: initialization by partial load of official `yolo11n.pt` (ultralytics/assets v8.4.0, sha256 `0ebbc80d…4ee1`): 448/499 state-dict tensors loaded (backbone + neck + **detection-head regression branch cv2** + BN running statistics); 51 tensors skipped, all `model.23.cv3.*` (the **entire classification branch** is reinitialized because its intermediate channel width depends on nc: 80 in the COCO model vs 64 for nc=5; Ultralytics's cv3 head is not shape-compatible across class counts). This makes the pretrained baseline conservative (classification head random), not merely a final class-layer swap.
Sources: `runs/p2_pretrained/<cond>_s<seed>/metrics_final.json`, aggregate `runs/p2_pretrained/pretrained_summary.json`; 25 runs all exit=0, 2026-12-18 14:32–14:53.

## 1. Venue / ID results (AP50:95 macro, mean ± SD over seeds 42–46, %)

| condition | init | val | id_test | venue_exploratory |
|---|---|---:|---:|---:|
| rgb_full | random (20ep grid) | 56.96 ± 0.45 (10 seeds) | 59.07 ± 0.58 | 29.06 ± 3.09 |
| rgb_full | **pretrained** | **60.32 ± 0.15** | **61.76 ± 0.41** | **57.20 ± 0.60** |
| ycc_full | random (same 5 seeds) | 56.58 ± 0.58 | 58.71 ± 0.66 | 26.95 ± 2.57 |
| ycc_full | pretrained | 60.08 ± 0.48 | 61.76 ± 0.29 | 43.71 ± 3.24 |
| luma75 | random (same 5 seeds) | 56.94 ± 0.44 | 59.11 ± 0.75 | 27.95 ± 2.16 |
| luma75 | pretrained | 60.02 ± 0.18 | 61.74 ± 0.27 | 41.27 ± 2.60 |
| balanced75 | random (same 5 seeds) | 56.97 ± 0.38 | 59.31 ± 0.39 | 28.46 ± 4.37 |
| balanced75 | pretrained | 60.36 ± 0.31 | 61.75 ± 0.57 | 40.82 ± 2.35 |
| chroma75 | random (same 5 seeds) | 56.72 ± 0.38 | 59.28 ± 0.33 | 24.80 ± 3.01 |
| chroma75 | pretrained | 60.39 ± 0.46 | 61.85 ± 0.54 | 41.39 ± 2.12 |

## 2. Venue per-class AP50:95 (pretrained, mean ± SD, %)

| condition | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---|---:|---:|---:|---:|---:|
| rgb_full | 65.49 ± 1.31 | 66.16 ± 4.16 | **27.52 ± 4.38** | 57.28 ± 2.63 | 69.52 ± 3.31 |
| ycc_full | 65.13 ± 1.41 | 31.45 ± 14.10 | 10.55 ± 6.61 | 44.68 ± 3.54 | 66.75 ± 4.30 |
| luma75 | 65.55 ± 3.02 | 20.26 ± 9.16 | 6.10 ± 4.49 | 46.14 ± 5.18 | 68.31 ± 4.40 |
| balanced75 | 66.49 ± 2.53 | 20.78 ± 8.65 | 1.58 ± 2.29 | 45.20 ± 5.38 | 70.07 ± 3.40 |
| chroma75 | 64.89 ± 2.40 | 24.50 ± 10.89 | 1.04 ± 0.93 | 46.00 ± 5.94 | 70.53 ± 1.65 |

Per-seed venue rgb_full: 56.24, 57.88, 57.41, 57.29, 57.15; white: 24.76, 29.68, 31.15, 30.85, 21.18%. Best epochs: 15–19/20.

## 3. Observations
1. **Pretrained rgb_full essentially eliminates the white collapse and the overall venue failure.** Venue AP rises from 29.06 (10-seed random grid) / 28.18 (same 5 seeds) to **57.20 ± 0.60**; `bear_white` from **0.00% to 27.52 ± 4.38%** (5/5 seeds 21–31%), `bear_brown` 13.2→66.2%, blue 16.2→57.3% (same-seed comparison: venue +~29 pp). ID metrics also improve ~+3.6 val / +2.7 id_test. The white failure is therefore **not a universal property of this dataset or of low-resolution detection**; it is strongly attributable to from-scratch training on limited data (learned visual-feature reliance), consistent with the early-layer BN-statistics intervention finding.
2. **Sampling-condition ranking changes but is confounded by pretraining channel semantics.** With pretrained init, non-RGB conditions reach venue 40.8–43.7 (higher than from-scratch 25–29), but remain far below rgb_full: paired rgb_full−ycc_full +13.48 ± 3.74, rgb_full−luma75 +15.92 ± 2.60, rgb_full−balanced75 +16.38 ± 2.27, rgb_full−chroma75 +15.80 ± 1.93 (5/5 positive). This comparison is confounded because the pretrained backbone expects RGB natural-image statistics; feeding YCrCb/declared channels to it is an input mismatch, and only 20 epochs of fine-tuning partially adapts it. The result should not be read as evidence that RGB is universally better for channel allocation.
3. **Non-RGB pretrained conditions still have low white AP** (chroma 1.0%, balanced 1.6%, luma 6.1%, ycc 10.6%), consistent with that channel-semantics mismatch; interpreting sampling effects with pretrained weights requires channel-remapped or condition-specific pretraining.
4. Pre-trained initialization also shows smaller white benefit for reduced-channel conditions than rgb_full, while val/id_test are uniformly ~60.0–60.4/61.7–61.9; ID remains insensitive.

## 4. Caveats
- Single pretrained checkpoint family (YOLO11n COCO v8.4.0), single initialization seed effect not tested (weight init is fixed across seeds; data-order/augmentation seeds vary).
- Partial weight load: 51 class-head tensors (detection head convs/bn/dfl excluded) reinitialized randomly; no pretrained detector with 13-class/other taxonomy tested yet.
- 20 epochs; best epoch 15–19 suggests still converging; a longer or full fine-tune could change magnitudes.
- Pretrained weights downloaded from github release (official ultralytics/assets) under the same AGPL-3.0 obligation.
