# P2-Diagnostic Experiment A — Input resolution probe (RGB full, YOLO11n random init, seed 42)

Date: 2026-12-17 · Status: exploratory single-seed diagnostic; not a compute-efficiency comparison; all runs identical recipe (20 epochs, batch 64, hflip 0.5, fp32 SGD lr0 0.01) except input side R. `R=112` was rejected a priori because YOLO11n max stride 32 requires R divisible by 32 (112→128 would be rounded or misalign P5). R=160 reference is existing `rgb_full_s42` run; R=128/224/320 trained sequentially on one RTX 4090 after code was generalized to arbitrary 32-multiple R.

Artifacts: `runs/p2_res/rgb_full_R{128,224,320}_s42/`; queue log `runs/p2_res/queue.log`.

## 1. Overall AP50:95 macro (single seed 42)

| R | val | id_test | venue_exploratory | venue AP50 | venue AP75 | best epoch | train_s | peak GPU mem (allocated) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.5307 | 0.5470 | 0.1952 | 0.3664 | 0.1761 | 18 | 248.2 | 607.6 MiB |
| 160 | 0.5733 | 0.5794 | 0.2964 | 0.5154 | 0.3018 | 18 | 235.5 | 929.3 MiB |
| 224 | 0.6082 | 0.6185 | 0.3216 | 0.4852 | 0.4057 | 18 | 270.0 | 1778.1 MiB |
| 320 | 0.6265 | 0.6401 | 0.3353 | 0.5084 | 0.3831 | 18 | 315.1 | 3593.3 MiB |

## 2. Per-class AP50:95

### venue_exploratory
| R | baseball | bear_brown | **bear_white** | sandbag_blue | sandbag_red |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.325 | 0.097 | **0.000** | 0.012 | 0.542 |
| 160 | 0.508 | 0.114 | **0.000** | 0.168 | 0.693 |
| 224 | 0.649 | 0.061 | **0.000** | 0.235 | 0.663 |
| 320 | 0.514 | 0.160 | **0.000** | 0.267 | 0.736 |

### id_test (in-domain reference)
| R | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.452 | 0.645 | 0.595 | 0.549 | 0.494 |
| 160 | 0.513 | 0.656 | 0.630 | 0.576 | 0.522 |
| 224 | 0.571 | 0.686 | 0.650 | 0.630 | 0.554 |
| 320 | 0.600 | 0.709 | 0.667 | 0.650 | 0.574 |

## 3. Venue discovery statistics at higher R (explicit matching, τ=0.5)
Using predictions at conf=0.001/NMS 0.7/maxDets=300 and the R-specific letterbox scale:

| R | bear_white recall | white preds / ≥0.25 | white max score | white GT max IoU(any)<0.1 | venue ca-Recall@0.5 | matched cls acc |
|---:|---:|---:|---:|---:|---:|---:|
| 224 | 0.005 | 162 / 0 | 0.056 | 0.911 | 0.575 | 0.993 |
| 320 | **0.000** | 69 / 0 | **0.012** | **0.972** | 0.584 | 0.999 |

## 4. Observations
1. **In-domain and overall venue AP improve with larger R**: id_test AP50:95 rises 0.5470→0.5794→0.6185→0.6401 (128→160→224→320); venue macro rises 0.1952→0.2964→0.3216→0.3353, driven mainly by localization (venue AP75 0.176→0.302→0.406→0.383) and by baseball/blue/red. Costs: training time 248→315 s and peak allocated memory 608→3593 MiB at R=320 (single-run measured; input computation grows with R²; not an efficiency claim).
2. **bear_white venue collapse is NOT explained by input resolution**: white AP50:95 is 0.000 at every R=128,160,224,320; at R=224/320 white recall stays ≤0.005, zero predictions ≥0.25, max white score 0.056→0.012, and 91–97% of white GT still have max IoU with any predicted box <0.1. Higher resolution even slightly reduces white confidence/predictions.
3. bear_brown stays poor across resolutions (0.061–0.160); sandbag_blue improves monotonically (0.012→0.168→0.235→0.267); sandbag_red stays relatively high (0.542→0.736).
4. Therefore, if white failure is due to spatial information bottleneck, it is not alleviated by simply raising network input resolution up to 320 (4× pixel area); the failure is more consistent with appearance/illumination/domain shift (or learning/data factors) than with input grid resolution alone. This matches the degradation probe where brightness reduction collapsed white AP while blur barely mattered.
5. Caveats: single seed (42), fixed 20 epochs (best epoch 18 for all R → still near best at end), one random-init model and recipe; changing R also changes compute/feature grid/training dynamics; not a causal decomposition. R=320 input is 4× tensor side area vs 160; cannot attribute effect solely to "spatial sampling". Results are exploratory.

## 5. Next
- Consider drawing error decomposition/TIDE for R=224/320 (not yet done) to check whether white failure stays "not detected" vs class confusion at higher R.
- If resolution extension pursued, pre-register R=320/224 as mechanism diagnostic only, not as a method claim.
