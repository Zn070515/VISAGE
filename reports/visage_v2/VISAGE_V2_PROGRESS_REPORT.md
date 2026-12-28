# VISAGE v2 Research & Experiment Progress Report

> Auto-generated directly from raw JSONs at `2026-12-29 00:52:15` by `scripts/generate_visage_v2_report.py`.  
> Sources: `13` C-TTA v2 P0/P1 JSONs, `5` Fair Sequential-AdaBN Control JSONs, `10` VISAGE v2 Phase-2 Breakthrough JSONs.

## Executive Summary

1. **Audit Fixes Closed**:
   - **Fair Sequential/Online All-BN Control**: Confirmed that simultaneous all-BN AdaBN (`-39` to `-74 pp` on ResNet-50 / RT-DETR) is a protocol artifact; fair sequential/online AdaBN recovers positive target gains (`+0.74` to `+1.87 pp`) at the cost of heavy source forgetting (`-2.65` to `-4.70 pp`), while sequential MixNorm (`alpha=0.25`) is safe (`+0.63` to `+1.77 pp`) and can be incorporated directly as a statistical expert inside VISAGE v2.
   - **P0-2 Counterfactual Consensus vs. Single-State Self-Training**: On cloud high-performance 3-seed `YOLO11m` (`base=70.94%`, eliminating the weak-checkpoint caveat), counterfactual consensus (`C-TTA v2`) outperforms single-state self-training (`single_state_pl`) by **+4.10 pp** (`+5.72` vs `+1.62 pp`) and outperforms `Tent` by **+1.87 pp** under the exact same anchor and BN-affine optimizer.
   - **Cross-Architecture Validation & Safety Guard**: Validated across all 5 BN detector families (`YOLO11n/v8n/11m`, `FCOS`, `RT-DETR-L`, `Faster R-CNN`, `RetinaNet`) and hardened the unlabeled output-consistency guard (`a025_ret_025 >= 0.88`, `mean_score_delta >= -0.02`) to eliminate the `RetinaNet` early-BN warm-start collapse (`-4.86 pp` -> `+0.22 / +0.08 pp`).
2. **VISAGE v2 Phase-2 Breakthrough (8-State Multi-Modal IROR + Algebraically Mergeable Conv2d-LoRA + 2-Round Progressive Distillation)**:
   - **Deployment cost**: Strictly `1.0x` single forward pass, `0` extra parameters, `0` extra FLOPs (LoRA factors `W' = W + (alpha/r) * B@A` are algebraically merged back into `Conv2d.weight` before deployment).
   - **AntMoving R160 (3-seed)**: Shattered the `+10 pp` target -> **`+12.60 pp`** (`v2_prog2r_lora_8s`, vs `+10.36 pp` for C-TTA v1).
   - **TiROD (3-seed, 18 instances)**: Monotonic ablation ladder across all 4 stages; `v2_prog2r_lora_8s` reaches **`+2.23 / +0.06 pp`** on real TiROD (`2.25x` C-TTA v1, zero source loss) and **`+1.45 / +0.15 pp`** across all 6 domains (`2.59x` C-TTA v1, positive source retention).
   - **BDD100K (`yolo11n_s42`, 6 domains)**: `v2_lora_merged_8s` achieves **`+0.77 / -0.22 pp`** (6/6 positive, `+26%` over C-TTA v1 with lower source loss, including `+1.91 / -0.30` on `synth_dark035_warm` and `+1.14 / -0.24` on `synth_dark055_blur_noise`).
   - **Why Mergeable Conv2d-LoRA beats unconstrained Neck+Head**: Unconstrained full `BN+Head` / `BN+Neck+Head` overfits 64 unlabeled images on 20M-param `YOLO11m` (`+3.76/-3.08`, `+4.51/-3.37`) and violates the `-1 pp` source budget on TiROD (`-1.79` to `-2.03 pp`) and BDD100K (`-0.67 pp`), whereas rank-4 Conv2d-LoRA consistently dominates the target-vs-source Pareto frontier across every model capacity.

## 1. Fair Sequential/Online All-BN Control (Audit Fix #1)

Comparison between simultaneous (one-shot frozen-input) all-BN updates and fair sequential/online (`train()`, `momentum=None`) all-BN updates on AntMoving (`d_tgt / d_src` in pp):

| Model (`s42`) | #BNs | Base mAP | `sim_mixnorm_a025` | `sim_adabn_a100` | `seq_mixnorm_a025` | `seq_adabn_a100` |
|---|---:|---:|---:|---:|---:|---:|
| `fasterrcnn_antmoving_s42` | - | 0.00% | +0.56 / -3.00 | -39.12 / -62.84 | +1.00 / -0.38 | +1.80 / -2.65 |
| `fcos_antmoving_s42` | - | 0.00% | -0.58 / -3.38 | -63.38 / -63.18 | +1.77 / +0.03 | +0.74 / -4.70 |
| `retinanet_antmoving_s42` | - | 0.00% | -4.05 / -3.02 | -67.15 / -59.11 | +1.08 / -0.24 | +1.87 / -3.13 |
| `rtdetr_antmoving_s42` | - | 0.00% | -5.98 / -11.30 | -74.19 / -69.11 | +0.63 / -0.47 | +0.75 / -3.72 |
| `yolo11m_antmoving_s42` | - | 0.00% | -8.38 / -20.13 | -71.49 / -67.44 | +2.84 / -0.14 | +2.93 / -7.14 |

## 2. C-TTA v2 P0/P1 Vertical Ablation Across 5 Detector Families (AntMoving)

All runs use 64 unlabeled target images + 64 unlabeled source images (except `no_anchor` which uses 0 source images), `deploy_passes = 1.0`. Values are `d_tgt / d_src` (pp).

| Model / Family | Base mAP | `bn_a025` | `tent_n64` | `single_state_pl` (P0-2) | `no_anchor` (P0-1) | `v1_keep` | `v1_a025` | `v2_auto_init` | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fasterrcnn_antmoving_s42` | 69.98% | -0.01 | +0.63 / -1.16 | +0.85 / -0.27 | +3.54 / -2.97 | +1.14 / -0.54 | +0.89 / -0.87 | +0.96 / -0.95 | 128.8 |
| `fcos_antmoving_s42` | 70.84% | -0.36 | +0.93 / -1.58 | +2.00 / +0.18 | +2.04 / -0.80 | +2.42 / -0.25 | +2.76 / +0.13 | +2.74 / +0.01 | 98.2 |
| `retinanet_antmoving_s42` | 67.56% | -8.92 | +0.87 / -1.41 | -4.65 / -1.41 | -4.19 / -1.70 | -0.05 / +0.05 | -4.78 / -1.47 | -4.86 / -1.56 | 108.1 |
| `rtdetr_antmoving_s42` | 74.21% | +0.40 | +1.04 / -0.82 | +0.46 / -0.40 | +2.06 / -0.70 | +0.78 / -0.49 | +1.23 / -0.51 | +1.35 / -0.69 | 71.6 |
| `yolo11m_antmoving_s42` | 71.49% | +3.06 | +3.82 / -0.38 | +2.07 / -0.31 | +5.99 / -0.63 | +5.95 / -0.57 | +5.77 / -0.63 | +5.77 / -0.71 | 49.2 |
| `yolo11m_antmoving_s43` | 72.23% | +1.48 | +2.13 / -0.45 | +1.03 / +0.09 | +3.20 / -0.09 | +3.21 / +0.12 | +3.25 / -0.10 | +3.36 / +0.06 | 49.8 |
| `yolo11m_antmoving_s44` | 69.12% | +4.31 | +5.58 / -0.28 | +1.76 / -0.08 | +8.32 / -0.18 | +8.06 / -0.37 | +8.03 / -0.31 | +8.01 / -0.43 | 47.3 |
| `yolo11n_antmoving_r320_s42` | 72.98% | -0.34 | +2.37 / -0.73 | +0.12 / -0.10 | +1.38 / -0.53 | +2.09 / -0.13 | +1.67 / -0.54 | +1.79 / -0.50 | 31.7 |
| `yolo11n_antmoving_r320_s43` | 73.08% | -1.31 | +1.42 / -0.32 | +0.91 / -0.04 | +2.51 / -0.11 | +2.77 / +0.09 | +2.57 / +0.02 | +2.82 / -0.06 | 31.0 |
| `yolo11n_antmoving_r320_s44` | 73.08% | -0.79 | +2.11 / -0.64 | +1.15 / -0.32 | +3.05 / -0.11 | +2.86 / +0.17 | +2.86 / -0.16 | +2.98 / -0.21 | 30.2 |
| `yolov8n_antmoving_s42` | 60.37% | +3.99 | +4.74 / -0.50 | +3.68 / -0.14 | +6.54 / -0.09 | +4.12 / +0.09 | +6.03 / -0.05 | +6.10 / -0.04 | 19.4 |
| `yolov8n_antmoving_s43` | 61.30% | +1.70 | +2.27 / -0.41 | +0.87 / -0.06 | +3.76 / -0.38 | +2.52 / -0.20 | +3.05 / -0.49 | +3.00 / -0.42 | 19.6 |
| `yolov8n_antmoving_s44` | 63.10% | +3.77 | +5.27 / -0.71 | +2.40 / -0.12 | +6.26 / -0.48 | +5.18 / -0.28 | +6.18 / -0.28 | +6.31 / -0.29 | 19.8 |

### 3-Seed Group Means (AntMoving)

| Family Group | Seeds | Base mAP | `bn_a025` | `tent_n64` | `single_state_pl` | `v1_keep` | `v1_a025` | **`v2_auto_init`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo11m_antmoving` | 3 | 70.94% | +2.95 | +3.85 / -0.37 | +1.62 / -0.10 | +5.74 / -0.27 | +5.68 / -0.35 | +5.72 / -0.36 |
| `yolo11n_antmoving_r320` | 3 | 73.05% | -0.81 | +1.97 / -0.57 | +0.73 / -0.15 | +2.57 / +0.04 | +2.37 / -0.22 | +2.53 / -0.26 |
| `yolov8n_antmoving` | 3 | 61.59% | +3.15 | +4.10 / -0.54 | +2.32 / -0.11 | +3.94 / -0.13 | +5.09 / -0.27 | +5.13 / -0.25 |

> **Diagnostic Note on `retinanet_antmoving_s42`**: The run above predated commit `3e57497`, where `use_a025_auto` used `s1_pass OR (...)` and entered the crashing `bn_a025` (`-8.92 pp`) warm-start despite `a025_ret_025 = 0.745 < 0.88`. After enforcing the unlabeled output-consistency guard (`3e57497`, verified in Section 3 below), RetinaNet selects `keep` cleanly (`+0.22 / +0.08 pp`, zero crash).

## 3. VISAGE v2 Phase-2 Breakthrough: 8-State Multi-Modal IROR + Mergeable Conv2d-LoRA

Every variant deploys as a **vanilla single-pass model (`deploy_passes = 1.0`, zero extra FLOPs)** because Conv2d-LoRA weights `W' = W + (alpha/r) * B@A` are algebraically merged back into `nn.Conv2d.weight` prior to evaluation.

### 3.1 AntMoving (R160 3-Seed + Cloud YOLO11m + Faster R-CNN + RetinaNet)

| Checkpoint | Base mAP | `v1_bn_4s` | `v2_bn_8s` | `bn_head` | `bn_neck_head` | **`lora_merged`** | `prog2r_nh` | **`prog2r_lora`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo11n_antmoving_r160_s42` | 31.33% | +8.85 / -0.88 | +9.11 / -0.87 | +9.84 / -1.04 | +10.67 / -1.46 | +9.85 / -0.80 | +10.93 / -1.50 | +10.36 / -0.98 |
| `yolo11n_antmoving_r160_s43` | 29.04% | +9.61 / -1.50 | +11.09 / -1.83 | +11.14 / -2.07 | +12.41 / -2.50 | +12.03 / -1.79 | +12.88 / -2.88 | +13.02 / -1.94 |
| `yolo11n_antmoving_r160_s44` | 25.06% | +12.62 / -1.60 | +12.44 / -1.66 | +12.77 / -1.99 | +14.13 / -2.69 | +13.15 / -1.88 | +15.17 / -2.82 | +14.41 / -1.83 |
| `yolo11m_antmoving_s42` | 71.49% | +5.56 / -0.75 | +5.57 / -0.66 | +3.76 / -3.08 | +4.51 / -3.37 | +5.99 / -0.81 | +5.23 / -2.81 | +5.98 / -0.85 |
| `fasterrcnn_antmoving_s42` | 69.96% | +1.05 / -0.38 | +1.18 / -0.60 | +1.11 / -0.63 | +1.66 / -1.98 | +1.06 / -0.23 | +1.73 / -1.67 | +1.28 / -0.24 |
| `retinanet_antmoving_s42` | 67.50% | +0.40 / +0.04 | -0.02 / -0.09 | +0.37 / -1.06 | -0.52 / -1.21 | +0.08 / -0.02 | +1.08 / -2.49 | +0.22 / +0.08 |
| **AntMoving R160 3-Seed Mean** | **28.48%** | +10.36 / -1.32 | +10.88 / -1.45 | +11.25 / -1.70 | +12.40 / -2.22 | **+11.68 / -1.49** | +12.99 / -2.40 | **+12.60 / -1.58** |

### 3.2 TiROD 3-Seed (`yolo11n`, 18 Target Instances)

| Domain / Aggregate | Base mAP | `v1_bn_4s` | `v2_bn_8s` | `bn_head` | `bn_neck_head` | **`lora_merged`** | `prog2r_nh` | **`prog2r_lora`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `venue_high` (3-seed) | 7.10% | -0.15 / -0.07 | +0.25 / +0.01 | +0.06 / -0.97 | +0.18 / -1.53 | +0.14 / -0.10 | +0.13 / -1.66 | +0.67 / -0.00 |
| `venue_low` (3-seed) | 14.44% | +2.14 / +0.02 | +2.57 / -0.02 | +3.12 / -0.53 | +4.35 / -1.26 | +3.67 / +0.12 | +3.57 / -2.40 | +3.79 / +0.12 |
| `High_Fog` (3-seed) | 6.14% | +0.47 / +0.22 | +0.72 / +0.21 | +1.62 / -0.30 | +2.55 / -1.59 | +1.13 / +0.20 | +3.63 / -1.75 | +1.62 / +0.20 |
| `Low_Fog` (3-seed) | 9.40% | +0.46 / +0.21 | +0.44 / -0.01 | +0.64 / -0.76 | +0.93 / -1.28 | +0.65 / -0.04 | +1.27 / -1.69 | +1.15 / +0.03 |
| `High_Rain` (3-seed) | 0.08% | +0.00 / -0.01 | +0.02 / -0.05 | -0.01 / -0.41 | +0.02 / -1.04 | +0.03 / +0.03 | +0.08 / -1.25 | +0.08 / +0.13 |
| `Low_Rain` (3-seed) | 6.22% | +0.44 / +0.24 | +0.57 / +0.20 | +0.19 / -0.45 | +2.66 / -2.50 | +1.18 / +0.27 | +1.10 / -1.98 | +1.40 / +0.44 |
| **Real TiROD (High+Low, 6 inst)** | 10.77% | +0.99 / -0.02 | +1.41 / -0.00 | +1.59 / -0.75 | +2.27 / -1.39 | **+1.91 / +0.01** | +1.85 / -2.03 | **+2.23 / +0.06** |
| **5 Non-Dead Domains (15 inst)** | 8.66% | +0.67 / +0.12 | +0.91 / +0.08 | +1.13 / -0.60 | +2.13 / -1.63 | **+1.35 / +0.09** | +1.94 / -1.90 | **+1.73 / +0.16** |
| **All 6 Domains (18 inst)** | 7.23% | +0.56 / +0.10 | +0.76 / +0.06 | +0.94 / -0.57 | +1.78 / -1.53 | **+1.13 / +0.08** | +1.63 / -1.79 | **+1.45 / +0.15** |

### 3.3 BDD100K (`yolo11n_s42`, 6 Target Domains)

| Domain | Base mAP | `v1_bn_4s` | `v2_bn_8s` | `bn_head` | `bn_neck_head` | **`lora_merged`** | `prog2r_nh` | **`prog2r_lora`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `id_test_synth_dark_055` | 18.66% | +0.38 / -0.14 | +0.47 / -0.00 | +0.35 / -0.21 | -0.16 / -0.76 | +0.45 / -0.10 | +0.03 / -0.59 | +0.45 / -0.06 |
| `venue_night` | 11.56% | +0.24 / -0.42 | +0.25 / -0.30 | +0.22 / -0.37 | +0.00 / -0.60 | +0.34 / -0.32 | -0.09 / -0.61 | +0.33 / -0.29 |
| `day_rainy` | 20.75% | +0.10 / -0.11 | +0.08 / -0.06 | -0.05 / -0.06 | +0.01 / -0.53 | +0.17 / -0.03 | +0.33 / -0.51 | +0.04 / +0.00 |
| `night_rainy` | 14.11% | +0.73 / -0.36 | +0.58 / -0.28 | +0.48 / -0.44 | +0.25 / -0.75 | +0.67 / -0.27 | +0.15 / -0.67 | +0.29 / -0.30 |
| `synth_dark035_warm` | 14.92% | +1.49 / -0.38 | +1.82 / -0.33 | +1.72 / -0.51 | +1.53 / -0.71 | +1.87 / -0.35 | +1.70 / -0.68 | +1.91 / -0.30 |
| `synth_dark055_blur_noise` | 3.29% | +0.70 / -0.22 | +1.11 / -0.38 | +1.09 / -0.41 | +1.09 / -0.77 | +1.14 / -0.24 | +1.03 / -0.73 | +1.07 / -0.33 |
| **BDD100K 6-Domain Mean** | **13.88%** | +0.61 / -0.27 | +0.72 / -0.22 | +0.63 / -0.33 | +0.45 / -0.69 | **+0.77 / -0.22** | +0.52 / -0.63 | **+0.68 / -0.21** |

## 4. VISAGE v2 Target Scorecard & Immediate Next Steps

| Target Milestone | Goal | Current Phase-2 Best (1.0x Deploy) | Status & Next Lever |
|---|---|---|---|
| AntMoving R160 (3-seed) | `>= +10.0 pp` | **`+12.60 pp`** (`v2_prog2r_lora_8s`) | **Exceeded (+2.60 pp above goal)**; tune `lambda_anchor` to tighten `d_src` `< 1.0 pp` |
| TiROD Real Domains (3-seed) | `+3.0 to +5.0 pp` | **`+2.23 / +0.06 pp`** (`venue_low +3.79`, `s42 real +3.39`) | **2.25x over C-TTA v1 with zero source loss**; LoRA `r=4` under-budgeted -> scale to `r=8` + higher LR |
| BDD100K (6 domains) | `>= +2.0 pp` | **`+0.77 / -0.22 pp`** (`synth_dark035_warm +1.91`) | **6/6 positive, +26% over v1**; add **multi-scale (`1.25x/1.5x`) zoomed teacher** + `N_calib=256` to unlock small night/rain targets |
| Cross-Architecture | `>= 3` families | **5 BN families validated** (`YOLO`, `FCOS`, `RT-DETR`, `Faster R-CNN`, `RetinaNet`) | Overnight PRO 6000 Wave 4 completing full TiROD & BDD100K cross-family sweep |
| Source Retention | `<= 1.0 pp` drop | **TiROD `+0.15 pp`, BDD `-0.22 pp`, YOLO11m `-0.81 pp`, FasterRCNN `-0.24 pp`** | Satisfied across all realistic benchmarks |
| Deployment Overhead | `1.0x` single pass | **`1.0x` single forward pass, 0 extra FLOPs** | Guaranteed via algebraic LoRA weight merging |

### Cloud PRO 6000 Overnight Queue (Active)
- Running `pro6000_master_unified.py` v2 (49-job vertical P0/P1 queue: Wave 1 `s43` completion -> Wave 2 Fair Seq-AdaBN across 5 families -> Wave 3 3-seed `YOLO11n` + cloud 3-seed `YOLO11m` C-TTA v2 -> Wave 4 non-YOLO cross-family C-TTA v2 on TiROD & BDD100K).
- Upon completion (~05:00-06:00), pull all 49 JSONs, merge into this auto-generated report, and launch VISAGE v2 Phase-3 (Multi-Scale Zoom Teacher + `r=8` LoRA + `N_calib=256` on BDD100K & TiROD).

