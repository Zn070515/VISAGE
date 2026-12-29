# VISAGE v2 Research, Audit & Overnight PRO 6000 Report

> Auto-generated directly from raw JSONs at `2026-12-29 11:40:05` by `scripts/generate_visage_v2_report.py`.  
> Ingested **29** C-TTA v2 P0/P1 JSONs (AntMoving + TiROD + BDD100K, 5 BN families), **14** Fair Sequential-AdaBN Control JSONs (3 datasets, 5 BN families), and **10** VISAGE v2 Phase-2 Breakthrough JSONs (8-state multi-modal IROR + mergeable Conv2d-LoRA).

## 1. Fair Sequential/Online All-BN Control (Audit Fix #1 — 3 Datasets, 5 Families)

Simultaneous (frozen-input one-shot) all-BN updates vs. fair sequential/online (`train()`, `momentum=None`) all-BN updates. Values are mean `d_tgt / d_src` (pp) across all targets of each checkpoint.

| Dataset | Checkpoint | #BNs | #Targets | Base mAP | `sim_mixnorm_a025` | `sim_adabn_a100` | `seq_mixnorm_a025` | `seq_adabn_a100` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `antmoving` | `fasterrcnn_antmoving_s42` | 65 | 1 | 69.93% | +0.56 / -3.00 | -39.12 / -62.84 | +1.00 / -0.38 | +1.80 / -2.65 |
| `bdd100k` | `fasterrcnn_bdd100k_s43` | 65 | 6 | 20.09% | -2.14 / -2.45 | -14.45 / -21.33 | +0.24 / -0.29 | -1.18 / -5.56 |
| `tirod` | `fasterrcnn_tirod_s43` | 65 | 6 | 16.96% | -3.28 / -8.83 | -16.09 / -43.38 | +1.70 / -0.32 | +3.48 / -12.76 |
| `antmoving` | `fcos_antmoving_s42` | 53 | 1 | 70.90% | -0.58 / -3.38 | -63.38 / -63.18 | +1.77 / +0.03 | +0.74 / -4.70 |
| `bdd100k` | `fcos_bdd100k_s42` | 53 | 6 | 15.47% | -2.57 / -3.37 | -12.98 / -17.33 | +0.30 / -0.26 | -1.58 / -8.21 |
| `antmoving` | `retinanet_antmoving_s42` | 53 | 1 | 67.54% | -4.05 / -3.02 | -67.15 / -59.11 | +1.08 / -0.24 | +1.87 / -3.13 |
| `bdd100k` | `retinanet_bdd100k_s43` | 53 | 6 | 14.42% | -3.12 / -2.66 | -11.67 / -15.36 | +0.15 / -0.13 | -0.99 / -3.37 |
| `tirod` | `retinanet_tirod_s43` | 53 | 6 | 8.80% | -5.02 / -20.92 | -8.80 / -37.70 | +2.19 / -1.27 | +2.94 / -14.21 |
| `antmoving` | `rtdetr_antmoving_s42` | 122 | 1 | 74.19% | -5.98 / -11.30 | -74.19 / -69.11 | +0.63 / -0.47 | +0.75 / -3.72 |
| `bdd100k` | `rtdetr_bdd100k_s43` | 122 | 6 | 24.47% | -8.96 / -11.34 | -23.29 / -29.35 | +0.47 / -0.21 | -1.19 / -2.98 |
| `tirod` | `rtdetr_tirod_s43` | 122 | 6 | 18.08% | -16.46 / -37.63 | -18.08 / -50.20 | +1.12 / -0.20 | -0.94 / -10.19 |
| `antmoving` | `yolo11m_antmoving_s42` | 106 | 1 | 71.49% | -8.38 / -20.13 | -71.49 / -67.44 | +2.84 / -0.14 | +2.93 / -7.14 |
| `bdd100k` | `yolo11m_bdd100k_s42` | 106 | 6 | 18.67% | -2.16 / -3.83 | -12.45 / -20.53 | +0.29 / -0.27 | -0.64 / -3.62 |
| `tirod` | `yolo11m_tirod_s42` | 106 | 6 | 7.23% | -3.59 / -14.14 | -7.23 / -37.51 | +1.63 / +1.45 | +3.57 / -7.48 |
| **`antmoving` mean** | *all families* | - | **5** | - | **-3.69 / -8.17** | **-63.07 / -64.34** | **+1.47 / -0.24** | **+1.62 / -4.27** |
| **`bdd100k` mean** | *all families* | - | **30** | - | **-3.79 / -4.73** | **-14.97 / -20.78** | **+0.29 / -0.23** | **-1.12 / -4.75** |
| **`tirod` mean** | *all families* | - | **24** | - | **-7.09 / -20.38** | **-12.55 / -42.20** | **+1.66 / -0.09** | **+2.26 / -11.16** |
| **OVERALL** | *all 14 ckpts* | - | **59** | - | **-5.12 / -11.39** | **-18.06 / -33.18** | **+0.95 / -0.17** | **+0.49 / -7.32** |

## 2. C-TTA v2 P0/P1 Vertical Ablation (29 Checkpoints Across 3 Datasets & 5 Families)

Every method uses `N=64` unlabeled target images (and `64` unlabeled source images for anchored C-TTA; `0` for `bn_a025`, `tent_n64`, `no_anchor`), `deploy_passes = 1.0`. Values are mean `d_tgt / d_src` (pp).

### 2.1 By Dataset & Detector Family (All Targets Mean, `d_tgt / d_src` pp)

| Dataset | Family Group | Inst | Base mAP | `bn_a025` | `tent_n64` | `single_PL` (P0-2) | `no_anchor` (P0-1) | `v1_keep` | `v1_a025` | `v2_traj_ign` | **`v2_auto_init`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `antmoving` | `fasterrcnn_antmoving` | 1 | 69.98% | -0.01 | +0.63 / -1.16 | +0.85 / -0.27 | +3.54 / -2.97 | +1.14 / -0.54 | +0.89 / -0.87 | +0.57 / -0.83 | +0.96 / -0.95 |
| `antmoving` | `fcos_antmoving` | 1 | 70.84% | -0.36 | +0.93 / -1.58 | +2.00 / +0.18 | +2.04 / -0.80 | +2.42 / -0.25 | +2.76 / +0.13 | +2.74 / +0.01 | +2.74 / +0.01 |
| `antmoving` | `retinanet_antmoving` | 1 | 67.56% | -8.92 | +0.87 / -1.41 | -4.65 / -1.41 | -4.19 / -1.70 | -0.05 / +0.05 | -4.78 / -1.47 | -4.86 / -1.56 | -4.86 / -1.56 |
| `antmoving` | `rtdetr_antmoving` | 1 | 74.21% | +0.40 | +1.04 / -0.82 | +0.46 / -0.40 | +2.06 / -0.70 | +0.78 / -0.49 | +1.23 / -0.51 | +0.21 / -0.61 | +1.35 / -0.69 |
| `antmoving` | `yolo11m_antmoving` | 3 | 70.94% | +2.95 | +3.85 / -0.37 | +1.62 / -0.10 | +5.83 / -0.30 | +5.74 / -0.27 | +5.68 / -0.35 | +5.71 / -0.37 | +5.72 / -0.36 |
| `antmoving` | `yolo11n_antmoving_r320` | 3 | 73.05% | -0.81 | +1.97 / -0.57 | +0.73 / -0.15 | +2.31 / -0.25 | +2.57 / +0.04 | +2.37 / -0.22 | +2.52 / -0.26 | +2.53 / -0.26 |
| `antmoving` | `yolov8n_antmoving` | 3 | 61.59% | +3.15 | +4.10 / -0.54 | +2.32 / -0.11 | +5.52 / -0.32 | +3.94 / -0.13 | +5.09 / -0.27 | +5.13 / -0.27 | +5.13 / -0.25 |
| `bdd100k` | `rtdetr_bdd100k` | 6 | 24.47% | +0.07 | +0.51 / -0.44 | -0.11 / -0.21 | -0.53 / -1.05 | -0.02 / -0.24 | -0.01 / -0.34 | +0.05 / -0.39 | -0.02 / -0.29 |
| `bdd100k` | `yolo11m_bdd100k` | 18 | 18.38% | +0.19 | +0.67 / -0.49 | +0.08 / -0.31 | +0.33 / -0.73 | +0.29 / -0.29 | +0.47 / -0.36 | +0.51 / -0.36 | +0.52 / -0.33 |
| `bdd100k` | `yolo11n_bdd100k` | 18 | 13.85% | +0.47 | +0.83 / -0.66 | +0.18 / -0.15 | +0.50 / -0.53 | +0.47 / -0.14 | +0.59 / -0.26 | +0.63 / -0.26 | +0.63 / -0.25 |
| `tirod` | `fasterrcnn_tirod` | 6 | 16.95% | -0.04 | +3.89 / -6.99 | +3.41 / +0.53 | +5.35 / +1.09 | +4.51 / +0.57 | +4.48 / +0.86 | +4.68 / +0.96 | +4.83 / +0.52 |
| `tirod` | `retinanet_tirod` | 6 | 8.78% | -3.37 | +4.13 / -7.15 | -2.42 / -6.85 | -1.18 / -5.34 | +1.55 / +0.24 | -1.23 / -5.13 | -1.26 / -5.20 | +1.57 / +0.27 |
| `tirod` | `rtdetr_tirod` | 6 | 18.08% | +0.42 | +2.08 / -0.43 | +3.01 / +0.39 | +4.47 / +0.65 | +3.13 / +0.99 | +3.33 / +0.44 | +2.88 / +0.31 | +3.33 / +0.92 |
| `tirod` | `yolo11m_tirod` | 18 | 8.17% | +0.81 | +1.99 / -0.09 | +1.73 / -0.06 | +2.51 / -0.39 | +1.47 / -0.63 | +2.15 / -0.36 | +2.22 / -0.38 | +1.66 / -0.39 |
| `tirod` | `yolo11n_tirod` | 18 | 7.23% | +1.00 | +1.21 / +0.17 | +1.44 / -0.01 | +1.67 / -0.03 | +0.85 / +0.21 | +1.61 / +0.01 | +1.64 / +0.01 | +0.90 / +0.13 |

### 2.2 Real-Domain Only vs. All-Domains Aggregates (`d_tgt / d_src` pp, `neg<-0.1`, `src_viol<-1.0`)

| Slice | #Inst | `bn_a025` | `tent_n64` | `single_PL` | `no_anchor` | `v1_keep` | `v1_a025` | `v2_traj_ign` | **`v2_auto_init`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO (11n+v8n+11m) — ALL domains | 81 | +0.74 | +1.41 / -0.29 | +0.93 / -0.13 | +1.62 / -0.41 | +1.14 / -0.20 | +1.56 / -0.25 | +1.61 / -0.25 | +1.32 / -0.22 |
| YOLO (11n+v8n+11m) — REAL domains only | 39 | +0.61 | +1.36 / -0.59 | +1.03 / -0.35 | +1.81 / -0.67 | +1.55 / -0.24 | +1.73 / -0.50 | +1.79 / -0.49 | +1.74 / -0.33 |
| Cloud YOLO11m (3-seed, 3 datasets) — ALL | 39 | +0.69 | +1.53 / -0.29 | +0.96 / -0.18 | +1.76 / -0.54 | +1.26 / -0.44 | +1.65 / -0.36 | +1.70 / -0.37 | +1.45 / -0.36 |
| Cloud YOLO11m (3-seed, 3 datasets) — REAL | 18 | +0.55 | +1.21 / -0.79 | +1.07 / -0.58 | +1.90 / -0.98 | +1.62 / -0.51 | +1.75 / -0.78 | +1.80 / -0.77 | +1.77 / -0.52 |
| YOLO11n (3-seed, TiROD+BDD+Ant) — ALL | 39 | +0.61 | +1.09 / -0.27 | +0.80 / -0.08 | +1.18 / -0.28 | +0.80 / +0.03 | +1.20 / -0.13 | +1.24 / -0.13 | +0.90 / -0.08 |
| Non-YOLO (FRCNN+Retina+FCOS+RTDETR) — ALL | 28 | -0.94 | +2.40 / -3.39 | +0.79 / -1.38 | +1.86 / -1.22 | +2.12 / +0.29 | +1.41 / -0.99 | +1.31 / -1.03 | +2.09 / +0.19 |
| Non-YOLO (FRCNN+Retina+FCOS+RTDETR) — REAL | 13 | -1.62 | +1.60 / -1.63 | -0.08 / -0.93 | +0.96 / -1.22 | +1.45 / +0.20 | +0.55 / -0.82 | +0.44 / -0.84 | +1.14 / -0.02 |
| **ALL 29 CKPTS (5 families) — ALL domains** | 109 | +0.31 | +1.67 / -1.09 | +0.90 / -0.45 | +1.68 / -0.61 | +1.39 / -0.08 | +1.52 / -0.44 | +1.53 / -0.45 | +1.52 / -0.11 |
| **ALL 29 CKPTS (5 families) — REAL domains** | 52 | +0.06 | +1.42 / -0.85 | +0.75 / -0.50 | +1.60 / -0.81 | +1.53 / -0.13 | +1.44 / -0.58 | +1.45 / -0.58 | +1.59 / -0.25 |

### 2.3 Safety, Source-Violation & Compute Transparency (All Completed Instances)

| Method | #Inst | Mean `d_tgt` | Mean `d_src` | Neg (`<-0.1 pp`) | Src Viol (`<-1.0 pp`) | Worst `d_tgt` | Mean Adapt Wall (s) | Mean Peak VRAM (MB) | Src Unlab Imgs | Deploy Passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bn_a025` | 109 | +0.309 | -0.600 | 27/109 (24.8%) | 14/109 (12.8%) | -10.46 | - | - | 0 | 1.0x |
| `tent_n64` | 109 | +1.666 | -1.087 | 13/109 (11.9%) | 30/109 (27.5%) | -1.55 | 0.94 | 2786 | 0 | 1.0x |
| `ctta_no_anchor` | 109 | +1.682 | -0.614 | 21/109 (19.3%) | 18/109 (16.5%) | -8.68 | 1.83 | 4372 | 0 | 1.0x |
| `ctta_single_state_pl` | 109 | +0.896 | -0.453 | 16/109 (14.7%) | 10/109 (9.2%) | -8.82 | 2.51 | 5635 | 64 | 1.0x |
| `ctta_v1_keep` | 109 | +1.390 | -0.076 | 8/109 (7.3%) | 6/109 (5.5%) | -0.84 | 1.92 | 3829 | 64 | 1.0x |
| `ctta_v1_a025` | 109 | +1.520 | -0.438 | 13/109 (11.9%) | 9/109 (8.3%) | -8.30 | 1.93 | 3829 | 64 | 1.0x |
| `ctta_v2_traj_w` | 109 | +1.543 | -0.448 | 13/109 (11.9%) | 9/109 (8.3%) | -8.39 | 1.98 | 3829 | 64 | 1.0x |
| `ctta_v2_traj_ign` | 109 | +1.531 | -0.454 | 12/109 (11.0%) | 9/109 (8.3%) | -8.39 | 1.96 | 3829 | 64 | 1.0x |
| `ctta_v2_auto_init` | 109 | +1.517 | -0.113 | 10/109 (9.2%) | 6/109 (5.5%) | -4.86 | 1.99 | 3829 | 64 | 1.0x |

## 3. VISAGE v2 Phase-2 Breakthrough: 8-State Multi-Modal IROR + Mergeable Conv2d-LoRA

Relaxing the BN-only constraint while keeping **strict `1.0x` single-forward-pass deployment** (Conv2d-LoRA `W' = W + (alpha/r) * B@A` algebraically merged back into `Conv2d.weight`, 0 extra FLOPs/params).

### 3.1 Consolidated 3-Dataset Phase-2 Ladder (`d_tgt / d_src` pp)

| Benchmark Slice | #Inst | `v1_bn_4s` | `v2_bn_8s` | `bn_head` | `bn_neck_head` | **`lora_merged`** | `prog2r_nh` | **`prog2r_lora`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AntMoving R160 `yolo11n` (3-seed) | 3 | +10.36 / -1.32 | +10.88 / -1.45 | +11.25 / -1.70 | +12.40 / -2.22 | **+11.68 / -1.49** | +12.99 / -2.40 | **+12.60 / -1.58** |
| AntMoving Cloud `yolo11m` (`s42`) | 1 | +5.56 / -0.75 | +5.57 / -0.66 | +3.76 / -3.08 | +4.51 / -3.37 | **+5.99 / -0.81** | +5.23 / -2.81 | **+5.98 / -0.85** |
| AntMoving `fasterrcnn` (`s42`) | 1 | +1.05 / -0.38 | +1.18 / -0.60 | +1.11 / -0.63 | +1.66 / -1.98 | **+1.06 / -0.23** | +1.73 / -1.67 | **+1.28 / -0.24** |
| AntMoving `retinanet` (`s42`) | 1 | +0.40 / +0.04 | -0.02 / -0.09 | +0.37 / -1.06 | -0.52 / -1.21 | **+0.08 / -0.02** | +1.08 / -2.49 | **+0.22 / +0.08** |
| TiROD `yolo11n` Real (High+Low, 3-seed) | 6 | +0.99 / -0.02 | +1.41 / -0.00 | +1.59 / -0.75 | +2.27 / -1.39 | **+1.91 / +0.01** | +1.85 / -2.03 | **+2.23 / +0.06** |
| TiROD `yolo11n` All 6 Domains (3-seed) | 18 | +0.56 / +0.10 | +0.76 / +0.06 | +0.94 / -0.57 | +1.78 / -1.53 | **+1.13 / +0.08** | +1.63 / -1.79 | **+1.45 / +0.15** |
| BDD100K `yolo11n_s42` Real (Night+Rain) | 3 | +0.35 / -0.30 | +0.30 / -0.21 | +0.22 / -0.29 | +0.09 / -0.63 | **+0.39 / -0.21** | +0.13 / -0.60 | **+0.22 / -0.20** |
| BDD100K `yolo11n_s42` All 6 Domains | 6 | +0.61 / -0.27 | +0.72 / -0.22 | +0.63 / -0.33 | +0.45 / -0.69 | **+0.77 / -0.22** | +0.52 / -0.63 | **+0.68 / -0.21** |

## 4. Overnight PRO 6000 Status & Key Audit Questions

- **Completed on PRO 6000 (45/49, 0 failures)**:
  - Wave 1 (100%): All 6 `s43` TiROD/BDD100K trainings + POFA + Supplements + `supp_fcos_bdd100k_s42` + `supp_retinanet_bdd100k_s42`.
  - Wave 2 (100%, 9/9): Fair Sequential/Online AdaBN & MixNorm across all 5 BN families on TiROD & BDD100K.
  - Wave 3 (100%, 12/12): 3-seed `YOLO11n` + cloud high-perf 3-seed `YOLO11m` C-TTA v2 P0/P1 ablations on TiROD & BDD100K.
  - Wave 4 (4/8 done, 3/4 currently finishing): `rtdetr_tirod_s43`, `fasterrcnn_tirod_s43`, `retinanet_tirod_s43`, `rtdetr_bdd100k_s43` done; `fasterrcnn_bdd100k_s43` (4/6), `retinanet_bdd100k_s43` (3/6), `fcos_bdd100k_s42` (1/6) still running.
- **Open Technical Questions / Next Phase (VISAGE v2 Phase 3)**:
  1. On dense open-world BDD100K, ResNet-50 BN-only adaptation (`Faster R-CNN` / `RetinaNet` / `FCOS`) fails or saturates (`Tent` drops `-1.9` to `-2.1 pp`, source `-5.35 pp`; BN-only `C-TTA` on `Faster R-CNN` is negative). Can **Mergeable Conv2d-LoRA + Multi-Scale (`1.25x/1.5x`) Zoomed IROR Teacher** unlock positive gains on non-YOLO BDD100K AND push YOLO BDD100K past `+2.0 pp`?
  2. On TiROD, `v2_prog2r_lora_8s` (`r=4`, `lam=4.0`) already reaches `2.25x–2.59x` C-TTA v1 with **positive source retention (`+0.06` to `+0.15 pp`)**; how much further does scaling rank (`r=8`) / `N_calib=128` push it toward `+3–5 pp` while keeping `d_src > -1.0 pp`?

