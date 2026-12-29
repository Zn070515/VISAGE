# VISAGE v2 Research, Audit & Overnight PRO 6000 Report (Audit-Hardened)

> Auto-generated directly from raw JSONs at `2026-12-29 11:51:51` by `scripts/generate_visage_v2_report.py`.  
> Ingested **29** C-TTA v2 P0/P1 JSONs (AntMoving + TiROD + BDD100K, 5 BN families), **14** Fair Sequential-AdaBN Control JSONs (3 datasets, 5 BN families), and **10** VISAGE v2 Phase-2 Breakthrough JSONs (8-state multi-modal IROR + mergeable Conv2d-LoRA).

## Audit Disclosures & Protocol Boundaries

1. **Source Access (`no_anchor` != source-free)**: Every C-TTA v1/v2 variant using the `phys_inv` teacher relies on offline unlabeled source reference images to fit the photometric Jacobian/nuisance basis (`offline_src_calib=True`). `ctta_no_anchor` sets `online_src_anchor_imgs=0` (disabling online output anchoring) and is **not** strictly source-free.
2. **Cross-Architecture Loss Granularity**: YOLO (`yolo11n/v8n/11m`) applies **instance-level** trajectory weighting and **anchor-level** uncertain-region background BCE masking; non-YOLO families (`Faster R-CNN`, `RetinaNet`, `FCOS`, `RT-DETR-L`) apply **batch-mean scalar** trajectory weighting without anchor-level uncertain masking.
3. **4-Stage Timing Transparency**: Tables distinguish `teacher_consensus_s` (4-state forward + WBF clustering), `student_adapt_s` (gradient updates + source anchor), and `deploy_passes = 1.0x` (offline source calibration is amortized once per checkpoint).
4. **Statistical Non-Independence**: The 109 instances share 29 checkpoints and 3 datasets (including synthetic weather/stress variants on shared frames); paired uncertainty is evaluated at the **checkpoint cluster level** (Section 2.4) in addition to per-dataset / real-domain slices.

## 1. Fair Sequential/Online All-BN Control (Audit Fix #1 — 3 Datasets, 5 Families)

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

## 2. C-TTA v2 P0/P1 Vertical Ablation (29 Checkpoints, 3 Datasets, 5 Families)

### 2.1 By Dataset & Detector Family (All Targets Mean, `d_tgt / d_src` pp)

| Dataset | Family Group | Loss Mode | Inst | Base mAP | `bn_a025` | `tent_n64` | `single_PL` | `no_anchor` | `v1_keep` | `v1_a025` | `v2_traj_ign` | **`v2_auto_init`** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `antmoving` | `fasterrcnn_antmoving` | batch | 1 | 69.98% | -0.01 | +0.63 / -1.16 | +0.85 / -0.27 | +3.54 / -2.97 | +1.14 / -0.54 | +0.89 / -0.87 | +0.57 / -0.83 | +0.96 / -0.95 |
| `antmoving` | `fcos_antmoving` | batch | 1 | 70.84% | -0.36 | +0.93 / -1.58 | +2.00 / +0.18 | +2.04 / -0.80 | +2.42 / -0.25 | +2.76 / +0.13 | +2.74 / +0.01 | +2.74 / +0.01 |
| `antmoving` | `retinanet_antmoving` | batch | 1 | 67.56% | -8.92 | +0.87 / -1.41 | -4.65 / -1.41 | -4.19 / -1.70 | -0.05 / +0.05 | -4.78 / -1.47 | -4.86 / -1.56 | -4.86 / -1.56 |
| `antmoving` | `rtdetr_antmoving` | batch | 1 | 74.21% | +0.40 | +1.04 / -0.82 | +0.46 / -0.40 | +2.06 / -0.70 | +0.78 / -0.49 | +1.23 / -0.51 | +0.21 / -0.61 | +1.35 / -0.69 |
| `antmoving` | `yolo11m_antmoving` | inst | 3 | 70.94% | +2.95 | +3.85 / -0.37 | +1.62 / -0.10 | +5.83 / -0.30 | +5.74 / -0.27 | +5.68 / -0.35 | +5.71 / -0.37 | +5.72 / -0.36 |
| `antmoving` | `yolo11n_antmoving_r320` | inst | 3 | 73.05% | -0.81 | +1.97 / -0.57 | +0.73 / -0.15 | +2.31 / -0.25 | +2.57 / +0.04 | +2.37 / -0.22 | +2.52 / -0.26 | +2.53 / -0.26 |
| `antmoving` | `yolov8n_antmoving` | inst | 3 | 61.59% | +3.15 | +4.10 / -0.54 | +2.32 / -0.11 | +5.52 / -0.32 | +3.94 / -0.13 | +5.09 / -0.27 | +5.13 / -0.27 | +5.13 / -0.25 |
| `bdd100k` | `rtdetr_bdd100k` | batch | 6 | 24.47% | +0.07 | +0.51 / -0.44 | -0.11 / -0.21 | -0.53 / -1.05 | -0.02 / -0.24 | -0.01 / -0.34 | +0.05 / -0.39 | -0.02 / -0.29 |
| `bdd100k` | `yolo11m_bdd100k` | inst | 18 | 18.38% | +0.19 | +0.67 / -0.49 | +0.08 / -0.31 | +0.33 / -0.73 | +0.29 / -0.29 | +0.47 / -0.36 | +0.51 / -0.36 | +0.52 / -0.33 |
| `bdd100k` | `yolo11n_bdd100k` | inst | 18 | 13.85% | +0.47 | +0.83 / -0.66 | +0.18 / -0.15 | +0.50 / -0.53 | +0.47 / -0.14 | +0.59 / -0.26 | +0.63 / -0.26 | +0.63 / -0.25 |
| `tirod` | `fasterrcnn_tirod` | batch | 6 | 16.95% | -0.04 | +3.89 / -6.99 | +3.41 / +0.53 | +5.35 / +1.09 | +4.51 / +0.57 | +4.48 / +0.86 | +4.68 / +0.96 | +4.83 / +0.52 |
| `tirod` | `retinanet_tirod` | batch | 6 | 8.78% | -3.37 | +4.13 / -7.15 | -2.42 / -6.85 | -1.18 / -5.34 | +1.55 / +0.24 | -1.23 / -5.13 | -1.26 / -5.20 | +1.57 / +0.27 |
| `tirod` | `rtdetr_tirod` | batch | 6 | 18.08% | +0.42 | +2.08 / -0.43 | +3.01 / +0.39 | +4.47 / +0.65 | +3.13 / +0.99 | +3.33 / +0.44 | +2.88 / +0.31 | +3.33 / +0.92 |
| `tirod` | `yolo11m_tirod` | inst | 18 | 8.17% | +0.81 | +1.99 / -0.09 | +1.73 / -0.06 | +2.51 / -0.39 | +1.47 / -0.63 | +2.15 / -0.36 | +2.22 / -0.38 | +1.66 / -0.39 |
| `tirod` | `yolo11n_tirod` | inst | 18 | 7.23% | +1.00 | +1.21 / +0.17 | +1.44 / -0.01 | +1.67 / -0.03 | +0.85 / +0.21 | +1.61 / +0.01 | +1.64 / +0.01 | +0.90 / +0.13 |

### 2.2 Real-Domain Only vs. All-Domains Aggregates (`d_tgt / d_src` pp)

| Slice | #Inst | `bn_a025` | `tent_n64` | `single_PL` | `no_anchor` | `v1_keep` | `v1_a025` | `v2_traj_ign` | **`v2_auto_init`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AntMoving — REAL (`venue_exploratory`) | 13 | +0.54 | +2.55 / -0.72 | +0.97 / -0.23 | +3.42 / -0.67 | +3.16 / -0.18 | +3.04 / -0.40 | +2.98 / -0.44 | +3.10 / -0.45 |
| TiROD — REAL (`venue_high` + `venue_low`) | 18 | -0.32 | +1.91 / -1.43 | +1.46 / -1.05 | +2.27 / -1.12 | +2.04 / +0.03 | +1.77 / -1.06 | +1.79 / -1.03 | +2.14 / -0.09 |
| BDD100K — REAL (`night` + `day_rainy` + `night_rainy`) | 21 | +0.08 | +0.30 / -0.43 | +0.01 / -0.19 | -0.10 / -0.63 | +0.08 / -0.23 | +0.16 / -0.28 | +0.22 / -0.28 | +0.19 / -0.28 |
| Cloud YOLO11m (3-seed, 3 datasets) — REAL | 18 | +0.55 | +1.21 / -0.79 | +1.07 / -0.58 | +1.90 / -0.98 | +1.62 / -0.51 | +1.75 / -0.78 | +1.80 / -0.77 | +1.77 / -0.52 |
| Non-YOLO (FRCNN+Retina+FCOS+RTDETR) — REAL | 13 | -1.62 | +1.60 / -1.63 | -0.08 / -0.93 | +0.96 / -1.22 | +1.45 / +0.20 | +0.55 / -0.82 | +0.44 / -0.84 | +1.14 / -0.02 |
| **ALL 29 CKPTS (5 families) — ALL domains** | 109 | +0.31 | +1.67 / -1.09 | +0.90 / -0.45 | +1.68 / -0.61 | +1.39 / -0.08 | +1.52 / -0.44 | +1.53 / -0.45 | +1.52 / -0.11 |
| **ALL 29 CKPTS (5 families) — REAL domains** | 52 | +0.06 | +1.42 / -0.85 | +0.75 / -0.50 | +1.60 / -0.81 | +1.53 / -0.13 | +1.44 / -0.58 | +1.45 / -0.58 | +1.59 / -0.25 |

### 2.3 Safety, Worst-Class Risk, Source Access & 4-Stage Timing Transparency (All Instances)

| Method | #Inst | `d_tgt` | `d_src` | `worst_cls` (mean / min) | Neg (`<-0.1`) | Src Viol (`<-1.0`) | Worst `d_tgt` | Teacher (s) | Adapt (s) | Peak VRAM (MB) | Src Access (Off/On) | Deploy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `bn_a025` | 109 | +0.309 | -0.600 | -1.43 / -19.16 | 27/109 (24.8%) | 14/109 (12.8%) | -10.46 | 0.00 | - | - | No / 0 | 1.0x |
| `tent_n64` | 109 | +1.666 | -1.087 | -0.55 / -7.76 | 13/109 (11.9%) | 30/109 (27.5%) | -1.55 | 0.00 | 0.94 | 2786 | No / 0 | 1.0x |
| `ctta_no_anchor` | 109 | +1.682 | -0.614 | -0.81 / -13.09 | 21/109 (19.3%) | 18/109 (16.5%) | -8.68 | 3.11 | 1.83 | 4372 | Yes / 0 | 1.0x |
| `ctta_single_state_pl` | 109 | +0.896 | -0.453 | -0.73 / -13.52 | 16/109 (14.7%) | 10/109 (9.2%) | -8.82 | 0.00 | 2.51 | 5635 | Yes / 64 | 1.0x |
| `ctta_v1_keep` | 109 | +1.390 | -0.076 | -0.31 / -3.09 | 8/109 (7.3%) | 6/109 (5.5%) | -0.84 | 3.11 | 1.92 | 3829 | Yes / 64 | 1.0x |
| `ctta_v1_a025` | 109 | +1.520 | -0.438 | -0.69 / -12.50 | 13/109 (11.9%) | 9/109 (8.3%) | -8.30 | 3.11 | 1.93 | 3829 | Yes / 64 | 1.0x |
| `ctta_v2_traj_w` | 109 | +1.543 | -0.448 | -0.69 / -12.66 | 13/109 (11.9%) | 9/109 (8.3%) | -8.39 | 3.11 | 1.98 | 3829 | Yes / 64 | 1.0x |
| `ctta_v2_traj_ign` | 109 | +1.531 | -0.454 | -0.67 / -12.66 | 12/109 (11.0%) | 9/109 (8.3%) | -8.39 | 3.11 | 1.96 | 3829 | Yes / 64 | 1.0x |
| `ctta_v2_auto_init` | 109 | +1.517 | -0.113 | -0.37 / -9.22 | 10/109 (9.2%) | 6/109 (5.5%) | -4.86 | 3.11 | 1.99 | 3829 | Yes / 64 | 1.0x |

### 2.4 Checkpoint-Clustered Paired Differences & 95% Bootstrap CIs (Audit Fix #6)

To avoid inflating significance across correlated target domains sharing a checkpoint, each checkpoint (`N=29`) is first averaged into one paired observation before computing paired mean delta, win rate, and 95% bootstrap CI (`2000` resamples).

| Paired Comparison (A - B) | Cluster Level | Mean `Δd_tgt` [95% CI] (pp) | Mean `Δd_src` [95% CI] (pp) | Ckpt Win Rate (`Δd_tgt > 0`) |
|---|---|---:|---:|---:|
| Multi-State vs Single-State (`v1_a025 - single_PL`) | 29 ckpts | `+1.163` [`+0.692`, `+1.700`] | `-0.056` [`-0.180`, `+0.097`] | 27/29 (93.1%) |
| Trajectory Weighting (`v2_traj_w - v1_a025`) | 29 ckpts | `+0.016` [`-0.007`, `+0.043`] | `-0.008` [`-0.029`, `+0.016`] | 15/29 (51.7%) |
| Uncertain Masking (`v2_traj_ign - v2_traj_w`) | 29 ckpts | `-0.031` [`-0.146`, `+0.056`] | `-0.015` [`-0.040`, `+0.010`] | 19/29 (65.5%) |
| C-TTA Keep vs Tent (`v1_keep - tent_n64`) | 29 ckpts | `+0.052` [`-0.301`, `+0.434`] | `+0.838` [`+0.234`, `+1.596`] | 11/29 (37.9%) |
| C-TTA Auto-init vs Tent (`v2_auto_init - tent_n64`) | 29 ckpts | `+0.111` [`-0.431`, `+0.620`] | `+0.714` [`+0.112`, `+1.485`] | 14/29 (48.3%) |
| C-TTA Auto-init vs Tent (REAL only) | 29 ckpts | `+0.290` [`-0.256`, `+0.783`] | `+0.578` [`+0.229`, `+1.028`] | 18/29 (62.1%) |

## 3. VISAGE v2 Phase-2 Exploratory Results (30 Instances — 8-State IROR + Mergeable Conv2d-LoRA)

> **Scope Note**: The 30 instances below are exploratory Phase-2 runs (varying teacher bank, epochs, LR, and anchor jointly). Controlled single-factor LoRA ablations and P0 teacher-pool oracle diagnostics are scheduled next.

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

