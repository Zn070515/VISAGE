# VISAGE v2 / v2.5 Research, Audit & Dual-GPU Progress Report (Audit-Hardened)

> Auto-generated directly from raw JSONs at `2026-12-29 15:26:12` by `scripts/generate_visage_v2_report.py`.  
> Ingested **32** C-TTA v2 P0/P1 JSONs (127 instances, Wave 1-4 complete, 5 BN families), **14** Fair Sequential-AdaBN Control JSONs (3 datasets, 5 BN families), **7** P0 Teacher-Pool Offline Oracle Diagnostic JSONs, **10** Exploratory Phase-2 JSONs, and **26** Controlled **VISAGE v2.5** JSONs (Decorrelated Multi-Scale SF Teacher + Decoupled Cls/Loc + Budgeted Mergeable Conv2d-LoRA).

## Audit Disclosures & Protocol Boundaries

1. **Source Access (`ctta_no_anchor` vs `v25_sf_no_anchor_lora`)**: In C-TTA v1/v2 (Sec. 2), variants using the `phys_inv` teacher rely on offline unlabeled source reference images (`offline_src_calib=True`), so `ctta_no_anchor` (`online_src_anchor_imgs=0`) is **not** strictly source-free. In **VISAGE v2.5** (Sec. 5), the 8-state decorrelated multi-scale teacher (`sf_dec`) drops `phys_inv`, making `v25_sf_no_anchor_lora` **strictly 100% source-free** (`offline_src_calib=False`, `online_src_anchor_imgs=0`).
2. **Cross-Architecture Loss Granularity**: YOLO (`yolo11n/v8n/11m`) applies **instance-level** trajectory weighting and **anchor-level** uncertain-region background BCE masking; non-YOLO families (`Faster R-CNN`, `RetinaNet`, `FCOS`, `RT-DETR-L`) apply **batch-mean scalar** trajectory weighting without anchor-level uncertain masking.
3. **4-Stage Timing Transparency**: Tables distinguish `teacher_consensus_s` (multi-state forward + WBF clustering), `student_adapt_s` (gradient updates + source anchor), and `deploy_passes = 1.0x` (Conv2d-LoRA algebraically merged at deploy; offline source calibration amortized once per checkpoint when used).
4. **Statistical Non-Independence**: The 127 C-TTA v2 instances share 32 checkpoints and 3 datasets (including synthetic weather/stress variants on shared frames); paired uncertainty is evaluated at the **checkpoint cluster level** (Section 2.4) in addition to per-dataset / real-domain slices.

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

## 2. C-TTA v2 P0/P1 Vertical Ablation (32 Checkpoints, 3 Datasets, 5 Families)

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
| `bdd100k` | `fasterrcnn_bdd100k` | batch | 6 | 20.09% | -0.11 | -0.49 / -2.93 | -1.08 / -1.21 | -0.51 / -1.41 | -0.67 / -0.85 | -0.63 / -0.91 | -0.75 / -1.00 | -0.65 / -0.89 |
| `bdd100k` | `fcos_bdd100k` | batch | 6 | 15.47% | -0.18 | -1.17 / -4.66 | -0.11 / -0.19 | -0.83 / -1.04 | +0.01 / -0.08 | -0.06 / -0.15 | -0.10 / -0.17 | -0.07 / -0.14 |
| `bdd100k` | `retinanet_bdd100k` | batch | 6 | 14.42% | -2.67 | -0.30 / -1.53 | -1.18 / -0.58 | -1.45 / -0.84 | +0.15 / -0.00 | -1.25 / -0.60 | -1.20 / -0.61 | +0.10 / +0.00 |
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
| BDD100K — REAL (`night` + `day_rainy` + `night_rainy`) | 30 | -0.37 | -0.24 / -0.82 | -0.32 / -0.35 | -0.53 / -0.77 | -0.05 / -0.26 | -0.19 / -0.37 | -0.17 / -0.38 | +0.01 / -0.30 |
| Cloud YOLO11m (3-seed, 3 datasets) — REAL | 18 | +0.55 | +1.21 / -0.79 | +1.07 / -0.58 | +1.90 / -0.98 | +1.62 / -0.51 | +1.75 / -0.78 | +1.80 / -0.77 | +1.77 / -0.52 |
| Non-YOLO (FRCNN+Retina+FCOS+RTDETR) — REAL | 22 | -1.54 | +0.33 / -1.66 | -0.50 / -0.85 | -0.07 / -1.18 | +0.72 / -0.01 | -0.10 / -0.73 | -0.18 / -0.76 | +0.50 / -0.15 |
| **ALL 32 CKPTS (5 families) — ALL domains** | 127 | +0.13 | +1.34 / -1.36 | +0.66 / -0.48 | +1.31 / -0.68 | +1.17 / -0.11 | +1.21 / -0.45 | +1.22 / -0.47 | +1.27 / -0.15 |
| **ALL 32 CKPTS (5 families) — REAL domains** | 61 | -0.16 | +0.99 / -0.98 | +0.48 / -0.53 | +1.13 / -0.86 | +1.25 / -0.16 | +1.07 / -0.58 | +1.08 / -0.59 | +1.30 / -0.27 |

### 2.3 Safety, Worst-Class Risk, Source Access & 4-Stage Timing Transparency (All Instances)

| Method | #Inst | `d_tgt` | `d_src` | `worst_cls` (mean / min) | Neg (`<-0.1`) | Src Viol (`<-1.0`) | Worst `d_tgt` | Teacher (s) | Adapt (s) | Peak VRAM (MB) | Src Access (Off/On) | Deploy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `bn_a025` | 127 | +0.125 | -0.581 | -1.56 / -19.16 | 36/127 (28.3%) | 17/127 (13.4%) | -10.46 | 0.00 | - | - | No / 0 | 1.0x |
| `tent_n64` | 127 | +1.337 | -1.364 | -0.90 / -15.51 | 25/127 (19.7%) | 44/127 (34.6%) | -2.89 | 0.00 | 1.08 | 3051 | No / 0 | 1.0x |
| `ctta_no_anchor` | 127 | +1.312 | -0.682 | -1.16 / -13.09 | 34/127 (26.8%) | 31/127 (24.4%) | -8.68 | 3.74 | 2.13 | 4114 | Yes / 0 | 1.0x |
| `ctta_single_state_pl` | 127 | +0.657 | -0.482 | -0.94 / -13.52 | 30/127 (23.6%) | 16/127 (12.6%) | -8.82 | 0.00 | 2.94 | 5481 | Yes / 64 | 1.0x |
| `ctta_v1_keep` | 127 | +1.169 | -0.109 | -0.46 / -7.61 | 14/127 (11.0%) | 7/127 (5.5%) | -1.72 | 3.74 | 2.36 | 3931 | Yes / 64 | 1.0x |
| `ctta_v1_a025` | 127 | +1.213 | -0.454 | -0.87 / -12.50 | 26/127 (20.5%) | 12/127 (9.4%) | -8.30 | 3.74 | 2.37 | 3931 | Yes / 64 | 1.0x |
| `ctta_v2_traj_w` | 127 | +1.230 | -0.468 | -0.92 / -12.66 | 26/127 (20.5%) | 13/127 (10.2%) | -8.39 | 3.74 | 2.40 | 3931 | Yes / 64 | 1.0x |
| `ctta_v2_traj_ign` | 127 | +1.217 | -0.474 | -0.91 / -12.66 | 25/127 (19.7%) | 14/127 (11.0%) | -8.39 | 3.74 | 2.37 | 3931 | Yes / 64 | 1.0x |
| `ctta_v2_auto_init` | 127 | +1.272 | -0.145 | -0.49 / -9.22 | 20/127 (15.7%) | 8/127 (6.3%) | -4.86 | 3.74 | 2.42 | 3931 | Yes / 64 | 1.0x |

### 2.4 Checkpoint-Clustered Paired Differences & 95% Bootstrap CIs (Audit Fix #6)

To avoid inflating significance across correlated target domains sharing a checkpoint, each checkpoint (`N=32`) is first averaged into one paired observation before computing paired mean delta, win rate, and 95% bootstrap CI (`2000` resamples).

| Paired Comparison (A - B) | Cluster Level | Mean `Δd_tgt` [95% CI] (pp) | Mean `Δd_src` [95% CI] (pp) | Ckpt Win Rate (`Δd_tgt > 0`) |
|---|---|---:|---:|---:|
| Multi-State vs Single-State (`v1_a025 - single_PL`) | 32 ckpts | `+1.068` [`+0.624`, `+1.607`] | `-0.041` [`-0.153`, `+0.103`] | 29/32 (90.6%) |
| Trajectory Weighting (`v2_traj_w - v1_a025`) | 32 ckpts | `+0.012` [`-0.011`, `+0.036`] | `-0.010` [`-0.030`, `+0.011`] | 16/32 (50.0%) |
| Uncertain Masking (`v2_traj_ign - v2_traj_w`) | 32 ckpts | `-0.030` [`-0.130`, `+0.044`] | `-0.014` [`-0.036`, `+0.009`] | 19/32 (59.4%) |
| C-TTA Keep vs Tent (`v1_keep - tent_n64`) | 32 ckpts | `+0.093` [`-0.255`, `+0.431`] | `+1.016` [`+0.437`, `+1.737`] | 13/32 (40.6%) |
| C-TTA Auto-init vs Tent (`v2_auto_init - tent_n64`) | 32 ckpts | `+0.143` [`-0.390`, `+0.598`] | `+0.901` [`+0.320`, `+1.615`] | 16/32 (50.0%) |
| C-TTA Auto-init vs Tent (REAL only) | 32 ckpts | `+0.363` [`-0.182`, `+0.783`] | `+0.652` [`+0.339`, `+1.060`] | 21/32 (65.6%) |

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

## 4. P0 Offline Teacher-Pool Diagnostic & Oracle Ceiling (7 Checkpoints)

Offline dev-set diagnostic quantifying individual teacher AP, naive vs. decorrelated multi-family fusion (`sf_dec`, 100% source-free; `scale_geom`), small-object recall recovery, error decomposition (`LocOK_ClsBad` vs `ClsOK_LocDrift`), FP correlation (`n_eff`), and offline Oracle upper bound (never used in TTA).

| Dataset | Checkpoint | Target | `keep` | `f4_naive` | **`sf_dec` (SF)** | **`scale_geom`** | `OR11` Ceiling | Small Rec (`keep -> OR11`) | `LocDrift / ClsBad` | `n_eff` (`stat3 -> orth6`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bdd100k` | `fasterrcnn_bdd100k_s42` | `venue_night` | 22.04% | 23.50% | **19.99%** | **21.69%** | 32.72% | 58.8% -> 74.4% | 1449 / 158 | 1.64 -> 2.18 |
| `bdd100k` | `fasterrcnn_bdd100k_s42` | `day_rainy` | 24.85% | 24.72% | **21.03%** | **21.95%** | 30.71% | 65.0% -> 75.5% | 257 / 96 | 1.28 -> 2.00 |
| `bdd100k` | `fasterrcnn_bdd100k_s42` | `night_rainy` | 15.87% | 18.57% | **18.57%** | **16.06%** | 33.93% | 56.0% -> 71.5% | 377 / 26 | 1.69 -> 2.23 |
| `tirod` | `fasterrcnn_tirod_s42` | `venue_high` | 30.12% | 31.37% | **34.93%** | **33.01%** | 38.45% | 25.0% -> 52.8% | 0 / 3 | 2.10 -> 2.54 |
| `tirod` | `fasterrcnn_tirod_s42` | `venue_low` | 16.65% | 18.14% | **25.45%** | **16.86%** | 29.77% | 10.0% -> 37.1% | 0 / 7 | 2.03 -> 2.35 |
| `tirod` | `fasterrcnn_tirod_s42` | `High_Fog` | 20.70% | 21.45% | **26.34%** | **20.67%** | 31.69% | 4.2% -> 27.8% | 0 / 7 | 1.90 -> 2.38 |
| `tirod` | `fasterrcnn_tirod_s42` | `High_Rain` | 4.50% | 5.06% | **6.10%** | **4.23%** | 14.05% | 1.4% -> 15.3% | 0 / 39 | 1.99 -> 2.75 |
| `tirod` | `fasterrcnn_tirod_s42` | `Low_Fog` | 9.51% | 9.98% | **14.25%** | **8.18%** | 19.76% | 2.9% -> 14.3% | 0 / 10 | 1.72 -> 1.99 |
| `tirod` | `fasterrcnn_tirod_s42` | `Low_Rain` | 4.72% | 9.46% | **13.16%** | **5.83%** | 19.20% | 2.9% -> 20.0% | 0 / 27 | 2.25 -> 2.61 |
| `bdd100k` | `rtdetr_bdd100k_s42` | `venue_night` | 25.09% | 25.25% | **24.07%** | **27.67%** | 40.59% | 65.6% -> 81.8% | 878 / 251 | 1.35 -> 1.85 |
| `bdd100k` | `rtdetr_bdd100k_s42` | `day_rainy` | 30.22% | 29.98% | **28.61%** | **32.37%** | 41.84% | 73.0% -> 87.1% | 164 / 133 | 1.17 -> 1.68 |
| `bdd100k` | `rtdetr_bdd100k_s42` | `night_rainy` | 27.43% | 27.77% | **26.55%** | **30.45%** | 40.76% | 64.2% -> 80.2% | 226 / 68 | 1.39 -> 1.93 |
| `antmoving` | `yolo11m_antmoving_s42` | `venue_exploratory` | 58.59% | 70.93% | **68.52%** | **59.71%** | 75.61% | 53.0% -> 98.8% | 0 / 17 | 1.50 -> 3.14 |
| `bdd100k` | `yolo11m_bdd100k_s42` | `venue_night` | 18.86% | 18.89% | **20.85%** | **21.42%** | 32.53% | 46.2% -> 69.4% | 504 / 58 | 1.33 -> 2.12 |
| `bdd100k` | `yolo11m_bdd100k_s42` | `day_rainy` | 25.68% | 24.93% | **26.44%** | **28.17%** | 33.12% | 59.2% -> 77.5% | 92 / 46 | 1.11 -> 1.78 |
| `bdd100k` | `yolo11m_bdd100k_s42` | `night_rainy` | 25.77% | 16.34% | **28.55%** | **29.20%** | 38.16% | 45.4% -> 65.2% | 120 / 9 | 1.37 -> 2.17 |
| `bdd100k` | `yolo11n_bdd100k_s42` | `venue_night` | 13.51% | 13.35% | **15.35%** | **15.29%** | 25.54% | 34.3% -> 60.2% | 551 / 65 | 1.38 -> 2.22 |
| `bdd100k` | `yolo11n_bdd100k_s42` | `day_rainy` | 18.42% | 17.53% | **19.04%** | **19.69%** | 26.24% | 50.3% -> 70.5% | 135 / 44 | 1.13 -> 1.90 |
| `bdd100k` | `yolo11n_bdd100k_s42` | `night_rainy` | 9.12% | 8.52% | **13.13%** | **10.20%** | 25.44% | 31.1% -> 58.2% | 118 / 15 | 1.44 -> 2.34 |
| `tirod` | `yolo11n_tirod_s42` | `venue_high` | 11.16% | 7.41% | **17.51%** | **12.97%** | 26.28% | 2.8% -> 33.3% | 0 / 1 | 2.37 -> 4.48 |
| `tirod` | `yolo11n_tirod_s42` | `venue_low` | 9.39% | 9.51% | **11.36%** | **9.05%** | 14.40% | 7.1% -> 17.1% | 0 / 1 | 2.21 -> 3.89 |
| `tirod` | `yolo11n_tirod_s42` | `High_Fog` | 11.28% | 3.44% | **9.65%** | **8.37%** | 17.91% | 4.2% -> 31.9% | 0 / 1 | 2.23 -> 3.27 |
| `tirod` | `yolo11n_tirod_s42` | `High_Rain` | 0.00% | 0.00% | **0.00%** | **0.00%** | 0.59% | 0.0% -> 0.0% | 0 / 1 | 2.10 -> 4.13 |
| `tirod` | `yolo11n_tirod_s42` | `Low_Fog` | 9.87% | 8.70% | **9.45%** | **9.61%** | 11.45% | 14.3% -> 18.6% | 0 / 2 | 2.01 -> 3.51 |
| `tirod` | `yolo11n_tirod_s42` | `Low_Rain` | 2.21% | 3.17% | **3.98%** | **0.73%** | 9.34% | 0.0% -> 10.0% | 0 / 1 | 2.06 -> 3.07 |

## 5. VISAGE v2.5 Controlled Pipeline (26 Completed Checkpoints — Dual-GPU Live Snapshot)

Every student strictly initializes from frozen `keep` (`theta_0`, zero risky BN warm-start) and deploys as a vanilla `1.0x` single-scale, single-pass model (Conv2d-LoRA merged algebraically). Single-factor controlled rungs (`t4_bn` -> `sfdec_bn` -> `r2/r4/r8` -> `decoupled_r4`) share identical epochs, LR, and anchor.

### 5.1 VISAGE v2.5 Main Controlled Results (3 Datasets, 5 Detector Families)

| Slice | #Inst | `seq_a25` | `tent_n` | `t4_bn` | `sfdec_bn` | `lora_r2` | `lora_r4` | `lora_r8` | **`decoupled_r4`** | **`sf_no_anc` (SF)** | **`prog2r_budg`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AntMoving `YOLO11n R160` (3-seed, N=64) | 3 | +2.47 / -1.51 | +8.76 / -3.03 | +10.71 / -0.84 | +7.91 / -0.54 | +8.11 / -0.54 | +8.23 / -0.56 | +8.23 / -0.66 | **+7.99 / -0.45** | **+8.29 / -0.79** | **+9.10 / -0.82** |
| AntMoving Cloud `YOLO11m` (3-seed, N=64) | 3 | +2.50 / -0.25 | +3.85 / -0.37 | +5.99 / -0.10 | +5.48 / -0.06 | +5.59 / -0.11 | +5.76 / -0.16 | +5.72 / -0.06 | **+5.52 / -0.07** | **+5.52 / -0.08** | **+6.12 / -0.02** |
| AntMoving `FCOS` R50 (s42, N=64) | 1 | +1.86 / +0.02 | +0.85 / -1.57 | +2.26 / +0.02 | +3.78 / -0.25 | +3.86 / -0.13 | +4.12 / -0.29 | +3.94 / -0.41 | **+4.10 / -0.22** | **+4.58 / -1.08** | **+3.71 / -0.15** |
| AntMoving `Faster R-CNN` R50 (s42, N=64) | 1 | +1.05 / -0.38 | +0.86 / -1.19 | +1.60 / -0.41 | +2.21 / -0.47 | +2.16 / -0.25 | +2.20 / -0.35 | +2.39 / -0.36 | **+2.12 / -0.25** | **+4.05 / -1.98** | **+1.41 / -0.56** |
| AntMoving `RT-DETR-L` (s42, N=64) | 1 | +0.56 / -0.42 | +1.38 / -0.80 | +2.18 / -0.50 | +1.88 / -0.31 | +2.21 / -0.41 | +1.98 / -0.50 | +1.67 / -1.17 | **+1.87 / -0.10** | **+2.98 / -0.79** | **+1.84 / -0.15** |
| AntMoving `RetinaNet` R50 (s42, N=64) | 1 | +1.06 / -0.20 | +0.93 / -1.37 | +0.65 / -0.12 | +0.76 / -0.03 | +1.00 / -0.10 | +1.03 / -0.21 | +1.23 / -0.25 | **+1.07 / -0.21** | **+1.13 / -0.29** | **+1.08 / -0.19** |
| TiROD `YOLO11n` Real High+Low (3-seed, N=128) | 6 | +0.88 / +0.37 | +1.04 / -0.75 | +2.32 / +0.30 | +2.65 / +0.14 | +2.71 / +0.07 | +2.67 / +0.03 | +2.83 / +0.01 | **+2.74 / +0.00** | **+3.08 / -0.59** | **+4.07 / +0.01** |
| TiROD `YOLO11n` All 6 Domains (3-seed, N=128) | 18 | +0.85 / +0.48 | +1.52 / -0.86 | +2.19 / +0.05 | +2.24 / -0.22 | +2.29 / -0.23 | +2.33 / -0.23 | +2.49 / -0.21 | **+2.30 / -0.22** | **+2.38 / -0.67** | **+2.74 / -0.00** |
| BDD100K `YOLO11n` Real 3 Domains (3-seed, N=128) | 9 | +0.63 / -0.25 | +0.40 / -0.96 | +0.36 / -0.20 | +0.40 / -0.15 | +0.38 / -0.16 | +0.47 / -0.16 | +0.42 / -0.19 | **+0.51 / -0.15** | **-0.01 / -0.61** | **+0.39 / -0.18** |
| BDD100K Cloud `YOLO11m` Real 3 Domains (3-seed, N=128) | 9 | +0.11 / -0.14 | -0.14 / -0.60 | +0.04 / -0.35 | +0.10 / -0.28 | +0.13 / -0.30 | +0.12 / -0.30 | +0.06 / -0.33 | **+0.19 / -0.28** | **-0.35 / -0.93** | **+0.13 / -0.31** |
| BDD100K `RT-DETR-L` Real 3 Domains (s43, N=128) | 3 | +0.05 / -0.12 | -0.09 / -0.61 | -0.24 / -0.31 | -0.11 / -0.32 | -0.70 / -1.05 | -0.66 / -2.23 | -1.07 / -3.08 | **-0.17 / -1.81** | **-0.91 / -1.42** | **-0.15 / -0.32** |
| **ALL Completed VISAGE v2.5 (Default N) — REAL** | 37 | +0.85 / -0.21 | +1.36 / -0.96 | +1.99 / -0.21 | +1.86 / -0.18 | +1.87 / -0.26 | +1.91 / -0.38 | +1.87 / -0.49 | **+1.94 / -0.31** | **+1.80 / -0.77** | **+2.23 / -0.24** |

### 5.2 Sample-Efficiency Scaling (`N_calib = 32 -> 64 -> 128 -> 256`)

| Slice | #Inst | `seq_a25` | `tent_n` | `t4_bn` | `sfdec_bn` | `lora_r2` | `lora_r4` | `lora_r8` | **`decoupled_r4`** | **`sf_no_anc` (SF)** | **`prog2r_budg`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BDD100K `yolo11n_s42` `venue_night` — **N=32** | 1 | +0.05 / -0.50 | +0.12 / -0.37 | +0.15 / -0.13 | +0.22 / -0.14 | +0.31 / -0.16 | +0.30 / -0.11 | +0.27 / -0.04 | **+0.32 / -0.05** | **+0.08 / -0.45** | **+0.30 / -0.18** |
| BDD100K `yolo11n_s42` `venue_night` — **N=64** | 1 | +0.08 / -0.48 | +0.03 / -0.98 | +0.21 / -0.20 | +0.32 / -0.10 | +0.30 / -0.09 | +0.34 / -0.08 | +0.44 / -0.13 | **+0.43 / -0.13** | **+0.19 / -0.76** | **+0.48 / -0.21** |
| BDD100K `yolo11n_s42` `venue_night` — **N=128** | 1 | +0.09 / -0.44 | -0.60 / -2.11 | +0.36 / -0.40 | +0.59 / -0.18 | +0.59 / -0.20 | +0.62 / -0.14 | +0.63 / -0.27 | **+0.61 / -0.27** | **+0.28 / -0.85** | **+0.61 / -0.39** |
| BDD100K `yolo11n_s42` `venue_night` — **N=256** | 1 | +0.09 / -0.47 | -2.03 / -3.89 | +0.32 / -0.36 | +0.45 / -0.20 | +0.50 / -0.29 | +0.52 / -0.23 | +0.63 / -0.28 | **+0.55 / -0.28** | **+0.34 / -0.90** | **+0.58 / -0.42** |
| BDD100K `yolo11n_s42` All 3 Real — **N=32** | 3 | +0.36 / -0.36 | +0.38 / -0.28 | +0.19 / -0.17 | +0.32 / -0.11 | +0.28 / -0.12 | +0.33 / -0.11 | +0.28 / -0.11 | **+0.34 / -0.08** | **+0.00 / -0.41** | **+0.09 / -0.15** |
| BDD100K `yolo11n_s42` All 3 Real — **N=64** | 3 | +0.35 / -0.33 | +0.41 / -0.71 | +0.31 / -0.17 | +0.12 / -0.14 | +0.20 / -0.13 | +0.35 / -0.08 | +0.41 / -0.09 | **+0.32 / -0.10** | **-0.07 / -0.62** | **+0.33 / -0.14** |
| BDD100K `yolo11n_s42` All 3 Real — **N=128** | 3 | +0.39 / -0.33 | +0.14 / -1.15 | +0.29 / -0.26 | +0.26 / -0.14 | +0.29 / -0.16 | +0.41 / -0.14 | +0.34 / -0.18 | **+0.45 / -0.16** | **-0.21 / -0.65** | **+0.42 / -0.23** |
| BDD100K `yolo11n_s42` All 3 Real — **N=256** | 3 | +0.38 / -0.34 | -0.35 / -1.75 | +0.32 / -0.25 | +0.22 / -0.14 | +0.23 / -0.21 | +0.25 / -0.17 | +0.22 / -0.20 | **+0.43 / -0.16** | **+0.02 / -0.64** | **+0.38 / -0.23** |
| TiROD `yolo11n_s42` Real (High+Low) — **N=32** | 2 | +0.92 / +0.17 | +0.97 / +0.02 | +1.95 / -0.05 | +4.46 / -0.55 | +4.77 / -0.55 | +4.93 / -0.50 | +5.12 / -0.61 | **+4.90 / -0.56** | **+5.14 / -0.26** | **+4.69 / -0.44** |
| TiROD `yolo11n_s42` Real (High+Low) — **N=64** | 2 | +1.07 / +0.18 | +1.38 / -0.42 | +2.09 / -0.20 | +4.66 / -0.72 | +4.78 / -0.70 | +4.69 / -0.93 | +4.64 / -0.94 | **+4.43 / -0.76** | **+4.88 / -1.09** | **+5.27 / -0.07** |
| TiROD `yolo11n_s42` Real (High+Low) — **N=128** | 2 | +0.84 / +0.27 | +0.97 / -1.30 | +1.93 / +0.05 | +3.46 / -0.37 | +3.55 / -0.36 | +3.70 / -0.36 | +3.89 / -0.28 | **+3.88 / -0.31** | **+4.58 / -1.18** | **+5.27 / -0.12** |
| TiROD `yolo11n_s42` Real (High+Low) — **N=256** | 2 | +0.81 / +0.27 | +0.12 / -2.23 | +1.52 / +0.14 | +3.50 / -0.13 | +3.21 / -0.13 | +3.38 / -0.26 | +3.42 / -0.46 | **+2.89 / -0.18** | **+3.28 / -0.89** | **+4.90 / +0.02** |

### 5.3 VISAGE v2.5 Safety, Worst-Class & Source-Access Summary (`49` Default-N Instances)

| Method | #Inst | Mean `d_tgt` | Mean `d_src` | `worst_cls` (mean / min) | Neg (`<-0.1`) | Src Viol (`<-1.0`) | Source Access (Off/On) | Deploy |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `seq_mixnorm_a025` | 49 | +0.847 | -0.031 | -0.75 / -5.58 | 8/49 (16.3%) | 2/49 (4.1%) | No / 0 | 1.0x |
| `tent_n` | 49 | +1.456 | -0.948 | -1.37 / -11.80 | 14/49 (28.6%) | 22/49 (44.9%) | No / 0 | 1.0x |
| `v25_t4_bn` | 49 | +2.024 | -0.181 | -0.49 / -3.11 | 8/49 (16.3%) | 1/49 (2.0%) | Yes / 64 | 1.0x |
| `v25_sfdec_bn` | 49 | +1.903 | -0.235 | -0.60 / -6.42 | 7/49 (14.3%) | 1/49 (2.0%) | No / 64 | 1.0x |
| `v25_sfdec_lora_r2` | 49 | +1.919 | -0.291 | -0.61 / -6.48 | 11/49 (22.4%) | 1/49 (2.0%) | No / 64 | 1.0x |
| `v25_sfdec_lora_r4` | 49 | +1.971 | -0.377 | -0.59 / -6.37 | 9/49 (18.4%) | 2/49 (4.1%) | No / 64 | 1.0x |
| `v25_sfdec_lora_r8` | 49 | +1.979 | -0.450 | -0.68 / -6.25 | 8/49 (16.3%) | 4/49 (8.2%) | No / 64 | 1.0x |
| `v25_decoupled_lora_r4` | 49 | +1.976 | -0.318 | -0.48 / -5.36 | 6/49 (12.2%) | 1/49 (2.0%) | No / 64 | 1.0x |
| `v25_sf_no_anchor_lora` | 49 | +1.861 | -0.752 | -1.04 / -6.31 | 13/49 (26.5%) | 16/49 (32.7%) | No / 0 | 1.0x |
| `v25_budgeted_prog2r_lora` | 49 | +2.188 | -0.183 | -0.49 / -3.91 | 6/49 (12.2%) | 2/49 (4.1%) | No / 64+32val | 1.0x |

