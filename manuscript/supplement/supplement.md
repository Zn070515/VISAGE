# Supplementary Material: When Should a Frozen Object Detector Adapt? Photometric Consistency and Constrained Output Feedback under Domain Shift

**Repository Commit Lock:** `1c0690b57f5bd39d97798aa4f45950345972ffbc`  
**Scope Note:** All tables below are self-contained verification matrices compiled directly from the frozen repository reports (`reports/*.md`), `manuscript/data/verified_report_data.json`, and executable scripts (`src/visage/`, `scripts/`) so reviewers can audit every main-text claim without executing external code. Desktop raw-artifact SHA-256 reconciliation and real Fig. 2(a) rendering are automated via `manuscript/scripts/audit_desktop_raw.py` and `manuscript/scripts/render_fig2a_desktop.py`.

---

## S1. Complete Sampling Grid, Horizon Extensions (20/40/80 Epochs), and Workstation Throughput

### S1.1 Pre-Resampling Scalar Budgets (`src/visage/sampling.py`)

All five AntMoving conditions emit an identical $3\times 160\times 160$ `float32` tensor normalized by `/255.0`. Only the pre-resampling luma/chroma grid sizes vary (implying zero FLOPs or edge-latency savings):
- `rgb_full`: RGB `(160, 160, 160)` -> `76,800` samples.
- `ycc_full`: YCrCb `(160, 160, 160)` -> `76,800` samples.
- `luma75`: YCrCb `(160, 126, 126)` -> `57,352` samples.
- `balanced75`: YCrCb `(139, 139, 139)` -> `57,963` samples.
- `chroma75`: YCrCb `(80, 160, 160)` -> `57,600` samples.

### S1.2 Full Multi-Seed AntMoving Grid (20 & 40 Epochs: 10 Seeds `42-51`; 80 Epochs: 5 Seeds `42-46`)

| Condition | 20 ep `val` | 20 ep `id_test` | 20 ep `venue` (10s) | 40 ep `venue` (10s) | `40 - 20` Paired (pp) | 80 ep `venue` (5s) | `80 - 40` Paired (5s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rgb_full` | 56.96 +/- 0.45 | 59.07 +/- 0.58 | 29.06 +/- 3.09 | 32.69 +/- 2.11 | +3.63 +/- 2.72 | 33.57 +/- 1.52 | +0.56 +/- 3.99 |
| `ycc_full` | 56.63 +/- 0.61 | 58.76 +/- 0.48 | 27.62 +/- 2.60 | 30.94 +/- 2.92 | +3.32 +/- 2.94 | --- | --- |
| `luma75` | 56.85 +/- 0.45 | 59.17 +/- 0.61 | 27.58 +/- 3.13 | 31.44 +/- 4.74 | +3.87 +/- 4.45 | 30.15 +/- 5.12 | -1.34 +/- 5.60 |
| `balanced75` | 56.99 +/- 0.40 | 59.13 +/- 0.47 | 29.53 +/- 3.90 | 30.27 +/- 3.47 | +0.74 +/- 3.37 | 30.21 +/- 5.52 | +1.43 +/- 4.67 |
| `chroma75` | 56.72 +/- 0.31 | 59.15 +/- 0.28 | 26.80 +/- 3.56 | 28.44 +/- 3.13 | +1.63 +/- 1.71 | 28.28 +/- 4.04 | +1.05 +/- 1.82 |

Paired `chroma75 - luma75` on `venue_exploratory`: 20 ep `-0.77 +/- 5.48 pp` (`5/10` positive; seed-42 2,000-rep group bootstrap `+0.97 pp`, 95% CI `[-0.72, +2.57]`); 40 ep `-3.00 +/- 5.03 pp` (`3/10` positive); 80 ep `-1.87 +/- 4.48 pp` (`3/5` positive). Across all 20/40/80-epoch scratch runs, `bear_white` mean AP stays `<= 0.23%`.

### S1.3 Photometric Augmentation x Sampling Interaction (50 Runs, 5 Seeds `42-46`, 20 ep Scratch)

Training-time `brightness` ($U[0.6, 1.4]$) lifts `venue` AP across all five conditions (`rgb_full`: `+11.73`, `ycc_full`: `+9.02`, `luma75`: `+10.21`, `balanced75`: `+8.24`, `chroma75`: `+12.76 pp`); `combined` lifts all five by `+9.17` to `+13.02 pp` (`chroma75`: `+13.02 pp`) and partially lifts `bear_white` to `3.27%-5.56%`. On COCO-pretrained `rgb_full` (5 seeds, full 1,124 `venue`), `brightness` reaches `64.49 +/- 1.55%` (`+7.29 +/- 1.26 pp`, `5/5` positive) and `combined` reaches `63.50 +/- 1.12%` (`bear_white` `51.71 +/- 1.23%`) with zero ID loss.

### S1.4 Training Hyperparameters & Workstation Throughput (Infrastructure Only)

All models use explicit-tensor YOLO11n (or YOLOv8n) via `scripts/train_pilot.py`: SGD (`lr0=0.01`, `lrf=0.01`, momentum `0.937`, weight decay `5e-4`, 3-epoch warmup, linear decay), batch `64`, `hflip=0.5`, FP32, deterministic cuDNN, COCOeval `maxDets=300`, custom size bins `<8px / 8-16px / 16-32px / >32px`. On an RTX 4090 / Ryzen 9 9950X workstation (`reports/THROUGHPUT_BENCHMARK.md`), 4 concurrent 20-epoch $R=160$ runs achieved ~72 runs/hour (training infrastructure benchmark only; not an edge/MCU latency claim).

---

## S2. Controlled Degradation, Resolution, 81-Layer & Calibration-Size Sweeps, and TiROD Lineage Audit

### S2.1 Controlled Degradation & Pre-NMS Probe (`val`, `rgb_full` s42)

- `none`: AP `57.33%` (`bear_white` `60.8%`, `raw IoU>=0.5` `96.3%`, `score_med` `0.844`).
- `brightness x0.5`: AP `38.52%` (`bear_white` `25.0%`, `raw IoU>=0.5` `94.7%`, `score_med` `0.0098`, `cond frac>=0.25` `13.9%`).
- `brightness x0.35`: AP `19.49%` (`bear_white` `0.0%`, `raw IoU>=0.5` `85.3%`, `score_med` `1.2e-4`, `cond frac>=0.25` `0.0%`).
- `contrast x0.5` / `saturation x0.5`: `bear_white` raw `score_med` stays `0.733 / 0.759` (no collapse); Gaussian blur $\sigma=0.5\text{--}1.5$: essentially no-op (`57.42%-57.49%`).

### S2.2 Input Resolution Sweep (`rgb_full` Scratch s42, 20 ep)

- `R=128`: `id_test` `54.70%`, `venue` `19.52%`, `bear_white` `0.000`.
- `R=160`: `id_test` `57.94%`, `venue` `29.64%`, `bear_white` `0.000`.
- `R=224`: `id_test` `61.85%`, `venue` `32.16%`, `bear_white` `0.000` (`91.1%` final IoU `< 0.1`).
- `R=320`: `id_test` `64.01%`, `venue` `33.53%`, `bear_white` `0.000` (`97.2%` final IoU `< 0.1`).

### S2.3 Full 81-Layer BN Scan, Calibration-Size Saturation, and YOLOv8n Sensitivity

- **81-layer single-BN scan (s42, fixed-606 eval):** Pretrained top layers are `model.2.cv1.bn` (`66.80%`), `model.1.bn` (`65.78%`), `model.2.cv2.bn` (`64.52%`), `model.3.bn` (`63.70%`), and `model.0.bn` (`61.41%`); scratch global best is `model.0.bn` (`45.54%`).
- **5-seed validated single layers (fixed-606, $N=128$):** Pretrained `model.2.cv1.bn` `+6.97 pp` (`id -1.27`), `model.1.bn` `+7.05 pp` (`id -2.22`), `model.0.bn` `-1.46 pp` (`id -3.81`).
- **Group-stratified small-sample stability (pretrained s42, 10 draws):** At $N=8$ distinct groups, `model1_exact` achieves `66 +/- 0%` `venue` / `55 +/- 0%` `white` with `0/10` failures ($N=8\text{..}518$ differ by `< 0.2 pp` across $\alpha$).
- **BDD100K $N\in\{8,32,128\}$ saturation (`venue_night` 9-cls $\Delta$ pp):** `none` `m1` $\alpha=1.0$ gives `-0.29 / -0.37 / -0.35 pp`; `bright` `m1` $\alpha=1.0$ gives `-0.38 / -0.48 / -0.43 pp`, confirming structural confounder bias rather than small-sample variance.
- **YOLOv8n 5-seed BN layer sensitivity (AntMoving, $N=128$):** Baseline `61.70 +/- 1.24%` (`id 62.13%`); `model.1.bn` `+3.56 pp` (`id -1.84`), `model.0.bn` `+2.22 pp` (`id -5.23`), `early_exact` (13 BN) `+4.10 pp` (`id -5.82`).

### S2.4 TiROD `r3` Class Support, 40-Epoch Control, and Weather-Lineage Contrasts (640, 5 Seeds)

- Domain 5 contains 3 classes (`ball`, `bucket`, untrained `gardening tool` with 0 training boxes). `id_test` has only 11 `bucket` boxes (AP `2.99 +/- 4.15%`), causing shared 2-class `venue_high` (`24.75%`) to exceed `id_test` (`14.31%`).
- 40-epoch convergence control (`40 - 20 ep` baseline): `venue_high` `-1.89 +/- 5.48 pp`, `id_test` `-2.10 +/- 1.66 pp`, ruling out under-training as the cause of TiROD BN negative transfer.
- Same-lineage weather contrasts (identical GT frames): `High_Fog - High = -5.38 +/- 3.45`, `High_Rain - High = -15.15 +/- 3.20`, `Low_Fog - Low = -1.67 +/- 2.15`, `Low_Rain - Low = -5.66 +/- 2.35`, `Low - High = -5.03 +/- 3.54 pp`.

---

## S3. Photometric Response Geometry, P0 Bootstrap Contrasts, and Exp 1-3 Complete Matrices

### S3.1 Gate 0 Scale-Invariant Metric & Regularization Audit ($N=32$ Held-Out Source Recovery, Mean $L_2$ Error)

| Estimator (5-Axis) | AntMoving | TiROD | BDD `none` | BDD `bright` |
|---|---:|---:|---:|---:|
| `joint_fisher_ols` ($\lambda=0$, no $B$) | 0.228 +/- 0.035 | 0.663 +/- 0.290 | 0.642 +/- 0.284 | 0.690 +/- 0.320 |
| `joint_fisher_obl` ($\lambda=0$, unreg.) | 0.227 +/- 0.106 | 0.620 +/- 0.315 | 0.690 +/- 0.285 | 0.785 +/- 0.346 |
| `joint_fisher_obl` ($\lambda_{\mathrm{rel}}=0.05$) | 0.166 +/- 0.091 | 0.294 +/- 0.067 | 0.241 +/- 0.076 | 0.256 +/- 0.074 |
| `joint_fisher_ortho` ($\lambda_{\mathrm{rel}}=0.05$) | 0.163 +/- 0.066 | 0.255 +/- 0.080 | 0.206 +/- 0.091 | 0.225 +/- 0.088 |
| `joint_euclidean_obl` ($\lambda_{\mathrm{rel}}=0.05$) | 0.174 +/- 0.103 | 0.305 +/- 0.062 | 0.240 +/- 0.074 | 0.249 +/- 0.074 |
| `joint_zscore_obl` ($\lambda_{\mathrm{rel}}=0.05$) | 0.147 +/- 0.075 | 0.282 +/- 0.070 | 0.234 +/- 0.077 | 0.256 +/- 0.071 |

### S3.2 P0 3-Seed Paired Group-Bootstrap Contrasts (2,000 Replicates, Dual-Layer 3-Axis PR-BN v2, pp)

| Regime | Oblique - Orthogonal Target [95% CI] | Oblique - Orthogonal Source [95% CI] | PR-BN - Matched-Norm Target [95% CI] |
|---|---:|---:|---:|
| AntMoving `venue` | +4.43 [+2.60, +5.72]$^\dagger$ | +2.06 [+1.59, +2.44]$^\dagger$ | -0.93 [-1.31, -0.65]$^\dagger$ |
| TiROD `venue_high` | +2.57 [+1.52, +3.50]$^\dagger$ | +1.16 [+0.36, +1.89]$^\dagger$ | +1.05 [+0.24, +1.60]$^\dagger$ |
| TiROD `venue_low` | -0.36 [-4.16, +2.91] | +0.46 [-0.55, +1.54] | -3.95 [-6.94, -1.06]$^\dagger$ |
| BDD `none synth_055` | +0.19 [+0.10, +0.27]$^\dagger$ | +0.83 [+0.74, +0.93]$^\dagger$ | -0.02 [-0.06, +0.04] |
| BDD `none venue_night` | +0.26 [+0.15, +0.37]$^\dagger$ | +0.43 [+0.37, +0.49]$^\dagger$ | +0.13 [-0.04, +0.34] |
| BDD `bright synth_055` | +0.23 [+0.16, +0.29]$^\dagger$ | +0.53 [+0.47, +0.61]$^\dagger$ | +0.04 [-0.01, +0.08] |
| BDD `bright venue_night` | +0.38 [+0.26, +0.51]$^\dagger$ | +0.29 [+0.23, +0.35]$^\dagger$ | -0.01 [-0.16, +0.19] |

$^\dagger$ denotes 95% paired group-bootstrap CI excludes zero.

### S3.3 Exp 1-3 Complete 7-Regime Stop-Gate Falsification Matrices (Seed 42, Target $\Delta\mathrm{AP}_{50:95}$ vs. `keep`, pp)

| Regime | Exp 1 `m1_std` / `glob` / `2D_CFAR` / `norm` | Exp 2 `glob` / `gt_fg` / `trim` / `clut` | Exp 3 `m1+m2` `purity` / `match` / `inv` |
|---|---:|---:|---:|
| AntMoving | +7.36 / +7.37 / +6.06 / +1.22 | +7.80 / +7.47 / -7.72 / -10.96 | +5.70 / +7.46 / +7.93 |
| TiROD High | -3.12 / -3.12 / -3.31 / -5.22 | -2.39 / -3.72 / -2.80 / -2.72 | -4.37 / -2.49 / -0.01 |
| TiROD Low | +1.25 / +1.13 / +0.96 / -14.82 | +1.22 / +2.16 / +1.37 / +0.46 | -2.35 / +1.81 / +2.39 |
| BDD `none s055` | +0.35 / +0.35 / -2.84 / -12.55 | +0.32 / -0.25 / +0.39 / +0.46 | +0.04 / +0.38 / +0.29 |
| BDD `none night` | -0.40 / -0.40 / -2.38 / -8.26 | -0.46 / -0.97 / -1.93 / -1.16 | +0.00 / -0.15 / -0.24 |
| BDD `bright s055` | +0.04 / +0.04 / -3.44 / -13.73 | +0.09 / -0.57 / +0.01 / +0.06 | -0.25 / +0.15 / +0.15 |
| BDD `bright night` | -0.23 / -0.24 / -2.81 / -8.88 | -0.22 / -0.61 / -1.00 / -0.65 | -0.18 / -0.02 / -0.07 |

---

## S4. POFA-v1 Proxy Correlations, Suite C Details, 2,000-Rep Bootstrap CIs, and Reproducibility

### S4.1 Exp 4 Mean Per-Instance Rank Correlations (11 Actions x 21 Development Instances)

| Label-Free Observable | Spearman $\rho$ ($\Delta\mathrm{tgt}$) | Kendall $\tau$ ($\Delta\mathrm{tgt}$) | Spearman $\rho$ ($\Delta\mathrm{src}$) | Spearman $\rho$ (`wc`) |
|---|---:|---:|---:|---:|
| `uncond_score_delta` (all base >=0.10, unmatched -> 0) | +0.614 | +0.513 | +0.493 | +0.512 |
| `matched_score_delta` (matched-only baseline boxes) | +0.315 | +0.266 | -0.146 | -0.037 |
| `src_ret_025` (unlabeled source retention @0.25) | +0.328 | +0.283 | +0.918 | +0.740 |
| `tgt_ret_010` (target retention @0.10) | +0.309 | +0.270 | +0.928 | +0.737 |
| `tgt_ret_eff` (low-support-safe target retention) | +0.305 | +0.269 | +0.874 | +0.700 |
| `hflip_f1_gain` (HFlip equivariance F1 gain) | +0.319 | +0.266 | +0.413 | +0.390 |
| `hflip_tp_gain_smooth` | +0.296 | +0.233 | -0.079 | -0.007 |
| `snr_exp_ratio` (`det25 / det05`) | +0.183 | +0.120 | +0.225 | +0.269 |
| `fisher_norm` (Fisher perturbation norm) | -0.288 | -0.248 | -0.921 | -0.727 |

### S4.2 Suite C Per-Regime Behavior on BDD100K Unseen Extension (24 Instances, 3-Seed Mean `dtgt / dsrc`, pp)

| Regime | POFA-v1 (Chosen Actions) | `phys_only_a050` | `n64_a025` | `n64_a050` | `n64_std_bn` |
|---|---|---:|---:|---:|---:|
| `none` / `day_rainy` | +0.00 / +0.00 (`keep x3`) | +0.00 / +0.00 | +0.12 / -0.05 | +0.14 / -0.14 | -0.15 / -0.70 |
| `bright` / `day_rainy` | +0.00 / +0.00 (`keep x3`) | +0.00 / +0.00 | -0.37 / -0.09 | -0.51 / -0.23 | -1.23 / -0.90 |
| `none` / `night_rainy` | +0.00 / +0.00 (`keep x3`) | +0.00 / +0.00 | +0.85 / -0.22 | +0.69 / -0.73 | -0.94 / -2.80 |
| `bright` / `night_rainy` | +0.00 / +0.00 (`keep x3`) | +0.00 / +0.00 | +0.16 / -0.19 | +0.14 / -0.59 | -1.08 / -2.06 |
| `none` / `dark035_warm` | +1.13 / -0.38 (`a025 x3`) | +1.60 / -1.28 | +1.12 / -0.37 | +1.61 / -1.25 | +0.25 / -5.87 |
| `bright` / `dark035_warm` | +0.73 / -0.41 (`prbn, a025, prbn`) | +0.66 / -0.91 | +0.58 / -0.25 | +0.67 / -0.90 | -0.55 / -3.78 |
| `none` / `dark055_blur_noise` | +0.09 / -0.08 (`a025, keep, keep`) | +0.40 / -0.90 | +0.34 / -0.21 | +0.41 / -0.90 | -0.09 / -3.64 |
| `bright` / `dark055_blur_noise` | +0.26 / -0.11 (`a025, keep, a025`) | +0.54 / -0.80 | +0.43 / -0.18 | +0.55 / -0.81 | -0.04 / -3.24 |

### S4.3 Exact 2,000-Replicate Paired Group-Bootstrap CIs on Original 7 Regimes (POFA-v1 vs. $N=32$ Comparators, 3-Seed Mean, pp)

| Regime (`n_tgt / n_src` grp) | POFA - `keep` (Tgt / Src) | POFA - `std_bn` (Tgt / Src) | POFA - `a050` (Tgt / Src) | POFA - `a025` (Tgt / Src) | POFA - `prbn_3ax` (Tgt / Src) |
|---|---|---|---|---|---|
| AntMoving (121 / 302) | +7.16 [+6.17,+8.18]$^\dagger$ / -1.26 [-1.59,-0.79]$^\dagger$ | +0.73 [-0.43,+1.47] / +6.85 [+5.75,+7.47]$^\dagger$ | +0.09 [-0.11,+0.27] / -0.04 [-0.13,+0.08] | +2.47 [+2.19,+2.95]$^\dagger$ / -0.99 [-1.26,-0.66]$^\dagger$ | +0.83 [+0.51,+1.16]$^\dagger$ / +0.39 [+0.05,+0.60]$^\dagger$ |
| TiROD High (9 / 15) | +0.00 [0,0] / +0.00 [0,0] | +4.03 [+1.57,+7.08]$^\dagger$ / +9.49 [+7.34,+12.38]$^\dagger$ | +3.24 [+2.09,+4.65]$^\dagger$ / +2.30 [+1.43,+3.29]$^\dagger$ | +1.82 [+1.20,+2.61]$^\dagger$ / +0.30 [-0.30,+0.99] | +0.66 [+0.31,+1.38]$^\dagger$ / +0.34 [-0.41,+1.03] |
| TiROD Low (7 / 15) | +0.00 [0,0] / +0.00 [0,0] | +0.43 [-3.58,+2.44] / +18.17 [+14.28,+23.01]$^\dagger$ | -3.65 [-6.07,-1.88]$^\dagger$ / +4.39 [+2.93,+5.65]$^\dagger$ | -3.02 [-4.23,-1.90]$^\dagger$ / +0.79 [+0.06,+1.30]$^\dagger$ | +0.47 [-1.38,+2.55] / +0.19 [-0.96,+1.23] |
| BDD `none s055` (3451) | +0.32 [+0.25,+0.39]$^\dagger$ / -0.27 [-0.35,-0.19]$^\dagger$ | +0.46 [+0.32,+0.60]$^\dagger$ / +1.66 [+1.53,+1.84]$^\dagger$ | -0.06 [-0.10,-0.00]$^\dagger$ / +0.22 [+0.18,+0.28]$^\dagger$ | +0.03 [-0.00,+0.05] / -0.13 [-0.16,-0.09]$^\dagger$ | -0.04 [-0.10,+0.01] / +0.20 [+0.14,+0.27]$^\dagger$ |
| BDD `none night` (2349) | +0.00 [0,0] / +0.00 [0,0] | +1.89 [+1.56,+2.25]$^\dagger$ / +3.22 [+2.98,+3.50]$^\dagger$ | +0.23 [+0.00,+0.46]$^\dagger$ / +0.85 [+0.72,+1.02]$^\dagger$ | -0.11 [-0.24,+0.04] / +0.27 [+0.19,+0.36]$^\dagger$ | +0.03 [-0.15,+0.21] / +0.88 [+0.75,+1.02]$^\dagger$ |
| BDD `bright s055` (3451) | +0.13 [+0.06,+0.20]$^\dagger$ / -0.24 [-0.33,-0.18]$^\dagger$ | +0.49 [+0.39,+0.59]$^\dagger$ / +0.98 [+0.87,+1.09]$^\dagger$ | +0.05 [+0.01,+0.10]$^\dagger$ / +0.12 [+0.08,+0.16]$^\dagger$ | +0.03 [-0.02,+0.08] / -0.12 [-0.17,-0.07]$^\dagger$ | +0.00 [0,0] / +0.00 [0,0] |
| BDD `bright night` (2349) | +0.00 [0,0] / +0.00 [0,0] | +1.61 [+1.27,+1.98]$^\dagger$ / +2.23 [+2.03,+2.47]$^\dagger$ | +0.32 [+0.09,+0.57]$^\dagger$ / +0.65 [+0.53,+0.78]$^\dagger$ | -0.02 [-0.15,+0.16] / +0.21 [+0.14,+0.29]$^\dagger$ | +0.26 [+0.09,+0.41]$^\dagger$ / +0.45 [+0.36,+0.55]$^\dagger$ |

Exact fast COCOeval parity error vs. `pycocotools.COCOeval`: `<= 2.22e-16` across all 378 evaluated model-view pairs. $^\dagger$ denotes 95% paired group-bootstrap CI excludes zero (valid for $N=32$ development contrasts only, not extrapolated to $N=64$ extension aggregates).

### S4.4 Reproducibility & Desktop Raw-Artifact Verification Commands

```bash
# 1. Regenerate all tables, vector figures, and LaTeX sources
python manuscript/scripts/build_tables.py
python manuscript/scripts/generate_figures.py
python manuscript/scripts/assemble_manuscript.py
python manuscript/scripts/build_supplement_pdf.py

# 2. Desktop raw-artifact numerical acceptance verifier (strict mode)
python manuscript/scripts/audit_desktop_raw.py --strict --out manuscript/data/desktop_raw_audit.json

# 3. Desktop real Fig. 2(a) counterfactual sample renderer (exact intervene_ctrl)
python manuscript/scripts/render_fig2a_desktop.py
python manuscript/scripts/generate_figures.py
```
