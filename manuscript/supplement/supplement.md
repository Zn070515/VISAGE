# Supplementary Material: When Should a Frozen Object Detector Adapt? Photometric Consistency and Constrained Output Feedback under Domain Shift

**Repository Commit Lock:** `1c0690b57f5bd39d97798aa4f45950345972ffbc`  
**Scope Note:** All tables below are self-contained verification matrices compiled directly from the frozen repository reports (`reports/*.md`), `manuscript/data/verified_report_data.json`, executable scripts (`src/visage/`, `scripts/`), and verified RTX 4090 desktop closure artifacts (`desktop_raw_audit.json`, `desktop_runtime_profile.json`, `bdd_suite_c_bootstrap_2000.json`, `exp5_dua_baseline_results.json`, and `fig2a_provenance.json`) so reviewers can audit every main-text claim end-to-end.

---

## S0. Academic Name to Repository Code-Key Traceability Map

To maintain clean journal prose while keeping 100% traceability to executable scripts and JSON artifacts, the table below maps every main-text policy, action, and stage label to its exact repository key (note: executable `POFA_V1_CFG` enforces `sret_min = 0.92`, superseding an outdated `0.90` header comment in `scripts/exp5_blind_validation.py`).

| Main-Text Label | Repository / JSON Code Key | Primary Script Anchor |
|---|---|---|
| POFA-v1 | `pofa_v1` (`POFA_V1_CFG`) | `scripts/exp5_blind_validation.py` |
| PhysGate-0.25 / PhysGate-0.50 | `phys_only_a025` / `phys_only_a050` | `manuscript/scripts/audit_desktop_raw.py` / `exp5_blind_validation.py` |
| OutputOnly | `out_only_uncond` | `scripts/exp5_blind_validation.py` |
| PhysGate+Score / PhysGate+Ret | `posthoc_phys_score_only` / `posthoc_phys_ret_only` | `manuscript/scripts/audit_desktop_raw.py` |
| DUA-N64 | `dua_n64` (`ALL_BLIND_41`, `D_dev21_orig7`) | `manuscript/scripts/exp5_dua_baseline.py` |
| Fixed-0.25 / Fixed-0.50 | `n64_a025` / `n64_a050` | `scripts/exp5_blind_validation.py` |
| Fixed-SeqBN / Fixed-PRBN / Fixed-StdBN | `n64_std_seq` / `n64_prbn_3ax` / `n64_std_bn` | `scripts/exp5_blind_validation.py` |
| Action pool $\mathcal{A}_5$: Keep, Interp-0.25, Interp-0.50, SeqBN, PRBN-3ax | `keep`, `m1_m2_interp_a025`, `m1_m2_interp_a050`, `m1_m2_std_seq`, `m1_m2_prbn_3ax_obl` | `scripts/exp4_output_feedback.py` / `exp5_blind_validation.py` |
| Counterfactual mask transform (`bg_gray` etc.) | `intervene_ctrl` | `scripts/fg_bg_mask_controls.py` |
| Stage-1 arithmetic-variance BN interp. | `bn_interpolation.py` | `scripts/bn_interpolation.py` |
| Parameter-recovery / downstream benchmarks | `Gate 0` (`prbn_gate0.py`) / `P0` (`prbn_v2_confirm.py`) | `scripts/prbn_gate0.py`, `scripts/prbn_v2_confirm.py` |
| Three structured-operator ablations | `Exp 1` (logit/CFAR), `Exp 2` (fg BN), `Exp 3` (purity) | `scripts/bc_gate0_probes.py` |
| Development LODO / Frozen Extension | `Exp 4` (`exp4_output_feedback.py`) / `Exp 5` (`Suites A-D`) | `scripts/exp4_output_feedback.py`, `scripts/exp5_blind_validation.py` |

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

### S1.4 Training Hyperparameters, Split/Pretraining Audit, & Workstation Throughput

All models use explicit-tensor YOLO11n (or YOLOv8n) via `scripts/train_pilot.py`: SGD (`lr0=0.01`, `lrf=0.01`, momentum `0.937`, weight decay `5e-4`, 3-epoch warmup, linear decay), batch `64`, `hflip=0.5`, FP32, deterministic cuDNN, COCOeval `maxDets=300`, custom size bins `<8px / 8-16px / 16-32px / >32px`. For COCO-pretrained YOLO11n models, `448/499` backbone, neck, and box-regression tensors are loaded from COCO weights while the `51` class-head tensors are randomly reinitialized.

**Data-split integrity audit:**
- *AntMoving*: Relative to the `7,032`-image raw archive, `174` non-primary images (`172` quarantined cross-domain weak-edge frames and `2` invalid frames) are excluded, leaving `6,858` primary images across `train` (`4,027`), `val` (`849`), `id_test` (`858`), and `venue` (`1,124`) with zero duplicate or cross-split image IDs.
- *BDD100K*: Across the complete `70k/10k` official BDD100K splits, only one raw 8-hex clip prefix (`fe189115`) overlaps; split-level auditing confirms it appears exclusively in `id_test` (`4` frames), establishing zero raw-prefix leakage between any training/calibration split (`train`, `val`, `calib_day`, `calib_night`, after excluding `908` official-train night frames overlapping assigned daytime prefixes) and either official validation split (`id_test`, `venue_night`). Within the official validation set, `209` raw prefixes are shared between `id_test` and `venue_night` and retained intact to preserve standard benchmark definitions.

On an RTX 4090 / Ryzen 9 9950X workstation (`reports/THROUGHPUT_BENCHMARK.md`), 4 concurrent 20-epoch $R=160$ runs achieved ~72 runs/hour (training infrastructure benchmark only; not an edge/MCU latency claim).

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

### S4.4 Verified Desktop Raw Audit (Scope-Distinguished), Stage-1/2 Split, Conditional Pareto Frontier, and Safe-Oracle Regret

Automated raw-artifact reconciliation (`audit_desktop_raw.py --strict` -> `desktop_raw_audit.json`) audited 21/21 prior repository artifacts (`PASS=144, FAIL=0, MISSING=0`, covering Exp 4/5 reconciliation and split integrity), complemented by local closure verification (`audit_desktop_raw.py --verify-closure`: `PASS=64, FAIL=0, MISSING=0`) covering LF-canonical SHA-256 digests, raw 62-instance `DUA-N64` re-aggregation, BDD bootstrap CIs, RTX 4090 runtime, Fig. 2(a) provenance, and compiled `main.pdf` text integrity. Data-split reconciliation resolves AntMoving's 174 archive exclusions (`172 quarantined_cross_domain_weak_edge` + `2 excluded_invalid`, 0 duplicate/cross-split IDs) and, combined with `prepare_bdd100k.py`'s full 70k/10k official split audit (1 shared prefix `fe189115`), confirms `fe189115` appears exclusively in `id_test` (`4` frames, 0 overlap with `train`/`val`/`calib_day`/`calib_night`) while official `id_test` and `venue_night` share `209` raw 8-hex prefixes (disclosed benchmark correlation, zero training leakage).

- **Exact Stage-1 vs. Stage-2 abstention split:** Dev 21 = `9` active (`42.9%`), `12` Stage-1 early exits (`57.1%`), `0` Stage-2 abstentions. Blind 41 = `14` active (`34.1%`), `24` Stage-1 early exits (`58.5%`), `3` Stage-2 feedback abstentions (`7.3%`, all on BDD100K `synth_dark055_blur_noise`).
- **Stage-1 physics-gate confusion vs. offline Safe-Oracle positive indicator $Y_i$ (base prevalence `51/62`):** `100%` precision (`26/26`: `9/9` dev, `17/17` blind, `0` false passes—meaning at least one safe positive candidate exists in $\mathcal{A}_5$, not that the chosen action is guaranteed safe), `100%` specificity (`11/11` true negatives rejected), and conservative recall (`51.0%` overall `26/51`; `48.6%` blind `17/35`).
- **Safe-Oracle taxonomy, missed opportunities (`21/27 = 77.8%` of Blind-41 abstentions), & per-suite safe-subset regret:** Dev 21 (`n=20` safe, `1` unsafe `antmoving_s44`): `8` captured, `7` missed, `5` correct abstentions, `1` unsafe, `0` unproductive; mean safe-subset regret `0.4853 pp` (`max 5.157 pp`). Blind 41 (`n=39` safe, `2` unsafe YOLOv8n `s43`/`s46`): `12` captured, `21` missed (`18` Stage-1 + `3` Stage-2), `6` correct abstentions, `2` unsafe, `0` unproductive; mean safe-subset regret `0.7954 pp` (`max 5.251 pp`). Per-suite Blind-41 breakdown: **TiROD** (`11` missed, `1` correct, regret `1.842 pp`), **BDD100K** (`9` captured, `10` missed, `5` correct, regret `0.300 pp`), **AntMoving YOLOv8n** (`3` captured, `0` missed, `2` unsafe, safe regret `0.572 pp`).
- **Stage-2 incremental target AP over post-hoc `phys_only_a025` (Blind 41):** Net `+0.095 pp` mean (`+3.887 pp`-sum) originates **100% from private AntMoving YOLOv8n** (`+3.774` vs. `+2.823 pp` = `+0.951 pp` mean / `+4.753 pp`-sum over 5 instances), vs. `0.000 pp` on TiROD (`12` inst.) and `-0.036 pp` (`+0.276` vs. `+0.312 pp` = `-0.866 pp`-sum) on public BDD100K (`24` inst.).

| Conditional Stage-1 Passed Subset | Dev ($n=9$): `ΔTgt / ΔSrc / wc` | Dev Neg / Viol | Blind ($n=17$): `ΔTgt / ΔSrc / wc` | Blind Neg / Viol |
|---|---:|---:|---:|---:|
| `phys_only_a025` | +1.693 / -0.178 / +0.047 | 0/9 / 0 | +1.271 / -0.224 / -0.069 | 0/17 / 0 |
| **Frozen POFA-v1** | **+2.538 / -0.589 / +0.033** | **0/9 / 1** | **+1.500 / -0.535 / -0.180** | **0/17 / 2** |
| `phys_only_a050` | +2.510 / -0.688 / +0.073 | 0/9 / 0 | +1.762 / -0.977 / -0.436 | 0/17 / 1 |
| `posthoc_phys_score_only` | +2.631 / -0.794 / +0.223 | 0/9 / 1 | +1.605 / -0.608 / -0.165 | 0/17 / 2 |
| `posthoc_phys_ret_only` | +2.490 / -1.033 / -0.101 | 1/9 / 2 | +1.522 / -0.830 / -0.508 | 2/17 / 6 |

On the `8` blind disagreements with `phys_only_a025`, POFA-v1 gains `+1.822` vs. `+1.336 pp` (`+0.486 pp`, winning `5/8`); on the `17` blind disagreements with `phys_only_a050`, POFA-v1 selects a more conservative candidate action or abstains in `16/17` cases and cuts source loss from `-0.977` to `-0.535 pp`.

### S4.5 Exact 2,000-Replicate Paired Group-Bootstrap CIs on BDD100K Suite C (`id_test`, 3,451 Groups)

Conditional on the 6 fixed checkpoints and frozen action choices (`exp5_bdd_source_bootstrap.py` -> `bdd_suite_c_bootstrap_2000.json`; max parity error vs. `pycocotools.COCOeval` $= 5.55\times 10^{-17}$):

| BDD100K Suite C Source Contrast (24 Instances / Active Regimes) | Point Diff (pp) | 95% Paired CI (pp) | Sign Reversals (/2,000) |
|---|---:|---:|---:|
| **Aggregate 24: POFA-v1 - `phys_only_a050`** (`-0.1223` vs `-0.4866`) | **+0.3643** | **[+0.3344, +0.4038]$^\dagger$** | **0** |
| Aggregate 24: POFA-v1 - `phys_only_a025` (`-0.1223` vs `-0.1280`) | +0.0057 | [-0.0058, +0.0182] | 340 |
| Aggregate 24: POFA-v1 - `keep` (`-0.1223` vs `0.0000`) | -0.1223 | [-0.1455, -0.1010]$^\dagger$ | 0 |
| `none / dark035_warm`: POFA - `a050` | +0.9009 | [+0.8120, +1.0187]$^\dagger$ | 0 |
| `none / dark055_blur_noise`: POFA - `a050` / POFA - `a025` | +0.8278 / +0.1380 | [+0.7005,+0.9807]$^\dagger$ / [+0.0710,+0.2024]$^\dagger$ | 0 / 0 |
| `bright / dark035_warm`: POFA - `a050` / POFA - `a025` | +0.4968 / -0.1539 | [+0.4145,+0.5788]$^\dagger$ / [-0.2045,-0.0999]$^\dagger$ | 0 / 0 |
| `bright / dark055_blur_noise`: POFA - `a050` / POFA - `a025` | +0.6887 / +0.0618 | [+0.5812,+0.8095]$^\dagger$ / [+0.0202,+0.1073]$^\dagger$ | 0 / 2 |

All four real rainy regimes (`day_rainy`, `night_rainy` for `none` and `bright`) exit at Stage 1 (`0.0000 pp` diff across all three Stage-1 gated rules).

### S4.6 Measured RTX 4090 Runtime/VRAM Profile and Fixed-Budget `DUA-N64` Suite Breakdown

**CUDA runtime & per-stage peak VRAM (single representative BDD100K $R=640$ checkpoint `pre640_none_s42`, batch 32, cached tensors, NVIDIA RTX 4090; not a 41-instance measured average):**
- Offline setup ($N_{\mathrm{ref}}=192$; covers $11\times 192=2{,}112$ forwards for source stats & 5-axis Jacobian $A$ plus additional subgroup forwards for nuisance basis $B$): **`10.221 s`**, peak VRAM **`1,380.1 MB`**.
- Online Path A — Stage-1 early exit (`calib_night`, 32 fwd): **`0.031 s` (31 ms)**, **`1,368.3 MB`** (2x faster than fixed $N=64$).
- Online Path B — Stage-1 pass + full Stage-2 (`synth_dark035_warm` -> `a025`, 384 fwd): **`1.371 s`** (`0.041 s` Stage-1 + `0.032 s` cand/`std_seq` + `1.299 s` Stage-2 feedback/select), **`1,368.3 MB`**. (Applying Blind-41's 24/41 early-exit rate gives an illustrative BDD100K rate-weighted estimate of $\approx 0.59\text{ s}$/instance.)
- Online Path C — Fixed $N=64$ `a025` (64 fwd): **`0.063 s` (63 ms)**, **`1,373.4 MB`**.
- Post-adaptation single-frame inference (active `a025` buffers, 100 reps; no additional architectural ops/parameters vs. `keep`, though paired `keep` timing was not separately repeated): **`4.211 ms`** raw forward / **`4.623 ms`** forward+NMS, **`48.4 MB`** peak VRAM.

**External BN-only baseline — `DUA-N64` (DUA, Mirza et al., CVPR 2022, adapted to VISAGE's fixed-budget one-shot protocol: 64 raw target images in 16 mini-batches of 4, no per-sample TTA aug., $m_t = 0.1\cdot 0.94^{t-1}+0.005$, all BN layers):**

| Suite (`n`) | DUA `ΔTgt / ΔSrc / wc` (pp) | Min T / Min S (pp) | Neg / Viol | Mean Adapt Time (RTX 4090) |
|---|---:|---:|---:|---:|
| Suite A: YOLOv8n AntMoving (`5`) | +5.249 / -2.905 / -0.224 | +3.57 / -4.18 | 0/5 / 5 | 0.074 s |
| Suite B: TiROD Weather (`12`) | +1.818 / -1.354 / -0.923 | -0.98 / -2.19 | 4/12 / 7 | 0.103 s |
| Suite C: BDD100K Unseen (`24`) | +0.927 / -1.859 / -0.969 | -1.31 / -4.44 | 6/24 / 13 | 0.211 s |
| **Blind Extension Total (`41`)** | **+1.715 / -1.839 / -0.865** | **-1.31 / -4.44** | **10/41 / 25** | **0.163 s** |
| Suite D: Development Set (`21`) | +0.973 / -1.350 / -1.936 | -3.63 / -2.48 | 9/21 / 13 | 0.223 s |

### S4.7 Reproducibility & Desktop Evidence-Closure Commands

```bash
# 1. Desktop RTX 4090 evidence-closure suite (zero model retraining)
python manuscript/scripts/audit_desktop_raw.py --strict \
  --out manuscript/data/desktop_raw_audit.json
python manuscript/scripts/render_fig2a_desktop.py
python manuscript/scripts/benchmark_pofa_runtime_desktop.py --require-cuda \
  --out manuscript/data/desktop_runtime_profile.json
python manuscript/scripts/exp5_bdd_source_bootstrap.py --n-reps 2000 \
  --out manuscript/data/bdd_suite_c_bootstrap_2000.json
python manuscript/scripts/exp5_dua_baseline.py --suites A,B,C,D \
  --out manuscript/data/exp5_dua_baseline_results.json

# 2. Regenerate all tables, submission-mode vector figures, and LaTeX PDFs
python manuscript/scripts/build_tables.py
python manuscript/scripts/generate_figures.py --submission-mode
python manuscript/scripts/assemble_manuscript.py
python manuscript/scripts/build_supplement_pdf.py
python manuscript/scripts/package_submission_ivc.py
```
