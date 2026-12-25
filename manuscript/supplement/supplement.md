# Supplementary Material: When Should a Frozen Object Detector Adapt?

**Repository Commit Lock:** `1c0690b57f5bd39d97798aa4f45950345972ffbc`  
**Scope Note:** All numerical entries below are compiled directly from the frozen repository reports (`reports/*.md`) and verified against executable scripts (`src/visage/`, `scripts/`). Desktop raw artifact SHA-256 verification and real single-sample Fig. 2A rendering are automated via `manuscript/scripts/audit_desktop_raw.py` and `manuscript/scripts/render_fig2a_desktop.py`.

---

## S1. Complete Sampling Grid, Horizon Extensions (20/40/80 Epochs), and Workstation Throughput

### S1.1 Pre-Resampling Scalar Budgets (`src/visage/sampling.py`)
All AntMoving conditions output an identical $3\times 160\times 160$ float32 tensor normalized solely by `/255.0`. Only the pre-resampling luma/chroma grid sides vary:
- `rgb_full`: RGB `(160, 160, 160)` $\to$ `76,800` samples.
- `ycc_full`: YCrCb `(160, 160, 160)` $\to$ `76,800` samples.
- `luma75`: YCrCb `(160, 126, 126)` $\to$ `57,352` samples.
- `balanced75`: YCrCb `(139, 139, 139)` $\to$ `57,963` samples.
- `chroma75`: YCrCb `(80, 160, 160)` $\to$ `57,600` samples.

### S1.2 Full Multi-Seed AntMoving Grid (20 ep & 40 ep: 10 Seeds `42–51`; 80 ep: 5 Seeds `42–46`)

| Condition | 20 ep `val` | 20 ep `id_test` | 20 ep `venue` (10s) | 40 ep `venue` (10s) | 40−20 Paired (pp) | 80 ep `venue` (5s) | 80−40 Paired (5s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rgb_full` | 56.96 ± 0.45 | 59.07 ± 0.58 | 29.06 ± 3.09 | 32.69 ± 2.11 | +3.63 ± 2.72 | 33.57 ± 1.52 | +0.56 ± 3.99 |
| `ycc_full` | 56.63 ± 0.61 | 58.76 ± 0.48 | 27.62 ± 2.60 | 30.94 ± 2.92 | +3.32 ± 2.94 | — | — |
| `luma75` | 56.85 ± 0.45 | 59.17 ± 0.61 | 27.58 ± 3.13 | 31.44 ± 4.74 | +3.87 ± 4.45 | 30.15 ± 5.12 | −1.34 ± 5.60 |
| `balanced75` | 56.99 ± 0.40 | 59.13 ± 0.47 | 29.53 ± 3.90 | 30.27 ± 3.47 | +0.74 ± 3.37 | 30.21 ± 5.52 | +1.43 ± 4.67 |
| `chroma75` | 56.72 ± 0.31 | 59.15 ± 0.28 | 26.80 ± 3.56 | 28.44 ± 3.13 | +1.63 ± 1.71 | 28.28 ± 4.04 | +1.05 ± 1.82 |

Paired `chroma75 − luma75` on `venue_exploratory`: 20 ep `−0.77 ± 5.48` pp (`5/10` pos; s42 2,000-rep group bootstrap `+0.97`, 95% CI `[−0.72, +2.57]`); 40 ep `−3.00 ± 5.03` pp (`3/10` pos); 80 ep `−1.87 ± 4.48` pp (`3/5` pos). Across all 20/40/80-epoch scratch runs, `bear_white` mean AP stays $\le 0.23\%$.

### S1.3 Photometric Augmentation × Sampling Interaction (50 Runs, 5 Seeds `42–46`, 20 ep Scratch)
`brightness` ($U[0.6,1.4]$) lifts `venue` AP across all five conditions (`rgb_full`: `+11.73`, `ycc_full`: `+9.02`, `luma75`: `+10.21`, `balanced75`: `+8.24`, `chroma75`: `+12.76` pp); `combined` lifts all five by `+9.17` to `+13.02` pp (`chroma75`: `+13.02` pp) and partially lifts `bear_white` to `3.27%–5.56%`. On COCO-pretrained `rgb_full` (5 seeds, full 1,124 `venue`), `brightness` reaches `64.49 ± 1.55%` (`+7.29 ± 1.26` pp, `5/5` pos) and `combined` reaches `63.50 ± 1.12%` (`bear_white` `51.71 ± 1.23%`) with zero ID cost.

### S1.4 Training Hyperparameters & Workstation Throughput (Infrastructure Only)
All models use explicit-tensor YOLO11n (or YOLOv8n) via `scripts/train_pilot.py`: SGD (`lr0=0.01`, `lrf=0.01`, momentum `0.937`, weight decay `5e-4`, 3-epoch warmup, linear decay), `batch=64`, `hflip=0.5`, FP32, deterministic cuDNN, COCOeval `maxDets=300`, custom size bins `<8px / 8-16px / 16-32px / >=32px`. On the RTX 4090 / Ryzen 9 9950X workstation (`reports/THROUGHPUT_BENCHMARK.md`), 4 concurrent 20-epoch $R=160$ runs achieved $\approx 72$ runs/hour (infrastructure measurement only; not an edge/MCU latency claim).

---

## S2. Controlled Degradation, Resolution, 81-Layer & Calibration-Size Sweeps, and TiROD Lineage Audit

### S2.1 Controlled Degradation & Pre-NMS Probe (`val`, `rgb_full` s42)
- `none`: AP `57.33%` (`bear_white` `60.8%`, raw IoU$\ge 0.5$ `96.3%`, `score_med` `0.844`).
- `brightness ×0.5`: AP `38.52%` (`bear_white` `25.0%`, raw IoU$\ge 0.5$ `94.7%`, `score_med` `0.0098`, cond frac$\ge 0.25$ `13.9%`).
- `brightness ×0.35`: AP `19.49%` (`bear_white` `0.0%`, raw IoU$\ge 0.5$ `85.3%`, `score_med` `1.2e-4`, cond frac$\ge 0.25$ `0.0%`).
- `contrast ×0.5` / `saturation ×0.5`: `bear_white` raw `score_med` stays `0.733` / `0.759` (no score collapse); `Gaussian blur σ=0.5–1.5`: essentially no-op (`57.42%–57.49%`).

### S2.2 Input Resolution Sweep (`rgb_full` Scratch s42, 20 ep)
- `R=128`: `id_test` `54.70%`, `venue` `19.52%`, `bear_white` `0.000`.
- `R=160`: `id_test` `57.94%`, `venue` `29.64%`, `bear_white` `0.000`.
- `R=224`: `id_test` `61.85%`, `venue` `32.16%`, `bear_white` `0.000` (`91.1%` final IoU $<0.1$).
- `R=320`: `id_test` `64.01%`, `venue` `33.53%`, `bear_white` `0.000` (`97.2%` final IoU $<0.1$).

### S2.3 Full 81-Layer BN Scan, Calibration-Size Saturation, and Cross-Architecture YOLOv8n Check
- **81-layer single-BN scan (s42, fixed-606 eval):** Pretrained top layers are `model.2.cv1.bn` (`66.80%`), `model.1.bn` (`65.78%`), `model.2.cv2.bn` (`64.52%`), `model.3.bn` (`63.70%`), `model.0.bn` (`61.41%`); scratch global best is `model.0.bn` (`45.54%`).
- **5-seed validated single layers (fixed-606, `N=128`):** Pretrained `model.2.cv1.bn` `+6.97 pp` (`id -1.27`), `model.1.bn` `+7.05 pp` (`id -2.22`), `model.0.bn` `-1.46 pp` (`id -3.81`).
- **Group-stratified small-sample stability (pretrained s42, 10 draws):** At $N=8$ distinct groups, `model1_exact` achieves `66±0%` venue / `55±0%` white with `0/10` failures (`N=8..518` differ by $<0.2$ pp across $\alpha$).
- **BDD100K $N\in\{8,32,128\}$ check (`venue_night` 9-cls $\Delta$ pp):** `none m1 α=1.0` gives `-0.29 / -0.37 / -0.35 pp`; `bright m1 α=1.0` gives `-0.38 / -0.48 / -0.43 pp`, confirming structural confounder bias rather than finite-sample variance.
- **YOLOv8n 5-seed BN layer sensitivity (AntMoving, `N=128`):** Baseline `61.70 ± 1.24%` (`id 62.13%`); `model.1.bn` `+3.56 pp` (`id -1.84`), `model.0.bn` `+2.22 pp` (`id -5.23`), `early_exact` (13 BN) `+4.10 pp` (`id -5.82`).

### S2.4 TiROD `r3` Class Support & Controlled Weather-Lineage Contrasts (640, 5 Seeds)
- Domain 5 contains 3 classes (`ball`, `bucket`, untrained `gardening tool` with 0 train boxes). `id_test` has only `11` `bucket` boxes (`AP = 2.99 ± 4.15%`), causing shared 2-class `venue_high` (`24.75%`) $>$ `id_test` (`14.31%`).
- Same-lineage weather contrasts (identical GT frames): `High_Fog − High = -5.38 ± 3.45`, `High_Rain − High = -15.15 ± 3.20`, `Low_Fog − Low = -1.67 ± 2.15`, `Low_Rain − Low = -5.66 ± 2.35`, `Low − High = -5.03 ± 3.54` pp.

---

## S3. Photometric Response Geometry, Metric Sensitivity (H7), and Exp 1–3 Full Controls

### S3.1 Gate 0 Scale-Invariant Metric & Regularization Audit (`N=32` Held-Out Source Recovery, Mean $L_2$ Error)

| Estimator (5-Axis) | AntMoving | TiROD | BDD `none` | BDD `bright` |
|---|---:|---:|---:|---:|
| `joint_fisher_ols` ($\lambda=0$, no $B$) | 0.228 ± 0.035 | 0.663 ± 0.290 | 0.642 ± 0.284 | 0.690 ± 0.320 |
| `joint_fisher_obl` ($\lambda=0$, unreg.) | 0.227 ± 0.106 | 0.620 ± 0.315 | 0.690 ± 0.285 | 0.785 ± 0.346 |
| `joint_fisher_obl` ($\lambda_{\mathrm{rel}}=0.05$) | 0.166 ± 0.091 | 0.294 ± 0.067 | 0.241 ± 0.076 | 0.256 ± 0.074 |
| `joint_fisher_ortho` ($\lambda_{\mathrm{rel}}=0.05$) | 0.163 ± 0.066 | 0.255 ± 0.080 | 0.206 ± 0.091 | 0.225 ± 0.088 |
| `joint_euclidean_obl` ($\lambda_{\mathrm{rel}}=0.05$) | 0.174 ± 0.103 | 0.305 ± 0.062 | 0.240 ± 0.074 | 0.249 ± 0.074 |
| `joint_zscore_obl` ($\lambda_{\mathrm{rel}}=0.05$) | 0.147 ± 0.075 | 0.282 ± 0.070 | 0.234 ± 0.077 | 0.256 ± 0.071 |

### S3.2 P0 3-Seed Multi-Layer Summary (`Δtgt / Δsrc`, pp, 21 Instances)
Full per-regime 3-seed means for `std_m1_m2`, `std_seq`, `interp_a025/a050/a075`, `prbn_3ax_m1_m2`, `prbn_3ax_ortho_m1_m2`, `match_global`, and `match_layerwise` match `reports/P3_PRBN_V2_CONFIRM_P0_REPORT.md` §3–§5 and are encoded in `manuscript/data/verified_report_data.json`.

---

## S4. POFA-v1 LODO Grid, Extension Suite Details, Bootstrap CIs, and Reproducibility Commands

### S4.1 Suite C Per-Regime Behavior on BDD100K Unseen Extension (24 Instances, 3-Seed Mean `Δtgt / Δsrc`, pp)

| Regime | `POFA-v1` (Actions) | `phys_only_a050` | `n64_a025` | `n64_a050` | `n64_std_bn` |
|---|---|---:|---:|---:|---:|
| `none · day_rainy` | `+0.00 / +0.00` (`keep ×3`) | `+0.00 / +0.00` | `+0.12 / -0.05` | `+0.14 / -0.14` | `-0.15 / -0.70` |
| `bright · day_rainy` | `+0.00 / +0.00` (`keep ×3`) | `+0.00 / +0.00` | `-0.37 / -0.09` | `-0.51 / -0.23` | `-1.23 / -0.90` |
| `none · night_rainy` | `+0.00 / +0.00` (`keep ×3`) | `+0.00 / +0.00` | `+0.85 / -0.22` | `+0.69 / -0.73` | `-0.94 / -2.80` |
| `bright · night_rainy` | `+0.00 / +0.00` (`keep ×3`) | `+0.00 / +0.00` | `+0.16 / -0.19` | `+0.14 / -0.59` | `-1.08 / -2.06` |
| `none · synth_dark035_warm` | `+1.13 / -0.38` (`a025 ×3`) | `+1.60 / -1.28` | `+1.12 / -0.37` | `+1.61 / -1.25` | `+0.25 / -5.87` |
| `bright · synth_dark035_warm` | `+0.73 / -0.41` (`prbn, a025, prbn`) | `+0.66 / -0.91` | `+0.58 / -0.25` | `+0.67 / -0.90` | `-0.55 / -3.78` |
| `none · synth_dark055_blur_noise` | `+0.09 / -0.08` (`a025, keep, keep`) | `+0.40 / -0.90` | `+0.34 / -0.21` | `+0.41 / -0.90` | `-0.09 / -3.64` |
| `bright · synth_dark055_blur_noise` | `+0.26 / -0.11` (`a025, keep, a025`) | `+0.54 / -0.80` | `+0.43 / -0.18` | `+0.55 / -0.81` | `-0.04 / -3.24` |

### S4.2 Exact 2,000-Replicate Paired Group Bootstrap CIs on Original 7 Regimes (`POFA-v1` vs. $N=32$ Baselines)
All 7 regime contrasts (`POFA-v1 − {keep, std_bn, a050, a025, prbn_3ax}` for both Target and Source, exactness error $\le 2.22\times 10^{-16}$ vs. `pycocotools.COCOeval`) are archived in `reports/P3_POFA_EXP4_EXP5_REPORT.md` §5.1.

### S4.3 Reproducibility & Desktop Raw-Artifact Verification Commands
```bash
# 1. Regenerate all tables and vector figures (PDF/SVG/PNG) + SHA-256 manifests
python manuscript/scripts/build_tables.py
python manuscript/scripts/generate_figures.py

# 2. On the desktop workstation (with runs/, data/, deliverables/): verify raw JSON SHA-256s,
#    AntMoving 174-image diff, BDD fe189115 membership, and exact 62-instance POFA logs
python manuscript/scripts/audit_desktop_raw.py

# 3. On the desktop workstation (if authorized to display 1 AntMoving val sample): render real Fig. 2A
python manuscript/scripts/render_fig2a_desktop.py
python manuscript/scripts/generate_figures.py

# 4. Compile full manuscript PDF locally (TeX Live 2026)
cd manuscript && latexmk -pdf -interaction=nonstopmode main.tex
```
