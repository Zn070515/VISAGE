# VISAGE Cross-Family & Reviewer-Supplement Experiment Report (Live Progress)

> **Last updated**: `2026-12-27 17:13 CST`  
> **Hardware**: Dual-GPU parallel execution — AutoDL NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 110 GB container RAM) + Local NVIDIA RTX 4090 (24 GB VRAM, 96 GB RAM, 32 threads, dual-lane staggered + IROR Stage-1 Oracle).  
> **Protocol**: Strict zero-retuning transfer of frozen `POFA-v1` (thresholds locked from `YOLO11n` on `AntMoving` / `TiROD` / `BDD100K`) + bit-exact `uint8` RAM caching + protocol-locked BF16 training (`VisageDataset`, `/255.0`, `hflip=0.5`, no photometric aug unless explicitly flagged `_bright`).  
> **Audit Notes**: (14:48) Unified safety-violation criterion (`d_src < -1.5 pp` or `wc < -1.5 pp`), stratified `aggregate_summary()`, corrected condition-number range (`6.7×–16.4×`); (15:57 `cedd9a8`) Fixed `SAR-N64` SAM second-forward double-BN running-stat update (`momentum=0.0` during perturbed step), added zero-alloc float64 BN hook (`1.4e-16` rel err), and asynchronous COCOeval futures (~5× faster BDD100K supplements). All Wave-L1 local results (`YOLO11n`/`YOLOv8n` across `AntMoving`/`TiROD`/`BDD100K`) use the unified post-`cedd9a8` SAR implementation.

---

## 1. Pipeline Milestone Status

| Stage | Scope | Status | Notes |
|---|---|---|---|
| **Stage A1** | `AntMoving s42`: All **7 architectures** (5 BN families + `ConvNeXt-Tiny` 0-BN + `YOLO11n R=160` supp) + **`YOLO11n R=320` (3 seeds `s42–s44`)** | **100% COMPLETE** | All 10 runs archived in [pro6000_snapshot/](file:///C:/Users/16275/Desktop/VISAGE/reports/cross_family/pro6000_snapshot) |
| **Wave L1 (Local 4090)** | Submitted IVC models (`YOLO11n` `AntMoving`/`TiROD`/`BDD100K` + `YOLOv8n` `AntMoving`, unified fixed SAR) | **10/12 COMPLETE** | `AntMoving` (6/6), `TiROD` (3/3), `BDD100K s42` (1/3) archived & pushed; `BDD100K s43/s44` running |
| **Stage A2 (PRO 6000)** | `BDD100K s42`: 5 BN families + `bright` (`Faster R-CNN`, `RT-DETR-L`) + `ConvNeXt-Tiny` 0-BN | **EVALUATING (7/7 trained)** | 7/7 trained (`RT-DETR 27.13%/27.16%`, `YOLO11m 22.62%`, `Faster R-CNN 22.19%/22.43%`, `FCOS 17.00%`, `RetinaNet 15.95%`); 5-way fast eval running (`99%` GPU, `41.3/97.9 GiB` VRAM) |
| **Stage A3** | `TiROD s42`: 5 BN families + `ConvNeXt-Tiny` 0-BN (local 4090) + Stage A archive | **QUEUED** | Auto-starts after Stage A2 |
| **Stage B** | Full **3-seed (`s43`, `s44`)** expansion across core paradigms × 3 benchmarks | **STARTED (Local L2)** | `yolo11m_antmoving_s44` complete (`bs=24`); `rtdetr_antmoving_s44` training on local 4090; PRO 6000 Stage B queued |

---

## 2. Five-Dimensional Controlled-Variable Design

To eliminate architectural/protocol confounders in cross-family claims, Stage A1 explicitly isolates five orthogonal axes on `AntMoving`:

1. **Resolution Control**: `YOLO11n (R=160, original IVC)` vs `YOLO11n (R=320, 3 seeds s42–s44)` — same architecture, doubled input resolution.
2. **Capacity / Scale Control**: `YOLO11n (2.6M, R=320)` vs `YOLO11m (20.1M, R=320)` — same family & resolution, 7.7× parameters.
3. **Detection Head Paradigm Control (Shared ResNet50-FPN Backbone)**: `Faster R-CNN v2` (two-stage anchor) vs `RetinaNet v2` (one-stage dense anchor + focal loss) vs `FCOS` (one-stage anchor-free).
4. **Decoder / NMS Paradigm Control**: CNN+NMS detectors vs **`RT-DETR-L`** (hybrid encoder + Hungarian-matching NMS-free Transformer decoder).
5. **Normalization Boundary Control**: `Faster R-CNN + ResNet50-FPN` (BN2d) vs **`Faster R-CNN + ConvNeXt-Tiny`** (`0` BN2d, `22` LayerNorm — explicit structural scope boundary).

---

## 3. Stage A1 Quantitative Results (`AntMoving`, `venue_exploratory`)

### 3.1 Baseline Operating Point & Universal Fisher-Rao Geometry

All six BN detector paradigms exhibit a consistent low-dimensional photometric geometry in early stem BN statistics: a **6.7×–16.4× condition-number reduction** from 5-axis to 3-axis (`12.41 → 1.86` on `RetinaNet` up to `26.15 → 1.59` on `YOLO11m`) and tight principal angles $\theta_{\min}(A_5, B) \in [14.1^\circ, 26.8^\circ]$.

| Model (Paradigm) | Res | Src AP (%) | Tgt AP (%) | Shift (pp) | `TP / FP` @0.25 (Src → Tgt) | `cond(A5)` → `cond(A3)` | $\theta_{\min}(A_5,B)$ Lab / Unlab | `min LOLO` Lab / Unlab | Stage-1 (`N_ref=32..192`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| **`YOLO11n` (orig. IVC)** | 160 | 61.62 | 58.14 | **-3.48** | 1592/136 → 1700/58 | — | 14.11° / **14.07°** | 0.867 / 0.857 | Pass (all) |
| **`YOLO11n` (3-seed mean)** | 320 | 65.26 | 73.04 | +7.78 | 1619/65 → 1929/44 | 20.70 → 1.83 | 16.45° / **15.40°** | 0.874 / 0.813 | Pass (all) |
| **`YOLO11m` (scale)** | 320 | 67.44 | 71.49 | +4.05 | 1626/43 → 1905/28 | 26.15 → 1.59 | 23.02° / **21.06°** | 0.898 / 0.890 | Pass (all) |
| **`Faster R-CNN` (2-stage R50)** | 320 | 64.55 | 70.00 | +5.45 | 1652/552 → 2441/80 | 12.78 → 1.58 | 19.40° / **17.76°** | 0.784 / 0.871 | Pass (all) |
| **`FCOS` (anchor-free R50)** | 320 | 64.66 | 70.81 | +6.15 | 1654/952 → 2366/756 | 17.68 → 1.75 | 23.49° / **21.93°** | 0.825 / 0.901 | Pass (all) |
| **`RetinaNet` (1-stage R50)** | 320 | 59.55 | 67.56 | +8.01 | 1618/1308 → 2147/560 | 12.41 → 1.86 | 26.81° / **25.12°** | 0.850 / 0.902 | Pass (all) |
| **`RT-DETR-L` (NMS-free ViT/CNN)** | 320 | 69.16 | 74.25 | +5.09 | 1649/256 → 2322/35 | 23.32 → 2.21 | 24.65° / **23.91°** | 0.773 / 0.829 | Pass (all) |
| **`Faster R-CNN + ConvNeXt-T`** | 320 | 63.16 | 70.12 | +6.96 | 1656/2791 → 2435/1500 | *0 BN / 22 LN* | *N/A (0-BN)* | *N/A* | *N/A* |

> **Key Finding — 100% Source-Label-Free `B_unlab` & Low Sample Budget (`N_ref=32`)**: Across all 9 AntMoving BN runs (`6` paradigms + `R=160` + `R=320` 3-seed), constructing the nuisance basis purely from unlabeled source images (`B_unlab`) matches labeled `B` within **`0.04°–1.96°`**, preserves or improves `min LOLO` (`0.802–0.902`), and yields **9/9 Stage-1 pass agreement even at `N_ref = 32` images**. *Scope caveat*: because all 9 AntMoving runs represent positive photometric shifts that pass Stage-1, this confirms **positive-shift consistency**; **negative-regime rejection consistency** of `B_unlab` remains to be verified on `BDD100K` / `TiROD` and non-photometric regimes.

---

### 3.2 Zero-Retuning `POFA-v1` vs. Stage-1-Only, Equal-Budget BN, and Modern External TTA

All numbers are **$\Delta\text{Tgt} / \Delta\text{Src}$ (pp)** relative to the frozen detector (`wc` = worst-class target delta). Consistent with the codebase (`scripts/run_cross_family_pro6000.py`) and IVC protocol, a **safety violation (`Viol`)** is defined as **$\Delta\text{Src} < -1.5\text{ pp}$ or $\text{wc} < -1.5\text{ pp}$**.

| Model | `POFA-v1` (Frozen) | `PhysGate-0.25` (Stage-1 only) | `Std-BN` (`N=64`) | `DUA` (`N=64`) | `Tent` (`N=64`, ICLR'21) | `SAR` (`N=64`, ICLR'23) | `MixNorm-AllBN` (NeurIPS'20) | `AdaBN-AllBN` | `Mid2 / Late2` BN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Faster R-CNN`** | `-0.28 / +0.03` | `-0.28 / +0.03` | `-5.08 / -3.05` | `+1.62 / -0.62` | `-0.05 / -1.37` | `+1.62 / -1.46` | `+0.52 / -2.79` | `-39.42 / -62.65` | `+0.01 / +0.10` |
| **`FCOS`** | **`+0.00 / +0.00`** *(Stage-2 rescue)* | `-0.35 / -0.54` (`wc -1.95`) | `-38.86 / -16.04` | `+1.32 / -1.10` | `+0.86 / -1.61` | `+0.29 / -3.60` | `-0.48 / -3.35` | `-63.27 / -63.21` | `+0.67 / +0.29` |
| **`RetinaNet`** | **`+0.00 / +0.00`** *(Stage-2 rescue)* | **`-8.69 / -2.62`** (`wc -19.10`) | `-67.53 / -56.03` | `+1.06 / -0.63` | `+0.84 / -1.49` | `+1.17 / -2.94` | `-4.07 / -2.98` | `-67.18 / -59.07` | `+0.09 / +0.00` |
| **`RT-DETR-L`** | `+0.41 / -0.30` | `+0.41 / -0.30` | `-0.98 / -6.47` | `+1.15 / -2.03` | `+1.32 / -0.94` | `+1.01 / -1.57` | `-6.03 / -11.17` | `-74.25 / -69.16` | `+0.01 / +0.00` |
| **`YOLO11m`** | `+3.74 / -4.06` | `+2.97 / -0.46` | `-9.85 / -15.33` | `+4.16 / -1.68` | `+3.81 / -0.36` | `+4.08 / -1.34` | `-8.38 / -20.13` | `-71.49 / -67.44` | `-0.14 / -0.08` |
| **`YOLO11n (R=320, 3s)`** | `-4.98 / -2.80` *(over-adapt)* | `-1.07 / -0.45` | `-29.13 / -17.11` | `+2.04 / -1.62` | `+1.97 / -0.58`* | `+2.10 / -1.30`* | `-15.34 / -14.18`* | `-72.19 / -64.82`* | `+0.32 / +0.00`* |
| **`YOLO11n (R=160, orig)`** | *(see IVC main)* | *(see IVC main)* | *(see IVC main)* | *(see IVC main)* | **`+6.60 / -0.60`** | `+7.46 / -1.52` | `+6.28 / -8.40` | `-50.14 / -57.27` | `-0.05 / +0.00` |

*\*Note: For `YOLO11n (R=320)`, the 3-seed means of `Tent/SAR/MixNorm/AdaBN/Mid2/Late2` are separated cleanly from `YOLO11n (R=160)` (`eval_supplements.json` exact values: `R=160` is shown on its own row; `R=320` 3-seed average computed from `s42–s44`).*

---

## 4. Major Scientific Insights & Scope Caveats (Stage A1)

1. **Concrete Counterfactual Evidence for Stage-2 Abstention on `FCOS` and `RetinaNet` (Not Yet Universal)**
   - In the original `YOLO11n/v8n` submission, `PhysGate-0.25` never triggered a regression, leaving Stage-2's standalone contribution unverified.
   - Across `ResNet50-FPN` dense detectors (`RetinaNet`, `FCOS`), `Stage 1` identifies the genuine physical illumination shift (`min_lolo_cos = 0.825–0.850`), causing Stage-1-only `PhysGate-0.25` to apply `alpha=0.25` and degrade **RetinaNet by `-8.69 / -2.62 pp` (`wc -19.10 pp`)** and **FCOS by `-0.35 / -0.54 pp` (`wc -1.95 pp`)**.
   - Frozen **`POFA-v1` Stage-2 rejects both updates (`+0.00 / +0.00 pp`)** with zero threshold retuning, demonstrating concrete abstention value.
   - *Important caveats*: Stage-2 is **not universally reliable** (`YOLO11n R=320` is a direct counterexample where Stage-2 still escalates and loses `-4.98 / -2.80 pp`), and because all 9 AntMoving runs passed Stage-1, AntMoving alone cannot separate the full two-stage gate from `OutputOnly` (`out_only`); that separation depends on non-photometric / multi-benchmark regimes (`BDD100K` / `TiROD`).

2. **Full-BN Replacement & Tested Mid/Late-BN Protocols**
   - Under our tested `N=64` full-BN replacement protocol (`AdaBN-AllBN`, `α=1.0`), every tested BN configuration collapses (`-39.4` to `-74.3 pp` target, `-57.3` to `-69.2 pp` source); under `MixNorm-AllBN-0.25` (`α=0.25` across all BN layers), source AP drops **`-2.79` to `-20.13 pp`** across all 7 BN configurations (violating the `1.5 pp` safety criterion on `7/7`). *(Note: these results apply strictly to our batch-64 full-BN replacement / uniform mixing protocols rather than every AdaBN variant in the literature.)*
   - Under our tested 2-layer mid/late BN intervention (`Mid2-BN` / `Late2-BN`, `α=0.25`), target and source changes remain small (`-0.14` to `+0.67 pp`), showing limited intervention leverage in those tested deeper BN layers compared with early stem BN layers.

3. **Detection-Adapted Gradient TTA (`Tent-N64`, `SAR-N64`) as Strong Competitive Baselines**
   - `Tent-N64` and `SAR-N64` are warehouse detection-adapted implementations (updating BN affine parameters and running statistics via detection classification-entropy minimization over `N=64` target images; exact alignment with the original classification methods should be documented and audited explicitly).
   - **`Tent-N64` is a genuinely strong competitor**: on `YOLO11n R=320` (3-seed mean) it achieves **`+1.97 / -0.58 pp`** (zero safety violations) versus `POFA-v1`'s `-4.98 / -2.80 pp`, and achieves `+6.60 / -0.60 pp` on `YOLO11n R=160` and `+3.81 / -0.36 pp` on `YOLO11m`.
   - Trade-off under the `1.5 pp` safety criterion (`d_src < -1.5` or `wc < -1.5`): `SAR-N64` triggers safety violations on **6/9 runs** (`Faster R-CNN`, `FCOS`, `RetinaNet`, `RT-DETR-L`, `YOLO11n R160`, and `1/3` seeds of `YOLO11n R320`; only `YOLO11m` has `0` SAR violations), whereas `Tent-N64` violates only on **FCOS** (`d_src -1.61 pp`, `wc -4.02 pp`) while staying within `1.5 pp` on the other 8/9 runs (`Faster R-CNN -1.37`, `RetinaNet -1.49`, `RT-DETR-L -0.94`, `YOLO11m -0.36`, `YOLO11n -0.58/-0.60`). If gradient TTA continues to outperform forward-only BN on `BDD100K` / `TiROD`, the manuscript should state transparently where gradient adaptation beats forward-only statistic interpolation.

4. **Honest Boundary Discovery: Shift Identifiability Decouples from Intervention Utility Across Operating Points**
   - Comparing `YOLO11n R=160` (`tgt=58.14% < src=61.62%`) vs `YOLO11n R=320` (`tgt=73.04% > src=65.26%`) reveals an identical photometric shift in early BN (`LOLO=0.87`, `Stage-1=True`), yet doubling resolution removes object suppression.
   - Because all 7 architectures on `AntMoving R=320` have `tgt AP > src AP`, Stage A1 primarily tests **unnecessary-intervention avoidance** under real physical shift without degradation. `Stage A2 (BDD100K Day→Night)` and `Stage A3 (TiROD Low-Light)` provide the complementary **severe-degradation recovery** testbed.

5. **Pure LayerNorm Structural Scope Boundary (`Faster R-CNN + ConvNeXt-Tiny`, 0 BN2d / 22 LN)**
   - Achieves `63.16%` source AP and `70.12%` target AP (`+6.96 pp`, `raw_cov=99.96%`, `joint_cov=99.31%`), explicitly delineating the architectural scope boundary where BN running-statistic adaptation does not apply. *(Caveat: because backbone architecture, pretraining weights, and normalization type co-vary between ResNet50-FPN and ConvNeXt-Tiny, performance differences cannot be attributed solely to BN vs. LayerNorm.)*

---

## 5. Three-Benchmark Label-Free `B_unlab` & `N_ref` Sample-Complexity Results (Wave L1)

Directly addressing the audit caveat that AntMoving only tested positive-shift consistency, we completed **100% source-label-free `B_unlab`** evaluations across **all three benchmarks** (30 total regime evaluations across `YOLO11n AntMoving R=160` 3s, `YOLOv8n AntMoving R=160` 3s, `YOLO11n TiROD R=640` 3s × 6 regimes, and `YOLO11n BDD100K R=640` s42 × 6 regimes):

| Model & Benchmark | Regimes (Pos / Neg) | $\theta_{\min}(A_5,B)$ Lab vs. Unlab (`N=192`) | `unlab@N=32` Agree | `unlab@N=64` Agree | `unlab@N=128` Agree | **`unlab@N=192` Agree** |
|---|---|---:|---:|---:|---:|---:|
| **`YOLO11n` AntMoving `R=160` (3s)** | 3 Pos / 0 Neg | `14.53°±0.47°` vs. **`14.30°±0.37°`** | 3/3 | 3/3 | **3/3** | **3/3 (100%)** |
| **`YOLOv8n` AntMoving `R=160` (3s)** | 3 Pos / 0 Neg | `13.04°±0.67°` vs. **`13.24°±0.27°`** | 3/3 | 3/3 | **3/3** | **3/3 (100%)** |
| **`YOLO11n` TiROD `R=640` (3s × 6)** | 0 Pos / 18 Neg | `24.94°±1.08°` vs. **`25.39°±1.50°`** | 15/18 *(3 `Low_Fog` FP)* | 15/18 | **18/18** | **18/18 (100%)** |
| **`YOLO11n` BDD100K `R=640` (s42 × 6)** | 3 Pos / 3 Neg | `20.35°` vs. **`19.84°`** (`0.51°` gap) | 4/6 *(2 night FP)* | 6/6 | **6/6** | **6/6 (100%)** |
| **Combined Three-Benchmark Total** | **9 Pos / 21 Neg** | **Diff `< 0.5°` mean** | **25/30 (83.3%)** | **27/30 (90.0%)** | **30/30 (100%)** | **30/30 (100%)** |

> **Key Takeaway**: Eliminating source labels (`B_unlab`) achieves **100% (30/30) Stage-1 decision parity** across BOTH positive photometric passes (`9/9`) and real-world negative/compound rejections (`21/21`, including BDD100K `venue_night`, `day_rainy`, `night_rainy` and all 6 TiROD venue/weather shifts) once `N_ref >= 128` unlabeled source images are provided. Below `N_ref = 128` (`N_ref = 32, 64`), finite-sample estimation variance produces false passes specifically on difficult negative regimes (`Low_Fog`, `venue_night`, `night_rainy`), establishing a clear empirical sample-complexity boundary.

---

## 6. Three-Benchmark External TTA & Depth Ablation (Unified Post-`cedd9a8` SAR)

All numbers below are **$\Delta\text{Tgt} / \Delta\text{Src}$ (pp)** (`v#` = count of safety violations where `d_src < -1.5` or `wc < -1.5`). Fixing the SAM second-forward double-BN update (`cedd9a8`) brings `SAR-N64` into close parity with `Tent-N64`.

### 6.1 Submitted IVC Models (`YOLO11n` & `YOLOv8n`, 3-seed means for AntMoving/TiROD, s42 for BDD100K)

| Benchmark / Regime | Base Tgt (Src) | `Stage-1` | `Tent-N64` | `SAR-N64` *(fixed)* | `MixNorm-AllBN` | `AdaBN-AllBN` | `Mid2 / Late2` BN |
|---|---:|:---:|---:|---:|---:|---:|---:|
| **AntMoving `R=160` (`YOLO11n`, 3s)** | 58.18 (61.88) | 3/3 Pass | `+5.56/-0.73 (v0)` | `+5.57/-0.72 (v0)` | `+6.94/-8.10 (v3)` | `-51.94/-59.59 (v3)` | `+0.10 / +0.00` |
| **AntMoving `R=160` (`YOLOv8n`, 3s)** | 61.59 (62.07) | 3/3 Pass | `+4.11/-0.55 (v0)` | `+4.09/-0.57 (v0)` | `+3.93/-6.82 (v3)` | `-51.77/-58.24 (v3)` | `-0.05 / -0.01` |
| **TiROD `venue_high` (`YOLO11n`, 3s)** | 7.09 (31.38) | 0/3 Rej | **`-0.90/-0.26 (v2)`** | **`-0.91/-0.31 (v2)`** | `-6.76/-22.29 (v3)` | `-7.09/-31.37 (v3)` | `+0.30 / -0.00` |
| **TiROD `venue_low` (`YOLO11n`, 3s)** | 14.42 (31.38) | 0/3 Rej | **`+3.61/+0.17 (v0)`** | **`+3.41/+0.11 (v0)`** | `-5.80/-21.93 (v3)` | `-14.42/-31.37 (v3)` | `+0.61 / +0.00` |
| **TiROD `Low_Fog` (`YOLO11n`, 3s)** | 9.40 (31.38) | 0/3 Rej | **`-0.22/+0.37 (v2)`** | **`-0.22/+0.42 (v2)`** | `-2.80/-10.28 (v3)` | `-8.50/-30.36 (v3)` | `-0.17 / +0.00` |
| **TiROD `Low_Rain` (`YOLO11n`, 3s)** | 6.20 (31.38) | 0/3 Rej | **`+4.35/+0.26 (v0)`** | **`+4.28/+0.29 (v0)`** | `-0.23/-19.58 (v3)` | `-6.20/-31.30 (v3)` | `+0.60 / +0.00` |
| **BDD100K `synth_dark_055` (`s42`)** | 18.66 (19.58) | 1/1 Pass | `+0.32/-0.30 (v0)` | `+0.39/-0.24 (v0)` | `-0.22/-2.04 (v1)` | `-14.04/-16.47 (v1)` | `-0.00 / -0.00` |
| **BDD100K `venue_night` (`s42`)** | 11.56 (19.58) | 0/1 Rej | `+0.03/-0.99 (v0)` | `-0.02/-0.98 (v0)` | `-4.50/-6.52 (v1)` | `-11.37/-19.25 (v1)` | `-0.07 / +0.01` |
| **BDD100K `day_rainy` (`s42`)** | 20.75 (19.58) | 0/1 Rej | `+0.38/-0.17 (v0)` | `+0.34/-0.15 (v0)` | `+0.06/-0.77 (v0)` | `-9.46/-9.75 (v1)` | `+0.07 / +0.00` |
| **BDD100K `night_rainy` (`s42`)** | 14.12 (19.58) | 0/1 Rej | `+0.82/-0.96 (v0)` | `+0.82/-0.90 (v0)` | `-6.15/-6.57 (v1)` | `-13.96/-19.39 (v1)` | `-0.04 / +0.01` |
| **BDD100K `synth_dark035_warm` (`s42`)** | 14.93 (19.58) | 1/1 Pass | `+1.85/-0.55 (v0)` | `+1.85/-0.54 (v0)` | `+0.84/-5.89 (v1)` | `-14.47/-19.35 (v1)` | `+0.04 / +0.00` |
| **BDD100K `synth_blur_noise` (`s42`)** | 3.29 (19.58) | 1/1 Pass | `+1.15/-1.48 (v0)` | `+1.09/-1.47 (v0)` | `-0.59/-9.91 (v1)` | `-3.29/-19.58 (v1)` | `+0.10 / -0.00` |

### 6.2 BDD100K Cross-Family Results (`YOLO11m` Complete 6-Regime Table + Live PRO 6000 Status)

**`YOLO11m` BDD100K `s42` (`R=640`, `id_test` source `AP = 26.05%`, `cond(A5) 24.30 → 2.45` [9.9×], $\theta_{\min}(A_5,B)=18.36^\circ$) — Complete 6-Regime Zero-Retuning Audit:**

| BDD100K Regime | Base Tgt (%) | `LOLO` | **`POFA-v1` (Dual-Stage)** | `OutputOnly` (Stage-2 only) | `Std-BN N64` | `DUA-N64` | Safe-Oracle Outcome |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `id_test_synth_dark_055` | 25.10 | `+0.970` | **`a025 (+0.23/-0.20)`** | `+0.23/-0.20` | `-0.19/-2.81` | `+0.49/-0.52` | `captured_safe` |
| `synth_dark035_warm` | 21.80 | `+0.794` | **`a025 (+0.97/-0.45)`** | `+0.97/-0.45` | `+0.33/-7.07` | `+1.98/-1.10` | `captured_safe` |
| `venue_night` | 16.45 | `+0.245` | **`keep (+0.00/+0.00)`** | `-0.18/-0.16` | `-3.30/-2.89` | `-1.16/-1.50` | `correct_abstain` |
| `night_rainy` | 19.59 | `+0.228` | **`keep (+0.00/+0.00)`** | **`-0.99/-0.16`** | `-3.67/-2.51` | `-1.19/-1.44` | `correct_abstain` |
| `day_rainy` | 26.02 | `+0.635` *(`|u|=0.018`)* | **`keep (+0.00/+0.00)`** | `-0.02/-0.05` | `-0.50/-0.44` | `-0.41/-0.21` | `missed_safe` |
| `synth_dark055_blur_noise` | 3.08 | `+0.098` | **`keep (+0.00/+0.00)`** | `+0.00/+0.00` | `-1.39/-8.91` | `+1.25/-4.52` | `correct_abstain` |

> **Dual-Stage Separation Confirmed**: Together with AntMoving (`RetinaNet`/`FCOS`), we now have symmetric evidence for **both stages**: Stage-2 protects against Stage-1-only (`PhysGate-0.25`) crashes on `RetinaNet` (`-8.69 → +0.00 pp`) and `FCOS` (`-0.35 → +0.00 pp`), while **Stage-1 protects against Stage-2-only (`OutputOnly`) regressions on BDD100K `YOLO11m`** (`night_rainy -0.99 → +0.00 pp`, `venue_night -0.18 → +0.00 pp`, `day_rainy -0.02 → +0.00 pp`), achieving **`0/6` negative regressions and `0/6` safety violations** on `YOLO11m BDD100K`.

- **`YOLO11m` BDD100K `s42` Supplements (`eval_supplements.json` — COMPLETE)**:
  - **100% Label-Free `B_unlab` Agreement Extended to `48/48` (`100.0%`) at `N_ref >= 128`**: On `YOLO11m BDD100K`, `B_unlab` achieves **`6/6 = 100%`** exact Stage-1 agreement with `B_lab` already at `N_ref = 64, 128, 192` (passing `synth_dark_055` & `synth_dark035_warm`, rejecting `venue_night`, `day_rainy`, `night_rainy`, `blur_noise`).
  - **All-BN & Gradient TTA Baselines on Real BDD100K Shifts**:
    - `AdaBN-AllBN`: catastrophic collapse on every regime (`venue_night -16.28/-25.55 pp`, `night_rainy -19.56/-25.95 pp`, `day_rainy -7.02/-6.41 pp`).
    - `MixNorm-AllBN (a=0.25)`: severe regressions on real shifts (`venue_night -4.80/-4.11 pp`, `night_rainy -6.32/-4.52 pp`, `day_rainy -1.00/-0.68 pp`).
    - `Tent-N64` & fixed `SAR-N64`: hurt BOTH target & source on all 3 real shifts (`venue_night -0.14/-0.61`, `day_rainy -0.17/-0.16`, `night_rainy -0.39/-0.49`), whereas `POFA-v1` achieved `0/6` neg & `0/6` violations.
    - `Mid2 / Late2 BN (a=0.25)`: near-zero target gain (`+0.00` to `+0.11 pp`), confirming early stem BNs carry the photometric signal.

- **`RT-DETR-L` (Vision Transformer) BDD100K `s42` (`R=640`, `id_test` Source `AP = 30.57%`, `cond(A5) 22.38 → 3.08` [7.3×], $\theta_{\min}(A_3,B)=35.96^\circ$) — Complete 6-Regime POFA Table**:

| BDD100K Regime | Base Tgt (%) | **`POFA-v1` (Dual-Stage)** | `PhysGate-0.25` | `PhysGate-0.50` | `OutputOnly` |
|---|---:|---:|---:|---:|---:|
| `id_test_synth_dark_055` | 30.24 | **`prbn_3ax_obl (+0.09/-0.43)`** | `+0.11/-0.12` | `+0.01/-0.28` | `+0.09/-0.43` |
| `synth_dark035_warm` | 28.76 | **`a025 (+0.45/-0.21)`** | `+0.45/-0.21` | `+0.49/-0.64` | `+0.45/-0.21` |
| `day_rainy` | 31.42 | **`keep (+0.00/+0.00)`** | `+0.00/+0.00` | `+0.00/+0.00` | **`-0.28/-0.30`** |
| `synth_dark055_blur_noise` | 10.49 | **`keep (+0.00/+0.00)`** | `+0.00/+0.00` | `+0.00/+0.00` | `+0.00/+0.00` |
| `venue_night` | 23.46 | `a025 (-0.21/-0.18)` | `-0.21/-0.18` | `-1.11/-0.61` | `-0.21/-0.18` |
| `night_rainy` | 24.34 | `a025 (-0.19/-0.20)` | `-0.19/-0.20` | `-1.46/-0.76` | `-0.19/-0.20` |

  > `RT-DETR-L` achieves **`0/6` safety violations** (`worst d_src = -0.43 pp`), cleanly abstaining on `day_rainy` (where `OutputOnly` regresses `-0.28/-0.30`) and `blur_noise`, while avoiding `PhysGate-0.50`'s `-1.11 / -1.46 pp` drops on real `venue_night / night_rainy` (mild `-0.21 / -0.19 pp` at `a025`).

- **`RT-DETR-L` BDD100K `s42` Supplements (`eval_supplements.json` — COMPLETE)**:
  - **100% Label-Free `B_unlab` Agreement Extended to `54/54` (`100.0%`) at `N_ref >= 128`**: On Vision Transformer `RT-DETR-L BDD100K`, `B_unlab` matches `B_lab` **`6/6 = 100%`** already at `N_ref = 32, 64, 128, 192`.
  - **All-BN Methods Collapse Completely on Hybrid Transformer**: `AdaBN-AllBN` drops AP to ~`0%` (`venue_night -23.46/-30.57 pp`, `night_rainy -24.33/-30.56 pp`, `synth_dark_055 -29.01/-29.74 pp`), `MixNorm-AllBN (a=0.25)` crashes **`-17.22/-13.72 pp`** (`venue_night`) & **`-17.12/-14.75 pp`** (`night_rainy`), and `Tent-N64` / `SAR-N64` hurt both target & source on real `venue_night` (`-0.42/-0.69`, `-0.42/-0.53`) and `night_rainy` (`-0.35/-0.60`, `-0.43/-0.54`); `Mid2/Late2 BN` yield `~0 pp` (`-0.04` to `+0.08`).

- **`Faster R-CNN + ConvNeXt-Tiny` (0-BN, 22 LayerNorm Negative Control) BDD100K `s42` (`eval_convnext_bdd100k_s42.json` — COMPLETE)**:
  - Source `id_test` `AP = 20.17%` (`raw_cov = 76.92%`, `score_med = 0.9283`):
    - Pure photometric shifts: `synth_dark_055` = `19.86%` (**only `-0.31 pp`**), `synth_dark035_warm` = `19.10%` (**only `-1.07 pp`**) — confirming BN running stats are the main amplifier of pure photometric shifts.
    - Real compound shifts: `venue_night` = `14.58%` (**`-5.59 pp`**), `night_rainy` = `16.77%` (**`-3.40 pp`**), `blur_noise` = `6.68%` (**`-13.49 pp`**), `day_rainy` = `21.44%` (`+1.27 pp`) — proving real compound degradation transcends BN normalization.

- **Local 4090 Milestone (`19:08 CST`)**: **`AntMoving` is now 100% COMPLETE across ALL 7 families × 3 seeds (`s42/s43/s44`) + `ConvNeXt` 0-BN** (`fasterrcnn / fcos AntMoving s43` POFA + supplements archived in `reports/cross_family/local4090_snapshot/`).
- **`Faster R-CNN R50-v2` BDD100K `s42` (`none` & `bright` Photometric-Aug Control) — BOTH COMPLETE**:
  - `none` (`Src AP = 25.37%`, `cond(A5) 15.78 → cond(A3) 1.72` [9.2×], $\theta_{\min}(A_3,B)=37.55^\circ$): `POFA-v1` achieves **`0/6` negative, `0/6` violations** (Stage-2 rescues `PhysGate-0.25` regressions on `venue_night -0.24` & `night_rainy -0.66 → +0.00 pp`), while `DUA-N64` degrades `venue_night -0.47/-1.16`, `night_rainy -0.23/-1.26`, and triggers source crashes `-1.69 / -4.12 pp` on `synth_dark035_warm / blur_noise`.
  - `bright` control (`Src AP = 25.43%`, `cond(A5) 15.46 → cond(A3) 1.76` [8.8×], $\theta_{\min}(A_3,B)=35.91^\circ$): adding brightness augmentation raises dark base AP (`synth_dark035_warm 21.80→23.41`, `night_rainy 20.21→21.48`), yet `POFA-v1` STILL achieves **`0/6` negative, `0/6` violations** — blocking `PhysGate-0.25`'s **`-1.79 pp`** crash and `DUA-N64`'s **`-1.84 / -1.37 pp`** crash on `night_rainy`!

- **PRO 6000 Live Status (`20:10 CST`, GPU `99%`, VRAM `40.3/97.9 GiB`, RAM `64.1/118.1 GB`, Disk `27 GB` free)**:
  - **`Stage A3 TiROD s42` Cross-Family Results (`RT-DETR-L`, `YOLO11m`, `Faster R-CNN` POFA + `RT-DETR-L`/`YOLO11m` Supplements COMPLETE!)**:
    - **`RT-DETR-L` TiROD `s42`** (`Src AP = 51.36%`, `cond 71.29 → 4.37` [**16.3×**], $\theta_3=42.91^\circ$): `POFA-v1` **`0/6` neg, `0/6` viol** vs `DUA-N64` `6/6` source crashes (`-2.98` to `-7.45 pp`), `AdaBN-AllBN` total collapse to `0.00%` (`-51.36 pp` source), `MixNorm-AllBN` `-32.02/-32.45 pp`, `Tent/SAR` source drops `-1.92` to `-2.62 pp`; `B_unlab` **`6/6` at `N_ref=64/128/192`**.
    - **`YOLO11m` TiROD `s42`** (`Src AP = 37.85%`, `cond 55.21 → 2.90` [**19.0×**], $\theta_3=39.10^\circ$): `POFA-v1` **`0/6` neg, `0/6` viol** (Stage-2 blocks `PhysGate-0.25`'s `-0.38 pp` on `Low_Fog`) vs `DUA-N64` `3/6` source crashes (`-4.23/-4.00/-1.93 pp`), `AdaBN-AllBN` `0.00%` (`-37.85 pp` source), `MixNorm-AllBN` `-17.68/-19.68 pp`; `B_unlab` **`6/6` at `N_ref=64/128`** (**cumulative `66/66 = 100.0%` at `N_ref=128` across 11 runs × 3 benchmarks!**), `5/6` at `N_ref=192`.
    - **`Faster R-CNN` TiROD `s42`** (`Src AP = 45.43%`, `cond 36.51 → 2.71` [**13.5×**], $\theta_3=41.13^\circ$): `POFA-v1` **`0/6` neg, `0/6` viol** vs `DUA-N64` **`6/6` catastrophic source crashes** (`-1.74` to **`-12.78 pp`**!).
  - Clean sequential TiROD backfill (`fcos_r50, retinanet_r50_v2`, `PID 26991`, `max_parallel=1`) launched with `57.6 GiB` free VRAM; `supp_fasterrcnn_bdd100k_s42/bright_s42`, `pofa_rtdetr_bdd100k_bright_s42`, and `supp_fasterrcnn_tirod_s42` running cleanly.
- **Local 4090 Complete Milestone (`19:55 CST`)**: **ALL 3 benchmarks × 3 seeds (28 regimes) of `SPAN + C-TTA` COMPLETE (`618ea90`)** — `CTTA-a025` strictly Pareto-dominates all 1-pass baselines overall (`+2.57 pp` #1, `-0.21 pp` ΔSrc, `2/28` neg, `2/28` viol vs `DUA +2.40 / -1.96 / 19/28` and `POFA +1.68 / -0.27 / 5/28`), with `0/12` neg & `0/12` viol on 3-seed `BDD100K`!

---

## 7. Next-Gen Research Track: IROR Oracle & Single-Pass `SPAN` + `C-TTA`

- **Stage-1 IROR Oracle** ([IROR_STAGE1_ORACLE_REPORT.md](file:///C:/Users/16275/Desktop/VISAGE/reports/iror_stage1/IROR_STAGE1_ORACLE_REPORT.md)): **ALL 3 benchmarks (`AntMoving` + `TiROD` + `BDD100K`) COMPLETE** (`3aff9e9`).
- **Single-Pass (`1.0x`) `SPAN` & `C-TTA` Paradigms** ([SPAN_CTTA_REPORT.md](file:///C:/Users/16275/Desktop/VISAGE/reports/span_ctta/SPAN_CTTA_REPORT.md)): **ALL 3 benchmarks × 3 seeds (28 regimes) COMPLETE** (`618ea90`).

---

## 8. Next Automatic Sync Milestones

- **Next check (`20:40 CST`)**: Pull completed PRO 6000 `pofa_rtdetr_bdd100k_bright_s42`, `supp_fasterrcnn_bdd100k_s42/bright_s42`, `supp_fasterrcnn_tirod_s42`, `fcos/retinanet_tirod_s42`, and `convnext_tirod_s42`.
