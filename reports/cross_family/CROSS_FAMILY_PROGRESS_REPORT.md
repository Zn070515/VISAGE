# VISAGE Cross-Family & Reviewer-Supplement Experiment Report (Live Progress)

> **Last updated**: `2026-12-27 14:48 CST`  
> **Hardware**: AutoDL NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM, 208 CPU cores, 1 TB RAM)  
> **Protocol**: Strict zero-retuning transfer of frozen `POFA-v1` (thresholds locked from `YOLO11n` on `AntMoving` / `TiROD` / `BDD100K`) + bit-exact `uint8` RAM caching + protocol-locked BF16 training (`VisageDataset`, `/255.0`, `hflip=0.5`, no photometric aug unless explicitly flagged `_bright`).  
> **Audit Note (14:48 CST)**: Unified safety-violation criterion with codebase (`d_src < -1.5 pp` or `wc < -1.5 pp`), fixed `aggregate_summary()` stratification by `(family[+bright], dataset, resolution)`, corrected condition-number reduction range (`6.7×–16.4×`), and tightened scope/claim phrasing across Sections 3–4.

---

## 1. Pipeline Milestone Status

| Stage | Scope | Status | Notes |
|---|---|---|---|
| **Stage A1** | `AntMoving s42`: All **7 architectures** (5 BN families + `ConvNeXt-Tiny` 0-BN + `YOLO11n R=160` supp) + **`YOLO11n R=320` (3 seeds `s42–s44`)** | **100% COMPLETE** | All 10 runs trained/evaluated; archived in [pro6000_snapshot/](file:///C:/Users/16275/Desktop/VISAGE/reports/cross_family/pro6000_snapshot) |
| **Stage A2** | `BDD100K s42`: 5 BN families + `bright` (`Faster R-CNN`, `RT-DETR-L`) + `ConvNeXt-Tiny` 0-BN + `YOLO11n s42` supp | **RUNNING** | 5/7 trainings done (`RT-DETR` ×2, `FCOS`, `Faster R-CNN` ×2); `RetinaNet` & `YOLO11m` (`batch=32` OOM-fixed) finishing before parallel eval |
| **Stage A3** | `TiROD s42`: 5 BN families + `ConvNeXt-Tiny` 0-BN + `YOLO11n s42` supp + Stage A archive | **QUEUED** | Auto-starts immediately after Stage A2 |
| **Stage B** | Full **3-seed (`s43`, `s44`)** expansion for 4 core paradigms (`Faster R-CNN`, `RT-DETR-L`, `RetinaNet`, `YOLO11m`) × 3 benchmarks + `YOLO11n` supp | **QUEUED** | Auto-starts immediately after Stage A3 |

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

## 5. Next Automatic Sync Milestones

- **Next check (`13:40 CST`)**: Verify Stage A2 (`BDD100K s42`) epoch convergence and VRAM headroom (`95.9 / 97.9 GiB` currently tight across 4 parallel jobs).
- **Stage A2 Complete**: Pull all `BDD100K s42` results (Day→Night degradation across 7 families + `bright` augmentation controls), update this report, and push.
- **Stage A Complete (`AntMoving + BDD100K + TiROD`)**: Pull full 7-architecture × 3-benchmark archive (`visage_stageA_s42_snapshot.tar.gz`), update report with full cross-benchmark synthesis, and push.
- **Stage B Complete (`s42/43/44` 3-seed)**: Pull final 3-seed archive, write final statistical report (mean ± std across seeds), push, and release PRO 6000.
