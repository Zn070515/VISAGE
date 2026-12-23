# P2 External Confirmatory Protocol (Phase A): BDD100K Day → Night Data Audit, Split Lock & Cloud Throughput Benchmark

- **Date**: 2026-12-23
- **Status**: Phase A complete & frozen before any confirmatory target-domain evaluation (`bdd100k_v1_day2night_2026-12-23`)
- **Codebase**: VISAGE `HEAD e34a54a` + BDD100K formal dataset adapter (`src/visage/external.py`, `scripts/prepare_bdd100k.py`, `scripts/bn_safety_observables.py`, `scripts/bdd100k_eval_suite.py`; `pytest tests -q`: 35 passed locally / 32 passed, 3 private-data skipped on Colab Linux)
- **Primary Artifact Sources**:
  - `deliverables/bdd100k_data_version.json`
  - `deliverables/bdd100k_audit.json`
  - `deliverables/bdd100k_manifest.csv` · `deliverables/bdd100k_split.csv` · `deliverables/bdd100k_annotations.jsonl`
  - `work/colab_bdd100k/phase_a_bench_t4.json`

---

## 1. Scientific Role & Pre-Registered Confirmatory Boundary

This track serves as an **independent, public external confirmatory validation** of the mechanisms observed on AntMoving (private 5-class robotic dataset, positive early-BN response) and TiROD (public 13-class robotic dataset, negative BN boundary):

1. Does **category-specific pre-NMS failure** (good raw localization with suppressed class scores vs joint collapse) replicate under natural daytime → night shift and controlled synthetic darkening?
2. Do **early single-layer BN recalibration** (`model.0.bn`, `model.1.bn`, `model.2.cv1.bn`), **source–target interpolation** (`α = 0.5`), **full sequential AdaBN**, and **target-free synthetic dark calibration** replicate, or fail?
3. How does **training-time brightness augmentation** (`Uniform[0.6, 1.4]`) interact with test-time BN adaptation on an independent domain?
4. Can **label-free BN safety observables** (`z_mean_abs`, `log_var_ratio`, cross-subset stability, prediction consistency) separate positive vs negative adaptation regimes across AntMoving, TiROD, and BDD100K?

**Pre-registration commitment**: Negative or null results on BDD100K are valid confirmatory outcomes and will be reported verbatim. No layer selection, `α` tuning, or checkpoint selection may use `id_test` or `venue_night`.

---

## 2. Data Provenance, License & Integrity Lock

| Archive | Official Endpoint | Bytes | SHA-256 |
|---|---|---:|---|
| Images (`bdd100k_images_100k.zip`) | `http://dl.yf.io/bdd100k/bdd100k_images_100k.zip` | 5,669,071,832 | `afd149eadb49657ef5ad7bb6e9d77cc8b7927a576ee2b475b720028274e02784` |
| Labels (`bdd100k_labels.zip`) | `http://dl.yf.io/bdd100k/bdd100k_labels.zip` | 189,638,612 | `7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a` |

- **License**: UC Berkeley / BAIR Open Research Commons License (non-commercial academic/research use; raw images and annotations are excluded from public git history).
- **Provenance note**: The legacy `dl.yf.io` file named `bdd100k_det_20_labels.zip` was audited and found to contain 2,000 test JPEGs rather than JSON annotations, and was discarded. Official per-image 100k JSON annotations (`bdd100k_labels.zip`, 70,000 official train + 10,000 official val, 0 duplicate names, 0 missing images) were verified and mapped deterministically to the canonical 10-class BDD100K detection taxonomy (`person → pedestrian`, `motor → motorcycle`, `bike → bicycle`; non-box `poly2d` lane/drivable labels ignored; 395 train + 52 val degenerate/out-of-bounds boxes dropped). Spot-checking 200 random manifest images confirmed uniform `1280×720` resolution (`{(1280, 720)}`).
- **Locked artifact hashes (`bdd100k_v1_day2night_2026-12-23`)**:
  - `split_sha256`: `6286638140827a41c44a5209ec974533a5885c0d895d99b6fab0e179907710f3`
  - `bdd100k_manifest.csv`: `646b3f01dd4028bb9b1e6ef081283fd2545ec3e74ae85c61e5ebcd01bb1ce1b1`
  - `bdd100k_split.csv`: `7cf3ce802ea1911aeb2f18817a9c30a3365ee1551c076633e63680299c99dfd8`
  - `bdd100k_annotations.jsonl`: `1bbf426822df2e3e502382835ebd43051a77a02eee79746093701c6179a4a9a6`

---

## 3. Split Design, Leakage Audit & Class-Support Profile

### 3.1 Time-of-Day Filtering & Prefix-Disjointness Audit
- Official `train` (70,000): `daytime` 36,800 · `night` 28,028 · excluded `dawn/dusk` 5,033 · excluded `undefined` 139.
- Official `val` (10,000): `daytime` 5,258 · `night` 3,929 · excluded `dawn/dusk` 778 · excluded `undefined` 35.
- **Prefix-leakage guard result**: Grouping by the 8-hex clip prefix (`<prefix>-<clip>.jpg`) caught **908** official-train night images sharing a prefix with assigned daytime splits (`train`/`val`/`calib_day`). Those 908 images were excluded prior to drawing `calib_night`, enforcing **100% prefix disjointness across `train`, `val`, `calib_day`, and `calib_night`**.
- **Documented official-split overlaps**: Official `train` vs official `val` shares only **1** prefix (`fe189115`); within official `val`, `id_test` (daytime) and `venue_night` (night) share 209 prefixes (retained intact because official `val` is preserved in full as the standard benchmark test set, and documented transparently).

### 3.2 Locked Split Summary & Scale-Bin Distribution

| Split | Source | Images | Unique Prefixes | Total Boxes | Low-Support (`<30`) | `<8px` @ `R=320` | `<8px` @ `R=640` |
|---|---|---:|---:|---:|---|---:|---:|
| `train` | official train (day) | 10,003 | 6,653 | 199,411 | none | 55.2% | 20.8% |
| `val` (`val_day_dev`) | official train (day) | 1,507 | 988 | 29,657 | `train` (7) | 54.7% | 20.4% |
| `calib_day` | official train (day) | 1,000 | 657 | 19,396 | `train` (1) | 54.6% | 21.2% |
| `calib_night` | official train (night) | 1,003 | 617 | 16,459 | `train` (1), `motorcycle` (24) | 55.4% | 21.2% |
| `id_test` | official val (day, full) | 5,258 | 3,451 | 105,388 | `train` (8) | **55.2%** | **20.5%** |
| `venue_night` | official val (night, full) | 3,929 | 2,349 | 64,951 | `train` (6) | **55.7%** | **20.4%** |

### 3.3 Per-Class Box Support on Final Isolated Test Splits

| Class | `train` | `val` | `id_test` (Day) | `venue_night` (Night) | In `supported_classes_ge30`? |
|---|---:|---:|---:|---:|---|
| `car` | 109,859 | 16,394 | 57,833 | 35,927 | Yes |
| `traffic sign` | 36,230 | 5,368 | 19,475 | 12,841 | Yes |
| `traffic light` | 24,224 | 3,492 | 12,867 | 11,873 | Yes |
| `pedestrian` | 17,812 | 2,737 | 9,366 | 2,843 | Yes |
| `truck` | 6,277 | 911 | 3,125 | 747 | Yes |
| `bus` | 2,343 | 336 | 1,156 | 302 | Yes |
| `bicycle` | 1,264 | 213 | 751 | 191 | Yes |
| `rider` | 813 | 129 | 478 | 125 | Yes |
| `motorcycle` | 559 | 70 | 329 | 96 | Yes |
| `train` | 30 | 7 | 8 | 6 | **No (`<30` boxes)** |

### 3.4 Documented Natural Day-vs-Night Confounders (Why Synthetic Dark Control Is Mandatory)
- **Weather label shift**: `id_test` is 33.5% `clear` / 19.8% `overcast` / 12.1% `partly cloudy` / 18.9% `undefined`, whereas `venue_night` is **83.3% `clear`** (cloud cover is rarely annotated at night).
- **Scene & class-prior shift**: `city street` rises from 58.3% (`id_test`) to 65.7% (`venue_night`), while `residential` drops from 16.4% to 7.1%; `pedestrian` boxes per image drop ~2.5× while `traffic light` boxes per image rise ~1.2×.
- **Scale floor risk at `R=320`**: Over **55%** of boxes fall below 8 px equivalent side at `R=320` (exact symmetric letterbox `1280×720 → 320×180`, pad 70 px top/bottom), dropping to **~20.5%** at `R=640`. Our pre-registered floor-check rule (`val_day_dev` `AP50:95_macro_supported < 18.0%` or ≥2 of `{car, pedestrian, traffic light, traffic sign}` `< 5.0%`) will objectively govern whether `R=640` is triggered.

---

## 4. Colab Provisioning Audit & Real Throughput Benchmark

### 4.1 Cloud Availability & Cost Audit
- **Account balance**: Started at `280.00 CU`; Phase A (including brief initial probes, 5.5 GB download at **64 MiB/s**, full 80k-image audit, and 6-case T4 throughput benchmark) consumed **`0.60 CU` total**, leaving **`279.40 CU`** (`Active assignments: 0`).
- **Dynamic GPU availability observation**: Consistent with Google Colab's dynamic allocation policy, `A100`, `G4`, and CLI `L4` returned HTTP `503` (capacity unavailable; verified in Colab web UI which reported *"The selected GPU type was not available"* and fell back to `L4`). `T4` (`1.32 CU/hr`, 15 GB VRAM, 2 vCPU, 12 GB RAM, 236 GB `/content` SSD) provisioned reliably in ~5 seconds.

### 4.2 T4 Throughput Benchmark (`R=320`, 1,024 train / 256 val, 2 epochs, YOLO11n partial COCO init)

| Case | Procs | Batch | Workers | AMP | Wall (s) | Steady Epoch (s) | Peak VRAM (MB) | GPU Util Mean / P90 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `tr_1p_b32_w2_fp32` | 1 | 32 | 2 | fp32 | 166.94 | 14.25 | 2,535 | 6.1% / 31.7% |
| `tr_1p_b64_w0_fp32` | 1 | 64 | 0 | fp32 | 149.77 | 15.06 | 4,471 | 6.8% / 32.4% |
| **`tr_1p_b64_w2_fp32`** | **1** | **64** | **2** | **fp32** | **139.62** | **13.55** | **4,469** | **7.2% / 32.8%** |
| `tr_1p_b64_w4_fp32` | 1 | 64 | 4 | fp32 | 145.02 | 14.16 | 4,471 | 7.8% / 34.2% |
| `tr_1p_b64_w2_fp16` | 1 | 64 | 2 | fp16 | 115.76 | 13.33 | 2,681 | 5.6% / 26.0% |
| `tr_2p_b64_w2_fp32` | 2 | 64 | 2 | fp32 | 300.11 | 27.71 (×2) | 8,939 | 6.8% / 29.7% |

### 4.3 Bottleneck Analysis & Calibrated Compute Routing Decision
- **T4 bottleneck**: On a 2-vCPU Colab T4, `1280×720` JPEG decoding + explicit-tensor sampling + per-epoch CPU `COCOeval` completely saturate the 2 vCPUs (`gpu_util_mean = 7.2%`). Adding a second concurrent process (`2p`) yields **zero speedup** (27.71 s vs 2 × 13.55 s).
- **Calibrated Phase B plan** (6 models: `YOLO11n pretrained R=320`, `batch=64`, `FP32`, `photometric ∈ {none, brightness}` × `seeds ∈ {42, 43, 44}`):
  - Because `A100` remained unavailable (`503`) on re-probe and the local workstation (`RTX 4090 24 GB + Ryzen 9 9950X 16C/32T + 96 GB RAM`) is now idle following completion of `work/run_photo_bn_interaction.sh`, Phase B is routed to the **local RTX 4090 at 0 CU cost** (~45–60 min total wall time vs ~5–5.5 hr on 2-vCPU T4).
  - Full **`279.40 CU`** balance is preserved intact for high-VRAM / heavy cloud workloads (such as `R=640` if triggered by the `val_day_dev` floor check once A100/G4 capacity returns).

---

## 5. Frozen Phase B & Phase C Protocol Summary

- **Phase B (6 models, `R=320`, `batch=64`, `epochs=20`, `FP32`)**:
  - `pre320_none_s{42,43,44}` and `pre320_brightness_s{42,43,44}`.
  - Checkpoint selection strictly on `val` (`val_day_dev`); `id_test` and `venue_night` untouched during training.
  - Floor check evaluated on `val_day_dev` immediately after Phase B.
- **Phase C (frozen checkpoints, `scripts/bdd100k_eval_suite.py` + `scripts/bn_safety_observables.py`)**:
  - 8 pre-registered BN interventions (`baseline`, `model.0.bn`, `model.1.bn`, `model.2.cv1.bn`, `α ∈ {0.25, 0.5, 0.75}` interpolation, `early_exact`, `all_exact` sequential AdaBN, source-domain synthetic dark single/interp) at primary `N = 32` + sensitivity `N ∈ {8, 32, 128}`.
  - Evaluated across 4 isolated views: `id_test`, `id_test_synth_dark_055` (`×0.55`), `id_test_synth_dark_unlab` (unlabeled `calib_night/calib_day` luminance ratio), and `venue_night`.
  - Pre-NMS raw detection-head diagnostics + label-free BN safety observables + saved per-image predictions for offline 9950X bootstrap CI and TIDE error decomposition.
