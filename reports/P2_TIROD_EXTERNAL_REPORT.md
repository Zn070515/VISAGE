# P2 TiROD external validation report (13-class, tirod_v1; exploratory)

Date: 2026-12-18 · Status: exploratory external validation on a second real robot-vision dataset (TiROD, `pastifra/TiROD`, HF revision e2c32d1d…44f0).
Data: `data/TiROD` (16,870 files, 5.62 GB); converted with `scripts/prepare_tirod.py` to `deliverables/tirod_{manifest,split,annotations}` (data_version `tirod_v1_2026-12-18_r2` (superseded by `tirod_v1_2026-12-18_r3` for future runs: split-aligned 30-frame blocks and lineage-aware IDs), SHA-256 recorded and verified).
Protocol `tirod_v1`: 16 annotated folders (Hugging Face release contains annotations only for these; 14 other folders are image-only and ignored):
- `train` / `val` / `id_test`: Domains 1–4 `High`, split by **contiguous frame time blocks** 70/15/15 with >=10-frame embargo (not random frames) → 2,108 / 380 / 420 images (6,603 / 1,130 / 1,211 boxes).
- OOD venue (Domain5, never seen in training): `venue_high` 515 imgs, `venue_low` 414, `venue_fog` 929 (Domain5 High_Fog+Low_Fog), `venue_rain` 929 (High_Rain+Low_Rain).
- `group_id` = 30-frame contiguous block within split (split-tagged; no cross-split groups). 13 classes kept as provided (no merging into AntMoving 5-class taxonomy).
Training: YOLO11n explicit-tensor adapter, imgsz=160, batch=64, 20 epochs, hflip 0.5, SGD lr0=0.01, FP32, seeds 42–46, val-only selection. Two inits: random (5 conditions × 5 seeds = 25 runs) and partial `yolo11n.pt` v8.4.0 pretrained init (rgb_full × 5 seeds = 5 runs; loaded 448/499 tensors = backbone+neck+cv2 regression branch+BN stats; skipped 51 tensors = entire cv3 classification branch because its width depends on nc, so classification branch is random — conservative baseline). All 30 runs exit=0, 2026-12-18 16:34–17:04; aggregate `runs/p2_tirod_rand/tirod_external_summary.json`.

**Weather-lineage caveat:** Fog/Rain folders are Albumentations-style derived variants of the same underlying frames: `combined_annotations.json` image lists and annotations have identical SHA-256 for Domain5 High / High_Fog / High_Rain (515 img / 680 boxes) and Domain4 High / High_Fog / High_Rain (674 img / 1825 boxes). `venue_fog` and `venue_rain` therefore share scene lineage with `venue_high`/`venue_low` and must not be treated as independent captures. Later protocol `r3` records explicit capture_id/frame_id/lineage_id/temporal_group_id and splits at 30-frame block granularity.

**Critical class-support caveat (discovered after training):** Domain5 contains only 3 classes — `ball`, `bucket`, `gardening tool` — and `gardening tool` has **zero training instances** anywhere in train/val/aux (all 894 boxes are in Domain5). The evaluator macro for venue splits therefore averages 3 classes, one of which is necessarily 0 (unseen class); to avoid this artifact we report both the official 3-class macro and a **seen-class macro over {ball, bucket}**. In-domain splits have different class support: val has 12 classes (incl. 6 bycicle boxes, no gardening tool), id_test has 9 classes (no bag/broom/bycicle/gardening tool). Cross-split macro comparisons are therefore class-composition-sensitive.

## 1. In-domain vs OOD (AP50:95 %, mean ± SD over seeds 42–46)

| init / condition | val | id_test | venue_high | venue_low | venue_fog | venue_rain |
|---|---:|---:|---:|---:|---:|---:|
| random rgb_full | 2.32 ± 0.57 | **10.14 ± 1.71** | 0.04 ± 0.05 | 0.23 ± 0.32 | 0.16 ± 0.15 | 0.07 ± 0.14 |
| random ycc_full | 2.16 ± 0.70 | 9.18 ± 1.97 | 0.05 ± 0.05 | 0.19 ± 0.24 | 0.15 ± 0.13 | 0.01 ± 0.01 |
| random luma75 | 1.86 ± 0.39 | 8.63 ± 3.32 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.04 | 0.00 ± 0.00 |
| random balanced75 | 2.00 ± 0.40 | 8.35 ± 0.89 | 0.01 ± 0.01 | 0.04 ± 0.04 | 0.04 ± 0.03 | 0.00 ± 0.00 |
| random chroma75 | 2.13 ± 0.76 | 8.40 ± 2.70 | 0.05 ± 0.07 | 0.09 ± 0.15 | 0.09 ± 0.13 | 0.01 ± 0.02 |
| **pretrained rgb_full** | **7.27 ± 0.34** | **19.26 ± 1.38** | **1.59 ± 0.50** | **1.60 ± 0.68** | **1.14 ± 0.32** | **0.47 ± 0.28** |

Pretrained − random rgb_full paired deltas (pp): val +4.95±0.63, id_test **+9.13±2.39**, venue_high +1.55±0.47, venue_low +1.37±0.96, venue_fog +0.98±0.45, venue_rain +0.40±0.38 (5/5 positive except rain 4/5).

## 2. Seen-class decomposition (ball, bucket) on venue vs ID

Venue 3-class macro is dominated by support composition; the two classes that actually appear in training:

| init / condition | id_test ball / bucket | id_test seen2 | venue_high seen2 | venue_low seen2 | venue_fog seen2 | venue_rain seen2 |
|---|---:|---:|---:|---:|---:|---:|
| random rgb_full | 0.00 ± 0.01 / 19.32 ± 11.73 | 9.66 ± 5.87 | 0.06 ± 0.07 | 0.35 ± 0.48 | 0.25 ± 0.22 | 0.11 ± 0.21 |
| random ycc_full | 0.01 / 18.07 | 9.04 ± 6.19 | 0.07 ± 0.07 | 0.28 ± 0.36 | 0.23 ± 0.19 | 0.01 ± 0.02 |
| random luma75 | 0.02 / 6.71 | 3.36 ± 3.88 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.06 | 0.00 ± 0.01 |
| random balanced75 | 0.12 / 11.75 | 5.93 ± 2.53 | 0.02 ± 0.01 | 0.06 ± 0.06 | 0.06 ± 0.04 | 0.00 ± 0.00 |
| random chroma75 | 0.01 / 11.99 | 6.00 ± 6.06 | 0.07 ± 0.10 | 0.14 ± 0.23 | 0.13 ± 0.20 | 0.02 ± 0.03 |
| **pretrained rgb_full** | **2.67 ± 1.60 / 37.95 ± 8.60** | **20.31 ± 4.43** | **2.39 ± 0.75** | **2.40 ± 1.02** | **1.71 ± 0.48** | **0.71 ± 0.42** |

Per-class detail (pretrained rgb_full, mean): val bucket 50.33 / potted plant 17.45 / chair 8.00 / cardboard box 5.18 / traffic cone 5.01 / ball 0.35; id_test bucket 37.95 / traffic cone 35.81 / potted plant 34.01 / bottle 22.87 / chair 21.40 / trashcan 10.47 / garden hose 8.07 / ball 2.67. On venue splits only `ball` and `bucket` have seen-class support; `gardening tool` has GT but no training examples (AP 0).

## 3. Observations
1. **Severe ID–OOD decoupling replicates on a second dataset, with much lower absolute AP.** Random-init ID test is 8.4–10.1% (macro over 9 supported classes) while venue macro is 0.0–0.23% and venue seen2 is 0.00–0.35%. The drop is ~2 orders of magnitude and consistent across all 5 sampling conditions and 5 seeds.
2. **Pretraining raises all splits but does not close the OOD gap.** Partial YOLO11n pretrained init improves id_test from 10.14→19.26 (+9.1 pp) and venue macro to 0.47–1.60 / seen2 0.71–2.40, yet venue remains ~1–3% for seen classes (vs ID seen2 20.3%). Unlike AntMoving (where pretrained rgb_full reached venue 57%/white 27%), TiROD Domain5 remains almost completely unsolved at 20 epochs / 160 input — the domain shift here is harder (unseen environment + different object/scene composition + unseen class).
3. **Class-specific failure is visible in external data too**: even with pretraining, `ball` has very low AP in ID (2.67) and near-zero OOD (0.4–3.7), whereas `bucket` reaches 38.0% ID but collapses to 1.0–3.2% OOD; `gardening tool` is entirely absent from training. The `val` split has lower macro than `id_test` (class support differs: val 12 classes incl. rare bycicle, id_test 9 classes) — cross-split macro comparisons must account for class composition.
4. **Sampling allocation remains secondary and no chroma-first advantage appears.** Random-init ordering on id_test: rgb_full 10.14 > ycc_full 9.18 > luma75 8.63 ≈ chroma75 8.40 ≈ balanced75 8.35 (seed SD 0.9–3.3 pp); channel-reduced conditions are weak on venue (seen2 ≤0.14). Differences are far smaller than the domain-shift/pretraining effects, consistent with the AntMoving conclusion that input-channel allocation is not the dominant lever.
5. TiROD 20-epoch models are clearly underfit (val 2.3%, id 10%; pretrained 7.3/19.3%; best epoch often at 19–20 on AntMoving); conclusions about relative condition performance in TiROD are preliminary and should be rechecked with longer training / stronger baselines before being treated as confirmatory.

## 3b. Sanity baselines under protocol r3 (`tirod_v1_2026-12-18_r3`, pretrained YOLO11n, rgb_full, seed 42)

Protocol r3 regenerated splits at 30-frame-block granularity with split-free `group_id` and lineage IDs:
train 2,070 / val 360 / id_test 398 images; venue_high 515 / venue_low 414 / venue_fog 929 / venue_rain 929. One-seed sanity runs (`runs/p2_tirod_sanity_v3/`; 2 concurrent):

| config | best_ep | train_s | val | id_test | venue_high | venue_low | venue_fog | venue_rain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pretrained 160×160, 40 epochs | 34 | 330 | 6.88 | 20.26 | 0.95 | 1.51 | 0.64 | 0.56 |
| **pretrained 320×320, 20 epochs** | 18 | 190 | 13.35 | **31.41** | **9.07** | **5.98** | **6.11** | 1.56 |
| **pretrained 640×640, 20 epochs** | 19 | 281 | **21.79** | **32.04** | **14.38** | **14.15** | **12.22** | **2.92** |

(AP50:95 macro %; AP50 at 640: val 38.52 / id_test 51.50 / venue_high 21.24 / venue_low 22.14 / venue_fog 21.86 / venue_rain 4.32.)

Observations:
1. **Input resolution is the dominant factor for TiROD at fixed 20 epochs**: 160→320 raises id_test 19–20→31.4 and venue_high 1→9.1; 640 reaches venue_high 14.38 / id_test 32.04 / val 21.79. The earlier 160-input 20-epoch TiROD experiments were largely in a resolution-limited floor-effect regime; future external validation should use 320/640 (and longer training) to test sampling/mechanism effects.
2. **High vs Low illumination remains nearly identical** under pretrained 640 (venue_high 14.38 vs venue_low 14.15; both AP50 ~21–22%), reinforcing that the Domain5 drop is not primarily low-light; fog is moderately lower (12.22) and rain is much harder (2.92).
3. `gardening tool` remains AP=0 (no training instances); venue macro remains diluted by this unseen class. Under 640, `ball` venue_high AP50:95 ~25.4%, `bucket` ~17.7% (seen-class macro ~21.6% at high vs ID ~?). External protocol should use shared-class metrics or add training data for gardening tool.
4. Old r2 results (2,108/380/420 train/val/id) and r3 (2,070/360/398) differ slightly in split composition; both show the same resolution/floor-effect conclusion, but only r3 should be used going forward.

## 4. Caveats / next steps
- **Unseen-class contaminates venue macro**: Do not report the 3-class venue macro without noting `gardening tool` is untrained; primary external venue metric should be the seen-class {ball, bucket} macro or a protocol that excludes unseen classes.
- `Domain5` is not only an appearance domain shift but also a **class-set shift** (only 3 of 13 classes vs 9–12 in ID); a fairer OOD benchmark should either train on all 13 classes (requires another source of gardening tool images) or evaluate only shared classes (seen2 reported).
- Only rgb_full was tested with pretrained init; other conditions with pretrained RGB-channel-mismatched backbones were not run on TiROD; same caveat as AntMoving applies.
- 5 seeds, 20 epochs, no test-set bootstrap, no per-GT mechanism diagnostics yet on TiROD; exploratory.
- Next: use 320/640 inputs and longer/stronger TiROD baselines before sampling/mechanism comparisons; evaluate shared classes or supply gardening-tool training data; run per-GT error decomposition/pre-NMS and BN-recalibration diagnostics on TiROD to test whether the early-BN mechanism generalizes externally; investigate the rain-specific drop and the pretrained channel-mismatch confound.
