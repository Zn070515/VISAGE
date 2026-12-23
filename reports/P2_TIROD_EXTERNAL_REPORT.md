# P2 TiROD external validation report (13-class, tirod_v1; exploratory)

Date: 2026-12-18 (revised 2026-12-19) · Status: exploratory external validation on a second real robot-vision dataset (TiROD, `pastifra/TiROD`, HF revision e2c32d1d…44f0).
Data: `data/TiROD` (16,870 files, 5.62 GB); converted with `scripts/prepare_tirod.py` to `deliverables/tirod_{manifest,split,annotations}`. **Protocol note:** §1–§2 use the initial r2 protocol/160-input runs (`tirod_v1_2026-12-18_r2`); all corrected analyses from §3b onward use `tirod_v1_2026-12-18_r3` (30-frame block-aligned splits with one-block embargo, split-free group IDs, capture/frame/lineage/temporal-group IDs; train 2070 / val 360 / id_test 398 / venue_high 515 / venue_low 414 / venue_fog 929 / venue_rain 929; split SHA-256 `3af75ef2f61c404591f983b47c5625b710fd6d8532005f2583bc3133894a1fed`). r2 is superseded for ID/OOD interpretation by §3b–§3f.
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

## 3. Initial r2 observations (superseded for ID/OOD interpretation by §3b–§3f)

Initial r2 runs (160 input, 20 epochs, n=5 seeds pretrained rgb_full) showed random id_test 8.4–10.1% vs venue 0.0–0.23%, and pretraining raised id_test to 19.26% with venue 0.47–1.60%. However, as later analysis showed (a) 160-input models were strongly resolution-limited (§3b), (b) Domain5 has only 3 classes and `gardening tool` is untrained, and (c) ID/venue splits differ sharply in class support and target scale (§3c). The earlier statements that TiROD demonstrates "severe ID–OOD decoupling" or that environment shift exceeds illumination/weather shift are therefore **withdrawn/qualified**; the corrected results are below.

## 3b. Sanity baselines under protocol r3 (`tirod_v1_2026-12-18_r3`, pretrained YOLO11n unless noted, rgb_full)

Protocol r3 regenerated splits at 30-frame-block granularity with split-free `group_id` and lineage IDs:
train 2,070 / val 360 / id_test 398 images; venue_high 515 / venue_low 414 / venue_fog 929 / venue_rain 929. `320×320` and `640×640` were run with 5 seeds (42–46); `160×160` seed-42 40 epochs; YOLOv8n row is one seed (s42). Source aggregate: `runs/p2_tirod_sanity_v3/tirod_seeds_summary.json`.

| config | seeds | val | id_test | venue_high | venue_low | venue_fog | venue_rain |
|---|---:|---:|---:|---:|---:|---:|---:|
| pretrained 160, 40 ep | 1 (s42) | 6.88 | 20.26 | 0.95 | 1.51 | 0.64 | 0.56 |
| **pretrained 320, 20 ep** | **5** | **13.13 ± 0.81** | **29.20 ± 1.97** | **10.76 ± 1.75** | **7.17 ± 1.58** | **6.17 ± 1.16** | **1.70 ± 0.94** |
| **pretrained 640, 20 ep** | **5** | **21.33 ± 2.28** | **32.71 ± 2.13** | **16.50 ± 3.14** | **11.47 ± 3.10** | **9.74 ± 2.19** | **3.06 ± 0.37** |
| YOLOv8n pretrained 320, 20 ep | 1 (s42) | 13.71 | 30.14 | 15.96 | 9.66 | 7.64 | 3.14 |

Paired 640 − 320 (5 seeds, pp): val +8.20±2.75; id_test +3.51±3.62; venue_high +5.74±4.27; venue_low +4.30±3.73; venue_fog +3.57±1.63; venue_rain +1.37±0.91.

## 3c. Corrected shared-class analysis, ID bucket anomaly, and scale/support confounds (640, 5 seeds)

Domain5 has only 3 classes (`ball`, `bucket`, `gardening tool`); `gardening tool` has 0 training instances and contributes AP=0 to the 3-class venue macro. Per-class 640 results (5 seeds):

| split | ball AP50:95 (n_gt; median side@160 / @640) | bucket AP50:95 (n_gt; median side@160 / @640) | seen2 macro |
|---|---:|---:|---:|
| val | 22.93±2.40 (122; 4.6 / 18.4 px) | 79.89±1.29 (56; 7.6 / 30.4 px) | 51.41±1.49 |
| id_test | 25.62±1.87 (101; 8.2 / 32.8 px) | 2.99±4.15 (**11**; 27.2 / 108.8 px) | **14.31±1.63** |
| venue_high | 28.09±7.32 (267; 10.6 / 42.4 px) | 21.42±3.44 (241; 8.6 / 34.4 px) | **24.75±4.72** |
| venue_low | 8.32±2.80 (227; 8.2 / 32.8 px) | 26.08±6.97 (150; 6.5 / 26.0 px) | 17.20±4.65 |
| venue_fog/mixture | 13.37±4.66 (494) | 15.85±5.49 (391) | 14.61±3.29 |
| venue_rain/mixture | 3.49±2.61 (494) | 5.70±2.01 (391) | 4.60±0.55 |

- **TiROD does NOT show a clean severe ID–OOD decoupling for shared classes at 640**: seen-class venue_high (24.75) is higher than id_test (14.31), driven largely by `bucket` id_test AP 2.99 with only **11 GT boxes** (per-seed bucket AP 1.3, 0.1, 0.0, 3.7, 9.9). ID test contains much larger/rarer bucket instances than val/venue and the time block composition differs. Venue_high ball AP 28.09 is also comparable to/higher than ID ball 25.62 (venue objects are larger, median side 10.6 vs 4.6 at R160 in val). Therefore ID-vs-venue macro comparison is strongly confounded by class support, object scale and time-block composition; we must not claim TiROD reproduces severe ID–OOD performance decoupling.

## 3d. Controlled weather-lineage contrasts (640, 5 seeds, Domain5)

Fog/Rain copies share identical annotations/frame lineage with their base condition (`High_Fog`/`High_Rain` with `High`; `Low_Fog`/`Low_Rain` with `Low`). Evaluating each condition separately (same class support, same 680 or 503 GT boxes per lineage):

| condition | macro AP50:95 | ball | bucket | n_gt |
|---|---:|---:|---:|---:|
| High | 16.50±3.14 | 28.09 | 21.42 | 680 |
| High_Fog | 11.12±3.19 | 19.87 | 13.49 | 680 |
| High_Rain | 1.35±1.27 | 3.90 | 0.15 | 680 |
| Low | 11.47±3.10 | 8.32 | 26.08 | 503 |
| Low_Fog | 9.80±1.38 | 6.69 | 22.70 | 503 |
| Low_Rain | 5.81±1.24 | 2.89 | 14.54 | 503 |

Paired lineage-controlled contrasts (mean±SD across 5 seeds): High_Fog−High **−5.38±3.45**, High_Rain−High **−15.15±3.20**, Low_Fog−Low **−1.67±2.15**, Low_Rain−Low **−5.66±2.35**, Low−High **−5.03±3.54** pp.
- Weather/illumination effects are real and consistent when lineage is controlled (rain strongest, fog moderate, low-light modest). The earlier comparison `venue_fog` (mixture High_Fog+Low_Fog) − `venue_high` mixed illumination levels and is not a pure fog effect; it is replaced by the controlled contrasts above. These contrast results do **not** justify claiming "environment shift > weather shift" from current macro numbers because class support/scale confounds the cross-split comparison.

## 3e. ID/val pre-NMS diagnostics (640, 5 seeds; `prenms_tirod_v3_id`)

| split | class | raw IoU≥0.5 | score median among IoU≥0.5 | joint τ0.5/conf0.25 |
|---|---|---:|---:|---:|
| val | ball | 0.975±0.010 | 0.207 | 0.444±0.064 |
| val | bucket | 1.000±0.000 | 0.923 | 0.979±0.029 |
| id_test | ball | 1.000±0.000 | 0.042 | 0.317±0.087 |
| id_test | bucket | 1.000±0.000 | 0.00032 | 0.000±0.000 |
| venue_high | ball | 0.927±0.028 | 0.0059 | 0.190±0.094 |
| venue_high | bucket | 0.971±0.003 | 0.0010 | 0.040±0.021 |

- Venue scores are lower than val for both shared classes (ball 0.207→0.0059; bucket 0.923→0.0010), but **id_test also shows large class/time-block variation**: id_test bucket (n=11) already has score median 3.2e-4 and joint 0 — so bucket's venue suppression cannot be attributed solely to domain shift; it partly reflects a difficult/undermodeled ID subset. Ball shows a clearer val→venue decline (score 0.207→0.0059, joint 0.444→0.190) but ID test is also intermediate (0.042/0.317).
- Cross-resolution caveat: raw candidate coverage is max IoU over all anchors; anchor count grows from 525 (R160) to 2,100 (R320) to 8,400 (R640), so cross-resolution raw-coverage comparisons partly reflect increased candidate count and should not be compared without normalization.

## 3f. BN adaptation OOF on TiROD 640 (venue_high, 5 folds over 30-frame groups, 5 seeds) — negative external boundary

5-fold group-disjoint OOF (each fold scored by stats calibrated on the other folds; pooled full-split AP):

| method | venue_high macro | ball | bucket | paired Δ vs baseline |
|---|---:|---:|---:|---:|
| baseline | 16.50±3.14 | 28.09 | 21.42 | — |
| early_exact (11 BN) | 10.71±1.85 | 25.99 | 6.13 | **−5.80 pp (5/5 negative)** |
| model0_exact (1 BN) | 16.92±2.13 | 27.71 | 23.07 | +0.42 pp (mixed) |
| model1_exact (1 BN) | 13.28±2.18 | 30.63 | 9.21 | **−3.22 pp (5/5 negative)** |

- Unlike AntMoving, **BN recalibration does not improve TiROD venue_high under OOF**; early/model1 significantly harm macro (mostly bucket), model0 is near-neutral/mixed. This is a valuable negative external boundary: the causal BN-statistics intervention observed on AntMoving does not automatically transfer to TiROD 640. Possible reasons: TiROD target shift is largely scene/class-support/object-scale composition rather than low-level normalization shift; pretrained statistics may already be suitable; only 18 temporal groups limits OOF folds. This result must be reported honestly as a boundary/negative validation, not tuned until positive.


### 3g. Independent synthetic calibration pilot (640 s42, calibration from TIROD val half, full venue_high n=515)
Baseline: venue_high 14.38 (ball 25.41, bucket 17.73), id_test 32.25. Raw val exact-moment recalibration: model0 16.52 (+2.14), early 15.23, model1 14.35. Brightness×0.55 val calibration: early 12.32 (−2.06), model0 15.52 (+1.14), model1 14.05 (−0.33); id_test 31.3–31.7 across variants. Synthetic brightness calibration does not transfer to TiROD in this pilot; only a small, method-dependent raw-val gain, consistent with the negative OOF result in §3f. Single seed exploratory.

### 3h. 40-epoch clean baseline control (640, 5 seeds, `runs/p2_tirod_clean40/pre640_ep40_s42..s46`)

To rule out under-training as the explanation for the TiROD negative boundary, the 640 pretrained protocol was repeated with 40 epochs (otherwise identical recipe/data/split; seeds 42–46). Later train_pilot revisions only add the `model_yaml` argument default and do not change the training math.

| split | pre640_ep20 (5 seeds) | pre640_ep40 (5 seeds) | paired Δ ep40−ep20 |
|---|---:|---:|---:|
| val | 21.33 ± 2.28 | 19.57 ± 0.92 | −1.75 ± 1.87 (1/5 +) |
| id_test | 32.71 ± 2.13 | 30.61 ± 0.84 | −2.10 ± 1.66 (0/5 +) |
| venue_high | 16.50 ± 3.14 | 14.61 ± 3.02 | −1.89 ± 5.48 (2/5 +) |
| venue_low | 11.47 ± 3.10 | 9.41 ± 1.20 | −2.06 ± 3.58 (2/5 +) |
| venue_fog (mixture) | 9.74 ± 2.19 | 8.17 ± 2.10 | −1.57 ± 3.42 (1/5 +) |
| venue_rain (mixture) | 3.06 ± 0.37 | 2.50 ± 1.06 | −0.56 ± 0.97 (2/5 +) |

- Extending fine-tuning to 40 epochs gives no gain on any split and slightly lowers ID/venue means (best epochs 26–39/40); it therefore does not rescue or materially change the negative TiROD BN boundary (§3f–§3g). As before, `venue_fog`/`venue_rain` are mixtures; lineage-controlled contrasts should be reported from per-frame analysis when comparing weather effects.

## 4. Caveats / next steps
- **Unseen-class contaminates venue macro**: Do not report the 3-class venue macro without noting `gardening tool` is untrained; report shared-class/per-class metrics; eventually include training data for gardening tool or exclude it by protocol.
- **Shared-class ID vs OOD is confounded** by class support (id_test bucket n=11), object scale (venue objects larger than val), and temporal block composition; TiROD cannot serve as clean evidence of severe ID–OOD decoupling at 640 without a class/scale-matched evaluation protocol.
- **Weather contrasts must be lineage-controlled** (High vs High_Fog/High_Rain; Low vs Low_Fog/Low_Rain); do not compare `venue_fog` mixture to `venue_high` as a pure weather effect. Anchor count differs across 160/320/640 for pre-NMS raw coverage.
- **BN mechanism does not transfer to TiROD 640 OOF** at current protocol; external causal validation remains unachieved (valuable boundary/negative result).
- Only rgb_full with pretrained YOLO11n (plus 1-seed YOLOv8n 320) was run on TiROD; r2 160 results differ slightly; r3 is the protocol for future use.
- Next: class/scale-matched TiROD benchmark (e.g., stratified/restricted shared classes with balanced scale; add gardening-tool training source if possible), multi-seed YOLOv8n on TiROD if pursued, ID/venue pre-NMS with matched support, and a dedicated analysis of the ID test bucket subset (11 boxes) vs val.
