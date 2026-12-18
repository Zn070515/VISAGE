# VISAGE

**Visual Information Sampling and Adaptive Generalization for Embedded Intelligence**

Exploratory research code for studying task-driven luminance–chroma sampling allocation and cross-domain robustness in low-resolution object detection (160×160 inputs, 5 classes, YOLO11n random-init pilot).

> Status: Phase 2 research/exploratory code; no scientific conclusions are claimed. This repository contains code, tests and public-safe documentation only. The private dataset, annotations, derived manifests/splits, model weights, raw predictions and internal review documents are **not** included.

## Layout
- `src/visage/sampling.py` — deterministic letterbox + YCrCb channel sampling geometry (`rgb_full`, `ycc_full`, `luma_only`, `chroma_only`, `luma75`, `balanced75`, `chroma75`, `luma50`), pure `letterbox_geometry`, and the content-first sensitivity protocol (`sample_condition_content_first`).
- `src/visage/data.py` — explicit-tensor Dataset adapter (bypasses framework colour/HSV/format pipelines; only `/255.0` normalization), strict manifest/split validation, optional training-time photometric augmentation (`none|brightness|contrast|chroma|combined`), memmap cache support.
- `src/visage/evaluator.py` — independent COCO-style evaluator wrapper (maxDets=300, custom 160-frame size bins, difficult-ignore sensitivity via custom COCOeval subclass).
- `src/visage/cache.py` — read-only shared float32 preprocessing cache (`.npy` memmap, content-hashed key).
- `src/visage/specs.py`, `src/visage/external.py` — lightweight dataset/sampling/run specs and external-dataset (TiROD) notes/spec stub.
- `scripts/train_pilot.py` — explicit-tensor YOLO11n pilot trainer with run-directory guard, atomic config, full checkpoint state, reference/throughput options (`--amp_mode`, `--channels_last`, `--cache_dir`, `--photometric`).
- `scripts/p0_diagnostics.py` — TIDE + one-to-one matching error decomposition (incl. maximum-cardinality bipartite matching and R-aware GT mapping).
- `scripts/bootstrap_groups.py` — group-level bootstrap of AP50:95 macro with multiprocessing and stored replicates.
- `scripts/prenms_diagnostics.py`, `scripts/prenms_multiseed.py`, `scripts/prenms_degradation.py` — pre-NMS raw detection-head diagnostics (venue, per-GT strata/joint-response curves, multi-seed orchestration, controlled degradation).
- `scripts/bn_recalibration.py`, `scripts/bn_recalib_prenms.py`, `scripts/bn_recalibration_oof.py` — AdaBN-style BN recalibration diagnostic (early/all/late layers, group-disjoint calibration, OOF).
- `scripts/fg_bg_color_intervention.py`, `scripts/fg_bg_mask_controls.py` — foreground/background colour and mask/position control probes.
- `scripts/prepare_tirod.py` — TiROD external dataset manifest/annotation/split preparation (`tirod_v1` r3 block-aligned/lineage-aware protocol).
- `scripts/bn_layer_scan.py`, `scripts/bn_ablation.py`, `scripts/bn_interpolation.py`, `scripts/bn_independent_calib.py`, `scripts/bn_calib_stability.py`, `scripts/bootstrap_pair_preds.py`, `scripts/conf_sweep.py` — BN mechanism ablations, source-target interpolation, synthetic independent calibration, small-sample stability, paired group bootstrap, confidence-threshold sweep.
- `scripts/domain_bn_feature_stats.py`, `scripts/fg_bg_color_intervention.py` — BatchNorm/feature input-statistics and foreground/background colour intervention probes.
- `scripts/controlled_degradation.py`, `scripts/build_cache.py`, `scripts/benchmark_throughput.py`, `scripts/smoke_model.py`, `scripts/make_condition_montage.py`.
- `tests/` — unit tests for sampling geometry, adapter tensor order, and evaluator edge cases; adapter integration tests skip automatically when private data/manifests are absent.

## Environment
- Python 3.12, PyTorch (CUDA build recommended), `ultralytics==8.4.244` (AGPL-3.0), `pycocotools`, `tidecv`, `pytest`, OpenCV, NumPy, pandas, Pillow. See `pyproject.toml` and `requirements.lock.txt`.

## Data
Set `VISAGE_DATA_ROOT` to a local copy of the dataset root containing `clean/<class_dir>/*.jpg|xml`; manifests/splits are provided locally via `deliverables/data_manifest.csv` and `deliverables/split_candidate.csv` (not shipped). Adapter tests skip automatically when these are absent.

## Tests
```bash
PYTHONPATH=src python -m pytest tests -q
```

## License / Use
Ultralytics is AGPL-3.0; code that uses it must comply with AGPL-3.0 on distribution. A copy of AGPL-3.0 is included in `LICENSE`. Dataset and private research materials are not published here.

## Public diagnostic reports
- `reports/MULTISEED_REPORT.md` — multi-seed pilot (seeds 42/43/44) and group-level bootstrap (exploratory).
- `reports/MULTISEED10_REPORT.md` — 10-seed main grid (seeds 42–51, 5 conditions), paired contrasts and 2,000-rep venue group bootstrap.
- `reports/P2_EPOCHS40_REPORT.md` — 40-epoch convergence extension (5 conditions × 10 seeds) and 20-vs-40 epoch paired comparison.
- `reports/P2_DIAGNOSTIC_P0_REPORT.md` — TIDE and explicit matching error decomposition, targeted fairness/annotation check.
- `reports/P2_DIAGNOSTIC_DEGRADATION_REPORT.md` — controlled imaging degradation probe (val split, inference-only).
- `reports/P2_DIAGNOSTIC_RESOLUTION_REPORT.md` — input-resolution probe R=128/160/224/320 (RGB full).
- `reports/P2_DIAGNOSTIC_PRENMS_REPORT.md` — pre-NMS raw detection-head diagnostics on venue split.
- `reports/P2_DIAGNOSTIC_PRENMS_DEGRADATION.md` — pre-NMS raw-head diagnostics under controlled degradation.
- `reports/P2_DIAGNOSTIC_MECHANISM_EXTENSION.md` — foreground/background colour interventions and BatchNorm/feature statistics (val vs venue).
- `reports/P2_PHOTOMETRIC_BASELINE_REPORT.md` — photometric augmentation baseline (brightness/contrast/chroma/combined, 5 seeds).
- `reports/MECHANISM_DIAGNOSTIC_REPORT.md` — consolidated exploratory mechanism synthesis and limitations.
- `reports/P2_DIAGNOSTIC_PRENMS_MULTISEED_REPORT.md` — multi-seed (60 checkpoints) pre-NMS raw-head diagnostics, joint response curves and strata.
- `reports/P2_BN_RECALIBRATION_REPORT.md` — early-layer BN recalibration diagnostic (20/40ep multi-seed, cross-condition, augmented, OOF, pre-NMS confirmation).
- `reports/P2_EPOCHS80_REPORT.md` — 80-epoch convergence diagnostic (4 conditions × 5 seeds).
- `reports/P2_PHOTOMETRIC_INTERACTION_REPORT.md` — photometric augmentation × sampling-condition interaction (50 runs).
- `reports/P2_PRETRAINED_BASELINE_REPORT.md` — YOLO11n COCO-pretrained vs random-init baseline (5 conditions × 5 seeds).
- `reports/P2_TIROD_EXTERNAL_REPORT.md` — TiROD external validation (13-class tirod_v1 protocol, random and pretrained init, ID vs venue OOD).
- `reports/P2_PHASE3_MECHANISM_DIAGNOSTICS.md` — pretrained pre-NMS, BN recalibration venue/ID trade-off, layer / mean-variance / calibration-size ablations, BN drift.
- `reports/THROUGHPUT_BENCHMARK.md` — workstation short-subset throughput/concurrency benchmark and caveats.
