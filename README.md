# VISAGE

**Visual Information Sampling and Adaptive Generalization for Embedded Intelligence**

Exploratory research code for studying task-driven luminance–chroma sampling allocation and cross-domain robustness in low-resolution object detection (160×160 inputs, 5 classes, YOLO11n random-init pilot).

> Status: Phase 2 design/pilot code; no scientific conclusions are claimed. This repository contains code, tests and public-safe documentation only. The private dataset, annotations, derived manifests/splits, model weights and internal review documents are **not** included.

## Layout
- `src/visage/sampling.py` — deterministic letterbox + YCrCb channel sampling geometry (`rgb_full`, `ycc_full`, `luma_only`, `chroma_only`, `luma75`, `balanced75`, `chroma75`, `luma50`).
- `src/visage/data.py` — explicit-tensor Dataset adapter (bypasses framework colour/HSV/format pipelines; only `/255.0` normalization).
- `src/visage/evaluator.py` — independent COCO-style evaluator wrapper (maxDets=300, custom 160-frame size bins, difficult-ignore sensitivity via custom COCOeval subclass).
- `scripts/train_pilot.py` — explicit-tensor YOLO11n pilot trainer (uses Ultralytics `DetectionModel`/loss only).
- `scripts/p0_diagnostics.py` — TIDE + one-to-one matching error decomposition.
- `scripts/controlled_degradation.py`, `scripts/bootstrap_groups.py`, `scripts/smoke_model.py`, `scripts/make_condition_montage.py`.
- `tests/` — unit tests for sampling geometry, adapter tensor order and evaluator edge cases.

## Environment
- Python 3.12, PyTorch (CUDA build recommended), `ultralytics==8.4.244` (AGPL-3.0), `pycocotools`, `tidecv`, `pytest`, OpenCV, NumPy, pandas, Pillow.

## Data
Set `VISAGE_DATA_ROOT` to a local copy of the dataset root containing `clean/<class_dir>/*.jpg|xml`; manifests/splits are provided locally via `deliverables/data_manifest.csv` and `deliverables/split_candidate.csv` (not shipped). Adapter tests skip automatically when these are absent.

## Tests
```bash
PYTHONPATH=src python -m pytest tests -q
```

## License / Use
Ultralytics is AGPL-3.0; code that uses it must comply with AGPL-3.0 on distribution. Dataset and private research materials are not published here.

## Public diagnostic reports
- `reports/MULTISEED_REPORT.md` — multi-seed pilot (seeds 42/43/44) and group-level bootstrap (exploratory).
- `reports/P2_DIAGNOSTIC_P0_REPORT.md` — TIDE and explicit matching error decomposition, targeted fairness/annotation check.
- `reports/P2_DIAGNOSTIC_DEGRADATION_REPORT.md` — controlled imaging degradation probe (val split, inference-only).
- `reports/P2_DIAGNOSTIC_RESOLUTION_REPORT.md` — input-resolution probe R=128/160/224/320 (RGB full).
