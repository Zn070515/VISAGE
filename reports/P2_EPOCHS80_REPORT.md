# P2 epoch-extension report: 80-epoch convergence diagnostic (4 representative conditions × 5 seeds; exploratory)

Date: 2026-12-18 · Status: exploratory convergence diagnostic (not a full 10-seed grid). Protocol identical to 20/40-epoch main grid except `--epochs 80` (linear LR decay horizon 80; same lrf=0.01, warmup=3): YOLO11n random init, imgsz=160, batch=64, hflip 0.5, SGD lr0=0.01, FP32, workers=2; split/data SHA `d6643f…6657`; model selection on val only.
Conditions: `rgb_full`, `luma75`, `balanced75`, `chroma75`; seeds 42–46 (20 runs, all exit=0, 2026-12-18 12:50–13:45, ≈3.5 summed GPU-hours). Sources: `runs/p2_epochs80/<cond>_s<seed>/metrics_final.json`, aggregate `runs/p2_epochs80/epochs80_summary.json`. Reference 20/40-epoch values are recomputed on the same 5 seeds (42–46).

## 1. Venue AP50:95 across epoch budgets (same 5 seeds, mean ± SD, %)

| condition | 20 epochs | 40 epochs | 80 epochs | paired 80−40 (pp) |
|---|---:|---:|---:|---:|
| rgb_full | 28.18 ± 3.25 | 33.01 ± 2.76 | 33.57 ± 1.52 | +0.56 ± 3.99 |
| luma75 | 27.95 ± 2.16 | 31.49 ± 6.84 | 30.15 ± 5.12 | −1.34 ± 5.60 |
| balanced75 | 28.46 ± 4.37 | 28.79 ± 3.85 | 30.21 ± 5.52 | +1.43 ± 4.67 |
| chroma75 | 24.80 ± 3.01 | 27.23 ± 3.31 | 28.28 ± 4.04 | +1.05 ± 1.82 |

Across all 20 runs, paired 80−40 differences are small and mixed: val +0.06 ± 0.65, id_test −0.40 ± 0.73, venue +0.42 ± 4.05 pp. Best epoch at 80 is spread 32–73 (mean 52.1), i.e. longer training keeps moving individual seeds around but does not systematically raise venue performance.

## 2. 80-epoch per-condition details

| condition | val | id_test | venue | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rgb_full | 58.50 ± 0.51 | 59.61 ± 0.39 | **33.57 ± 1.52** | 56.59 ± 5.37 | 23.06 ± 11.52 | 0.01 ± 0.02 | 22.83 ± 9.51 | 65.37 ± 4.07 |
| luma75 | 57.85 ± 0.47 | 59.74 ± 0.68 | 30.15 ± 5.12 | 55.94 ± 7.72 | 17.02 ± 9.93 | 0.23 ± 0.49 | 15.87 ± 6.64 | 61.69 ± 7.69 |
| balanced75 | 58.02 ± 0.21 | 59.04 ± 0.36 | 30.21 ± 5.52 | 53.31 ± 2.42 | 21.48 ± 13.93 | 0.00 ± 0.00 | 16.09 ± 12.58 | 60.19 ± 1.77 |
| chroma75 | 58.01 ± 0.96 | 59.17 ± 0.53 | 28.28 ± 4.04 | 53.57 ± 8.49 | 12.50 ± 4.82 | 0.00 ± 0.00 | 12.63 ± 12.40 | 62.69 ± 3.98 |

Per-seed venue (seeds 42–46):
- rgb_full: 31.83, 32.17, 35.17, 33.85, 34.84
- luma75: 32.57, 31.22, 29.18, 22.04, 35.74
- balanced75: 26.00, 26.15, 39.53, 30.04, 29.36
- chroma75: 33.01, 29.12, 30.51, 22.55, 26.20

## 3. Paired venue differences at 80 epochs

| pair | mean ± SD (pp) | min … max | seeds positive |
|---|---:|---:|---:|
| chroma75 − luma75 | −1.87 ± 4.48 | −9.54 … +1.32 | 3/5 |
| chroma75 − rgb_full | −5.29 ± 4.86 | −11.30 … +1.18 | 1/5 |
| balanced75 − chroma75 | +1.94 ± 6.83 | −7.01 … +9.03 | 3/5 |
| rgb_full − luma75 | +3.42 ± 5.46 | −0.90 … +11.81 | 3/5 |

## 4. Conclusions
1. **Performance saturates around 40 epochs on these data/models.** Going 40→80 epochs changes venue AP by +0.42±4.05 pp overall, with no condition showing a consistent gain; seed-to-seed variability remains 1.5–5.5 pp SD. 40 epochs is a sufficient budget for main-grid claims; 60/80-epoch full grids are not justified by this diagnostic.
2. **H1 remains unsupported at 80 epochs**: chroma75−luma75 = −1.87±4.48 pp (3/5 positive), chroma75−rgb_full = −5.29±4.86 pp (1/5); chroma75 again has the lowest mean venue AP (28.28).
3. **bear_white remains collapsed at 80 epochs** (per-class venue AP 0.01 / 0.23 / 0.00 / 0.00 for rgb/luma/balanced/chroma; single-seed max 1.11% for luma75 s46). Neither more epochs nor input resolution nor simple sampling allocation recovers it; early-layer BN recalibration does (see `P2_BN_RECALIBRATION_REPORT.md`).
4. In-domain val/id_test continue to sit around 57.9–58.5 / 59.0–59.7 with no meaningful condition ordering, reinforcing ID–OOD decoupling.

## 5. Caveats
- 4 conditions, 5 seeds (20 runs), single run per cell; not a replacement for the 10-seed 20/40-epoch grids; no test-set bootstrap for 80-epoch models.
- Changing epochs changes the LR schedule horizon (linear decay over 80), not only step count.
- Source-hash provenance: the queue ran while code review fixes were applied to `train_pilot.py`/`data.py`/`evaluator.py`; default AntMoving behavior was verified numerically unchanged (smoke loss identical) but later-launched runs record the newer source hashes in `config.json`.
