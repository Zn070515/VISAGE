# Stage-1 IROR Oracle Ceiling & Falsification Report

> Generated: `2026-12-27 17:11:14` | Strict disjoint N=64 calibration vs test eval | Non-cheating oracles (all FPs retained).

## 1. AP50:95 Ceilings vs. Single-State, Equal-Pass Input TTA, and Multi-State WBF

| Run | Regime | Keep | Best-1 | TTA6-WBF | MS6-WBF | MS9-WBF | PhysInv | Orac-Rescore | Orac-TTA6 | Orac-MS9-WBF | Orac-MS9-Best | Δ(MS6-Best1) | Δ(MS6-TTA6) | Δ(Orac-MS9) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo11m_antmoving_s44_local` | `venue_exploratory` | 40.22 | 63.43 (seq_bn) | 51.71 | 58.07 | 60.01 | 49.70 | 44.18 | 57.56 | 67.72 | 74.83 | -5.35 | +6.37 | +7.71 |
| `yolo11n_antmoving_r160_s42` | `venue_exploratory` | 58.06 | 68.21 (phys_inv) | 64.12 | 67.86 | 67.76 | 68.21 | 63.78 | 70.40 | 73.35 | 78.24 | -0.35 | +3.74 | +5.59 |
| `yolo11n_tirod_s42` | `venue_high` | 5.77 | 6.16 (tent_n64) | 6.18 | 6.25 | 6.35 | 3.66 | 12.54 | 16.47 | 15.74 | 17.60 | +0.09 | +0.07 | +9.40 |
| `yolo11n_tirod_s42` | `venue_low` | 17.75 | 20.12 (tent_n64) | 19.99 | 21.47 | 21.45 | 16.58 | 23.14 | 27.33 | 30.20 | 32.31 | +1.36 | +1.48 | +8.75 |
| `yolo11n_tirod_s42` | `Low_Fog` | 9.90 | 11.09 (bn_a050) | 11.60 | 11.09 | 11.06 | 10.00 | 17.43 | 21.62 | 22.08 | 24.09 | -0.01 | -0.51 | +11.02 |
| `yolo11n_tirod_s42` | `Low_Rain` | 7.66 | 14.20 (dua_n64) | 9.92 | 15.30 | 15.09 | 9.81 | 8.71 | 12.61 | 20.79 | 22.54 | +1.10 | +5.38 | +5.70 |

## 2. Recall@0.25 Complementarity & Newly-Rescued Cluster Trajectory Separability (Image-Grouped 5-Fold CV)

| Run | Regime | R_keep | R_Best1 | R_TTA6 | R_All9 | Int-Only (not TTA6) | Rescued N (TP/FP) | CV-AUC `s_max` | CV-AUC `s_mean` | **CV-AUC Full Traj** | ΔAUC |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `yolo11m_antmoving_s44_local` | `venue_exploratory` | 49.6% | 91.6% | 71.1% | 92.2% | +21.0% (516) | 1238 (919/319) | 0.7693 | 0.839 | **0.8522** | +0.0829 |
| `yolo11n_antmoving_r160_s42` | `venue_exploratory` | 69.3% | 89.8% | 84.6% | 91.5% | +7.0% (171) | 723 (516/207) | 0.9044 | 0.8868 | **0.9496** | +0.0452 |
| `yolo11n_tirod_s42` | `venue_high` | 0.5% | 1.0% | 0.5% | 1.0% | +0.5% (2) | 24 (2/22) | n/a | n/a | **n/a** | n/a |
| `yolo11n_tirod_s42` | `venue_low` | 2.9% | 9.4% | 6.5% | 14.2% | +8.4% (23) | 78 (24/54) | 0.3526 | 0.6273 | **0.8472** | +0.4946 |
| `yolo11n_tirod_s42` | `Low_Fog` | 5.5% | 6.5% | 8.7% | 8.0% | +0.7% (2) | 47 (5/42) | 0.8095 | 0.8143 | **0.8524** | +0.0429 |
| `yolo11n_tirod_s42` | `Low_Rain` | 0.0% | 5.5% | 0.0% | 5.5% | +5.5% (15) | 58 (15/43) | 0.4465 | 0.3333 | **0.6822** | +0.2357 |
