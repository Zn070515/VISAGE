# P2 epoch-extension report: 40 epochs (5 conditions × 10 seeds, n=50; exploratory)

Date: 2026-12-18 · Status: exploratory; run after the 20-epoch 10-seed grid because best epoch was 17–19/20 in all 50 runs. No preregistered equivalence/superiority claim.
Protocol: identical to the 20-epoch main grid except `--epochs 40` (so the linear LR decay now spans 40 epochs with the same lrf=0.01 and warmup_epochs=3; horizon changed, not just extra steps at fixed schedule): YOLO11n random init, imgsz=160, batch=64, hflip 0.5, SGD lr0=0.01/lrf=0.01/momentum=0.937/wd=5e-4, FP32, workers=2, 4 concurrent processes; split/data-version SHA same `d6643f…6657`; model selection on val only. Seeds 42–51 × conditions rgb_full, ycc_full, luma75, balanced75, chroma75.
Sources: `runs/p2_epochs40/<condition>_s<seed>/metrics_final.json` (50/50 completed, all exit 0, 2026-12-18 10:54–12:05; ≈4.35 GPU-hours summed, wall ≈70 min with 4 concurrent); aggregate `runs/p2_epochs40/epochs40_summary.json`. 20-epoch reference: `runs/p2_pilot` (seeds 42–44) + `runs/p2_seeds10` (seeds 45–51), see `MULTISEED10_REPORT.md`.
Provenance note: during the queue the local repo was switched to the sanitized public `main`; 18 runs record `train_pilot.py` SHA `cb1fca24` and 32 record `2c230435`. The only difference is the default dataset-root string (env var/relative path vs local absolute path); `data.py`/`sampling.py`/`evaluator.py` are identical and a 1-epoch smoke test confirmed the sanitized entry point resolves the same data.

## 1. 20 vs 40 epochs (AP50:95 macro, mean ± SD over 10 seeds, %)

| condition | val 20 | val 40 | id_test 20 | id_test 40 | venue 20 | venue 40 | venue Δ (40−20, paired) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rgb_full | 56.96 ± 0.45 | 58.05 ± 0.50 | 59.07 ± 0.58 | 59.51 ± 0.40 | 29.06 ± 3.09 | **32.69 ± 2.11** | +3.63 ± 2.72 |
| ycc_full | 56.63 ± 0.61 | 57.91 ± 0.37 | 58.76 ± 0.48 | 59.80 ± 0.61 | 27.62 ± 2.60 | **30.94 ± 2.92** | +3.32 ± 2.94 |
| luma75 | 56.85 ± 0.45 | 58.03 ± 0.45 | 59.17 ± 0.61 | 59.68 ± 0.49 | 27.58 ± 3.13 | **31.44 ± 4.74** | +3.87 ± 4.45 |
| balanced75 | 56.99 ± 0.40 | 57.92 ± 0.32 | 59.13 ± 0.47 | 59.72 ± 0.43 | 29.53 ± 3.90 | 30.27 ± 3.47 | +0.74 ± 3.37 |
| chroma75 | 56.72 ± 0.31 | 58.25 ± 0.36 | 59.15 ± 0.28 | 59.82 ± 0.63 | 26.80 ± 3.56 | 28.44 ± 3.13 | +1.63 ± 1.71 |

Per-seed venue AP50:95 at 40 epochs (%):

| seed | rgb_full | ycc_full | luma75 | balanced75 | chroma75 |
|---|---:|---:|---:|---:|---:|
| 42 | 36.67 | 30.32 | 38.02 | 26.65 | 32.40 |
| 43 | 34.59 | 30.70 | 23.88 | 31.09 | 27.82 |
| 44 | 31.98 | 32.45 | 35.95 | 33.77 | 27.29 |
| 45 | 29.38 | 29.84 | 24.28 | 23.82 | 24.28 |
| 46 | 32.45 | 35.62 | 35.35 | 28.60 | 24.37 |
| 47 | 31.50 | 27.07 | 30.71 | 31.36 | 34.27 |
| 48 | 34.33 | 27.18 | 30.62 | 28.68 | 28.83 |
| 49 | 33.19 | 29.44 | 33.84 | 31.93 | 28.73 |
| 50 | 30.53 | 31.48 | 32.84 | 35.81 | 27.10 |
| 51 | 32.31 | 35.34 | 28.94 | 30.99 | 29.30 |

## 2. Paired venue differences at 40 epochs (pp, same seed)

| pair | mean ± SD | min … max | seeds positive |
|---|---:|---:|---:|
| chroma75 − luma75 | **−3.00 ± 5.03** | −10.98 … +3.94 | 3/10 |
| chroma75 − balanced75 | −1.83 ± 4.32 | −8.71 … +5.75 | 4/10 |
| chroma75 − rgb_full | −4.25 ± 2.89 | −8.08 … +2.78 | 1/10 |
| rgb_full − balanced75 | +2.42 ± 4.30 | −5.28 … +10.02 | 8/10 |
| rgb_full − luma75 | +1.25 ± 4.50 | −3.97 … +10.71 | 5/10 |
| rgb_full − ycc_full | +1.75 ± 3.81 | −3.17 … +7.15 | 5/10 |
| luma75 − ycc_full | +0.50 ± 5.10 | −6.82 … +7.70 | 6/10 |

## 3. Venue per-class AP50:95 (mean ± SD over 10 seeds, %) at 40 epochs

| condition | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---|---:|---:|---:|---:|---:|
| rgb_full | 56.27 ± 3.09 | 19.74 ± 9.72 | 0.00 ± 0.01 | 23.50 ± 5.84 | 63.95 ± 3.62 |
| ycc_full | 54.44 ± 6.99 | 15.23 ± 9.48 | 0.00 ± 0.01 | 22.00 ± 5.42 | 63.05 ± 3.08 |
| luma75 | 53.99 ± 7.00 | 18.40 ± 11.20 | 0.05 ± 0.10 | 24.11 ± 5.15 | 60.67 ± 6.15 |
| balanced75 | 49.47 ± 9.05 | 19.00 ± 8.90 | 0.00 ± 0.01 | 19.79 ± 10.28 | 63.08 ± 4.88 |
| chroma75 | 52.98 ± 8.22 | 7.55 ± 4.83 | 0.01 ± 0.01 | 21.20 ± 10.22 | 60.44 ± 3.42 |

(For comparison at 20 epochs: rgb_full brown 11.71 ± 6.54; luma75 brown 8.53 ± 5.93; chroma75 brown 6.31 ± 4.44; blue 14–21; red 59–63; baseball 49–52.)

## 4. Observations

1. **40 epochs raises venue AP for every condition**, but unevenly: rgb_full +3.63 ± 2.72 pp, luma75 +3.87 ± 4.45, ycc_full +3.32 ± 2.94, chroma75 +1.63 ± 1.71, balanced75 +0.74 ± 3.37. Validation/id_test gain modestly (~+1.0–1.3 val, ~+0.3–1.0 id).
2. **H1 remains unsupported.** chroma75 − luma75 venue is −3.00 ± 5.03 pp (3/10 positive; at 20 epochs −0.77 ± 5.48, 5/10). chroma75 still has the lowest mean venue AP (28.44) and loses to rgb_full on 9/10 seeds (−4.25 ± 2.89). The improvement pattern by condition (rgb/luma/ycc gain most, chroma/balanced least) reinforces that chroma-heavy input conditions are not advantageous out-of-domain.
3. **bear_white venue collapse persists at 40 epochs**: mean AP ≤0.05% for every condition (max per-seed 0.31%, luma75 s42). Longer training does not recover it.
4. **Brown venue AP roughly doubles with 40 epochs** (rgb 11.7→19.7; ycc 9.1→15.2; luma 8.5→18.4), while blue changes modestly and red/baseball rise slightly; seed-to-seed SD for brown/blue remains large (5–11 pp), especially chroma75 brown (7.55 ± 4.83, the lowest).
5. **Not fully converged yet:** best epochs at 40 are 26–39 (means 33.6–35.8), mostly clustered 31–37 but with a few at 39; 20-epoch best was 17–19. An even longer horizon (e.g., 60 epochs) could still move results, but would need uniform application across all conditions/seeds as a separate protocol.

## 5. Caveats
- 40 epochs changes the LR decay horizon relative to the 20-epoch grid (lr decays linearly over 40 instead of 20), so differences are not purely "more steps at identical schedule".
- Exploratory single run per cell; n=10 seeds; no group bootstrap for 40-epoch models.
- Source-hash split during the queue (see provenance note); numerically equivalent entry points, verified by 1-epoch smoke test and earlier exact reproduction checks for none/brightness runs.
- `runs/p2_epochs40` is not included in the 10-seed 20-epoch bootstrap; comparisons are across-seed paired means/SDs only.
