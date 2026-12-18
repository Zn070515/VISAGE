# P2 photometric augmentation × sampling-condition interaction (20 epochs, 5 conditions × 5 seeds × 2 modes; exploratory)

Date: 2026-12-18 · Status: exploratory; adds augmentation to all five sampling conditions to test whether the photometric-baseline benefit is specific to rgb_full and whether sampling allocation interacts with it.
Protocol: YOLO11n random init, 20 epochs, imgsz=160, batch=64, hflip 0.5, SGD lr0=0.01/lrf=0.01, FP32; split/data SHA `d6643f…6657`; model selection on val only; seeds 42–46.
Modes: `brightness` = BGR × U(0.6,1.4); `combined` = brightness → contrast (around global mean ×U(0.7,1.3)) → chroma (luma-preserving ×U(0.5,1.5)), applied to original BGR before hflip/sampling, train split only (same definitions as `P2_PHOTOMETRIC_BASELINE_REPORT.md`).
Runs: 50 (2 modes × 5 conditions × 5 seeds), 4 concurrent; all exit=0, 2026-12-18 13:45–14:31. Sources: `runs/p2_photo_x_sampling/<mode>_<cond>_s<seed>/metrics_final.json`, aggregate `runs/p2_photo_x_sampling/photo_interaction_summary.json`. Reference `none` runs: `runs/p2_pilot` (seeds 42–44) + `runs/p2_seeds10` (seeds 45–46).

## 1. Venue AP50:95 (mean ± SD, %): augmented conditions vs paired `none`

| condition | none (same 5 seeds) | + brightness | Δ brightness | + combined | Δ combined |
|---|---:|---:|---:|---:|---:|
| rgb_full | 28.18 ± 3.25 | **39.91 ± 0.96** | +11.73 ± 2.60 | **39.00 ± 3.21** | +10.83 ± 3.60 |
| ycc_full | 26.95 ± 2.57 | 35.97 ± 2.05 | +9.02 ± 2.50 | 38.57 ± 3.89 | +11.61 ± 4.42 |
| luma75 | 27.95 ± 2.16 | 38.17 ± 3.04 | +10.21 ± 2.34 | 38.58 ± 2.07 | +10.62 ± 2.51 |
| balanced75 | 28.46 ± 4.37 | 36.70 ± 3.00 | +8.24 ± 4.54 | 37.62 ± 3.22 | +9.17 ± 5.01 |
| chroma75 | 24.80 ± 3.01 | 37.56 ± 1.89 | +12.76 ± 4.28 | 37.82 ± 2.13 | +13.02 ± 4.76 |

(`none` means recomputed on seeds 42–46 for direct pairing; the 10-seed values are in `MULTISEED10_REPORT.md`.)

## 2. Val / id_test / venue trade-off

| mode | condition | val | id_test | venue |
|---|---|---:|---:|---:|
| brightness | rgb_full | 56.94 ± 0.63 | 59.01 ± 0.11 | 39.91 ± 0.96 |
| brightness | ycc_full | 56.94 ± 0.45 | 59.38 ± 0.44 | 35.97 ± 2.05 |
| brightness | luma75 | 56.85 ± 0.53 | 59.17 ± 0.54 | 38.17 ± 3.04 |
| brightness | balanced75 | 57.08 ± 1.10 | 59.44 ± 0.61 | 36.70 ± 3.00 |
| brightness | chroma75 | 56.70 ± 0.40 | 58.92 ± 0.55 | 37.56 ± 1.89 |
| combined | rgb_full | 56.23 ± 0.31 | 58.81 ± 0.31 | 39.00 ± 3.21 |
| combined | ycc_full | 56.57 ± 0.50 | 59.27 ± 0.26 | 38.57 ± 3.89 |
| combined | luma75 | 56.18 ± 0.43 | 59.03 ± 0.54 | 38.58 ± 2.07 |
| combined | balanced75 | 56.67 ± 0.20 | 59.07 ± 0.39 | 37.62 ± 3.22 |
| combined | chroma75 | 56.67 ± 0.46 | 59.05 ± 0.33 | 37.82 ± 2.13 |

Val stays ~56.2–57.1 and id_test ~58.8–59.4 across all modes/conditions (combined val slightly lower by ~0.5–0.8 pp). Best epoch remains 17–19/20 in every run.

## 3. Venue per-class AP50:95 (mean, %)

| mode | condition | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---|---|---:|---:|---:|---:|---:|
| brightness | rgb_full | 60.15 | 32.95 | 0.94 | 37.34 | 68.16 |
| brightness | ycc_full | 54.30 | 29.86 | 0.58 | 29.20 | 65.91 |
| brightness | luma75 | 57.14 | 36.11 | 0.53 | 28.93 | 68.11 |
| brightness | balanced75 | 54.33 | 27.58 | 0.30 | 35.18 | 66.12 |
| brightness | chroma75 | 57.02 | 32.80 | 0.15 | 32.89 | 64.93 |
| combined | rgb_full | 56.28 | 38.39 | 4.65 | 31.07 | 64.64 |
| combined | ycc_full | 55.89 | 38.45 | 3.27 | 32.25 | 62.98 |
| combined | luma75 | 54.66 | 34.45 | 5.21 | 37.12 | 61.45 |
| combined | balanced75 | 53.79 | 39.41 | 3.92 | 30.86 | 60.15 |
| combined | chroma75 | 55.07 | 29.01 | 5.56 | 37.39 | 62.05 |

## 4. Venue paired condition differences under augmentation (pp)

| pair | brightness mean ± SD | combined mean ± SD |
|---|---:|---:|
| chroma75 − luma75 | −0.61 ± 3.77 | −0.76 ± 2.81 |
| chroma75 − rgb_full | −2.35 ± 1.83 | −1.19 ± 2.86 |
| balanced75 − chroma75 | −0.86 ± 2.78 | −0.19 ± 3.86 |
| rgb_full − luma75 | +1.74 ± 3.89 | +0.43 ± 2.13 |
| luma75 − balanced75 | +1.46 ± 2.91 | +0.95 ± 3.58 |

## 5. Observations
1. **Photometric augmentation lifts venue AP for every sampling condition** (+8.2 to +12.8 pp brightness; +9.2 to +13.0 pp combined; all 25 paired differences per mode mostly positive). The benefit is not specific to rgb_full and is much larger than any sampling-condition difference (~1–5 pp).
2. **No sampling condition shows a chroma-first advantage under augmentation**: chroma75−luma75 is −0.61±3.77 (brightness) and −0.76±2.81 (combined); chroma75 still slightly below rgb_full on average (−2.35±1.83 / −1.19±2.86; 1/5 seeds positive).
3. **Condition differences shrink after augmentation**: venue means cluster at 35.97–39.91 (brightness; spread ~3.9 pp) and 37.62–39.00 (combined; spread ~1.4 pp), versus `none` spread ~3.7–3.7 pp with chroma lowest at 24.80. In particular chroma75 gains the most from augmentation (+12.8/+13.0 pp), suggesting its domain weakness is partly an under-robustness to photometric shift rather than a fundamental information advantage of luminance.
4. **White partial recovery is general**: combined augmentation raises bear_white to 3.27–5.56% across all conditions; brightness gives 0.15–0.94%. No sampling allocation itself rescues white.
5. **ID performance is insensitive** to both factors (val ~56.2–57.1, id_test ~58.8–59.4); the augmentation effect is almost entirely OOD.

## 6. Caveats
- 5 seeds per cell, 20 epochs; single augmentation range per mode (not tuned); exploratory; no test-set/bootstrap CIs computed for these runs.
- Augmentation parameters were chosen after inspecting venue degradation diagnostics (domain-informed baseline, not blind).
- Runs started after code review fixes; defaults numerically identical to reference training (verified separately) but config source hashes differ.
