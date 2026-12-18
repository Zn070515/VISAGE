# P2 photometric augmentation baseline (rgb_full, 5 training seeds; exploratory)

Date: 2026-12-18 · Status: exploratory baseline (P1 in the 2026-12-17 review); not pre-registered before the venue degradation probe and not tuned on venue.
Question: Can simple training-time photometric augmentation (brightness / contrast / chroma / combined) explain or mitigate the venue cross-domain degradation and the bear_white collapse?
Protocol: YOLO11n random init, 20 epochs, imgsz=160, batch=64, hflip 0.5, SGD lr0=0.01/lrf=0.01, FP32; condition `rgb_full` only; same data/split SHA `d6643f…6657`; model selection on val only; seeds 42–46 per mode (25 runs total: 5 modes × 5 seeds).
Augmentation (applied to original BGR pixels before hflip and before letterbox/sampling; train split only; deterministic per (seed, epoch, idx)):
- `brightness`: multiply BGR by U(0.6, 1.4)
- `contrast`: around global image mean, x = (x − mean)·U(0.7, 1.3) + mean
- `chroma`: luma-preserving saturation scale, x = gray + U(0.5, 1.5)·(x − gray), gray = 0.114·B + 0.587·G + 0.299·R (OpenCV BGR luma weights)
- `combined`: brightness → contrast → chroma, in that order
- `none`: no photometric augmentation (identical to the original 10-seed rgb_full baseline)
Outputs: `runs/p2_pilot/photometric5_summary.json`; per-run `runs/p2_photo/<mode>_s<seed>` (none s42–44 from `runs/p2_pilot/rgb_full_s<seed>`, none s45–46 from `runs/p2_photo/none_s<seed>`, brightness/contrast from `runs/p2_photo/`, corrected chroma/combined from `runs/p2_photo_v2/`).
Note on code version: chroma/combined in `runs/p2_photo/` were produced with an earlier chroma-branch bug (luma weights applied to the wrong BGR/RGB channel order) and are **superseded** by `runs/p2_photo_v2/`; the final code was validated against the earlier snapshot by re-running brightness s42 under final code (identical train loss all 20 epochs, identical final AP to 8 decimals). All numbers below use the corrected runs.

## 1. Main results (AP50:95 macro, mean ± SD across seeds 42–46, %)

| mode | val | id_test | venue_exploratory | venue Δ vs none (paired, pp) |
|---|---:|---:|---:|---:|
| none | 56.96 ± 0.42 | 59.01 ± 0.68 | 28.18 ± 3.25 | — |
| brightness | 56.94 ± 0.63 | 59.01 ± 0.11 | **39.91 ± 0.96** | **+11.73 ± 2.60** |
| contrast | 56.73 ± 0.30 | 58.81 ± 0.40 | 25.63 ± 5.97 | −2.55 ± 7.47 |
| chroma | 56.42 ± 0.45 | 59.33 ± 0.60 | 33.22 ± 2.22 | +5.04 ± 3.07 |
| combined | 56.23 ± 0.31 | 58.81 ± 0.31 | **39.00 ± 3.21** | **+10.83 ± 3.60** |

Per-seed venue_exploratory AP50:95 (%):

| mode | s42 | s43 | s44 | s45 | s46 |
|---|---:|---:|---:|---:|---:|
| none | 29.64 | 28.70 | 24.10 | 25.98 | 32.46 |
| brightness | 40.63 | 39.88 | 38.26 | 40.28 | 40.50 |
| contrast | 24.69 | 16.04 | 31.73 | 26.73 | 28.95 |
| chroma | 33.85 | 36.59 | 30.58 | 32.53 | 32.56 |
| combined | 35.56 | 42.67 | 38.82 | 36.18 | 41.79 |

Paired venue differences vs `none` (pp): brightness +10.99, +11.18, +14.16, +14.29, +8.03 (5/5 positive); combined +5.92, +13.97, +14.72, +10.19, +9.33 (5/5 positive); chroma +4.21, +7.90, +6.48, +6.54, +0.09 (4/5 clearly positive); contrast −4.96, −12.66, +7.63, +0.74, −3.52 (sign flips).

## 2. Venue per-class AP50:95 (mean ± SD over 5 seeds, %)

| mode | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---|---:|---:|---:|---:|---:|
| none | 51.46 ± 7.37 | 11.77 ± 7.32 | 0.00 ± 0.00 | 15.21 ± 1.68 | 62.45 ± 6.73 |
| brightness | 60.15 ± 4.61 | 32.95 ± 4.24 | 0.94 ± 0.99 | 37.34 ± 5.49 | 68.16 ± 2.89 |
| contrast | 46.60 ± 12.80 | 10.42 ± 10.42 | 0.09 ± 0.19 | 19.53 ± 9.45 | 51.48 ± 5.66 |
| chroma | 53.24 ± 10.43 | 25.25 ± 6.14 | 0.23 ± 0.23 | 28.47 ± 8.72 | 58.92 ± 4.14 |
| combined | 56.28 ± 1.60 | 38.39 ± 5.87 | **4.65 ± 2.63** | 31.07 ± 5.76 | 64.64 ± 4.90 |

Per-seed venue bear_white AP (%):

| mode | s42 | s43 | s44 | s45 | s46 |
|---|---:|---:|---:|---:|---:|
| none | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| brightness | 0.57 | 0.47 | 2.66 | 0.84 | 0.16 |
| contrast | 0.03 | 0.00 | 0.44 | 0.00 | 0.00 |
| chroma | 0.07 | 0.03 | 0.54 | 0.40 | 0.12 |
| combined | 4.16 | 2.74 | 3.41 | 3.66 | 9.26 |

## 3. Observations

1. **Brightness augmentation is a strong, low-variance baseline on venue.** +11.73 ± 2.60 pp over `none` (5/5 seeds positive; relative +41.6%), with no id_test change (0.00 ± 0.67 pp) and no val change (−0.02 ± 0.52 pp). Between-seed SD drops from 3.25 to 0.96 pp on the same 5 seeds. This raises venue AP far above every sampling condition tested (best 10-seed sampling condition: balanced75 29.53 ± 3.90; rgb_full 29.06 ± 3.09), so any sampling-based "contribution" must be compared against this simple augmentation baseline.
2. **The gain is broad across classes, not only bear_white.** Brightness improves brown (11.8→33.0), blue (15.2→37.3), baseball (51.5→60.2), red (62.5→68.2); bear_white remains near zero (0→0.94). Thus brightness augmentation mitigates much of the low-light degradation for objects still visually detectable, but does **not** recover the bear_white failure.
3. **Combined augmentation is the only mode that partially recovers bear_white** (0.00→4.65 ± 2.63; all 5 seeds 2.74–9.26), with venue AP +10.83 ± 3.60 pp and brown 38.4, blue 31.1. It has a small val cost (−0.73 ± 0.52 pp) and no id_test change (−0.20 ± 0.59 pp). White recovery is still negligible relative to the other classes (AP≈0.05), so photometric augmentation alone does not eliminate the white failure.
4. **Chroma (saturation) augmentation gives a moderate gain** (+5.04 ± 3.07 pp venue, 4/5 seeds positive) with brown 25.3 and blue 28.5, but bear_white stays ≈0.2%. **Contrast augmentation does not help** on average (−2.55 ± 7.47 pp) and is highly seed-sensitive.
5. **Mechanistic link.** These results are consistent with the exploratory probes: low brightness is a sufficient synthetic probe to reproduce white score suppression, and removing foreground/background chroma collapses detection; brightness/chroma augmentation during training improves venue robustness broadly, but the bear_white failure is only partially touched even by combined augmentation — consistent with it being a multi-factor failure (low light + color/brightness context shift + box regression collapse, see pre-NMS report) rather than a single nuisance factor.
6. **Caveat on blindness.** The augmentation family and ranges were chosen after inspecting venue statistics/degradation results (e.g., venue images are dark; brightness range includes darkening to 0.6). This is therefore an exploratory, potentially domain-informed baseline, not a blind test of "generic photometric augmentation"; it should be reported as a strong baseline and, if used in a paper, pre-registered on an independent domain.

## 4. Caveats
- One model condition (`rgb_full`), 5 seeds per mode; `none` comparison is same-seed paired; no group-level test-set bootstrap for augmentation modes (not yet run).
- Single augmentation hyperparameter setting; no sweep over ranges or probability (augmentation applied to every training sample).
- All modes still have best epoch 17–19 out of 20; 20 epochs may be under-trained for some modes.
- The combined magnitude of validation drop is small (≤0.73 pp) but consistent across seeds; do not over-interpret as a significant cost without a formal paired test.
