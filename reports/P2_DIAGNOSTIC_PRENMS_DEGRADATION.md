# Pre-NMS raw-head diagnostics under controlled degradation (val, rgb_full_s42, exploratory)

Date: 2026-12-17 · Input: existing `runs/p2_pilot/rgb_full_s42/best.pt` (val split 849 images, no retraining); degradations applied to original BGR before letterbox; raw pre-NMS head output (525 anchors, P3/P4/P5), no confidence filtering/NMS. Script: `scripts/prenms_degradation.py`; output: `runs/p2_pilot/diagnostics/prenms_degradation_rgb_full_val.json`.

## Key raw-head statistics by degradation

| degradation | class | frac raw IoU≥0.5 | median raw IoU | target score among anchors IoU≥0.5 median | frac target≥0.25 | target score @ best-IoU median |
|---|---|---:|---:|---:|---:|---:|
| none | bear_white | 0.963 | 0.870 | 0.844 | 0.967 | 0.699 |
| brightness ×0.7 | bear_white | 0.958 | 0.845 | 0.794 | 0.907 | 0.469 |
| brightness ×0.5 | bear_white | 0.947 | 0.810 | **0.0098** | **0.139** | 0.0017 |
| brightness ×0.35 | bear_white | 0.853 | 0.701 | **0.00012** | **0.000** | 0.0000 |
| contrast ×0.5 | bear_white | 0.947 | 0.832 | 0.733 | 0.878 | 0.528 |
| saturation ×0.5 | bear_white | 0.953 | 0.831 | 0.759 | 0.928 | 0.568 |
| combined venue-like | bear_white | 0.358 | 0.417 | 0.00007 | 0.000 | 0.0000 |
| none | bear_brown | 0.982 | 0.877 | 0.834 | 0.986 | 0.768 |
| brightness ×0.35 | bear_brown | 0.863 | 0.809 | 0.398 | 0.598 | 0.0108 |
| combined | bear_brown | 0.772 | 0.758 | 0.074 | 0.336 | 0.0029 |
| none | sandbag_blue | 0.924 | 0.812 | 0.788 | 0.761 | 0.354 |
| brightness ×0.35 | sandbag_blue | 0.697 | 0.645 | 0.070 | 0.371 | 0.0002 |
| combined | sandbag_blue | 0.452 | 0.434 | 0.0017 | 0.107 | 0.0000 |

## Observations
1. **Brightness reduction alone reproduces the raw-head white-score collapse**: at brightness ×0.5, raw box regression still succeeds for 94.7% of white GT (raw IoU≥0.5), but the target-class score among those candidate anchors (conditional) collapses from median 0.844 (none) to 0.0098, and only 13.9% of candidate GT (≈13.2% of all white GT) have target score ≥0.25; at ×0.35 the conditional fraction is 0% (and the score median is ~1.2e-4). This is the same signature as venue (raw IoU≥0.5 only 14.7% AND score ~1e-5), and isolates **luminance/brightness** rather than contrast, saturation or blur as a sufficient probe to reproduce the white class-score suppression (though not the full raw regression collapse of venue).
2. **Brown** also loses score under brightness ×0.35 (frac≥0.25 0.598 vs 0.986 none) and combined (0.336), consistent with venue brown being score-suppressed. **Blue** drops similarly.
3. **Contrast ×0.5 and saturation ×0.5 do NOT reproduce white score collapse** (frac≥0.25 0.878 / 0.928); combined does (white raw IoU≥0.5 0.358, score ~7e-5). This supports brightness/low-light as the key factor in the synthetic degradation probe, without proving causation for real venue.
4. Raw regression candidate quality (frac raw IoU≥0.5) remains high for white under brightness ×0.5 (0.947) whereas in real venue it is only 0.147; so brightness alone explains the **score/confidence collapse** better than the **box-regression quality collapse** seen at real venue; additional domain factors likely contribute to regression degradation.

## Caveats
- One checkpoint (rgb_full seed 42), val split only, synthetic degradations, single degradation order/scale; exploratory.
- Raw boxes decoded from model output; no independent reimplementation of Detect head decoding beyond matching NMS behavior.
