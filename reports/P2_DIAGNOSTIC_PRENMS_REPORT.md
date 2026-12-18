# P2-Diagnostic pre-NMS raw detection-head report (seed 42 checkpoints, exploratory)

Date: 2026-12-17 · Status: exploratory diagnostic using existing checkpoints (no retraining)
Question addressed: Are post-filter failures (conf=0.001, NMS 0.7, maxDets=300) already present in the raw detection-head output before confidence filtering / NMS?
Script: `scripts/prenms_diagnostics.py`; outputs: `runs/p2_pilot/diagnostics/prenms_*.json`.
Raw head output for YOLO11n at 160×160: tensor `(B, 4+nc, 525)` after decode, channels `[cx,cy,w,h, class scores (sigmoid)]` in input-pixel coordinates; anchors: P3=400 (0:400), P4=100 (400:500), P5=25 (500:525). For every GT, we compute max raw-box IoU across all anchors, best level, class scores at best-IoU anchor, and target/any-class scores among all anchors with raw IoU ≥ 0.5.

## 1. Venue_exploratory raw-head summary (rgb_full / luma75 / chroma75 seed 42)

| condition | class | n_gt | frac raw IoU≥0.5 | median raw IoU | target score at best-IoU: median / max | among anchors IoU≥0.5: target score median / max | frac target≥0.25 among IoU≥0.5 (conditional) |
|---|---|---:|---:|---:|---:|---:|---:|
| rgb_full | baseball | 648 | 0.965 | 0.812 | 0.092 / 0.853 | 0.205 / 0.853 | 0.440 |
| rgb_full | bear_brown | 641 | 0.955 | 0.771 | 0.0005 / 0.294 | 0.002 / 0.521 | 0.021 |
| rgb_full | **bear_white** | 651 | **0.147** | **0.357** | **0.0000 / 0.001** | **0.000017 / 0.000186** | **0.000** |
| rgb_full | sandbag_blue | 1128 | 0.725 | 0.693 | 0.0009 / 0.833 | 0.065 / 0.874 | 0.309 |
| rgb_full | sandbag_red | 1089 | 0.965 | 0.888 | 0.715 / 0.916 | 0.812 / 0.931 | 0.942 |
| luma75 | baseball | 648 | 0.963 | 0.829 | 0.177 / 0.768 | 0.302 / 0.807 | 0.566 |
| luma75 | bear_brown | 641 | 0.807 | 0.698 | 0.0002 / 0.439 | 0.002 / 0.609 | 0.019 |
| luma75 | **bear_white** | 651 | **0.134** | **0.357** | **0.0000 / 0.066** | **0.000032 / 0.068** | **0.000** |
| luma75 | sandbag_blue | 1128 | 0.614 | 0.664 | 0.0003 / 0.731 | 0.022 / 0.775 | 0.182 |
| luma75 | sandbag_red | 1089 | 0.947 | 0.852 | 0.355 / 0.923 | 0.577 / 0.937 | 0.755 |
| chroma75 | baseball | 648 | 0.958 | 0.822 | 0.041 / 0.887 | 0.162 / 0.898 | 0.401 |
| chroma75 | bear_brown | 641 | 0.978 | 0.802 | 0.0003 / 0.180 | 0.001 / 0.675 | 0.005 |
| chroma75 | **bear_white** | 651 | **0.065** | **0.270** | **0.0000 / 0.000** | **0.000018 / 0.000124** | **0.000** |
| chroma75 | sandbag_blue | 1128 | 0.628 | 0.631 | 0.0005 / 0.763 | 0.042 / 0.945 | 0.347 |
| chroma75 | sandbag_red | 1089 | 0.991 | 0.847 | 0.661 / 0.919 | 0.821 / 0.924 | 0.910 |

Note on denominators: `frac target≥0.25 among IoU≥0.5` is conditional on the GT having at least one anchor with raw IoU≥0.5; the corresponding fraction over all GT is that quantity multiplied by `frac raw IoU≥0.5` (e.g., brown rgb 0.955×0.021≈2.0%, white 0% in all conditions).

## 2. Val reference (rgb_full seed 42)
All classes: 90.5–98.9% of GT have raw IoU≥0.5; target score at best-IoU median 0.35–0.77; among IoU≥0.5 anchors, target score ≥0.25 fraction 0.76–0.99. Bear_white val: raw IoU≥0.5 = 0.963, target score median among IoU≥0.5 = 0.844, max = 0.938, frac≥0.25 = 0.967.

## 3. Key findings (exploratory)
1. **The bear_white venue failure is already present in the raw detection head, not caused by confidence filtering or NMS**: even with zero filtering, only 14.7% (rgb) / 13.4% (luma75) / 6.5% (chroma75) of white GT have any raw box with IoU≥0.5; median max raw IoU is 0.36/0.36/0.27; and the target-class score among IoU≥0.5 candidate anchors is essentially zero: max 1.9e-4 for rgb_full and 1.2e-4 for chroma75, while luma75 has a tiny tail with max 0.068; the fraction of candidate GT with target score ≥0.25 is 0.000 in all three conditions. Compare val where 96.3% of white GT have raw IoU≥0.5 and score median 0.844. So both box regression and class-score branches fail at white GT locations in venue.
2. **bear_brown has the opposite signature**: raw regression candidates exist for 80–98% of brown GT at IoU≥0.5 (median raw IoU 0.70–0.80), but target-class scores at those anchors are extremely suppressed (median 0.001–0.002; only 0.5–2.1% ≥0.25). Brown failure is primarily a classification/confidence suppression problem despite good box candidates (though a few GT have high score ≤0.68; note max).
3. **sandbag_blue** is intermediate: 61–73% raw IoU≥0.5, target score among candidates median 0.02–0.065, fraction≥0.25 18–35%.
4. **red/baseball** have high raw IoU≥0.5 (95–99%) and relatively high class scores, matching their better AP (red best, baseball next).
5. All GT best raw IoU anchors are on P3 (stride 8) — expected because almost all objects are tiny; P4/P5 produce no better raw boxes for these GT at 160 input.
6. Condition differences in raw head: chroma75 has the *worst* white raw IoU (6.5%, median 0.270) and lower blue raw IoU fraction (0.628) than rgb_full (0.725). Its brown raw box quality is NOT worse than rgb_full (fraction raw IoU≥0.5 0.978 vs 0.955; median 0.802 vs 0.771); luma75 brown raw fraction/median are lower (0.807 / 0.698), so brown raw-candidate coverage alone does not explain the post-filter AP ordering. This does not support chroma75 superiority on venue.

## 4. Implications
- The ChatGPT review was right that post-NMS diagnostics alone could not distinguish filtering from head failure; now pre-NMS evidence shows white fails **before** conf/NMS (combined regression + class-score failure), while brown is mainly **post-regression class-score collapse**.
- Next mechanism probes: per-anchor feature/BN activation comparison at white GT locations ID vs venue; controlled brightness degradation raw-head analysis (does brightness×0.35 reproduce raw white score collapse pre-NMS?); foreground/background color intervention.
- Caveats: single seed per condition; raw boxes decoded from model output (not independently verified against Detect head internals beyond matching non_max_suppression behavior); class scores are sigmoid outputs; P4/P5 are not expected to match tiny GT at 160; GT includes difficult boxes (none in venue).
