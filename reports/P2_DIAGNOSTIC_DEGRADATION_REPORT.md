# P2-Diagnostic Experiment B — Controlled degradation on val (existing rgb_full seed-42 model, inference-only)

Date: 2026-12-17 · Status: exploratory; synthetic degradations applied to original BGR images before letterbox/sampling; evaluated on **val** split only (849 images; no id_test/venue tuning); difficult GT treated as normal GT (primary convention).
Checkpoint: `runs/p2_pilot/rgb_full_s42/best.pt` (best epoch 18). Eval params: conf=0.001, NMS IoU=0.7, maxDets=300; metric AP50:95 macro (5 classes). Script: `scripts/controlled_degradation.py`; outputs: `runs/p2_pilot/diagnostics/degradation_val_rgb_full_s42.json`.

## 1. Results

| degradation | AP50:95 | AP50 | AP75 | ca-Recall@0.5 | ca-Recall@0.75 | bear_white AP | bear_brown AP | sandbag_blue AP | sandbag_red AP | baseball AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none (baseline) | 0.5733 | 0.9000 | 0.6522 | 0.945 | 0.742 | 0.608 | 0.665 | 0.465 | 0.634 | 0.495 |
| brightness ×0.7 | 0.5273 | 0.8670 | 0.5826 | 0.911 | 0.689 | 0.560 | 0.640 | 0.389 | 0.580 | 0.467 |
| brightness ×0.5 | 0.3852 | 0.6885 | 0.3953 | 0.838 | 0.546 | **0.250** | 0.546 | 0.302 | 0.436 | 0.391 |
| brightness ×0.35 | 0.1949 | 0.3730 | 0.1783 | 0.623 | 0.342 | **0.000** | 0.395 | 0.170 | 0.269 | 0.142 |
| contrast ×0.7 | 0.5237 | 0.8684 | 0.5682 | 0.915 | 0.672 | 0.592 | 0.630 | 0.370 | 0.552 | 0.474 |
| contrast ×0.5 | 0.3661 | 0.7465 | 0.3158 | 0.849 | 0.495 | 0.502 | 0.386 | 0.204 | 0.329 | 0.409 |
| saturation ×0.5 | 0.4305 | 0.8330 | 0.3984 | 0.891 | 0.556 | 0.517 | 0.534 | 0.246 | 0.474 | 0.381 |
| saturation ×0.0 (gray) | 0.0000 | 0.0001 | 0.0000 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gaussian blur σ0.5 | 0.5742 | 0.9007 | 0.6558 | 0.945 | 0.747 | 0.612 | 0.664 | 0.466 | 0.635 | 0.496 |
| Gaussian blur σ1.0 | 0.5749 | 0.9009 | 0.6606 | 0.945 | 0.748 | 0.613 | 0.661 | 0.469 | 0.636 | 0.496 |
| Gaussian blur σ1.5 | 0.5742 | 0.9003 | 0.6626 | 0.945 | 0.750 | 0.613 | 0.661 | 0.469 | 0.632 | 0.496 |
| warm (R×1.1, B÷1.1) | 0.5543 | 0.8846 | 0.6142 | 0.926 | 0.707 | 0.593 | 0.650 | 0.439 | 0.605 | 0.484 |
| cool (R×0.9, B÷0.9) | 0.5456 | 0.8945 | 0.6049 | 0.946 | 0.714 | 0.548 | 0.633 | 0.454 | 0.614 | 0.480 |
| combined venue-like* | 0.1516 | 0.3164 | 0.1244 | 0.505 | 0.253 | **0.0002** | 0.304 | 0.039 | 0.293 | 0.122 |

*combined = brightness ×0.55 → contrast ×0.70 → saturation ×0.68 → Gaussian blur σ1.0, applied in that order to original BGR.
`ca-Recall` = class-agnostic one-to-one recall at IoU 0.5/0.75 (ignores class); AP columns are per-class AP50:95 macro components.
Full per-class error decomposition and high-conf recall proxy per degradation are in the JSON (`explicit_tau0.5`, `explicit_tau0.75`).

## 2. Observations (exploratory, single checkpoint, synthetic)
1. **Brightness reduction is the single strongest lever and reproduces the venue class pattern qualitatively**: at ×0.35, bear_white AP collapses to 0.000 (analogous to venue ≈0), blue drops from 0.465→0.170, red from 0.634→0.269; bear_brown remains relatively more robust (0.395) than white/blue, partially reproducing the venue collapse of white/blue; however the full class ordering does NOT match venue (at ×0.35 brown is highest 0.395 and baseball lowest-but-one 0.142, whereas venue has red 0.693 > baseball 0.508 > blue 0.168 > brown 0.114 > white 0.000). At ×0.5 white AP 0.250 (relative drop ≈58.9% from 0.6078, retaining ≈41.1%), blue 0.302, red 0.436.
2. **Contrast reduction** also degrades strongly (×0.5 AP 0.366) and drops blue (0.204) and red (0.329) most; white remains higher (0.502) than under brightness degradation — not identical to venue pattern.
3. **Saturation reduction** at ×0.5 moderately degrades (0.431) with blue most affected (0.246); **full grayscale (sat=0)** collapses the detector almost completely (AP 0.000, ca-recall 0.002). The model depends heavily on chroma/saturation to produce detections; but grayscale is out-of-distribution relative to training (no colour augmentation), so this is a diagnostic probe not a claim about natural images.
4. **Blur σ0.5–1.5 at original resolution is essentially no-op** for this pipeline (AP 0.573–0.575); likely because letterbox INTER_AREA already low-passes to 160×160 and the model tolerates it. Do not claim blur insensitivity generally; different kernels/scales needed.
5. **Warm/cool colour cast** modestly reduces AP (0.554/0.546 vs 0.573), blue/white sensitive to white balance (white 0.593/0.548).
6. **Combined venue-like degradation** reproduces a venue-like collapse pattern: AP 0.152 (vs venue model 0.28–0.30), bear_white 0.0002, sandbag_blue 0.039, bear_brown 0.304, sandbag_red 0.293, baseball 0.122; ca-recall@0.5 0.505 (vs venue 0.61–0.70). This only partially reproduces the venue pattern (white/blue collapse) and does not preserve the venue class ordering (here brown 0.304≈red 0.293 > baseball 0.122); synthetic degradation is a plausible partial contributor, not proof of the real venue cause.
7. Degradation is **class- and error-type-specific**, not a uniform AP drop; brightness/combined collapse is driven by loss of detections (ca-recall falls), matching the venue P0 finding that white is "not discovered" rather than misclassified.

## 3. Caveats
- Single checkpoint (seed 42) and single degradation order/scale; no multiple seeds; no calibration of degradation parameters to exact venue image statistics (brightness factor chosen ~roughly from Phase1 matched-brightness ratio 52.6/92.6≈0.57).
- Degradations are synthetic and out-of-distribution; cannot establish causation for real venue failure.
- `blur ≈ no-op` result may be kernel/sigma too small relative to 0.5× downsample; should not be generalized.
- val split used to avoid touching id_test/venue for mechanism design; results are exploratory diagnostics.
