# P2 pre-NMS raw-head diagnostics — multi-seed, 20/40 epoch and augmented models (exploratory)

Date: 2026-12-18 · Script: `scripts/prenms_diagnostics.py` (v2, per-GT records + strata) / `scripts/prenms_multiseed.py`; outputs: `runs/p2_pilot/diagnostics/prenms_v2/prenms_<label>.json` (per-checkpoint with per-GT records) and `prenms_multiseed_aggregate.json`.
Scope: 60 checkpoints = 5 conditions (`rgb_full,ycc_full,luma75,balanced75,chroma75`) × 5 seeds (42–46) × {20 epoch, 40 epoch} + augmented rgb_full 20 epoch {brightness, combined} × 5 seeds. Splits venue_exploratory (OOD, 1,124 images) and val (ID) evaluated; inference-only on existing best checkpoints.
Definitions: raw detection-head output (no confidence filter/NMS); for each GT we take max raw-box IoU across all anchors, target/any/other class scores and class ranks at best-IoU anchor and among anchors with IoU≥τ (τ=0.3/0.5/0.75); joint success at τ/conf means ∃ anchor with IoU≥τ and target score ≥conf. Fractions "among IoU≥0.5" are conditional on having such an anchor; `joint_over_all_gt` is unconditional over all GT. Values below: mean ± SD across seeds (unless noted).

## 1. bear_white (venue): raw candidate coverage and score stay collapsed in every group

| group | raw IoU≥0.5 | target score median among IoU≥0.5 candidates | joint τ0.5/conf0.25 (all GT) | predcls@05 correct (conditional) |
|---|---:|---:|---:|---:|
| val rgb_full ep20 | 0.969 ± 0.007 | 0.838 | 0.923 ± 0.012 | — |
| rgb_full ep20 | 0.091 ± 0.037 | 3.7e-5 | 0.000 ± 0.000 | 0.095 ± 0.069 |
| ycc_full ep20 | 0.072 ± 0.053 | 1.7e-5 | 0.000 ± 0.000 | 0.060 ± 0.115 |
| luma75 ep20 | 0.141 ± 0.051 | 2.7e-5 | 0.000 ± 0.000 | 0.195 ± 0.198 |
| balanced75 ep20 | 0.124 ± 0.080 | 2.6e-5 | 0.000 ± 0.000 | 0.091 ± 0.130 |
| chroma75 ep20 | 0.093 ± 0.114 | 1.9e-5 | 0.000 ± 0.000 | 0.048 ± 0.106 |
| rgb_full ep40 | 0.299 ± 0.084 | 6.4e-6 | 0.000 ± 0.000 | 0.191 ± 0.156 |
| ycc_full ep40 | 0.191 ± 0.126 | 3.0e-6 | 0.000 ± 0.000 | 0.150 ± 0.169 |
| luma75 ep40 | 0.316 ± 0.277 | 4.4e-6 | 0.000 ± 0.001 | 0.194 ± 0.115 |
| balanced75 ep40 | 0.267 ± 0.213 | 2.5e-6 | 0.000 ± 0.000 | 0.048 ± 0.057 |
| chroma75 ep40 | 0.181 ± 0.102 | 1.8e-6 | 0.000 ± 0.000 | 0.009 ± 0.013 |
| rgb_full + brightness ep20 | 0.568 ± 0.098 | 4.7e-4 | 0.004 ± 0.005 | 0.507 ± 0.109 |
| rgb_full + combined ep20 | 0.879 ± 0.070 | 2.0e-3 | 0.046 ± 0.045 | 0.275 ± 0.163 |

- 40 epochs roughly doubles/triples raw box candidate coverage for white (0.09→0.30 rgb_full) but leaves target-class score ~1e-6–1e-5 and **joint τ0.5/conf0.25 = 0** in all 10 non-augmented groups; this explains why 40-epoch venue AP for white remains ≈0.
- Combined photometric augmentation restores raw candidate coverage for white to 0.879±0.070 while class scores remain ~2e-3 (joint 4.6±4.5%) — consistent with its partial post-filter white AP recovery (~4.65%).
- Predicted class at IoU≥0.5 candidates is almost never correct (2–20%), and target-class rank 1 at best IoU is rare (only ~13% for rgb_full ep20; consistent with "not just suppressed confidence but wrong class/background responses").

## 2. bear_brown (venue): raw candidates exist, class scores suppressed

| group | raw IoU≥0.5 | target score median among IoU≥0.5 | joint τ0.5/conf0.25 |
|---|---:|---:|---:|
| val rgb_full ep20 | 0.978 ± 0.006 | 0.842 | 0.966 ± 0.008 |
| rgb_full ep20 | 0.879 ± 0.105 | 0.0042 | 0.042 ± 0.039 |
| ycc_full ep20 | 0.841 ± 0.146 | 0.0014 | 0.007 ± 0.006 |
| luma75 ep20 | 0.889 ± 0.082 | 0.0014 | 0.012 ± 0.012 |
| balanced75 ep20 | 0.922 ± 0.059 | 0.0081 | 0.039 ± 0.052 |
| chroma75 ep20 | 0.807 ± 0.197 | 0.0007 | 0.020 ± 0.039 |
| rgb_full ep40 | 0.968 ± 0.023 | 0.019 | 0.122 ± 0.112 |
| ycc_full ep40 | 0.935 ± 0.077 | 0.011 | 0.107 ± 0.129 |
| luma75 ep40 | 0.837 ± 0.197 | 0.012 | 0.113 ± 0.101 |
| balanced75 ep40 | 0.859 ± 0.227 | 0.0030 | 0.082 ± 0.059 |
| chroma75 ep40 | 0.833 ± 0.222 | 0.0010 | 0.061 ± 0.041 |
| rgb_full + brightness ep20 | 0.999 ± 0.002 | 0.035 | 0.122 ± 0.076 |
| rgb_full + combined ep20 | 0.997 ± 0.003 | 0.324 | 0.559 ± 0.161 |

- Brown raw box quality is high across all conditions (0.81–0.97), while target score median is 0.001–0.019 (vs val 0.842). This classification-score suppression signature is robust across 5 seeds and 40 epochs; 40 epochs and especially combined augmentation raise brown scores/joint success (still far below val).

## 3. sandbag_blue (venue): intermediate

| group | raw IoU≥0.5 | target score median | joint τ0.5/conf0.25 |
|---|---:|---:|---:|
| val rgb_full ep20 | 0.938 ± 0.010 | 0.795 | 0.706 ± 0.009 |
| rgb_full ep20 | 0.646 ± 0.126 | 0.057 | 0.173 ± 0.100 |
| ycc_full ep20 | 0.633 ± 0.109 | 0.076 | 0.178 ± 0.150 |
| luma75 ep20 | 0.698 ± 0.067 | 0.077 | 0.201 ± 0.111 |
| balanced75 ep20 | 0.653 ± 0.171 | 0.071 | 0.172 ± 0.174 |
| chroma75 ep20 | 0.579 ± 0.195 | 0.038 | 0.130 ± 0.142 |
| rgb_full ep40 | 0.802 ± 0.031 | 0.054 | 0.243 ± 0.057 |
| rgb_full + brightness ep20 | 0.891 ± 0.050 | 0.260 | 0.443 ± 0.092 |
| rgb_full + combined ep20 | 0.849 ± 0.083 | 0.359 | 0.469 ± 0.119 |

## 4. Joint response curves (rgb_full ep20, venue, all-GT rates)

| τ | conf | white | brown |
|---:|---:|---:|---:|
| 0.3 | 0.10 | 0.000 ± 0.001 | 0.097 ± 0.073 |
| 0.3 | 0.25 | 0.000 ± 0.000 | 0.043 ± 0.038 |
| 0.3 | 0.50 | 0.000 ± 0.000 | 0.015 ± 0.018 |
| 0.5 | 0.10 | 0.000 ± 0.000 | 0.096 ± 0.073 |
| 0.5 | 0.25 | 0.000 ± 0.000 | 0.042 ± 0.039 |
| 0.5 | 0.50 | 0.000 ± 0.000 | 0.015 ± 0.018 |
| 0.75 | 0.10 | 0.000 ± 0.000 | 0.054 ± 0.038 |
| 0.75 | 0.25 | 0.000 ± 0.000 | 0.023 ± 0.017 |

White joint success is essentially zero at every (τ,conf) pair; brown success is highest at low τ/conf and drops with stricter thresholds.

## 5. Stratification by target scale and photometric descriptors (rgb_full, venue, 5 seeds; median split within each seed)

- **bear_white**: failure is not concentrated in one stratum — raw IoU≥0.5 is ~0.07–0.11 across low/high bins of GT area, foreground luma, local background luma, luma difference and colour contrast (20ep); target scores ~1e-5 in all bins; 40ep raises raw coverage similarly across bins (0.26–0.34) while scores remain ~1e-5 and joint success stays 0. Within venue, none of these simple descriptors isolates a "rescuable" white subset.
- **bear_brown** (20ep): larger objects (GT area high: median 368 vs 169 px²), brighter foreground (fg_luma high: 64.6 vs 53.0) and brighter local background (bg_luma high: 80 vs 71) have higher raw IoU≥0.5 (0.95–0.96 vs 0.80–0.83) and higher target scores (0.009–0.010 vs 0.002–0.003) and joint success; higher foreground-background luma/colour contrast bins have *lower* scores/joint success than low-contrast bins (0.002 vs 0.008), a descriptive association (contrast bins correlate with scale/scene composition). The brightness/low-light association is consistent with the photometric augmentation results.

## 6. Caveats
- Raw boxes decoded from model output; class scores are sigmoid outputs; joints are evaluated per GT/any anchor, not one-to-one assignment.
- Strata are median splits within each seed and averaged; exploratory, no multiplicity correction; foreground/background descriptors come from GT-box rectangles, not segmentation masks.
- Per-GT records are stored in `prenms_v2/prenms_<label>.json` (can be re-analyzed without rerunning inference); aggregate JSON contains seed-level mean/SD.
- This multi-seed baseline was complemented by early-BN recalibration diagnostics (`P2_BN_RECALIBRATION_REPORT.md`), where white raw IoU≥0.5 returns to ~96–97% and target scores to ~0.5–0.7.
