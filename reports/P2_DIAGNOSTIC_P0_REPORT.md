# P2-Diagnostic P0 report — Error decomposition, discoverability, and targeted venue inspection (exploratory, seed 42)

Date: 2026-12-17 · Status: exploratory diagnostic on existing seed-42 pilot predictions (no new training for P0)
Inputs: `runs/p2_pilot/<condition>_s42/preds_{split}_primary.json` (conf=0.001, NMS IoU=0.7, maxDets=300, best checkpoint by val AP); GT from clean XML mapped to 160×160.
Tools: final `src/visage/evaluator.py` (re-evaluated all 5×3 prediction files with 0 difference vs stored primary metrics), TIDE `tidecv==1.0.1` (pos_threshold .5 & .75, background .1, max_dets 300; difficult objects treated as normal GT to match primary convention), and explicit one-to-one matching (also treats difficult objects as normal GT) (`scripts/p0_diagnostics.py`).
Artifacts: `runs/p2_pilot/diagnostics/p0_*.json`, `deliverables/p0_error_decomposition.csv`, `deliverables/p0_per_class_diagnostics.csv`.

**All findings below are single-seed exploratory and cannot be used as confirmatory evidence.**

## 1. Re-evaluation with final evaluator
All 15 (5 conditions × 3 splits) re-evaluated AP50:95/AP50/AP75/per-class/area-bin exactly match previously stored metrics. Primary table unchanged:

| condition | val AP50:95 | id_test AP50:95 | venue AP50:95 | venue AP50 | venue AP75 |
|---|---:|---:|---:|---:|---:|
| rgb_full | 0.5733 | 0.5794 | 0.2964 | 0.5154 | 0.3018 |
| ycc_full | 0.5603 | 0.5812 | 0.2804 | 0.4625 | 0.3185 |
| luma75 | 0.5702 | 0.5963 | 0.2830 | 0.4825 | 0.3043 |
| balanced75 | 0.5688 | 0.5916 | 0.2863 | 0.4786 | 0.3103 |
| chroma75 | 0.5665 | 0.5974 | 0.2927 | 0.4942 | 0.3182 |

## 2. TIDE main-error decomposition (delta AP in percentage points)

### venue_exploratory (τ=0.5)
| condition | Cls | Loc | Dupe | Bkg | Miss | ca-Recall@0.5 | matched cls-acc@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| rgb_full | 5.76 | 3.79 | 0.64 | 3.97 | 5.69 | 0.698 | 0.846 |
| ycc_full | 0.59 | 6.98 | 0.67 | 3.28 | 6.84 | 0.607 | 0.951 |
| luma75 | 0.37 | 3.00 | 1.14 | 5.18 | 14.10 | 0.621 | 0.985 |
| balanced75 | 6.93 | 3.53 | 0.51 | 2.02 | 6.46 | 0.686 | 0.819 |
| chroma75 | 8.06 | 1.98 | 0.50 | 3.47 | 8.60 | 0.668 | 0.831 |

(Also Both errors at τ=0.5: rgb 0.08, ycc 0.06, luma 0.10, balanced 0.16, chroma 0.06 dAP; full values in `p0_error_decomposition.csv`.)

### id_test (τ=0.5), reference
| condition | Cls | Loc | Dupe | Bkg | Miss | ca-Recall@0.5 | matched cls-acc@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| rgb_full | 0.00 | 3.02 | 0.26 | 0.74 | 1.03 | 0.951 | 0.996 |
| ycc_full | 0.16 | 2.80 | 0.42 | 0.59 | 0.97 | 0.960 | 0.988 |
| luma75 | 0.12 | 2.23 | 0.32 | 0.54 | 1.21 | 0.965 | 0.990 |
| balanced75 | 0.07 | 2.37 | 0.31 | 0.67 | 1.16 | 0.958 | 0.993 |
| chroma75 | 0.17 | 2.27 | 0.32 | 0.45 | 1.28 | 0.966 | 0.992 |

### Strict threshold τ=0.75 — venue
| condition | Cls | Loc | Both | Dupe | Bkg | Miss | ca-Recall@0.75 | matched cls-acc@0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rgb_full | 1.51 | 26.08 | 0.03 | 0.02 | 1.38 | 1.84 | 0.440 | 0.870 |
| ycc_full | 0.13 | 22.64 | 0.02 | 0.02 | 1.11 | 2.34 | 0.400 | 0.966 |
| luma75 | 0.05 | 22.08 | 0.02 | 0.01 | 0.85 | 3.13 | 0.409 | 0.994 |
| balanced75 | 1.20 | 20.91 | 0.04 | 0.00 | 0.21 | 3.16 | 0.452 | 0.877 |
| chroma75 | 3.62 | 20.12 | 0.04 | 0.00 | 1.38 | 3.87 | 0.465 | 0.845 |

## 3. Explicit per-class venue diagnostics (τ=0.5, class-aware matching)

| condition | class | n_gt | n_pred | pred≥0.25 | max score | recall | fn_wrongclass_overlap | fn_not_detected | fp_wrong_class | fp_dup | fp_loc | fp_bkg | GT max IoU(any)<0.1 | GT max IoU(same)≥0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rgb_full | baseball | 648 | 955 | 275 | 0.853 | 0.929 | 21 | 19 | 2 | 177 | 8 | 166 | 0.003 | 0.929 |
| rgb_full | bear_brown | 641 | 1353 | 14 | 0.521 | 0.477 | 254 | 70 | 14 | 33 | 15 | 985 | 0.098 | 0.477 |
| rgb_full | bear_white | 651 | 209 | 0 | 0.223 | 0.000 | 2 | 647 | 4 | 0 | 2 | 203 | 0.883 | 0.000 |
| rgb_full | sandbag_blue | 1128 | 1396 | 278 | 0.874 | 0.591 | 1 | 356 | 1 | 312 | 160 | 256 | 0.294 | 0.591 |
| rgb_full | sandbag_red | 1089 | 2900 | 1016 | 0.931 | 0.963 | 0 | 2 | 709 | 428 | 46 | 668 | 0.002 | 0.963 |
| luma75 | baseball | 648 | 1234 | 370 | 0.807 | 0.946 | 0 | 24 | 6 | 233 | 15 | 367 | 0.037 | 0.946 |
| luma75 | bear_brown | 641 | 1334 | 11 | 0.609 | 0.459 | 28 | 287 | 6 | 28 | 34 | 972 | 0.438 | 0.459 |
| luma75 | bear_white | 651 | 57 | 0 | 0.068 | 0.015 | 2 | 635 | 3 | 1 | 5 | 38 | 0.880 | 0.015 |
| luma75 | sandbag_blue | 1128 | 6644 | 129 | 0.775 | 0.536 | 0 | 488 | 21 | 220 | 48 | 5750 | 0.421 | 0.537 |
| luma75 | sandbag_red | 1089 | 2548 | 779 | 0.937 | 0.945 | 0 | 4 | 38 | 494 | 81 | 906 | 0.004 | 0.945 |
| chroma75 | baseball | 648 | 706 | 249 | 0.898 | 0.901 | 11 | 47 | 2 | 84 | 7 | 29 | 0.062 | 0.901 |
| chroma75 | bear_brown | 641 | 1086 | 3 | 0.675 | 0.381 | 316 | 80 | 7 | 17 | 3 | 815 | 0.123 | 0.381 |
| chroma75 | bear_white | 651 | 51 | 0 | 0.013 | 0.000 | 0 | 646 | 5 | 0 | 3 | 43 | 0.883 | 0.000 |
| chroma75 | sandbag_blue | 1128 | 1082 | 247 | 0.945 | 0.483 | 0 | 496 | 53 | 232 | 108 | 144 | 0.419 | 0.483 |
| chroma75 | sandbag_red | 1089 | 3495 | 994 | 0.924 | 0.990 | 0 | 3 | 633 | 419 | 14 | 1351 | 0.003 | 0.990 |

## 4. Main observations (exploratory)

1. **ID is near-ceiling on discovery/classification at τ=0.5**: class-agnostic recall 0.94–0.97, matched classification accuracy 0.988–0.996; TIDE Cls error ≈0–0.16 dAP, Miss ≤1.2 dAP. Even in ID, strict τ=0.75 Loc error is 27–31 dAP (localization precision is the dominant strict-IoU bottleneck everywhere).
2. **Venue degrades primarily by detection/recognition failures at τ=0.5**, not localization: class-agnostic recall falls to 0.61–0.70, matched classification accuracy drops to 0.82–0.99, and TIDE Cls+Bkg+Miss rise to ~10–26 dAP depending on condition. At τ=0.75 localization errors (20–26 dAP) also dominate.
3. **bear_white venue collapse (AP≈0) is not a class-confusion artifact**: 88% of white GT have max IoU with ANY predicted box <0.1; class-aware recall 0.000–0.015; only 0–2 wrong-class overlapping misses; predicted white boxes are few with max confidence 0.013–0.223 (0 predictions ≥0.25). This is consistent with "not discovered / no localized candidate", or severe appearance/scale/exposure failure — not with "found but misclassified". Needs targeted visual/annotation audit (done below).
4. **bear_brown failure is mixed**: in rgb_full/luma75/chroma75, 49–61% of brown GT have max same-class IoU <0.1; 28–316 GT are overlapped by wrong-class detections (≤IoU.5) while confident brown detections are rare (pred≥0.25 = 14 / 11 / 3). Background false positives of class brown dominate FP counts (815–985).
5. **sandbag_blue**: 42–49% of blue GT have no detection overlapping ≥0.1 in luma/chroma/rgb (29–49% not-detected); luma75 produces 5750 blue background FPs (total predictions 6644) — the source of its huge `n_dt=11817` — while chroma75 cuts blue background FPs to 144 but has lower class-aware recall (0.483 vs rgb 0.591).
6. **sandbag_red**: high class-aware recall (0.945–0.990) but many false positives (chroma75 1351 background + 633 wrong-class + 419 duplicate; luma75 906 background + 494 duplicate); macro AP is still highest for red but its precision is poor.
7. **Condition-dependent error profiles differ qualitatively** even at similar macro AP: luma75 has largest Miss (14.1 dAP) + Bkg (5.18) while chroma75 has largest Cls (8.06) + Miss (8.60) and lowest Loc (1.98); rgb_full/ycc/balanced sit between. With single seed, this is a hypothesis for multi-seed mechanism analysis, not a conclusion.
8. **The claimed Phase1→Phase2 beneficiary switch is supported descriptively**: Phase1 color-LR venue recall gains favored blue (+36.3pp) and white (+13.0pp), brown 0pp; Phase2 detection chroma75−luma75 venue macro gain (+0.97pp) came mostly from brown (+4.2pp class AP → +0.84pp macro contribution), while white −0.5pp/blue +0.5pp. Different metrics/models/class balance; not a causal contradiction, but motivates the recognizability-vs-detectability question.

## 5. Targeted venue semantic/annotation spot check
Generated GT-overlay sheets by class from venue_exploratory (`work/inspection/venue_bear_white_gt.jpg` 12 imgs, `venue_bear_brown_gt.jpg` 8, `venue_sandbag_blue_gt.jpg` 8; random seed 20261217). Visual review:
- All white/brown/blue boxes enclose actual plush/bag objects with plausible class labels; no evidence of systematic class-mapping or XML corruption in these 28 images.
- Venue images are visibly much darker/desaturated and lower-contrast than ID; white plush appears gray-blue against bright floor/mat, blue bags blend into blue mat, brown plush is dark. The extreme white/brown/blue collapse is therefore unlikely to be a simple label error, but could still involve tiny scale/occlusion; larger systematic audit remains a risk (R05).
- No bear_white predictions above confidence 0.25 in any condition; even at conf 0.001 predicted white boxes are rare and all low-score, matching "not discovered/ranked" rather than wrong-class overlap.

## 6. Caveats
- One seed (42) only; models initialized randomly, 20 epochs (best epochs 18–19; convergence not fully proven).
- TIDE uses single IoU pos_threshold per run (.5 or .75); our explicit matching uses pre-specified greedy rules; categories are related but not identical to TIDE's definitions. Do not mix denominators.
- Predictions are post-NMS at conf=0.001, IoU=0.7, maxDets=300; lower conf or different NMS could change FP/discovery counts.
- All GT/annotations assumed correct based on formal audit + 144-image general spot-check + 28-image targeted check; no exhaustive human verification.
- Controlled degradation / resolution intervention not yet run (planned in ADR-004).
