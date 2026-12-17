# P2 multi-seed summary (seeds 42, 43, 44; 20 epochs; YOLO11n random init; hflip 0.5)

Date: 2026-12-17 · Status: exploratory pilot; n=3 training seeds; no group-level bootstrap yet; no equivalence test yet.
Source artifacts: `runs/p2_pilot/<condition>_s<seed>/metrics_final.json`, aggregate `runs/p2_pilot/multiseed_summary.json`. All runs sequential on one RTX 4090, identical recipe/data/split SHA `d6643f…6657`.

## 1. Per-condition mean ± SD (AP50:95 macro, n=3 seeds)

| condition | val mean±SD | id_test mean±SD | venue mean±SD | venue seeds |
|---|---:|---:|---:|---|
| rgb_full | 0.5712±0.0043 | 0.5882±0.0077 | 0.2748±0.0296 | 0.2964, 0.2870, 0.2410 |
| ycc_full | 0.5627±0.0047 | 0.5824±0.0019 | 0.2781±0.0045 | 0.2804, 0.2809, 0.2729 |
| luma75 | 0.5669±0.0039 | 0.5884±0.0075 | 0.2844±0.0042 | 0.2830, 0.2811, 0.2892 |
| balanced75 | 0.5711±0.0034 | 0.5926±0.0028 | 0.3038±0.0369 | 0.2863, 0.2789, 0.3461 |
| chroma75 | 0.5669±0.0013 | 0.5929±0.0038 | 0.2594±0.0353 | 0.2927, 0.2631, 0.2224 |

## 2. Paired differences (same seed; percentage points of AP50:95)

### Primary contrast chroma75 − luma75
| split | seed42 | seed43 | seed44 | mean±SD |
|---|---:|---:|---:|---:|
| val | −0.37 | +0.33 | +0.04 | −0.00±0.35 |
| id_test | +0.11 | +0.33 | +0.94 | +0.46±0.43 |
| venue | +0.97 | −1.80 | −6.68 | **−2.50±3.87** |

### Other venue paired differences
| pair | seed42 | seed43 | seed44 | mean±SD |
|---|---:|---:|---:|---:|
| chroma75 − balanced75 | +0.64 | −1.57 | −12.37 | −4.44±6.94 |
| chroma75 − ycc_full | +1.24 | −1.78 | −5.06 | −1.87±3.20 |
| chroma75 − rgb_full | −0.37 | −2.38 | −1.86 | −1.54±1.03 |
| luma75 − balanced75 | −0.33 | +0.22 | −5.69 | −1.93±3.32 |
| luma75 − ycc_full | +0.27 | +0.02 | +1.63 | +0.64±0.88 |
| luma75 − rgb_full | −1.34 | −0.59 | +4.82 | +0.97±3.42 |
| balanced75 − ycc_full | +0.59 | −0.20 | +7.32 | +2.57±4.17 |

## 3. Observations
- **H1 is not supported by this multi-seed pilot**: chroma75−luma75 on venue is +0.97pp (seed42), −1.80pp (seed43), −6.68pp (seed44); mean −2.50pp with SD 3.87pp, sign flips. On id_test the paired difference is small positive but <1pp (mean +0.46pp). No condition shows a stable advantage over ycc_full or rgb_full.
- Seed-to-seed variance is large for rgb_full / balanced75 / chroma75 on venue (SD 0.030–0.037; seed 44 is an outlier for rgb_full 0.2410, balanced75 0.3461, chroma75 0.2224). ycc_full and luma75 are notably more stable (SD 0.004–0.005). With n=3, means/SDs are unstable themselves; do not interpret ordering.
- In-domain (val/id_test) all conditions are tightly clustered (~0.56–0.57 val; ~0.58–0.59 id_test); venue is where conditions diverge/vary.
- Best epochs across all 15 runs are 17–19 (out of 20), suggesting training was still near its peak/not fully plateaued; a uniform extension (e.g., 40 epochs all conditions) may be needed before final claims, but must be applied to all conditions/seeds together.
- Source-hash note: two behavior-preserving code fixes (evaluator `summarize()` print removal + n_gt; sampling fallback) landed mid-queue; new configs record different `src_sha256` for sampling/evaluator. Primary metric computation is unchanged (tests + full re-eval show 0 diff; training path identical); this hash drift is recorded for transparency and should be cleaned by a final uniform re-evaluation/retrain if results are used formally.

## 4. Required next statistics before any claim
- Group-level bootstrap on venue/id_test (resample whole `group_id`, recompute full COCO AP; report 95% CI) for primary contrast and key controls.
- Predefine meaningful-effect margin and run equivalence/superiority framing with training-seed paired differences (n=3 only preliminary).
- Evaluate whether to extend epochs uniformly (all conditions × all seeds) given best-epoch pattern 17–19.

## 5. Group-level bootstrap (venue_exploratory, seed 42, 100 reps; 242 groups, 1124 images)
Protocol: resample whole `group_id` groups with replacement, duplicate group copies as new image ids, evaluate all conditions on same resampled multiset, recompute full COCO AP (no averaging of per-image AP). Output: `runs/p2_pilot/diagnostics/bootstrap_venue_exploratory_s42_n100.json`.

| condition | point | boot mean | boot SD | 95% percentile CI |
|---|---:|---:|---:|---:|
| rgb_full | 0.2964 | 0.2980 | 0.0117 | [0.2757, 0.3191] |
| ycc_full | 0.2804 | 0.2826 | 0.0082 | [0.2666, 0.2982] |
| luma75 | 0.2830 | 0.2856 | 0.0084 | [0.2716, 0.3002] |
| balanced75 | 0.2863 | 0.2882 | 0.0098 | [0.2720, 0.3098] |
| chroma75 | 0.2927 | 0.2951 | 0.0082 | [0.2803, 0.3102] |

Paired bootstrap differences (pp):
- chroma75 − luma75: point +0.97, bootstrap mean +0.94, 95% CI **[−0.51, +2.48]** (includes 0; seed-42 test-set uncertainty alone)
- chroma75 − balanced75: +0.64, CI [−0.68, +2.08]
- chroma75 − ycc_full: +1.24, CI [−0.43, +2.96]
- chroma75 − rgb_full: −0.37, CI [−2.40, +2.11]
- luma75 − ycc_full: +0.27, CI [−0.79, +1.50]
- luma75 − rgb_full: −1.34, CI [−3.42, +0.93]

Interpretation: even for the favorable seed 42, the venue chroma75−luma75 difference is not resolved from zero by test-set (group) uncertainty alone; combining with multi-seed training variance (mean −2.50pp, SD 3.87pp) makes H1 clearly unsupported by this pilot. This is exploratory and n=100 bootstrap reps; it is not an equivalence test (CI crossing 0 does not prove equality).
