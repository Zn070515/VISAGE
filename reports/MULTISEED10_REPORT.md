# P2 multi-seed summary — 10 training seeds (42–51), 5 primary conditions

Date: 2026-12-18 · Status: exploratory; n=10 training seeds per condition (50 runs total); no confirmatory equivalence test pre-registered.
Protocol: YOLO11n random init, 20 epochs, imgsz=160, batch=64, hflip 0.5, SGD lr0=0.01/lrf=0.01/momentum=0.937/wd=5e-4/warmup 3 epochs, FP32; identical data/split SHA `d6643f…6657`; model selection on val only.
Sources: seeds 42–44 from `runs/p2_pilot/<cond>_s<seed>/metrics_final.json` (pilot runs, report `MULTISEED_REPORT.md`); seeds 45–51 from `runs/p2_seeds10/<cond>_s<seed>/metrics_final.json` (runs `ycc_full s45` and `balanced75 s45` were retried after a launch failure and completed in `runs/p2_seeds10`; aggregate `runs/p2_pilot/multiseed10_summary.json`).
Metric: AP50:95 macro over 5 classes (independent COCO-style evaluator; conf=0.001, NMS IoU=0.7, maxDets=300; primary convention treats difficult boxes as normal GT — `diffignore` column re-evaluates identical predictions with difficult GT as ignore).

## 1. Per-condition mean ± SD across 10 seeds (AP50:95, %)

| condition | val | id_test | venue_exploratory | venue diffignore |
|---|---|---|---|---|
| rgb_full | 56.96 ± 0.45 | 59.07 ± 0.58 | 29.06 ± 3.09 | 29.06 ± 3.09 |
| ycc_full | 56.63 ± 0.61 | 58.76 ± 0.48 | 27.62 ± 2.60 | 27.62 ± 2.60 |
| luma75 | 56.85 ± 0.45 | 59.17 ± 0.61 | 27.58 ± 3.13 | 27.58 ± 3.13 |
| balanced75 | 56.99 ± 0.40 | 59.13 ± 0.47 | 29.53 ± 3.90 | 29.53 ± 3.90 |
| chroma75 | 56.72 ± 0.31 | 59.15 ± 0.28 | 26.80 ± 3.56 | 26.80 ± 3.56 |

## 2. Per-seed venue_exploratory AP50:95 (%) and paired primary contrast

| seed | rgb_full | ycc_full | luma75 | balanced75 | chroma75 | chroma75 − luma75 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 29.64 | 28.04 | 28.30 | 28.63 | 29.27 | +0.97 |
| 43 | 28.70 | 28.09 | 28.11 | 27.89 | 26.31 | −1.80 |
| 44 | 24.10 | 27.29 | 28.92 | 34.61 | 22.24 | −6.68 |
| 45 | 25.98 | 26.23 | 24.34 | 22.29 | 22.21 | −2.13 |
| 46 | 32.46 | 25.12 | 30.10 | 28.88 | 23.95 | −6.15 |
| 47 | 29.88 | 26.24 | 22.70 | 28.16 | 33.16 | +10.46 |
| 48 | 33.87 | 24.55 | 23.89 | 28.48 | 27.02 | +3.12 |
| 49 | 31.26 | 26.51 | 28.63 | 35.80 | 30.16 | +1.53 |
| 50 | 25.76 | 31.93 | 33.09 | 27.91 | 25.17 | −7.92 |
| 51 | 28.91 | 32.20 | 27.68 | 32.68 | 28.55 | +0.88 |

## 3. Paired differences (same seed), venue_exploratory (percentage points)

| pair | mean ± SD | min … max | seeds where positive |
|---|---:|---:|---:|
| chroma75 − luma75 | **−0.77 ± 5.48** | −10.46 … +7.92 | 5/10 |
| chroma75 − balanced75 | −2.73 ± 4.59 | −12.37 … +5.00 | 2/10 |
| balanced75 − luma75 | +1.96 ± 4.14 | −5.18 … +7.17 | 6/10 |
| rgb_full − chroma75 | +2.25 ± 3.41 | −3.27 … +8.52 | 9/10 |
| ycc_full − luma75 | +0.04 ± 2.79 | −4.97 … +4.52 | 4/10 |
| rgb_full − ycc_full | +1.44 ± 4.92 | −6.17 … +9.32 | 6/10 |
| luma75 − balanced75 | −1.96 ± 4.14 | −7.17 … +5.18 | 4/10 |

ID test paired differences are near zero and much smaller than venue variance: chroma75 − luma75 = −0.02 ± 0.68 pp; balanced75 − luma75 = −0.04 ± 0.81 pp; chroma75 − rgb_full = +0.09 ± 0.81 pp.

## 4. Venue per-class mean ± SD across 10 seeds (AP50:95, %)

| condition | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---|---|---|---|---|---|
| rgb_full | 51.78 ± 6.67 | 11.71 ± 6.54 | 0.00 ± 0.00 | 19.02 ± 7.06 | 62.77 ± 4.79 |
| ycc_full | 52.14 ± 6.48 | 9.13 ± 5.29 | 0.00 ± 0.00 | 14.12 ± 9.93 | 62.71 ± 5.48 |
| luma75 | 49.01 ± 4.92 | 8.53 ± 5.93 | 0.06 ± 0.16 | 20.98 ± 6.91 | 59.29 ± 6.07 |
| balanced75 | 50.04 ± 5.86 | 17.55 ± 11.98 | 0.00 ± 0.00 | 17.70 ± 10.93 | 62.38 ± 4.67 |
| chroma75 | 49.13 ± 6.85 | 6.31 ± 4.44 | 0.00 ± 0.01 | 17.17 ± 10.38 | 61.41 ± 4.14 |

## 5. Observations

1. **H1 (chroma-first sampling superiority) remains unsupported.** Over 10 seeds the paired chroma75 − luma75 venue difference is −0.77 ± 5.48 pp with both signs (+10.46 to −10.46); ID test difference is −0.02 ± 0.68 pp. Chroma75 also has the lowest mean venue AP (26.80) and loses to rgb_full on 9/10 seeds (+2.25 pp).
2. **The apparent condition-specific venue instability at n=3 does not hold at n=10.** All five conditions now show similar between-seed venue SD (2.60–3.90 pp) and overlapping ranges. The earlier impression of "stable ycc/luma vs unstable rgb/balanced/chroma" was driven by the seed-44 outlier and is not supported by seeds 45–51.
3. **In-domain performance is essentially condition-independent.** Val is 56.63–56.99 and id_test 58.76–59.17 across conditions with small SD (0.28–0.61 pp); sampling budget/layout differences only manifest out-of-domain (venue 26.80–29.53).
4. **Venue bear_white AP≈0 is universal across 10 seeds × 5 conditions** (max per-seed value 0.50% for luma75 s42, otherwise ≤0.02%). This is not a single-seed artifact. Brown/blue venue AP vary strongly across seeds; the pre-NMS/mechanism diagnostics (single seed 42) should be read as existence proofs of a mechanism, not as seed-robust magnitude estimates.
5. **Convergence is not plateaued:** best epoch is 17–19 out of 20 in all 50 runs (42/50 at epoch 19). An epoch-extension experiment (e.g., 40 epochs applied uniformly to all conditions × seeds) is still needed before any final efficiency-vs-performance claim.
6. `difficult=1` ignore sensitivity is numerically identical to primary on venue (no difficult boxes in venue), as expected.

## 6. Caveats
- All runs are exploratory; no multiplicity-adjusted confirmatory test; n=10 seeds still leaves mean uncertainty of roughly SD/√10 ≈ 1.0–1.2 pp on venue.
- Seeds 42–44 were trained with earlier source snapshot (same preprocessing/training recipe; later commits only added strict manifest checks, logging/checkpoint fields, evaluation reuse and config fields); seeds 45–51 use the 2026-12-17 evening snapshot. Source hashes are recorded per run in `config.json`.
- Group-level bootstrap (test-set uncertainty) was computed only for seed 42 (see `runs/p2_pilot/diagnostics/bootstrap_venue_exploratory_s42_n2000.json` and §7 when populated); it quantifies test-set uncertainty conditional on one trained model, not training-seed uncertainty.

## 7. Group-level bootstrap (venue_exploratory, seed 42, 2,000 reps; 242 groups, 1,124 images)
Protocol: resample whole `group_id` groups with replacement, duplicate copies as new image ids, evaluate all 5 conditions on the same resampled multiset with full COCO AP recomputation; percentile 95% CI; replicate seeds `42*1000003 + b`. Output: `runs/p2_pilot/diagnostics/bootstrap_venue_exploratory_s42_n2000.json` (all 2,000 per-replicate APs saved; 10 CPU workers).
Point estimates (original data, unchanged): rgb_full 29.64, ycc_full 28.04, luma75 28.30, balanced75 28.63, chroma75 29.27.

| quantity | point | bootstrap mean ± SD | 95% CI (pp) |
|---|---:|---:|---:|
| chroma75 − luma75 | +0.97 | +0.92 ± 0.83 | **[−0.72, +2.57]** |
| chroma75 − balanced75 | +0.64 | +0.61 ± 0.90 | [−1.13, +2.33] |
| chroma75 − ycc_full | +1.24 | +1.12 ± 0.98 | [−0.75, +3.09] |
| chroma75 − rgb_full | −0.37 | −0.42 ± 1.43 | [−3.23, +2.33] |
| luma75 − ycc_full | +0.27 | +0.20 ± 0.79 | [−1.46, +1.59] |
| luma75 − rgb_full | −1.34 | −1.34 ± 1.42 | [−4.18, +1.20] |

Marginal venue AP 95% CIs: rgb_full [27.53, 32.26], ycc_full [26.65, 29.89], luma75 [26.84, 30.33], balanced75 [26.97, 30.95], chroma75 [27.85, 31.04]. Even on the chroma-favorable seed 42, all pairwise differences are unresolved from zero by test-set group uncertainty alone; combined with the 10-seed paired training-seed SD (5.48 pp for chroma75−luma75), H1 remains unsupported. This bootstrap is conditional on one trained model per condition and does not include training-seed variance.
