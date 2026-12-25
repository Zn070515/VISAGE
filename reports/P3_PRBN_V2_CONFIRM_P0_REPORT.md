# VISAGE Stage 2 (PR-BN v2) P0 Strong-Baseline Confirmation Report

- **Date**: 2026-12-25
- **Protocol**: Zero-retraining 3-seed confirmation (`scripts/prbn_v2_confirm.py`, version `prbn_v2_confirm_v2_p0_baselines`, protocol seed `20261218`, `n_src_ref=192`, `n_tgt_calib=32`, `lam_rel=0.05`, LOLO gate threshold `0.5`)
- **BN-state fix (2026-12-25)**: every target-domain loop now restores frozen checkpoint BN buffers before estimating target calibration statistics (`_restore_bn(model, ckpt_bn)`). Previous multi-target runs leaked the previous target's last intervention into the next target's `tgt_stats` (affecting only second targets: `tirod venue_low`, `bdd100k none/bright venue_night`). All results below are from the corrected 12-model rerun; pre-fix snapshots are archived under `runs/prbn_v2_confirm/archive_pre_bnstate_fix/` and `runs/prbn_v2_gate0/gate0_results_v2_pre_bnstate_fix.json`.
- **Scope**: 12 frozen checkpoints (`s42/s43/s44` × AntMoving `R=160`, TiROD `R=640`, BDD100K-640 `none`, BDD100K-640 `brightness`), 7 target regimes, 21 model-target instances, **873 exact `COCOeval` runs** (41 evaluations per target instance + 12 model-level source baselines).
- **Evaluations per target instance**:
  - Single-layer (`model.1.bn`, `model.2.cv1.bn`): `std_bn_a100`, `prbn_v2_3axis_obl` (trust-region capped, Fisher metric), `prbn_v2_3axis_obl_lolo_gated` (true restore-on-abstain), `prbn_v2_3axis_ortho` (3-axis orthogonal), `ctrl_matched_scalar_3ax` (exact Fisher-norm matched scalar), each on target + source views.
  - Multi-layer (`model.1.bn + model.2.cv1.bn`): `std_bn_m1_m2`, `std_bn_m1_m2_seq` (sequential AdaBN: update m1, recompute m2 input stats under updated m1), `std_interp_m1_m2_a025/a050/a075`, `prbn_v2_3axis_m1_m2`, `prbn_v2_3axis_m1_m2_lolo_gated`, `prbn_v2_3axis_ortho_m1_m2`, `ctrl_matched_scalar_m1_m2_layerwise`, `ctrl_matched_scalar_m1_m2_global`.
- **Additional outputs**: per-class AP50:95 / AP50 for every evaluation; compact per-image detection arrays under `runs/prbn_v2_confirm/preds/<domain>_s<seed>/<target>/*.npz`; configuration/checkpoint/split SHA-256 resume fingerprints.

---

## 1. Executive Summary

1. **PR-BN does not show a Pareto advantage over strong scalar / fixed-α / sequential baselines.** Over 21 model-target instances, `prbn_v2_3axis_m1_m2` beats `ctrl_matched_scalar_m1_m2_global` on both target and source in only **5/21** instances (target 11/21, source 11/21) and beats `std_interp_m1_m2_a025` in **2/21**; it reliably beats only raw `std_bn_m1_m2` (17/21). The stable advantages over raw `std` are real but the same or better trade-offs are achieved by simple shrinkage baselines.
2. **Where PR-BN still has clear value**:
   - **Negative-transfer shrinkage (`tirod venue_high`)**: `-0.66 ± 0.29 / -0.34 ± 0.15 pp` vs matched scalar `-1.71 / -0.18`, `a025 -1.81 / -0.30`, `std -4.03 / -9.49`; all 3 seeds negative but least severe. Safety comes from `u_3ax.log_exposure ≈ 0` (automatic update shrinkage), with the gate APPLY.
   - **Worst-class protection on `tirod venue_high`**: `bucket` drops `-13.89 pp` under `std_m1_m2`, `-5.68 pp` under matched scalar, but only `-1.30 pp` under PR-BN (`m2` single-layer `-0.25 pp`).
   - **LOLO abstention on confounded real nights**: 6/6 `venue_night` instances ABSTAIN -> exact `+0.00 / +0.00 pp`, avoiding `std_m1_m2` target collapses of `-1.61 to -1.89 pp` (source `-2.23 to -3.22 pp`) and 8-class damage (`bus/car/motorcycle`, worst `-3.00 to -3.79 pp`). Note `interp_a025` is nearly harmless too (`+0.02 to +0.11 pp` target at `-0.21 to -0.27 pp` source), though its worst-class is `-0.46 to -0.73 pp`.
3. **3-axis oblique deconfounding beats 3-axis orthogonal end-to-end** in every multi-layer regime (e.g., AntMoving `+6.33/-1.64` vs `+1.90/-3.71`; TiROD High `-0.66/-0.34` vs `-3.23/-1.51`; BDD `none` night `-0.03/-0.88` vs `-0.29/-1.31`), even though Gate 0 parameter recovery showed orthogonal slightly better mean L2 error. Deconfounding matters for intervention safety, not parameter accuracy.
4. **Gate margin narrowed on clean data**: `min(LOLO cos)` is `0.651–0.970` across the 15 photometric instances vs `0.305–0.396` across the 6 confounded-night instances; threshold `0.5` sits between them with margins 0.104 / 0.151. Decisions are 21/21 consistent over the known 7 regimes × 3 seeds, not evidence of generalization to independent unknown environments; the threshold was chosen post-hoc on Gate 0 and needs independent calibration.

---

## 2. LOLO Gate and 3-Axis Inversion Stability

| Domain · Target | n | `min(LOLO cos)` `s42 / s43 / s44` | Gate | `u_3ax.log_exposure` `s42 / s43 / s44` |
|---|---:|---|---|---|
| AntMoving `venue_exploratory` | 3 | `0.867 / 0.820 / 0.686` | APPLY ×3 | `-0.538 / -0.458 / -0.511` |
| TiROD `venue_high` | 3 | `0.651 / 0.701 / 0.725` | APPLY ×3 | `+0.004 / -0.010 / -0.011` |
| TiROD `venue_low` | 3 | `0.886 / 0.833 / 0.856` | APPLY ×3 | `-0.254 / -0.343 / -0.318` |
| BDD `none` `synth_055` | 3 | `0.960 / 0.969 / 0.966` | APPLY ×3 | `-0.263 / -0.255 / -0.252` |
| BDD `none` `venue_night` | 3 | `0.385 / 0.396 / 0.378` | **ABSTAIN ×3** | `-0.233 / -0.213 / -0.218` |
| BDD `bright` `synth_055` | 3 | `0.970 / 0.968 / 0.969` | APPLY ×3 | `-0.235 / -0.241 / -0.239` |
| BDD `bright` `venue_night` | 3 | `0.325 / 0.334 / 0.305` | **ABSTAIN ×3** | `-0.185 / -0.200 / -0.193` |

- `synth_055` true exposure is `ln(0.55) = -0.598`; recovered `-0.235 to -0.263` corresponds to effective multiplier ~0.77–0.79. The estimator is **conservative**, not an exact physical inverse.
- `TiROD venue_high` is consistently near-zero exposure (`|log_exposure| ≤ 0.011`), explaining its automatic shrinkage; `wb_gm ≈ +0.05`.
- Confounded nights still yield non-zero `u_3ax` (`log_exposure ≈ -0.19 to -0.23`, `wb_rb ≈ +0.07 to +0.09`), but cross-layer consistency rejects them.

---

## 3. Multi-Layer Intervention (3-seed mean ± SD, `Δtgt / Δsrc`, pp)

| Target Regime | `std_m1_m2` | `std_seq` | `interp_a025` | `interp_a050` | `prbn_3ax_m1_m2` | `match_global` |
|---|---:|---:|---:|---:|---:|---:|
| AntMoving `venue` | `+6.43±0.65 / -8.11±4.36` | `+7.13±0.68 / -2.42±1.10` | `+4.69±0.86 / -0.27±0.07` | `+7.07±1.39 / -1.21±0.45` | `+6.33±1.08 / -1.64±0.33` | **`+7.26±1.50 / -1.36±0.33`** |
| TiROD `venue_high` | `-4.03±1.38 / -9.49±2.21` | `-3.15±0.56 / -1.97±0.78` | `-1.81±0.36 / -0.30±0.37` | `-3.24±0.71 / -2.30±0.70` | **`-0.66±0.29 / -0.34±0.15`** | `-1.71±0.29 / -0.18±0.34` |
| TiROD `venue_low` | `-0.43±3.95 / -18.17±2.50` | `+3.59±4.31 / -3.44±0.53` | `+3.02±1.88 / -0.79±0.25` | `+3.65±4.10 / -4.39±0.36` | `-0.47±1.80 / -0.19±0.58` | **`+3.48±2.37 / -1.11±0.20`** |
| BDD `none` `synth_055` | `-0.15±0.13 / -1.93±0.23` | `+0.33±0.06 / -0.64±0.14` | `+0.29±0.05 / -0.14±0.03` | `+0.38±0.05 / -0.49±0.07` | `+0.36±0.08 / -0.47±0.04` | **`+0.37±0.03 / -0.43±0.05`** |
| BDD `none` `venue_night` | `-1.89±0.24 / -3.22±0.27` | `-0.73±0.29 / -1.20±0.14` | **`+0.11±0.22 / -0.27±0.08`** | `-0.23±0.34 / -0.85±0.14` | `-0.03±0.10 / -0.88±0.12` (gated `0/0`) | `-0.17±0.40 / -0.80±0.16` |
| BDD `bright` `synth_055` | `-0.36±0.12 / -1.22±0.11` | `+0.02±0.07 / -0.42±0.06` | `+0.10±0.04 / -0.13±0.02` | `+0.08±0.05 / -0.36±0.03` | `+0.13±0.07 / -0.24±0.04` | `+0.10±0.06 / -0.27±0.02` |
| BDD `bright` `venue_night` | `-1.61±0.11 / -2.23±0.18` | `-0.74±0.09 / -1.03±0.09` | **`+0.02±0.03 / -0.21±0.01`** | `-0.32±0.06 / -0.65±0.02` | `-0.26±0.07 / -0.45±0.12` (gated `0/0`) | `-0.25±0.08 / -0.52±0.06` |

Additional columns (3-seed mean ± SD):

| Target Regime | `interp_a075` | `prbn_3ax_ortho_m1_m2` | `match_layerwise` |
|---|---:|---:|---:|
| AntMoving | `+7.56±1.13 / -3.53±1.78` | `+1.90±4.64 / -3.71±1.20` | `+7.26±1.46 / -1.37±0.36` |
| TiROD High | `-3.94±1.02 / -5.57±1.26` | `-3.23±0.54 / -1.51±0.67` | `-1.71±0.32 / -0.16±0.40` |
| TiROD Low | `+2.61±4.25 / -10.87±1.25` | `-0.11±0.89 / -0.65±0.78` | `+3.39±2.28 / -1.05±0.20` |
| BDD none synth | `+0.23±0.07 / -1.07±0.15` | `+0.17±0.08 / -1.30±0.14` | `+0.37±0.03 / -0.43±0.06` |
| BDD none night | `-0.95±0.31 / -1.83±0.15` | `-0.29±0.17 / -1.31±0.10` | `-0.18±0.39 / -0.80±0.17` |
| BDD bright synth | `-0.05±0.09 / -0.72±0.09` | `-0.09±0.15 / -0.78±0.09` | `+0.10±0.05 / -0.27±0.02` |
| BDD bright night | `-0.86±0.11 / -1.31±0.08` | `-0.64±0.06 / -0.74±0.08` | `-0.24±0.09 / -0.52±0.06` |

**Win counts for `prbn_v2_3axis_m1_m2` over 21 model-target instances**:

| Baseline | Target wins | Source wins | Both wins |
|---|---:|---:|---:|
| `std_m1_m2` | 17/21 | 21/21 | 17/21 |
| `std_seq` | 14/21 | 20/21 | 14/21 |
| `interp_a050` | 14/21 | 16/21 | 12/21 |
| `match_global` | 11/21 | 11/21 | **5/21** |
| `interp_a025` | 11/21 | 5/21 | **2/21** |

---

## 4. Single-Layer Actuators (3-seed mean ± SD, `Δtgt / Δsrc`, pp)

### 4.1 `model.1.bn`

| Regime | `std_bn_a100` | `prbn_3axis_obl` | `prbn_3axis_ortho` | `ctrl_matched_scalar_3ax` |
|---|---:|---:|---:|---:|
| AntMoving | `+6.61±0.84 / -2.23±0.86` | `+5.49±1.58 / -0.65±0.21` | `+4.14±3.96 / -1.13±0.08` | `+4.85±0.95 / -0.52±0.29` |
| TiROD High | `-3.27±0.72 / -1.74±0.86` | **`-0.57±0.14 / +0.10±0.16`** | `-2.20±0.98 / -0.44±0.38` | `-0.90±0.34 / 0.00±0.15` |
| TiROD Low | `+3.38±3.93 / -3.86±1.24` | `-0.14±1.42 / +0.40±0.27` | `-0.04±0.63 / -0.39±0.44` | `+2.14±1.21 / -0.17±0.14` |
| BDD none synth | `+0.33±0.06 / -0.58±0.12` | `+0.30±0.05 / -0.14±0.02` | `+0.36±0.04 / -0.40±0.05` | `+0.28±0.03 / -0.12±0.02` |
| BDD none night | `-0.25±0.34 / -0.85±0.10` | `+0.08±0.10 / -0.32±0.03` | `+0.07±0.17 / -0.43±0.04` | `+0.14±0.23 / -0.20±0.09` |
| BDD bright synth | `+0.01±0.06 / -0.44±0.02` | `+0.11±0.04 / -0.10±0.02` | `+0.10±0.05 / -0.28±0.04` | `+0.09±0.03 / -0.12±0.01` |
| BDD bright night | `-0.33±0.10 / -0.76±0.02` | `-0.02±0.06 / -0.21±0.06` | `-0.13±0.07 / -0.30±0.02` | `+0.02±0.05 / -0.20±0.02` |

### 4.2 `model.2.cv1.bn`

| Regime | `std_bn_a100` | `prbn_3axis_obl` | `prbn_3axis_ortho` | `ctrl_matched_scalar_3ax` |
|---|---:|---:|---:|---:|
| AntMoving | `+6.74±1.49 / -1.51±0.46` | `+4.03±0.78 / -0.35±0.06` | `+4.59±0.88 / -0.75±0.24` | `+5.06±0.98 / -0.36±0.15` |
| TiROD High | `-2.83±1.04 / -2.17±0.40` | **`+0.02±0.34 / +0.10±0.07`** | `-1.47±0.40 / -0.36±0.24` | `-0.58±0.12 / +0.02±0.16` |
| TiROD Low | `+3.87±3.23 / -3.99±0.75` | `-0.21±1.14 / +0.55±0.47` | `+0.01±0.40 / -0.23±0.41` | `+1.98±0.86 / -0.06±0.09` |
| BDD none synth | `+0.29±0.09 / -0.57±0.06` | `+0.22±0.07 / -0.16±0.02` | `+0.28±0.10 / -0.41±0.05` | `+0.23±0.08 / -0.15±0.01` |
| BDD none night | `-0.34±0.31 / -1.05±0.21` | `-0.02±0.04 / -0.24±0.03` | `-0.08±0.09 / -0.40±0.05` | `+0.04±0.21 / -0.34±0.13` |
| BDD bright synth | `+0.09±0.08 / -0.34±0.07` | `+0.08±0.06 / -0.08±0.01` | `+0.05±0.08 / -0.27±0.04` | `+0.09±0.05 / -0.10±0.01` |
| BDD bright night | `-0.53±0.12 / -0.65±0.06` | `-0.09±0.03 / -0.14±0.03` | `-0.23±0.02 / -0.24±0.03` | `-0.05±0.08 / -0.17±0.04` |

Gated variants are identical to ungated on the 15 APPLY instances and exact `+0.00 / +0.00` on the 6 ABSTAIN instances.

---

## 5. Per-Class Safety / Worst-Class Analysis (Target AP50:95, vs frozen baseline, 3-seed mean)

| Regime · Method | Macro Δ | Worst-class Δ mean (min) | Worst class | Classes with Δ < -0.5 pp |
|---|---:|---:|---|---:|
| AntMoving · `std_m1_m2` | +6.43 | -2.05 (-2.98) | baseball/bear | 1.0 |
| AntMoving · `prbn_m1_m2` | +6.33 | -0.94 (-2.03) | sandbag_red/baseball | 0.7 |
| AntMoving · `match_global` | +7.26 | **+0.71 (-0.14)** | — | 0.0 |
| TiROD High · `std_m1_m2` | -4.03 | **-13.89 (-15.77)** | **bucket** | 1.3 |
| TiROD High · `prbn_m1_m2` | -0.66 | **-1.30 (-2.08)** | bucket/ball | 1.7 |
| TiROD High · `match_global` | -1.71 | -5.68 (-7.12) | bucket | 1.0 |
| TiROD Low · `prbn_m1_m2` | -0.47 | **-3.73 (-5.81)** | **ball** | 0.7 |
| TiROD Low · `match_global` | +3.48 | **0.00** | — | 0.0 |
| TiROD Low · `a025` | +3.02 | **0.00** | — | 0.0 |
| BDD none synth · `std_m1_m2` | -0.15 | -0.94 (-1.09) | motorcycle | 2.7 |
| BDD none synth · `prbn_m1_m2` | +0.36 | -0.19 (-0.35) | train/motorcycle | 0.0 |
| BDD none synth · `match_global` | +0.37 | -0.02 (-0.06) | train/motorcycle | 0.0 |
| BDD none night · `std_m1_m2` | -1.89 | -3.79 (-4.60) | **bus/car** | 8.0 |
| BDD none night · `prbn_gated` | 0.00 | **0.00** | — | 0.0 |
| BDD none night · `prbn` ungated | -0.03 | -1.19 (-1.31) | **truck** | 2.0 |
| BDD none night · `a025` | +0.11 | -0.46 (-0.90) | motorcycle/bus | 0.3 |
| BDD bright synth · `std_m1_m2` | -0.36 | -1.01 (-1.28) | truck/motorcycle | 2.3 |
| BDD bright synth · `prbn_m1_m2` | +0.13 | -0.14 (-0.27) | truck/bicycle | 0.0 |
| BDD bright synth · `match_global` | +0.10 | -0.37 (-0.60) | truck/motorcycle | 0.3 |
| BDD bright night · `std_m1_m2` | -1.61 | -3.00 (-3.23) | **car** | 8.0 |
| BDD bright night · `prbn_gated` | 0.00 | **0.00** | — | 0.0 |
| BDD bright night · `prbn` ungated | -0.26 | -1.09 (-1.18) | motorcycle/traffic light | 2.0 |
| BDD bright night · `a025` | +0.02 | -0.73 (-1.15) | motorcycle | 0.7 |

Key safety asymmetry: PR-BN strongly protects the worst class on `TiROD High` (`bucket`: -1.30 vs std -13.89 / matched -5.68; single-layer `m2` only -0.25), but is *not* universally class-safe: on AntMoving its worst class is -0.94 (matched +0.71), on TiROD Low `ball` drops -3.73 (matched/a025 0.00), and on nights ungated PR-BN drops truck/motorcycle ~1.1-1.3 pp while the LOLO gate guarantees exact 0.00.

---

## 6. Conclusions & Caveats

1. **Method verdict**: PR-BN v2 is a conservative candidate actuator, not a Pareto-dominant adaptation method. Its statistically credible niche is (a) automatic shrinkage on `TiROD High` (least negative target change + strong worst-class protection), and (b) the LOLO-gated abstention layer (exact baseline preservation on confounded nights). Against `matched-norm scalar`, `fixed-α interpolation`, and `sequential AdaBN`, PR-BN does not win on AntMoving, TiROD Low, or BDD100K synth regimes.
2. **Deconfounding matters**: oblique 3-axis projection strongly outperforms 3-axis orthogonal projection end-to-end despite orthogonal's slight edge in Gate 0 parameter recovery — the B-projection removes harmful photometric-mimicking components during intervention.
3. **Gate threshold**: 21/21 decisions are consistent over the 7 known regimes × 3 seeds, but the clean-data margin is thin (`night max 0.396` vs `photometric min 0.651` around threshold `0.5`); threshold calibration on independent/synthetic environments and multi-signal gating (cos, rel_residual, amplitude, calibration uncertainty) are required before general risk claims.
4. **Statistics**: 3 model seeds per regime; single protocol sampling seed; `tirod_s43` has an anomalously low `venue_low` baseline (`8.07%` vs `17.78% / 17.47%`), so per-seed values and median should accompany mean±SD. Exact 2,000-replicate paired group-level COCO AP bootstrap CIs are now completed in Section 8 below (`runs/prbn_v2_confirm/p0_pofa_group_bootstrap_2000.json`).

---

## 7. Reproducibility

- Script: `scripts/prbn_v2_confirm.py` (`prbn_v2_confirm_v2_p0_baselines`)
- Raw results: `runs/prbn_v2_confirm/confirm_p0_results.json`; 3-seed aggregation: `runs/prbn_v2_confirm/confirm_p0_summary.json`; log: `runs/prbn_v2_confirm/confirm_p0_v2_full.log`
- Paired group bootstrap: `scripts/prbn_p0_group_bootstrap.py`, `tests/test_prbn_p0_group_bootstrap.py`, artifact `runs/prbn_v2_confirm/p0_pofa_group_bootstrap_2000.json`
- Per-image predictions: `runs/prbn_v2_confirm/preds/<domain>_s<seed>/<target>/*.npz`
- Pre-fix archive: `runs/prbn_v2_confirm/archive_pre_bnstate_fix/`
- Corrected Gate 0 rerun: `runs/prbn_v2_gate0/gate0_results.json` (pre-fix snapshot `gate0_results_v2_pre_bnstate_fix.json`)

---

## 8. Exact 2,000-Replicate Paired Group-Level Bootstrap CIs (`PR-BN v2` vs Baselines, 3-Seed Mean, pp)

Exactness vs `pycocotools.COCOeval`: max error `2.22e-16` across all 7 regimes × 2 views × 27 models; max parity error vs `confirm_p0_results.json`: `5.0e-5 pp`. (`*` = 95% percentile CI excludes 0.)

| Regime (`n_grp_tgt / n_grp_src`) | `prbn_3ax − std_bn` (`TGT` / `SRC`) | `prbn_3ax − match_global` (`TGT` / `SRC`) | `prbn_3ax − ortho` (`TGT` / `SRC`) | `prbn_3ax − a025` (`TGT` / `SRC`) |
|---|---|---|---|---|
| **AntMoving** `venue` (`121 / 302`) | `-0.10 [-1.14,+0.65]` / **`+6.46 [+5.53,+7.02]*`** | `-0.93 [-1.31,-0.65]*` / `-0.29 [-0.47,+0.04]` | **`+4.43 [+2.60,+5.72]*`** / **`+2.06 [+1.59,+2.44]*`** | **`+1.64 [+1.31,+2.14]*`** / `-1.38 [-1.67,-0.87]*` |
| **TiROD** `venue_high` (`9 / 15`) | **`+3.38 [+0.93,+6.09]*`** / **`+9.15 [+7.34,+11.73]*`** | **`+1.05 [+0.24,+1.60]*`** / `-0.17 [-0.59,+0.37]` | **`+2.57 [+1.52,+3.50]*`** / **`+1.16 [+0.36,+1.89]*`** | **`+1.16 [+0.41,+1.76]*`** / `-0.04 [-0.50,+0.46]` |
| **TiROD** `venue_low` (`7 / 15`) | `-0.04 [-5.90,+3.00]` / **`+17.98 [+14.48,+22.21]*`** | `-3.95 [-6.94,-1.06]*` / `+0.92 [-0.08,+1.81]` | `-0.36 [-4.16,+2.91]` / `+0.46 [-0.55,+1.54]` | `-3.49 [-6.29,-0.88]*` / `+0.60 [-0.45,+1.41]` |
| **BDD none** `synth_055` (`3451 / 3451`) | **`+0.50 [+0.37,+0.63]*`** / **`+1.46 [+1.33,+1.62]*`** | `-0.02 [-0.06,+0.04]` / `-0.04 [-0.08,+0.01]` | **`+0.19 [+0.10,+0.27]*`** / **`+0.83 [+0.74,+0.93]*`** | **`+0.07 [+0.01,+0.13]*`** / `-0.33 [-0.40,-0.26]*` |
| **BDD none** `venue_night` (`2349 / 3451`) | **`+1.86 [+1.56,+2.21]*`** / **`+2.34 [+2.15,+2.55]*`** | `+0.13 [-0.04,+0.34]` / `-0.08 [-0.19,+0.04]` | **`+0.26 [+0.15,+0.37]*`** / **`+0.43 [+0.37,+0.49]*`** | `-0.14 [-0.28,+0.03]` / `-0.61 [-0.72,-0.49]*` |
| **BDD bright** `synth_055` (`3451 / 3451`) | **`+0.49 [+0.39,+0.59]*`** / **`+0.98 [+0.87,+1.09]*`** | `+0.04 [-0.01,+0.08]` / `+0.03 [-0.00,+0.07]` | **`+0.23 [+0.16,+0.29]*`** / **`+0.53 [+0.47,+0.61]*`** | `+0.03 [-0.02,+0.08]` / `-0.12 [-0.17,-0.07]*` |
| **BDD bright** `venue_night` (`2349 / 3451`) | **`+1.35 [+1.06,+1.68]*`** / **`+1.78 [+1.60,+1.98]*`** | `-0.01 [-0.16,+0.19]` / `+0.07 [-0.03,+0.17]` | **`+0.38 [+0.26,+0.51]*`** / **`+0.29 [+0.23,+0.35]*`** | `-0.28 [-0.38,-0.11]*` / `-0.24 [-0.33,-0.16]*` |

- **Statistical Confirmation of Core Findings**:
  1. **Oblique vs Orthogonal (`Identification != Control`)**: Oblique PR-BN significantly outperforms Orthogonal on **both target and source in 6/7 regimes** (`p ≤ 0.002`; neutral on TiROD Low, `p = 0.911`).
  2. **Falsification vs Matched-Norm Scalar**: PR-BN significantly beats `match_global` **only on TiROD High** (`+1.05 [+0.24,+1.60], p=0.009`), significantly loses on AntMoving (`-0.93`) and TiROD Low (`-3.95`), and is statistically indistinguishable on all 4 BDD100K regimes (`p ≥ 0.118`).
