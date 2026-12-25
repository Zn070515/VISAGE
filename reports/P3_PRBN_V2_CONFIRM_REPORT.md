# VISAGE Stage 2 (PR-BN v2) 3-Seed Confirmation Report

- **Date**: 2026-12-24
- **Protocol**: Zero-retraining confirmation of the Gate 0 compact winner (`scripts/prbn_v2_confirm.py`, protocol seed `20261218`, `n_src_ref=192`, `n_tgt_calib=32`, `lam_rel=0.05`, LOLO gate threshold `0.5`)
- **Correction (2026-12-25)**: fixed a BN-state leak in the multi-target loop (`restore ckpt BN buffers` before each target's calibration stats). Only second targets of multi-target models were affected (`tirod venue_low`, `bdd100k none/bright venue_night`); numbers for those regimes below are refreshed from the corrected 12-model rerun (`runs/prbn_v2_confirm/confirm_p0_results.json`; pre-fix snapshot archived under `runs/prbn_v2_confirm/archive_pre_bnstate_fix/`). AntMoving, `tirod venue_high` and both `synth_055` regimes are unchanged.
- **Scope**: 12 frozen checkpoints (`s42/s43/s44` × AntMoving `R=160`, TiROD `R=640`, BDD100K-640 `none`, BDD100K-640 `brightness`), 7 target regimes, 21 target-regime instances, 495 exact `COCOeval` runs (23 evaluations per target-regime instance + 12 source baselines)
- **Methods per target regime**:
  - Single-layer (`model.1.bn` and `model.2.cv1.bn`): `std_bn_a100`, `prbn_v2_3axis_obl` (trust-region capped, Fisher metric), exact Fisher-norm matched scalar control `ctrl_matched_scalar_3ax`, and LOLO-gated `prbn_v2_3axis_obl_lolo_gated` (apply only when `min(LOLO cos) ≥ 0.5`).
  - Multi-layer (`model.1.bn + model.2.cv1.bn`): `std_bn_m1_m2`, `prbn_v2_3axis_m1_m2`, and `prbn_v2_3axis_m1_m2_lolo_gated`.
- **Primary metric**: target/source `AP50:95` primary AP (`%`); all deltas reported in percentage points (`pp`), mean ± SD over `s42/s43/s44`.

---

## 1. Executive Summary

1. **LOLO gate behaves consistently across training seeds on the 7 pre-registered conditions (21/21 decisions = 7 known regimes × 3 seeds, not 21 independent unknown environments)**: `min(LOLO cos) ≥ 0.5` on all 15 instances of the 5 photometric regimes (`antmoving venue`, `tirod venue_high/low`, `bdd100k none/bright synth_055`), and `< 0.5` on all 6 instances of the 2 confounded `venue_night` regimes (`0.305–0.396`; threshold margin 0.10–0.15). Within these known conditions, the gate abstains on the confounded nights and never abstains on the photometric regimes. **Scope caveat**: this is a *photometric cross-layer consistency diagnostic*, not a general negative-transfer predictor — `tirod venue_high` passes the gate yet still loses `-0.66 pp` target (its safety comes from update shrinkage, not abstention), and `tirod venue_low` passes the gate without a reliable positive gain; the `0.5` threshold was fixed after Gate 0 on the same domains and still needs calibration on independent environments.
2. **Multi-layer `prbn_v2_3axis_m1_m2` is confirmed as a source-safe stabilizer**:
   - Better source retention than `std_bn_m1_m2` on **7/7 regimes** (e.g., AntMoving `-1.64 ± 0.33` vs `-8.11 ± 4.36 pp`; TiROD `venue_high` `-0.34 ± 0.15` vs `-9.49 ± 2.21 pp`; TiROD `venue_low` `-0.19 ± 0.58` vs `-18.17 ± 2.50 pp`).
   - Target AP better than `std_bn_m1_m2` on **5/7 regimes** by 3-seed mean, with **3/3 seed sign consistency on all 5 winning regimes** (`tirod venue_high`, `bdd100k none synth_055`, `bdd100k bright synth_055`, and both night regimes). It loses on target AP on `antmoving` (`+6.33 ± 1.08` vs `+6.43 ± 0.65`, `-0.10 pp` tie-level, 1/3 seeds ahead) and on `tirod venue_low` (`-0.47 ± 1.80` vs `-0.43 ± 3.95`, 1/3 seeds ahead, where the raw `std` target gain is dominated by a large variance and comes at `-18.17 pp` source cost).
   - With the LOLO gate, both BDD100K `venue_night` regimes abstain (`+0.00 / +0.00`), avoiding the residual `-0.88 / -0.45 pp` source loss of ungated `prbn_v2_3axis_m1_m2`.
3. **Single-layer `prbn_v2_3axis_obl` confirms strong source protection and negative-transfer mitigation, but is not a universal single-layer target-AP winner**:
   - Robustly dominates `std_bn_a100` on `tirod venue_high` (`m1 -0.57 ± 0.14` vs `-3.27 ± 0.72 pp`, 3/3; `m2 +0.02 ± 0.34` vs `-2.83 ± 1.04 pp`, 3/3) and on `bdd100k bright synth_055` (`m1 +0.11 ± 0.03` vs `+0.01 ± 0.06 pp`, 3/3).
   - On `antmoving m1`, 3-axis beats the exact matched-norm scalar control (`+5.49 ± 1.58` vs `+4.85 ± 0.95 pp`, mean `+0.65 pp`, ahead in 2/3 seeds) while keeping much lower source loss than raw `std_bn_a100` (`-0.65` vs `-2.23 pp`), but raw `std_bn_a100` still reaches higher target AP (`+6.61 ± 0.84 pp`).
   - On `tirod venue_low`, `prbn_v2_3axis_obl` is target-neutral (`-0.14 ± 1.42 pp` for `m1`), whereas `std_bn_a100` (`+3.38 ± 3.93 pp`) and matched-scalar (`+2.14 ± 1.21 pp`) gain more target AP — with `std_bn_a100` losing `-3.86 pp` source AP. Note `tirod_s43` has an anomalous low baseline on `venue_low` (`8.07%` vs `17.78% / 17.47%` for `s42/s44`), inflating the mean/SD.
   - Exact Fisher-norm matched scalar control is matched or beaten by 3-axis PR-BN on `antmoving m1`, `tirod venue_high` (both layers), and `bdd100k bright synth_055 m1`; on `bdd100k synth_055` the two are statistically tied. On `tirod venue_low` the matched scalar control is substantially better on target AP.
4. **No regression on confounded night roads**: `prbn_v2_3axis_obl_lolo_gated` gives exactly `+0.00 / +0.00 pp` on all 6 `venue_night` instances (vs `std_bn_a100` `-0.25 to -0.53 pp` target, `-0.65 to -1.05 pp` source; `std_bn_m1_m2` `-1.61 to -1.89 pp` target, `-2.23 to -3.22 pp` source).

---

## 2. LOLO Gate Decisions (3 Seeds)

| Domain · Target Regime | `min(LOLO cos)` `s42 / s43 / s44` | Gate decisions | Photometric consistency |
|---|---|---|---|
| AntMoving `venue_exploratory` | `0.867 / 0.820 / 0.686` | APPLY ×3 | clean dark shift |
| TiROD `venue_high` | `0.651 / 0.701 / 0.725` | APPLY ×3 | structural shift, small `u_3ax ≈ 0` |
| TiROD `venue_low` | `0.886 / 0.833 / 0.856` | APPLY ×3 | dark + texture variance↑ |
| BDD100K `none` `synth_055` | `0.960 / 0.969 / 0.966` | APPLY ×3 | pure synthetic darkening |
| BDD100K `bright` `synth_055` | `0.970 / 0.968 / 0.969` | APPLY ×3 | pure synthetic darkening |
| BDD100K `none` `venue_night` | `0.385 / 0.396 / 0.378` | **ABSTAIN ×3** | confounded real night |
| BDD100K `bright` `venue_night` | `0.325 / 0.334 / 0.305` | **ABSTAIN ×3** | confounded real night |

---

## 3. Multi-Layer Decoupled Intervention (`model.1.bn + model.2.cv1.bn`)

3-seed mean ± SD (`s42/s43/s44`) of `Δtarget / Δsource` in `pp` relative to frozen baseline.

| Target Regime | `std_bn_m1_m2` (`Δtgt / Δsrc`) | `prbn_v2_3axis_m1_m2` (`Δtgt / Δsrc`) | `prbn_v2_3axis_m1_m2_lolo_gated` (`Δtgt / Δsrc`) |
|---|---:|---:|---:|
| **AntMoving `venue_exploratory`** | `+6.43 ± 0.65 / -8.11 ± 4.36` | `+6.33 ± 1.08 / -1.64 ± 0.33` | `+6.33 ± 1.08 / -1.64 ± 0.33` |
| **TiROD `venue_high`** | `-4.03 ± 1.38 / -9.49 ± 2.21` | `-0.66 ± 0.29 / -0.34 ± 0.15` | `-0.66 ± 0.29 / -0.34 ± 0.15` |
| **TiROD `venue_low`** | `-0.43 ± 3.95 / -18.17 ± 2.50` | `-0.47 ± 1.80 / -0.19 ± 0.58` | `-0.47 ± 1.80 / -0.19 ± 0.58` |
| **BDD100K `none` `synth_055`** | `-0.15 ± 0.13 / -1.93 ± 0.23` | `+0.36 ± 0.08 / -0.47 ± 0.04` | `+0.36 ± 0.08 / -0.47 ± 0.04` |
| **BDD100K `none` `venue_night`** | `-1.89 ± 0.24 / -3.22 ± 0.27` | `-0.03 ± 0.10 / -0.88 ± 0.12` | **`+0.00 ± 0.00 / +0.00 ± 0.00`** |
| **BDD100K `bright` `synth_055`** | `-0.36 ± 0.12 / -1.22 ± 0.11` | `+0.13 ± 0.07 / -0.24 ± 0.04` | `+0.13 ± 0.07 / -0.24 ± 0.04` |
| **BDD100K `bright` `venue_night`** | `-1.61 ± 0.11 / -2.23 ± 0.18` | `-0.26 ± 0.07 / -0.45 ± 0.12` | **`+0.00 ± 0.00 / +0.00 ± 0.00`** |

Per-seed `Δtgt / Δsrc` for `prbn_v2_3axis_m1_m2`:

| Target Regime | `s42` | `s43` | `s44` |
|---|---:|---:|---:|
| AntMoving `venue_exploratory` | `+7.56 / -1.98` | `+5.53 / -1.33` | `+5.92 / -1.62` |
| TiROD `venue_high` | `-0.99 / -0.51` | `-0.45 / -0.29` | `-0.54 / -0.23` |
| TiROD `venue_low` | `-1.01 / +0.47` | `+1.53 / -0.46` | `-1.94 / -0.60` |
| BDD100K `none` `synth_055` | `+0.45 / -0.51` | `+0.33 / -0.47` | `+0.29 / -0.43` |
| BDD100K `none` `venue_night` | `-0.05 / -1.00` | `-0.12 / -0.88` | `+0.07 / -0.76` |
| BDD100K `bright` `synth_055` | `+0.18 / -0.28` | `+0.06 / -0.26` | `+0.16 / -0.20` |
| BDD100K `bright` `venue_night` | `-0.23 / -0.36` | `-0.34 / -0.58` | `-0.22 / -0.41` |

---

## 4. Single-Layer Actuators (`prbn_v2_3axis_obl` vs `std_bn_a100` vs exact matched scalar)

3-seed mean ± SD (`Δtarget / Δsource`, `pp`).

### 4.1 `model.1.bn`

| Target Regime (`base_tgt / base_src` mean) | `std_bn_a100` | **`prbn_v2_3axis_obl`** | `prbn_v2_3axis_obl_lolo_gated` | `ctrl_matched_scalar_3ax` |
|---|---:|---:|---:|---:|
| AntMoving `venue` (`58.18 / 61.88`) | `+6.61 ± 0.84 / -2.23 ± 0.86` | `+5.49 ± 1.58 / -0.65 ± 0.21` | `+5.49 ± 1.58 / -0.65 ± 0.21` | `+4.85 ± 0.95 / -0.52 ± 0.29` |
| TiROD `venue_high` (`7.09 / 31.38`) | `-3.27 ± 0.72 / -1.74 ± 0.86` | **`-0.57 ± 0.14 / +0.10 ± 0.16`** | `-0.57 ± 0.14 / +0.10 ± 0.16` | `-0.90 ± 0.34 / -0.00 ± 0.15` |
| TiROD `venue_low` (`14.44 / 31.38`) | `+3.38 ± 3.93 / -3.86 ± 1.24` | `-0.14 ± 1.42 / +0.40 ± 0.27` | `-0.14 ± 1.42 / +0.40 ± 0.27` | `+2.14 ± 1.21 / -0.17 ± 0.14` |
| BDD `none` `synth_055` (`18.68 / 19.55`) | `+0.33 ± 0.06 / -0.58 ± 0.12` | `+0.30 ± 0.05 / -0.14 ± 0.02` | `+0.30 ± 0.05 / -0.14 ± 0.02` | `+0.28 ± 0.03 / -0.12 ± 0.02` |
| BDD `none` `venue_night` (`11.59 / 19.55`) | `-0.25 ± 0.34 / -0.85 ± 0.10` | `+0.08 ± 0.10 / -0.32 ± 0.03` | **`+0.00 / +0.00`** | `+0.14 ± 0.23 / -0.20 ± 0.09` |
| BDD `bright` `synth_055` (`19.31 / 19.59`) | `+0.01 ± 0.06 / -0.44 ± 0.02` | **`+0.11 ± 0.04 / -0.10 ± 0.02`** | `+0.11 ± 0.04 / -0.10 ± 0.02` | `+0.09 ± 0.03 / -0.12 ± 0.01` |
| BDD `bright` `venue_night` (`12.04 / 19.59`) | `-0.33 ± 0.10 / -0.76 ± 0.02` | `-0.02 ± 0.06 / -0.21 ± 0.06` | **`+0.00 / +0.00`** | `+0.02 ± 0.05 / -0.20 ± 0.02` |

### 4.2 `model.2.cv1.bn`

| Target Regime | `std_bn_a100` | **`prbn_v2_3axis_obl`** | `prbn_v2_3axis_obl_lolo_gated` | `ctrl_matched_scalar_3ax` |
|---|---:|---:|---:|---:|
| AntMoving `venue` | `+6.73 ± 1.49 / -1.51 ± 0.46` | `+4.03 ± 0.78 / -0.35 ± 0.06` | `+4.03 ± 0.78 / -0.35 ± 0.06` | `+5.06 ± 0.98 / -0.36 ± 0.15` |
| TiROD `venue_high` | `-2.83 ± 1.04 / -2.17 ± 0.40` | **`+0.02 ± 0.34 / +0.10 ± 0.07`** | `+0.02 ± 0.34 / +0.10 ± 0.07` | `-0.58 ± 0.12 / +0.02 ± 0.16` |
| TiROD `venue_low` | `+3.87 ± 3.23 / -3.99 ± 0.75` | `-0.21 ± 1.14 / +0.55 ± 0.47` | `-0.21 ± 1.14 / +0.55 ± 0.47` | `+1.98 ± 0.86 / -0.06 ± 0.09` |
| BDD `none` `synth_055` | `+0.29 ± 0.09 / -0.57 ± 0.06` | `+0.22 ± 0.07 / -0.16 ± 0.02` | `+0.22 ± 0.07 / -0.16 ± 0.02` | `+0.23 ± 0.08 / -0.15 ± 0.01` |
| BDD `none` `venue_night` | `-0.34 ± 0.31 / -1.05 ± 0.21` | `-0.02 ± 0.04 / -0.24 ± 0.03` | **`+0.00 / +0.00`** | `+0.04 ± 0.21 / -0.34 ± 0.13` |
| BDD `bright` `synth_055` | `+0.09 ± 0.08 / -0.34 ± 0.07` | `+0.08 ± 0.06 / -0.08 ± 0.01` | `+0.08 ± 0.06 / -0.08 ± 0.01` | `+0.09 ± 0.05 / -0.10 ± 0.01` |
| BDD `bright` `venue_night` | `-0.53 ± 0.12 / -0.65 ± 0.06` | `-0.09 ± 0.03 / -0.14 ± 0.03` | **`+0.00 / +0.00`** | `-0.05 ± 0.08 / -0.17 ± 0.04` |

---

## 5. Inversion Stability (`u_3ax_obl` across 3 seeds)

| Target Regime | `log_exposure` `s42 / s43 / s44` | `wb_rb` | `wb_gm` |
|---|---|---|---|
| AntMoving `venue` | `-0.538 / -0.458 / -0.510` | `+0.159 / +0.115 / +0.160` | `-0.035 / -0.006 / -0.005` |
| TiROD `venue_high` | `+0.004 / -0.010 / -0.011` | `-0.014 / -0.008 / -0.011` | `+0.050 / +0.055 / +0.052` |
| TiROD `venue_low` | `-0.254 / -0.343 / -0.318` | `-0.020 / -0.027 / -0.029` | `+0.031 / +0.046 / +0.041` |
| BDD `none` `synth_055` | `-0.263 / -0.255 / -0.252` | `+0.018 / +0.013 / +0.016` | `+0.006 / +0.004 / +0.005` |
| BDD `bright` `synth_055` | `-0.234 / -0.241 / -0.239` | `+0.009 / +0.010 / +0.013` | `+0.004 / +0.003 / +0.004` |
| BDD `none` `venue_night` | `-0.233 / -0.213 / -0.218` | `+0.092 / +0.083 / +0.086` | `-0.028 / -0.032 / -0.030` |
| BDD `bright` `venue_night` | `-0.185 / -0.200 / -0.193` | `+0.075 / +0.081 / +0.082` | `-0.033 / -0.036 / -0.033` |

The recovered 3-axis photometric shift is highly repeatable across seeds on pure-photometric regimes (`synth_055` spread `≤ 0.011`, AntMoving `log_exposure` spread `0.08`) and remains near zero for `TiROD venue_high` (`|log_exposure| ≤ 0.011`), matching Gate 0.

---

## 6. Honest Boundaries & Caveats

- **AntMoving single-layer gain is real but raw `std_bn` still slightly higher on target AP**: 3-axis PR-BN trades ~`1.1–2.7 pp` target AP for ~`1.2–2.6 pp` better source retention on `m1`/`m2`; its win there is against the *matched-norm scalar* control on `m1` (`+5.49` vs `+4.85 pp`, ahead in 2/3 seeds) and in multi-layer source preservation (`-1.64` vs `-8.11 pp`).
- **TiROD `venue_low` is not solved by 3-axis PR-BN**: target AP is neutral-to-slightly-negative across seeds; `std_bn` and matched-scalar achieve higher mean target gain, though with large source cost (especially `std_bn_m1_m2` at `-18.17 pp` source). The 3-seed mean is also noisy because `tirod_s43` baseline is `8.07%` vs `~17.6%` on `s42/s44`.
- **`TiROD venue_high` safety comes from shrinkage, not LOLO abstention**: `min(LOLO cos) = 0.65–0.73 ≥ 0.5`, so the gate applies; the `u_3ax` estimate is naturally near zero, shrinking the update norm to `~0.9–1.2` (vs `~4.3` for `std_bn`).
- **Confounded nights are intentionally untouched by the gate**: the gate converts `prbn_v2_3axis`'s residual target loss (up to `-0.26 pp`) and source loss (`-0.45 to -0.88 pp`) into `+0.00 / +0.00` (baseline-equivalent AP), at the cost of forgoing any night-domain gain (which Gate 0 showed is bounded anyway).
- **LOLO gate scope**: the `21/21` consistency figure is over 7 known pre-registered conditions × 3 model seeds; it is not accuracy over 21 independent unknown environments, and TiROD `venue_high` / `venue_low` show that passing the gate does not imply positive transfer. The gate is best framed as a label-free cross-layer photometric-consistency diagnostic (requiring independent-environment threshold calibration before being used as a general risk predictor).

---

## 7. Reproducibility

- Script: `scripts/prbn_v2_confirm.py`
- Protocol seed `20261218`, judge seeds `s42/s43/s44`, `coco_workers=10`, `R` read from each checkpoint's `config.json` via `best.pt` args.
- Results: corrected values for these v1 methods are in `runs/prbn_v2_confirm/confirm_p0_results.json` (and aggregated in `confirm_p0_summary.json`); the pre-fix snapshot is archived under `runs/prbn_v2_confirm/archive_pre_bnstate_fix/`; log `runs/prbn_v2_confirm/confirm_full.log`.
- Smoke parity: `antmoving_s42` reproduces the Gate 0 v2 numbers exactly (`m1 +7.31/-0.87`, `m2 +4.93/-0.41`, `m1+m2 +7.56/-1.98`).
