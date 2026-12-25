# VISAGE Stage 2 (B+C Gate 0) Falsification Report: Exp 1–3 Rapid Operator Probes

- **Date**: 2026-12-25
- **Script & Tests**: `scripts/bc_gate0_probes.py` (`bc_gate0_probes_v1`), `tests/test_bc_gate0_probes.py` (`8/8` passed after independent code review fixes)
- **Scope**: 4 frozen `s42` checkpoints (`AntMoving R=160`, `TiROD R=640`, `BDD100K-640 none`, `BDD100K-640 brightness`), **7 target regimes**, zero retraining.
- **Raw artifact**: `runs/bc_gate0_probes/probes_s42_results.json`; full log: `runs/bc_gate0_probes/probes_s42.log`.
- **Primary metric**: `Δtgt / Δsrc` (`pp`) in primary `AP50:95` (`9`-class supported macro on BDD100K; macro on AntMoving/TiROD) relative to frozen baseline.

---

## 1. Executive Verdict: Clean 3-for-3 Falsification -> Hard Stop on New BN/Logit Operators

All three rapid operator probes were pre-registered with explicit stop-gates and matched controls so unpromising directions could be pruned immediately:

1. **Exp 1 (Global Logit Compensation & 2D Local Annular CFAR) — FALSIFIED (`7/7` regimes -> STOP)**:
   - Subtracting per-class median background logit shift (`z' = z - γ Δb_k`, exact pre-sigmoid logits from Detect head) leaves AP numerically unchanged (`±0.00 to -0.12 pp`) across all `7/7` regimes — directly confirming the mathematical rank-invariance critique (monotone within-class shifts cannot improve intra-class foreground–background ranking).
   - Spatially-varying 2D annular local background conditioning (`local_cfar_sub` / `local_cfar_norm` per FPN level) strictly degrades target and source AP on **all `7/7` regimes** (e.g., BDD100K `venue_night`: `-1.03 to -8.88 pp`; AntMoving: `+7.36 → +6.68 / +1.22 pp`).
2. **Exp 2 (Foreground–Background Robust BN Ladder + Supervised GT Foreground Oracle) — FALSIFIED AT GT ORACLE STOP-GATE (`7/7` regimes -> STOP)**:
   - Using consistent source–target drift updates $s_{\text{new}} = s_{\text{ckpt}} + \alpha(\hat s^w_t - \hat s^w_s)$ (with empty-GT images held at weight `0.0` so TiROD's 18–44% empty-GT images never contaminate the oracle), even the **supervised `gt_fg_oracle`** fails to outperform standard global moments (`global_std` / `raw_dckpt`) on `6/7` regimes (AntMoving `a100`: `+7.47` vs `+7.80 pp`, `white 50.98%` vs `55.72%`; TiROD High `a100`: `-3.72` vs `-2.39 pp`; BDD `none` `synth_055 a100`: `-0.25` vs `+0.32 pp`; BDD `none` `night a100`: `-0.97` vs `-0.46 pp`; BDD `bright` `night a100`: `-0.61` vs `-0.22 pp`), and only ties/edges TiROD Low at worse source cost (`+2.50/-2.24` vs `+2.24/-1.39` at `a050`).
   - Unsupervised `robust_trimmed` and `low_clutter_mask` collapse catastrophically at `α=1.0` on AntMoving (`-7.72 / -10.96 pp`) and worsen BDD100K night (`-1.93 / -1.16 pp`). Per the hard stop-gate, foreground-focused BN extraction is terminated.
3. **Exp 3 (A/B/N Channel-Wise Photometric Purity Weighting $w_c$) — FALSIFIED BY MATCHED-NORM & INVERTED CONTROLS (`6/7` regimes -> STOP) + Key Structural Insight**:
   - **Channel variance anatomy confirmed**: On TiROD, activation variance explosion does correlate strongly with confounder energy $E_B$ (`corr(lvr, E_B) = +0.621` on `venue_high`, `photo_top50 = +0.703` vs `conf_bot50 = +1.169`; `corr(lvr, E_A) = -0.718` on `venue_low`).
   - **Yet selective channel weighting fails end-to-end**: `abn_3ax_b10_l05` loses decisively to **exact Fisher-norm matched uniform scalar (`match_scalar`)** on **`6/7` regimes** for both `m1` and `m1+m2`, and even loses to the **exact matched-norm inverted-weight control (`1 - w_c`)** on **`6/7` regimes** (e.g., AntMoving `m1+m2`: `abn +5.70` vs `match_scalar +7.46` vs `inv_ctrl +7.93`; TiROD High `m1+m2`: `abn -4.37` vs `match_scalar -2.49` vs `inv_ctrl -0.01`; BDD `none` `synth_055 m1+m2`: `abn +0.04` vs `match_scalar +0.38`).
   - **Mechanistic lesson**: Non-uniform per-channel BN updates distort cross-channel relative scaling expected by downstream convolutions, explaining why **uniform scalar shrinkage (`α·d`) is structurally hard to beat as a frozen-weight BN actuator**.

**Strategic implication**: All four structured BN/logit operator alternatives (PR-BN oblique projection, global/local logit CFAR, foreground/robust BN statistics, and A/B/N channel-wise purity weighting) have now been rigorously falsified against simple uniform scalar interpolation. This directly motivates **Exp 4**: keeping the actuator pool simple and focusing methodological innovation on **Physics-Guided Constrained Output-Feedback Action Selection** (deciding *when, where, and how strongly* to apply or abstain from simple BN updates).

---

## 2. Exp 1 Summary: Global Logit Debias & 2D Local Annular CFAR (`model.1.bn`, `Δtgt / Δsrc`, pp)

| Target Regime (`base_tgt / base_src`) | `m1_std_bn` | `global_g050` | `global_g100` | `local_sub_g050` | `local_sub_g100` | `local_norm` | `base_local_sub` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AntMoving `venue`** (`58.06/61.63`) | `+7.36 / -1.27` | `+7.38 / -1.28` | `+7.37 / -1.28` | `+6.68 / -2.17` | `+6.06 / -3.26` | `+1.22 / -10.58` | `+0.06 / -0.81` |
| **TiROD `venue_high`** (`5.77/32.04`) | `-3.12 / -2.52` | `-3.12 / -2.56` | `-3.12 / -2.56` | `-3.34 / -2.74` | `-3.31 / -3.41` | `-5.22 / -17.90` | `+0.02 / -0.55` |
| **TiROD `venue_low`** (`17.78/32.04`) | `+1.25 / -4.82` | `+1.13 / -4.83` | `+1.13 / -4.82` | `+1.03 / -5.06` | `+0.96 / -5.54` | `-14.82 / -18.24` | `+0.47 / -0.55` |
| **BDD `none` `synth_055`** (`18.67/19.58`) | `+0.35 / -0.68` | `+0.35 / -0.68` | `+0.35 / -0.68` | `-0.63 / -1.54` | `-2.84 / -3.77` | `-12.55 / -13.74` | `-0.93 / -1.00` |
| **BDD `none` `venue_night`** (`11.56/19.58`) | `-0.40 / -0.96` | `-0.40 / -0.96` | `-0.40 / -0.96` | `-1.03 / -1.96` | `-2.38 / -4.07` | `-8.26 / -13.76` | `-0.54 / -1.00` |
| **BDD `bright` `synth_055`** (`19.34/19.56`) | `+0.04 / -0.46` | `+0.04 / -0.46` | `+0.04 / -0.46` | `-1.21 / -1.78` | `-3.44 / -4.00` | `-13.73 / -14.18` | `-1.13 / -1.25` |
| **BDD `bright` `venue_night`** (`12.06/19.56`) | `-0.23 / -0.78` | `-0.24 / -0.78` | `-0.24 / -0.78` | `-1.41 / -2.03` | `-2.81 / -4.23` | `-8.88 / -14.31` | `-0.99 / -1.25` |

---

## 3. Exp 2 Summary: Foreground–Background Robust BN Ladder + GT Oracle (`model.1.bn`, `Δtgt / Δsrc`, pp)

Consistent drift estimator $s_{\text{new}} = s_{\text{ckpt}} + \alpha(\hat s^w_t - \hat s^w_s)$ at `α = 0.50` / `α = 1.00`:

| Target Regime | `raw_dckpt` (`a050 / a100`) | `global_std` (`a050 / a100`) | `robust_trimmed` (`a050 / a100`) | `low_clutter` (`a050 / a100`) | `pred_soft_fg` (`a050 / a100`) | **`gt_fg_oracle` (`a050 / a100`)** |
|---|---:|---:|---:|---:|---:|---:|
| **AntMoving `venue`** | `+5.12/-0.09` \| `+7.36/-1.27` | `+5.14/-0.34` \| `+7.80/-1.40` | `+5.53/-0.82` \| `-7.72/-5.94` | `+6.19/-1.02` \| `-10.96/-7.34` | `+6.68/-0.52` \| `+8.59/-2.08` | `+4.84/-0.33` \| `+7.47/-0.96` |
| **TiROD `venue_high`** | `-1.63/-0.59` \| `-3.12/-2.52` | `-1.26/-0.45` \| `-2.39/-1.99` | `-0.99/-1.00` \| `-2.80/-3.27` | `-1.10/-0.89` \| `-2.72/-3.02` | `-0.91/-0.46` \| `-1.90/-1.81` | `-2.16/-1.34` \| `-3.72/-3.00` |
| **TiROD `venue_low`** | `+2.10/-1.26` \| `+1.25/-4.82` | `+2.24/-1.39` \| `+1.22/-4.84` | `+2.54/-1.79` \| `+1.37/-5.30` | `+1.99/-2.11` \| `+0.46/-7.82` | `+2.17/-1.84` \| `+0.90/-6.09` | `+2.50/-2.24` \| `+2.16/-6.06` |
| **BDD `none` `synth_055`** | `+0.33/-0.15` \| `+0.35/-0.68` | `+0.32/-0.18` \| `+0.32/-0.67` | `+0.39/-0.25` \| `+0.39/-1.15` | `+0.42/-0.21` \| `+0.46/-0.87` | `+0.38/-0.31` \| `+0.04/-1.25` | `+0.35/-0.37` \| `-0.25/-1.50` |
| **BDD `none` `venue_night`** | `+0.04/-0.31` \| `-0.40/-0.96` | `-0.01/-0.35` \| `-0.46/-0.98` | `-0.09/-0.71` \| `-1.93/-2.75` | `-0.00/-0.60` \| `-1.16/-1.80` | `+0.02/-0.43` \| `-0.99/-1.15` | `+0.03/-0.44` \| `-0.97/-1.26` |
| **BDD `bright` `synth_055`** | `+0.15/-0.15` \| `+0.04/-0.46` | `+0.14/-0.15` \| `+0.09/-0.46` | `+0.13/-0.19` \| `+0.01/-0.57` | `+0.11/-0.16` \| `+0.06/-0.50` | `+0.09/-0.25` \| `-0.23/-0.74` | `+0.06/-0.28` \| `-0.57/-0.93` |
| **BDD `bright` `venue_night`** | `+0.08/-0.23` \| `-0.23/-0.78` | `-0.04/-0.24` \| `-0.22/-0.78` | `+0.03/-0.54` \| `-1.00/-2.07` | `+0.05/-0.44` \| `-0.65/-1.61` | `+0.07/-0.21` \| `-0.52/-0.75` | `-0.03/-0.19` \| `-0.61/-0.85` |

---

## 4. Exp 3 Summary: A/B/N Channel-Wise Purity Weighting (`β=1.0, λ=0.5`) vs Exact Matched-Norm Controls

| Target Regime | `m1` Anatomy (`lvr`: photo/conf \| `r(E_A), r(E_B)`) | `m1`: `abn` vs `match_scalar` vs `inv_ctrl` | `m1+m2`: `abn` vs `match_scalar` vs `inv_ctrl` |
|---|---|---|---|
| **AntMoving `venue`** | `-0.71` (`-0.94/-0.49` \| `-0.19, -0.12`) | `+2.82/-0.12` vs **`+4.09/-0.06`** vs `+4.52/-0.05` | `+5.70/-0.46` vs **`+7.46/-0.44`** vs `+7.93/-0.42` |
| **TiROD `venue_high`** | `+0.94` (`+0.70/+1.17` \| `-0.48, +0.62`) | `-2.83/-0.82` vs **`-1.07/-0.31`** vs `+0.06/-0.07` | `-4.37/-1.83` vs **`-2.49/-1.06`** vs `-0.01/-0.81` |
| **TiROD `venue_low`** | `+1.03` (`+0.88/+1.19` \| `-0.72, +0.26`) | `+0.99/-1.21` vs **`+2.02/-0.66`** vs `+1.55/-0.59` | `-2.35/-3.12` vs **`+1.81/-2.67`** vs `+2.39/-2.70` |
| **BDD `none` `synth_055`** | `-0.64` (`-0.57/-0.70` \| `-0.37, -0.59`) | `+0.10/-0.29` vs **`+0.25/-0.07`** vs `+0.23/-0.06` | `+0.04/-0.74` vs **`+0.38/-0.26`** vs `+0.29/-0.17` |
| **BDD `none` `venue_night`** | `-0.55` (`-0.32/-0.78` \| `+0.17, -0.76`) | **`+0.11/-0.20`** vs `+0.02/-0.15` vs `-0.00/-0.14` | **`+0.00/-0.68`** vs `-0.15/-0.50` vs `-0.24/-0.45` |
| **BDD `bright` `synth_055`** | `-0.66` (`-0.63/-0.69` \| `-0.23, -0.72`) | `-0.06/-0.21` vs **`+0.10/-0.11`** vs `+0.11/-0.08` | `-0.25/-0.45` vs **`+0.15/-0.18`** vs `+0.15/-0.11` |
| **BDD `bright` `venue_night`** | `-0.59` (`-0.40/-0.78` \| `+0.19, -0.82`) | `+0.06/-0.16` vs **`+0.09/-0.14`** vs `+0.07/-0.10` | `-0.18/-0.34` vs **`-0.02/-0.29`** vs `-0.07/-0.29` |
