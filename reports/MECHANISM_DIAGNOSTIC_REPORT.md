# VISAGE mechanism diagnostic synthesis (P2-Diagnostic, exploratory)

Date: 2026-12-18 · Status: exploratory consolidation of existing reports; single-seed (42) mechanistic probes unless noted; no retraining except the photometric-baseline experiment (§6).
Source reports: `P2_DIAGNOSTIC_P0_REPORT.md`, `P2_DIAGNOSTIC_PRENMS_REPORT.md`, `P2_DIAGNOSTIC_RESOLUTION_REPORT.md`, `P2_DIAGNOSTIC_DEGRADATION_REPORT.md`, `P2_DIAGNOSTIC_PRENMS_DEGRADATION.md`, `P2_DIAGNOSTIC_MECHANISM_EXTENSION.md`, `MULTISEED10_REPORT.md`, `P2_PHOTOMETRIC_BASELINE_REPORT.md`; raw outputs under `runs/p2_pilot/diagnostics/` and `runs/p2_photo*/`.

## 1. Research question
After the preregistered chroma-first sampling hypothesis (H1) was not supported, the working question became: **why do models with nearly identical in-domain (ID) performance fail so differently out-of-domain (venue), and in particular why does `bear_white` collapse?** The 2026-12-17 review correctly pointed out that post-NMS diagnostics alone cannot distinguish confidence filtering / NMS from failure inside the detection head, and that synthetic degradation must be treated as a probe rather than proof.

## 2. Evidence chain (seed 42 unless stated)

### 2.1 Post-NMS / error decomposition (P0)
- ID val/id_test: recall@0.5 (class-agnostic) 0.94–0.97, matched classification accuracy ≈0.99; failure is elsewhere.
- Venue (rgb_full seed 42): ca-recall@0.5 0.61–0.70; bear_white 88% of GT have max IoU (any prediction) <0.1 and no prediction ≥0.25; brown/blue errors are mixed and condition-dependent; luma75 venue has many blue detections/background FPs.

### 2.2 Pre-NMS raw detection head (before confidence filter/NMS/maxDets)
Raw head output (525 anchors at 160×160: P3 400, P4 100, P5 25) removes the post-processing ambiguity:
- **bear_white venue**: only 14.7% (rgb_full) / 13.4% (luma75) / 6.5% (chroma75) of white GT have any raw box with IoU≥0.5 (median max raw IoU 0.36/0.36/0.27); target-class score at those anchors is essentially zero (max ≤1.9e-4). Val reference: 96.3% raw IoU≥0.5, target score median 0.844. ⇒ White failure is already present in both the box-regression and class-score branches of the raw head; it is **not** caused by conf/NMS.
- **bear_brown venue**: opposite signature — 80–98% of GT have raw boxes at IoU≥0.5 (median raw IoU 0.70–0.80) but target-class scores are strongly suppressed (median 0.001–0.002; 0.5–2.1% ≥0.25). ⇒ Classification/confidence suppression with good regression candidates.
- **sandbag_blue venue**: intermediate (61–73% raw IoU≥0.5; target score median 0.02–0.065; 18–35% ≥0.25). **red/baseball** have high raw IoU and higher scores, matching their better AP.
- All best raw matches are on P3 (stride 8), expected for tiny objects at 160; chroma75 has the worst white raw IoU and lower brown/blue raw quality than rgb_full, further arguing against chroma-first sampling.

### 2.3 Input resolution probe (R = 128, 160, 224, 320; rgb_full seed 42)
- ID and venue improve with R (venue AP 0.195→0.296→0.322→0.335) but **bear_white venue AP = 0.000 at all R**, including R=320 (97.2% white GT max IoU any <0.1; max score 0.012). ⇒ Larger input grids do not solve the white failure.

### 2.4 Controlled degradation probe (val, rgb_full seed 42, inference-only)
- Brightness reduction is the strongest single lever: at ×0.35 AP 0.195 (white 0.000); ×0.5 AP 0.385 (white 0.250; ≈58.9% relative drop from 0.608). Contrast and saturation reductions also degrade, full grayscale collapses (AP 0.000), blur σ0.5–1.5 is ≈no-op, colour cast modest.
- Pre-NMS under degradation: at brightness ×0.5, raw box regression still succeeds for 94.7% of white GT (IoU≥0.5) while target score among candidate anchors collapses from median 0.844 to 0.0098 (13.9% ≥0.25); at ×0.35, 0.012% and 0%. Contrast ×0.5 and saturation ×0.5 do not reproduce white score collapse. Combined venue-like degradation gives raw IoU≥0.5 35.8% and score ~7e-5.
- ⇒ Low brightness is sufficient to reproduce the **white class-score collapse** (and darkening also degrades brown/blue/red), but it does not fully reproduce the **raw box-regression collapse** seen at real venue (raw IoU≥0.5 14.7% at venue vs 94.7% at brightness ×0.5). Other domain factors (e.g., texture/contrast/context/clutter) likely contribute to regression failure.

### 2.5 Feature activation and BatchNorm input-statistics diagnostic (val vs venue, 128 images/split, rgb_full seed 42)
- Median across 81 BatchNorm layers of z = |batch_mean − running_mean| / sqrt(running_var + eps): val 0.097 vs venue 0.224 (≈2.3× larger shift on venue). Largest shifts concentrate in early backbone BN layers (`model.0.bn` 0.720 vs 0.094; `model.1.bn` 0.663; `model.2.cv1.bn` 0.586; `model.9.cv2.bn` 0.623; `model.10.cv1.bn` 0.578) and several conv channel-mean shifts. Descriptive only (no causal intervention yet; global statistics, not GT-localized).

### 2.6 Foreground/background colour interventions (val, 849 images, rgb_full seed 42)
- Background chroma removed (`bg_gray`): AP 0.573→0.282, **bear_white 0.608→0.049 (−92%)**, much more than replacing background by its mean (`bg_mean` 0.567). Foreground chroma removed: collapse across all classes (AP 0.063). Both gray: 0.000.
- ⇒ This model relies strongly on both target chroma and chromatic background context (consistent with shortcut/context reliance on the blue mat); interventions are synthetic and out-of-distribution, so this is a property of the trained model, not a universal claim about detectors.

## 3. Seed robustness of the venue failure
Across the 10-seed × 5-condition main grid (50 runs, 20 epochs), venue bear_white mean AP is ≤0.06% for every condition and per-seed values are ≤0.50% (luma75 s42; otherwise ≤0.02%). Thus the white collapse is not a seed-42 artifact; the magnitudes of brown/blue venue AP vary substantially across seeds, so single-seed mechanism numbers should be read as existence proofs of mechanisms, not final effect sizes.

## 4. Simple photometric augmentation baseline
In the new 5-seed × 5-mode experiment (rgb_full, 20 epochs; §see `P2_PHOTOMETRIC_BASELINE_REPORT.md`), simple training-time augmentation is a strong baseline:
- Brightness augmentation (×U(0.6,1.4)): venue AP 28.18→39.91 (+11.73 ± 2.60 pp, 5/5 seeds positive; ID val/id_test unchanged), brown 11.8→33.0, blue 15.2→37.3, white 0→0.94.
- Combined (brightness→contrast→chroma): venue 28.18→39.00 (+10.83 ± 3.60 pp); the only mode that partially recovers **bear_white** (0→4.65 ± 2.63%, all seeds 2.7–9.3%).
- Chroma-only +5.04 ± 3.07 pp; contrast-only −2.55 ± 7.47 pp (no help); white stays ≈0 for contrast/chroma.
- ⇒ (a) Any sampling method claiming benefit must beat or be compared with this simple augmentation baseline; (b) augmentation designed after seeing venue statistics is not a blind domain-general claim; (c) the bear_white failure is only partially alleviated even by combined photometric augmentation, consistent with a multi-factor failure.

## 5. Synthesis
The evidence supports a two-regime description:
1. **Score/confidence suppression (brown, and partially blue):** raw object candidates exist but class scores are suppressed; this is strongly modulated by photometric domain shift (low brightness), and low-level BN input statistics shift 2–3× on venue.
2. **Joint regression + score collapse (bear_white):** in venue, raw boxes themselves do not align with white GT and target scores are near zero; neither higher input resolution nor simple brightness augmentation recovers it; combined brightness/contrast/chroma augmentation only lifts venue white AP to ~4.7%. The model's strong dependence on foreground and background chroma context (and the domain BN shift) are plausible contributors, but causality is not established by these passive probes.

## 6. Limitations / not yet done
- Mechanism probes are exploratory, mostly single checkpoint (seed 42) and single intervention scale/order; no multiple-comparison correction; synthetic interventions are out-of-distribution.
- BN/feature statistics are global (not localized at GT boxes), and BN recalibration/AdaBN causal test (e.g., recomputing BN stats on venue or intervening on early-layer normalization) has not been run.
- Raw-head decoding was validated against NMS behavior, not against an independent re-implementation of the Detect head.
- No independent external dataset (TiROD) experiment yet; TiROD download via hf-mirror timed out on 2026-12-17 and the interface exists only as a specification/stub (`src/visage/external.py`).
- Convergence: best epoch is 17–19/20 in all 50 main-grid runs. The 40-epoch extension (5 conditions × 10 seeds, `runs/p2_epochs40`, 50/50 completed 2026-12-18) raises venue AP for all conditions (rgb 29.06→32.69, luma 27.58→31.44, chroma 26.80→28.44) but does not change H1 (chroma75−luma75 −3.00±5.03 pp) or recover bear_white (venue AP ≤0.05% on average); best epochs remain 26–39/40; see `P2_EPOCHS40_REPORT.md`.

## 7. Recommended next steps
1. Finish the 40-epoch main-grid extension and compare condition rankings/white collapse against 20 epochs.
2. Mechanistic causal tests: localized feature/activation probes at white GT in val vs venue; BN-statistics recalibration or layer-wise intervention as a diagnostic, not a method claim; per-class raw-head diagnostics across seeds (at least 3 seeds) to estimate seed variability of the brown/blue/white signatures.
3. Test whether photometric augmentation interacts with sampling conditions or only rgb_full, and whether it transfers to an independent dataset; keep a blind external validation set.
4. Strengthen engineering reproducibility (complete Run ID registry/lock, synthetic tests independent of private data, TiROD download retry) before scaling to confirmatory claims.
