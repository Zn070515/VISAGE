# P2-Diagnostic mechanism extension: foreground/background colour interventions and domain feature/BN statistics (exploratory)

Date: 2026-12-17 · Inputs: existing `runs/p2_pilot/rgb_full_s42/best.pt`, val split only (no retraining; no id_test/venue tuning). Scripts: `scripts/fg_bg_color_intervention.py`, `scripts/domain_bn_feature_stats.py`; outputs: `runs/p2_pilot/diagnostics/fgbg_val_rgb_full_s42.json`, `runs/p2_pilot/diagnostics/domain_feature_bn_val_vs_venue.json`.

## 1. Foreground/background colour interventions (val, 849 images)
GT boxes (class-agnostic mask) at original image resolution; intervention applied to original BGR before letterbox/sampling; NMS conf=0.001, IoU=0.7, maxDets=300. `*_gray` = desaturate (3-channel grayscale) only that region; `*_mean` = replace region pixels with the image's mean BGR colour.

| intervention | AP50:95 | AP50 | baseball | bear_brown | bear_white | sandbag_blue | sandbag_red |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.5733 | 0.9000 | 0.495 | 0.665 | 0.608 | 0.465 | 0.634 |
| bg_gray (background chroma removed, foreground colour kept) | 0.2821 | 0.6053 | 0.267 | 0.254 | **0.049** | 0.229 | 0.612 |
| fg_gray (foreground chroma removed, background kept) | 0.0631 | 0.1479 | 0.014 | 0.157 | 0.141 | 0.001 | 0.003 |
| both_gray | 0.0000 | 0.0001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| bg_mean (background replaced by its mean BGR) | 0.5408 | 0.8930 | 0.474 | 0.601 | 0.567 | 0.442 | 0.620 |
| fg_mean (foreground replaced by its mean BGR) | 0.2920 | 0.5715 | 0.288 | 0.285 | 0.248 | 0.174 | 0.465 |
| fg_gray_bg_mean | 0.0379 | 0.1053 | 0.006 | 0.073 | 0.099 | 0.000 | 0.012 |

**Observations**
- Removing **foreground chroma** collapses all classes (AP 0.573→0.063, 89% relative drop), far stronger than removing background chroma alone (0.282); replacing foreground with mean colour also hurts strongly (0.292). Target colour is a dominant cue for this random-init detector.
- Removing **background chroma** (bg_gray) also hurts strongly (0.282), with **bear_white dropping 0.608→0.049** (−92%) — much larger than bg_mean (white AP 0.567; overall AP 0.541). Thus background chromatic context (not merely any uniform replacement) is important for white/brown/blue; consistent with shortcut/context reliance on the blue mat.
- Both gray = 0; results are synthetic and out-of-distribution, so they demonstrate strong reliance of *this model/training* on chromatic foreground and background context, not a universal claim about detectors or classes.

## 2. Domain feature-activation and BatchNorm input-statistics diagnostic (val vs venue)
For 128 randomly sampled images per split (seed 42), forward pass through rgb_full_s42; for every BatchNorm2d layer compare its input batch-statistics shift against training running stats:
`z = mean(|batch_mean − running_mean| / sqrt(running_var + eps))`; median across 81 BN layers: **val 0.0966 vs venue 0.2239 (≈2.3× larger on venue)**.
Top BN input-statistics shifts (venue z vs val z): `model.0.bn` 0.720 vs 0.094; `model.1.bn` 0.663 vs 0.110; `model.2.cv1.bn` 0.586 vs 0.107; `model.9.cv2.bn` 0.623 vs 0.275; `model.2.cv2.bn` 0.424 vs 0.079; `model.4.cv1.bn` 0.405 vs 0.073; `model.10.cv1.bn` 0.578 vs 0.254; `model.3.bn` 0.390 vs 0.082.
Conv channel-mean relative L2 shift (val vs venue) top layers: `model.2.cv1.conv` 0.599, `model.10.m.0.attn.pe.conv` 0.528, `model.10.m.0.attn.proj.conv` 0.527, `model.1.conv` 0.523, `model.10.cv2.conv` 0.520, `model.10.m.0.ffn.0.conv` 0.500, `model.4.cv1.conv` 0.499, `model.10.m.0.attn.qkv.conv` 0.490.

**Observations**
- Early backbone BN layers (model.0/1/2/3/4) show the largest input-statistics shift on venue, consistent with low-level appearance/brightness/colour distribution shift propagating through the network; deeper layers/attention also shift.
- This is descriptive (no causal test); it gives a concrete mechanistic lead: domain shift alters normalization statistics at low-level layers, consistent with brightness/colour domain probe. Next step would be BN recalibration / AdaBN diagnostic or comparing BN statistics at white GT vs background, not done here.

## 3. Combined with earlier diagnostics
- Post-filter: venue white AP≈0, no ≥0.25 white predictions; P0 explicit matching: 88% white GT max IoU(any)<0.1.
- Pre-NMS raw head: white failure already in raw head (raw IoU≥0.5 14.7% rgb/6.5% chroma vs 96.3% val; target-class score among candidates max ≤0.0002 for rgb_full/chroma75 (luma75 max 0.068; fraction ≥0.25 is 0 in all three)), while brown has good raw regression candidates (80–98% raw IoU≥0.5) but suppressed target-class scores (≥0.25 in 0.5–2.1%).
- Controlled degradation: brightness reduction suppresses white score (×0.5: raw score≥0.25 fraction 0.139; ×0.35: 0); contrast/saturation alone less so; foreground/background colour interventions show strong reliance on both target and background chroma.
- Resolution probe: white AP=0 at R=128/160/224/320, so simple input-resolution enlargement does not recover it.

## Caveats
- All exploratory, single seed (42) model, val-only intervention probes; synthetic interventions out-of-distribution; BN/feature stats on 128 images per split only, global (not GT-localized), no causal claims; no multiple-comparison correction.

## 2b. Mask/position controls for foreground-background colour intervention (val, rgb_full_s42; `scripts/fg_bg_mask_controls.py`)
Addresses the review's two concerns (hard rectangular masks; artificial boundary at GT boxes):

| variant | overall AP50:95 | bear_white | bear_brown | sandbag_blue | baseball | sandbag_red |
|---|---:|---:|---:|---:|---:|---:|
| none | 0.5733 | 0.608 | 0.665 | 0.465 | 0.495 | 0.634 |
| bg_gray (hard GT-box background) | 0.2821 | 0.049 | 0.254 | 0.229 | 0.267 | 0.612 |
| bg_gray_soft (feathered outward mask, fg interior alpha=1) | 0.2982 | 0.068 | 0.271 | 0.251 | 0.283 | 0.618 |
| bg_gray_dilate (keep colour in 25%-dilated GT boxes, desaturate rest) | 0.4581 | 0.409 | 0.553 | 0.350 | 0.371 | 0.607 |
| gray_random_boxes (same number/sizes of desaturated boxes, random positions avoiding all GT) | 0.5242 | 0.432 | 0.648 | 0.426 | 0.489 | 0.626 |
| fg_gray (foreground desaturated) | 0.0631 | 0.141 | 0.157 | 0.001 | 0.014 | 0.003 |

Observations:
1. Feathering the background mask does not remove the collapse (overall AP 0.298, white 0.068): the effect is not solely an artifact of a hard rectangular boundary at the GT box edge.
2. Desaturating the same boxes/sizes at random background positions avoiding all GT boxes is far less damaging (overall 0.524 vs 0.282; white 0.432 vs 0.049), though it still degrades relative to none (white 0.608→0.432), consistent with added OOD texture/contrast artifacts; object-aligned local background colour has a large extra effect.
3. Keeping colour inside a 25%-dilated neighbourhood around objects recovers part of the drop (white 0.409), i.e. the effective context region sits immediately around the object; the GT box remains an approximation (no segmentation masks available).
