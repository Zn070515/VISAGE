# VISAGE Journal Positioning & Submission Guide (*Image and Vision Computing*)

**Prepared:** 2026-12-26 | **Repository Commit Lock:** `1c0690b57f5bd39d97798aa4f45950345972ffbc`  
**Primary Target Journal:** *Image and Vision Computing* (Elsevier, IVC)  
**Secondary Fallbacks (sequential only, never simultaneous):** *Computers & Electrical Engineering* (CAEE) · *Computer Vision and Image Understanding* (CVIU)

---

## 1. Why *Image and Vision Computing* Is the #1 Fit

1. **Direct topical resonance:** IVC recently published directly adjacent test-time object detection adaptation work (*Dynamic Dual Teaching*, Zhang et al., IVC Vol. 163, 105740, 2025, cited in Section 2 & Section 8) and welcomes mechanism-driven empirical studies paired with a concrete, auditable vision methodology.
2. **Natural framing without forced hardware claims:** Our paper does not need fabricated embedded latency benchmarks or artificial electrical-engineering wrapping; chromatic shortcut reliance, pre-NMS head diagnostics, early-BN Fisher geometry, operator falsification, and POFA-v1 selective adaptation fit IVC's core computer-vision readership directly.
3. **Formatting already locked to Elsevier `elsarticle`:**
   - Main LaTeX file: `manuscript/main.tex` (`\documentclass[preprint,5p,times,twocolumn]{elsarticle}`, `\journal{Image and Vision Computing}`, `\bibliographystyle{elsarticle-num}`).
   - To switch to single-column double-spaced peer-review format for Editorial Manager upload, swap line 4 to `\documentclass[review,12pt]{elsarticle}` and recompile.
   - Highlights file (`manuscript/highlights.md`): 5 bullets, every bullet strictly $\le 85$ characters including spaces.
   - Required Elsevier end-matter included: CRediT authorship contribution statement, Declaration of competing interest, Declaration of generative AI disclosure, Data availability, and Appendix A (Supplementary data).

---

## 2. Anticipated Reviewer Questions & Built-in Defenses

1. **"How does this differ from Jhawar & Wang (2026) on TTA identifiability or AMROD (ESWA 2026) / Dynamic Dual Teaching (IVC 2025)?"**
   - *Answered proactively in Sections 1, 2.2, 2.3, and 8.2:* We explicitly credit Jhawar & Wang (2026) for formalizing non-identifiability in classification TTA and AMROD / Dynamic Dual Teaching for continual weight-updating detection TTA. Our distinct contribution is the white-box detector anatomy (chromatic shortcuts, pre-NMS score/localization decoupling, early-BN Fisher principal angles, four operator falsifications) and a frozen-weight, gradient-free, one-shot selective BN policy.
2. **"Why didn't you compare directly against external TTA baselines (DUA, TTN, STFAR, AMROD)?"**
   - *Answered quantitatively in Sections 2.2, 7.1–7.2, Table 4, and 8.3:* We now directly evaluate **DUA (CVPR 2022)** adapted to our exact finite-budget $N=64$ frozen-weight protocol across all 62 instances (`+1.715 pp` blind target AP, but `19/62` negative regressions and `38/62` safety violations), while making zero claim of beating post-trained TTN or weight-updating CTTA-OD frameworks (STFAR, AMROD, DDT), which operate outside our frozen-weight scope.
3. **"Does POFA-v1 achieve 0/62 regressions simply by abstaining too often?"**
   - *Answered quantitatively in Section 7.2, Table 4, and Supplement S4.4:* We report exact Stage-1/Stage-2 decomposition (`14/41` active = `34.1%`, `24/41` Stage-1 early exits = `58.5%`, `3/41` Stage-2 feedback abstentions = `7.3%`), Stage-1's `100%` precision (`26/26`, `0` false passes) vs. Safe-Oracle $Y_i$, safe-subset regret (`0.485 / 0.795 pp`), conditional Stage-1 Pareto frontier across `phys_only_a025` (`0/62` violations), POFA-v1, and `phys_only_a050`, exact 2,000-rep paired BDD100K source-protection CI (`+0.3643 pp`, `[+0.3344, +0.4038]`, `0/2,000` reversals), and full opportunity cost vs. `n64_a025` and DUA.
4. **"What is the actual inference cost beyond 64 target images?"**
   - *Answered with direct RTX 4090 CUDA profiling in Section 6.3, Fig. 7, and Supplement S4.6:* Offline setup `10.221 s` (`1,380.1 MB` VRAM); Stage-1 early exit **`0.031 s` (31 ms)** (`1,368.3 MB`, 2x faster than fixed $N=64$ at `63 ms`); full Stage-1+2 **`1.371 s`** (`1,368.3 MB`, `384` zero-backprop fwd passes); post-adaptation single-frame inference `4.211 ms` raw / `4.623 ms` fwd+NMS (`48.4 MB` VRAM, ~216 FPS, zero steady-state overhead).

---

## 3. Draft Cover Letter Template (Ready to Customize for IVC)

> **Dear Editors of *Image and Vision Computing*,**
>
> We submit our original research manuscript titled **"When Should a Frozen Object Detector Adapt? Photometric Consistency and Constrained Output Feedback under Domain Shift"** for consideration for publication in *Image and Vision Computing*.
>
> Test-time Batch Normalization (BN) adaptation is widely used to adapt deployed vision models without backpropagation, yet unconditional BN updates frequently cause negative transfer or source-domain degradation in object detectors. Rather than proposing another complex always-on update operator, our manuscript investigates the white-box failure mechanisms governing frozen object detectors across three benchmarks (AntMoving, TiROD, and BDD100K Day-to-Night) and demonstrates that three properties often conflated in practice—environmental shift identifiability, normalization-statistic repairability, and downstream detection utility—are empirically distinct.
>
> Specifically, we: (1) falsify luma–chroma input budget reallocation across 10 seeds while exposing strong local chromatic context shortcuts; (2) separate pre-NMS localization collapse from class-score suppression and document three cross-domain failure modes of unconditional early-BN updates; (3) quantify practical photometric-versus-nuisance subspace overlap ($14^\circ$–$25^\circ$) in local Fisher coordinates and report pre-registered falsifications of four structured BN/logit operators against uniform scalar shrinkage; and (4) introduce **POFA-v1**, a frozen, source-assisted, gradient-free, one-shot selective BN policy combining physical consistency gating with survivorship-free output feedback and explicit `keep` abstention. Across 21 development and 41 frozen extension evaluations (spanning YOLO11n and YOLOv8n), POFA-v1 observes 0/62 negative target-AP regressions while cutting BDD100K source-domain degradation by 74.9% relative to physics-only gating, with full disclosure of activation coverage, safety violations, forward-pass cost, and abstention opportunity cost.
>
> Given *Image and Vision Computing*'s strong coverage of visual domain shift, representation diagnosis, and test-time adaptation for object detection (e.g., Zhang et al., IVC 2025), we believe this manuscript fits the journal's scope and readership well. The manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. All authors approve the submission and declare no competing interests.
>
> Sincerely,  
> **Xin Xu**  
> College of Information Engineering, Zhejiang University of Technology, Hangzhou, China

---

## 4. Pre-Submission Checklist (Desktop Evidence Closure 100% Completed on RTX 4090)

All 5 RTX 4090 desktop closure artifacts (`desktop_raw_audit.json`, `fig2a_real_panel.png` + `fig2a_provenance.json`, `desktop_runtime_profile.json`, `bdd_suite_c_bootstrap_2000.json`, `exp5_dua_baseline_results.json`) have been generated, verified (`PASS=144, FAIL=0, MISSING=0`), copied to `manuscript/`, and integrated into `main.pdf` and `supplement.pdf`.

Before Editorial Manager upload, verify:
- Corresponding email is locked to official institutional address `302025510036@zjut.edu.cn` (recommend binding Gmail as secondary/ORCID backup in case of international delivery filtering).
- Institutional journal-ranking list (2025/2026 CAS partition & school graduation/postgraduate recognition rules) and traditional subscription (zero-APC) vs. OA option.
- Upload clean source bundle (`main.tex`, `references.bib`, `tables/*.tex`, `figures/*.pdf`, `highlights.md`, `supplement/supplement.pdf`) and switch line 4 of `main.tex` to `\documentclass[review,12pt]{elsarticle}` if Editorial Manager requests single-column double-spaced peer-review layout.
