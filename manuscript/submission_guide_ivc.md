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
2. **"Why didn't you compare directly against TTN, DUA, STFAR, or AMROD?"**
   - *Answered honestly in Sections 2.2 and 8.3:* We make zero claim of beating unimplemented external TTA-OD pipelines; we evaluate strictly against matched-target-budget frozen-weight BN controls and explicitly flag shared-protocol TTN / external baseline comparison as the top future extension (and optional minor revision if requested by reviewers).
3. **"Does POFA-v1 achieve 0/62 regressions simply by abstaining too often?"**
   - *Answered quantitatively in Section 7.2 & Table III:* We explicitly report `14/41 (34.1%)` active coverage (`27/41` abstained), implied conditional active mean `+1.821 pp` target / `-0.649 pp` source on active instances, BDD100K `74.9%` source-loss reduction vs. `phys_only_a050` (`-0.122` vs. `-0.487 pp`), and the exact opportunity cost vs. unconditional `n64_a025` (`+0.930` vs. `+0.622 pp`, `5/41` regressions).
4. **"What is the actual inference cost beyond 64 target images?"**
   - *Answered transparently in Section 6.4 & Section 8.3:* `32` forward passes on abstention (`27/41` cases); up to `384` standard single-pass forward evaluations (zero backprop) when evaluating all 5 actions on `(x_tfb, x_sfb)` (`14/41` cases), plus one-time offline `N_ref=192` Jacobian/nuisance setup.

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

## 4. Pre-Submission Closure on Your Desktop Workstation (Zero Retraining, ~18–25 min on RTX 4090)

After `git pull` on the desktop workstation (where `runs/`, `data/`, and `deliverables/` reside), run the single orchestrator command:

```powershell
# Runs all 5 P0 + P1 closure steps in sequence (strict 62-inst audit + simple proxy baselines +
# Safe Oracle + real Fig. 2(a) --submission-mode + fixed GPU runtime/VRAM profiler +
# BDD100K Suite C 2,000-rep paired bootstrap CI + fair-protocol N=64 DUA external baseline):
python manuscript/scripts/run_desktop_closure.py
```

Or run individual steps selectively:
```powershell
python manuscript/scripts/audit_desktop_raw.py --strict --out manuscript/data/desktop_raw_audit.json
python manuscript/scripts/render_fig2a_desktop.py
python manuscript/scripts/generate_figures.py --submission-mode
python manuscript/scripts/benchmark_pofa_runtime_desktop.py --dataset bdd100k --run-dir runs/p2_bdd100k_r640/pre640_none_s42 --require-cuda
python manuscript/scripts/exp5_bdd_source_bootstrap.py --out manuscript/data/bdd_suite_c_bootstrap_2000.json
python manuscript/scripts/exp5_dua_baseline.py --suites A,B,C,D --out manuscript/data/exp5_dua_baseline_results.json
```

Also verify before Editorial Manager upload:
- Confirm official institutional corresponding email in `manuscript/main.tex` (`\ead{...}`, e.g. `302025510036@zjut.edu.cn`).
- Institutional journal-ranking list (2025/2026 CAS partition & school graduation/postgraduate recognition rules) and traditional subscription (zero-APC) vs. OA option.
- Remove any temporary LaTeX build artifacts if uploading source `.tex` bundle (`main.tex`, `references.bib`, `tables/*.tex`, `figures/*.pdf`, `highlights.md`, `supplement/supplement.pdf`).
