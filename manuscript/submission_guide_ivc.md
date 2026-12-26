# VISAGE Journal Positioning & Submission Guide (*Image and Vision Computing*)

**Prepared:** 2026-12-26 | **Experimental Code Lock:** `1c0690b57f5bd39d97798aa4f45950345972ffbc`  
**Primary Target Journal:** *Image and Vision Computing* (Elsevier, IVC, ISSN 0262-8856)  
**Publishing Model:** Traditional **Subscription ($0 APC)** — do *not* select Open Access ($2,470 APC)  
**Secondary Fallbacks (sequential only, never simultaneous):** *Computer Vision and Image Understanding* (CVIU) · *IET Image Processing*

---

## 1. Manuscript Summary & IVC Compliance Check

- **Title:** *When Should a Frozen Object Detector Adapt? Photometric Consistency and Constrained Output Feedback under Domain Shift*
- **Author:** Xin Xu (`302025510036@zjut.edu.cn`, College of Information Engineering, Zhejiang University of Technology, Hangzhou, China; sole & corresponding author)
- **Length & Structure:** **18 pages** (`elsarticle` `5p,times,twocolumn`), **214-word Abstract** ($\le 250$), **6,871 body words** across Sections 1–9 (strictly inside IVC's 4,500–7,500-word window), **9 figures**, **5 tables**, **1 formal mathematical algorithm**, **44 verified references**.
- **Required IVC Front/End Matter Included:**
  - Mandatory **Highlights** (`submission_ivc/highlights.docx`, 5 bullets, 78–82 chars each $\le 85$).
  - Mandatory **Graphical Abstract** (`submission_ivc/graphical_abstract.pdf` & `.png`, `2655 × 1062 px @ 300 DPI` $\ge 1328 \times 531$).
  - **Figure Alt Texts** (`submission_ivc/figure_alt_texts.txt`, Graphical Abstract + Figures 1–9, each $\le 200$ chars).
  - **CRediT authorship contribution statement**, **Funding** (zero specific grant disclosure), **Declaration of competing interest**, **Declaration of generative AI and AI-assisted technologies** (disclosing ChatGPT, Gemini, and Antigravity), **Data availability**, and **Appendix A (Supplementary data)**.
- **LaTeX Peer-Review Option:** `submission_ivc/manuscript_source.zip` contains the self-contained compilable LaTeX source (`main.tex`, `references.bib`, `tables/*.tex`, `figures/*.pdf`). If Editorial Manager asks for single-column double-spaced layout, swap line 4 of `main.tex` to `\documentclass[review,12pt]{elsarticle}`.

---

## 2. Anticipated Reviewer Questions & Built-in Defenses

1. **"How does this differ from Doan et al. (CVIU 2024), Jhawar & Wang (2026), or Dynamic Dual Teaching (IVC 2025) / AMROD (ESWA 2026)?"**
   - *Answered proactively in Sections 1, 2.2, 2.3, and 8.2:* Doan et al. (CVIU 2024) study *domain-gap triggering* (MMD/DSS/SWD) for multi-thousand-iteration continual retraining, whereas we study *intervention-reliability gating* for frozen-weight, 32-image gradient-free BN updates where large domain gaps can still cause negative transfer. Jhawar & Wang (2026) formalize classification non-identifiability, and DDT / AMROD perform continual weight-updating detection TTA. Our distinct contribution is the white-box detector anatomy (Figs. 1–4), Fisher subspace geometry and four operator falsifications (Figs. 5–7), and a frozen-weight selective BN trade-off audit (Figs. 8–9, Tables 4–5).
2. **"Why didn't you compare directly against external TTA baselines (DUA, TTN, STFAR, AMROD)?"**
   - *Answered quantitatively in Sections 2.2, 7.1–7.2, Table 5, and 8.3:* We directly evaluate **DUA-N64** (adapting DUA, CVPR 2022, to our exact 64-image frozen-weight protocol across all 62 evaluations: `+1.715 pp` extension target AP, but `19/62` negative regressions and `38/62` safety violations), while scoping post-trained TTN and weight-updating detection TTA outside our frozen-weight setting.
3. **"Does POFA-v1 beat conservative PhysGate-0.25, or does it abstain too often?"**
   - *Answered transparently in Sections 7.2, 8.2, Table 5, and Fig. 9:* Both PhysGate-0.25 (`0/62` violations) and POFA-v1 (`1` YOLO11n dev, `2` YOLOv8n ext violations) observe `0/62` target regressions. POFA-v1 adds `+0.095 pp` mean target AP across all 41 extension evaluations (originating entirely on the 5 AntMoving YOLOv8n evaluations at `+0.951 pp` subset mean), cuts BDD100K source loss by `74.9%` vs. PhysGate-0.50 (`+0.3643 pp`, 2,000-rep 95% CI `[+0.3344, +0.4038]`, `0/2,000` reversals), and incurs `21/27` (`77.8%`) missed safe opportunities among extension abstentions (`12` captured safe gains / `2` violations / `21` missed safe / `6` correct abstentions).
4. **"What is the real computational cost?"**
   - *Answered in Table 4 & Section 6.3 (RTX 4090, representative BDD100K $R=640$ checkpoint):* One-time offline basis `10.22 s` (`1,380 MB`); Stage-1 early exit **`31 ms`** (2× faster than Fixed-0.25 at `63 ms`, DUA-N64 mean `163 ms`); full Stage 1+2 **`1,371 ms`** (`≤ 384` zero-backprop passes; illustrative rate-weighted estimate `≈ 590 ms`); post-adaptation steady-state single-frame inference `4.21 ms` raw / `4.62 ms` + NMS (`48.4 MB`, zero extra parameters).

---

## 3. Cover Letter (Synced with Frozen Manuscript — Also in `submission_ivc/cover_letter.docx`)

> **Dear Editors of *Image and Vision Computing*,**
>
> I submit my original research manuscript titled **"When Should a Frozen Object Detector Adapt? Photometric Consistency and Constrained Output Feedback under Domain Shift"** for consideration for publication as a Research Article in *Image and Vision Computing*.
>
> Test-time Batch Normalization (BN) recalibration is widely used to adapt deployed vision models without backpropagation, yet unconditional BN updates frequently cause negative transfer or source-domain degradation in frozen object detectors. Rather than proposing another always-on update operator, this manuscript investigates the white-box mechanisms governing frozen object detectors across three benchmarks (AntMoving, TiROD, and BDD100K Day-to-Night) and demonstrates that environmental shift identifiability, normalization-statistic repairability, and downstream detection utility are empirically distinct.
>
> Specifically, the study makes three contributions: (1) cross-benchmark failure anatomy linking spatial chromatic shortcuts and pre-NMS localization/score decoupling directly to early-BN modulation—revealing that early-BN recalibration rescues AntMoving targets (`+12.36 pp`) at severe source cost (`-38.25 pp`), induces consistent negative transfer on TiROD (`-5.80 pp`), and raises raw pre-NMS scores on BDD100K night scenes while still lowering post-NMS AP (`-0.37 pp`); (2) local diagonal-Gaussian Fisher geometry quantifying narrow principal angles (`14.1°–25.5°`) between photometric drift and luminance-matched scene nuisances, alongside a unified falsification showing that four structured BN and logit operators fail to consistently outperform their respective strong scalar or global baselines; and (3) **POFA-v1**, a frozen, source-assisted, gradient-free, one-shot selector pairing photometric consistency gating with unlabeled output-feedback constraints over five BN actions (including abstention). Across 62 correlated model–target evaluations (21 development and 41 frozen extension across YOLO11n and YOLOv8n), photometric gating—shared by conservative PhysGate-0.25 and POFA-v1—observes no target-domain AP regressions; POFA-v1 achieves `+0.622 pp` extension target AP (`34.1%` active rate, `2/41` safety-threshold violations), reduces BDD100K source loss by `74.9%` relative to PhysGate-0.50 (`+0.3643 pp`, 95% paired group-bootstrap CI `[+0.3344, +0.4038]`), and transparently quantifies deployment latency (Table 4) and Safe-Oracle abstention opportunity cost (`21/27` missed safe opportunities) against Fixed-0.25 and fixed-budget DUA-N64.
>
> Given *Image and Vision Computing*'s strong coverage of visual domain shift, detector diagnostics, and test-time object detection adaptation (e.g., Zhang et al., IVC 2025), I believe this manuscript fits the journal's scope and readership closely. This manuscript is original, has not been published previously, and is not under consideration elsewhere. I declare no competing financial or personal interests, and I have transparently disclosed the use of generative AI tools in the manuscript according to Elsevier policy.
>
> Sincerely,  
> **Xin Xu**  
> College of Information Engineering, Zhejiang University of Technology, Hangzhou, China  
> Email: 302025510036@zjut.edu.cn

---

## 4. Upload Checklist (`submission_ivc/`)

| Local File | Editorial Manager File Type | Notes |
|---|---|---|
| `submission_ivc/main.pdf` | Manuscript (PDF) | 18 pages, 0 errors, Funding + AI disclosure included |
| `submission_ivc/manuscript_source.zip` | LaTeX Source Files | Self-contained `main.tex`, `references.bib`, `tables/*.tex`, `figures/*.pdf` |
| `submission_ivc/supplement.pdf` | Supplementary Material | 7 pages (`S0–S4` full traceability & tables) |
| `submission_ivc/cover_letter.docx` | Cover Letter | Synced with frozen manuscript |
| `submission_ivc/highlights.docx` | Highlights | 5 bullets, every bullet $\le 85$ characters |
| `submission_ivc/graphical_abstract.pdf` | Graphical Abstract | Also `.png` (`2655 × 1062 px @ 300 DPI`) |
| `submission_ivc/figures/Figure_1.pdf` .. `Figure_9.pdf` | Figure (1–9) | High-res vector PDFs in exact manuscript order |
| `submission_ivc/figure_alt_texts.txt` | Portal Alt-Text Metadata | Copy-paste ($\le 200$ chars each) |
| `submission_ivc/declaration_of_interest_template.docx` | Declaration of Interest | Or generate via Elsevier's built-in Declaration Tool during upload |
