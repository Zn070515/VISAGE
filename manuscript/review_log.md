# VISAGE Final Acceptance & Integrity Audit Log (`review_log.md`)

**Date:** 2026-12-26  
**Repository Commit Lock:** `1c0690b57f5bd39d97798aa4f45950345972ffbc`  
**Target Venue:** *Image and Vision Computing* (Elsevier, `elsarticle`) — Fallbacks: CAEE, CVIU  
**Authority Mode:** Authoritative repository reports (`reports/*.md`, 29 files) + executable scripts (`scripts/*.py`, `src/visage/*.py`) verified on laptop; raw desktop binary artifacts (`runs/`, `data/`, `*.pt`) reconciled via `manuscript/scripts/audit_desktop_raw.py` and `manuscript/scripts/render_fig2a_desktop.py`.

---

## 1. Handoff & Repository Integrity Verification

| Check | Result |
|---|---|
| `git rev-parse HEAD` matches handoff lock `1c0690b` | **PASS** |
| Byte-for-byte SHA-256 parity (`VISAGE-Paper-Handoff/repository_snapshot/` vs. live repo) | **PASS** (95/95 files, 0 diffs) |
| `VISAGE-Paper-Handoff/SHA256SUMS` verification | **PASS** (140/140 ok, 0 bad, 0 missing) |
| Read-only handoff directory (`VISAGE-Paper-Handoff/`) unmodified | **PASS** |
| Existing code, tests, and reports (`src/`, `scripts/`, `reports/`, `tests/`) unmodified | **PASS** (all outputs strictly under `manuscript/`) |

---

## 2. Scientific & Draft Audit Checklist (P0 & P1 Alignment)

| Audit Item (from `SCIENTIFIC_AND_DRAFT_AUDIT.md` & `advice.md`) | Status | Verification Location |
|---|---|---|
| **P0-1: `sret_min = 0.92` executable config vs. stale `0.90` comment** | **FIXED** | `sec6_method.md`, Table III, Fig. 7, `evidence_ledger.csv` (C30) |
| **P0-2: Stage-1 arithmetic variance vs. Stage 2–3 log-variance BN coords** | **FIXED** | `sec3_protocol.md`, `sec4_diagnosis.md`, `sec6_method.md`, Table I |
| **P0-3: Dual-layer PR-BN uncapped (single-layer `cap3` distinct)** | **FIXED** | `sec5_identifiability.md`, `sec6_method.md`, Fig. 7 |
| **P0-4: No zero-risk / binomial safety guarantee; 62 correlated instances** | **VERIFIED** | `sec0_abstract.md`, `sec1_intro.md`, `sec3_protocol.md`, `sec7_eval.md`, `sec8_discussion.md`, Table III |
| **P0-5: `phys_only_a050` also `0/62` target regressions; `POFA-v1` has 1 dev + 2 blind violations** | **VERIFIED** | `sec0_abstract.md`, `sec1_intro.md`, `sec7_eval.md`, `sec8_discussion.md`, Table III, Fig. 8 |
| **P0-6: Source-assisted (NOT source-free); $N_{\mathrm{ref}}=192$ labeled for $B$** | **VERIFIED** | `sec0_abstract.md`, `sec1_intro.md`, `sec2_related.md`, `sec3_protocol.md`, `sec6_method.md`, `sec8_discussion.md`, Table I |
| **P0-7: `74.9%` (`-0.122` vs. `-0.487` pp) scoped strictly to BDD100K Suite C (24 inst.)** | **VERIFIED** | `sec0_abstract.md`, `sec1_intro.md`, `sec7_eval.md`, Table III, Fig. 8c |
| **P0-8: Unlabeled count ratios (`det@0.05`/`0.25`) never called FP counts; separate probe** | **VERIFIED** | `sec3_protocol.md`, `sec4_diagnosis.md`, `sec6_method.md`, Table II, Fig. 4c |
| **P0-9: Class-score suppression (NOT miscalibration); no score ceiling; no permanent forgetting** | **VERIFIED** | `sec4_diagnosis.md` |
| **P0-10: AntMoving fixed-606 vs. full-1,124 baselines never merged** | **VERIFIED** | `sec3_protocol.md`, `sec4_diagnosis.md`, Table II, Fig. 3a |
| **Coverage & opportunity cost quantified (`14/41` = 34.1% active; `+1.821 pp` active mean)** | **VERIFIED** | `sec1_intro.md`, `sec7_eval.md`, `sec8_discussion.md`, Table III, Fig. 8 |
| **Full forward-pass accounting (`32` on abstain; up to `384` on active + offline `N_ref=192`)** | **VERIFIED** | `sec6_method.md`, `sec8_discussion.md`, Table I |
| **No claim of beating unimplemented external TTA baselines (TTN, DUA, STFAR, AMROD, DDT)** | **VERIFIED** | `sec2_related.md`, `sec8_discussion.md` |
| **Explicit differentiation vs. 2024–2026 selective/identifiability TTA (Jhawar & Wang 2026, AMROD, DDT, MORPHEUS, TTALine, PACE, NEO, FACTOR)** | **VERIFIED** | `sec1_intro.md`, `sec2_related.md`, `sec8_discussion.md`, `references.bib` |

---

## 3. Build, Typography, Bibliography, and Visual Verification

* **Main Manuscript PDF (`manuscript/main.pdf`):**
  * Format: Official Elsevier `elsarticle` (`\documentclass[preprint,5p,times,twocolumn]{elsarticle}`, `\journal{Image and Vision Computing}`, `\bibliographystyle{elsarticle-num}`), **18 pages**.
  * LaTeX compilation (3-pass `pdflatex` + `bibtex`): **0 errors, 0 undefined citations/references, 0 overfull `\hbox` warnings**.
  * Word counts: Abstract **227 whitespace-delimited words** (within IVC's 100–250 word window); body Sections 1–8 **~9,132 token-count / ~7,800–8,200 prose words**.
  * Elsevier Highlights (`manuscript/highlights.md`): **5/5 bullets verified $\le 85$ characters** (`82, 81, 80, 82, 81` chars).
* **Bibliography (`manuscript/references.bib`):**
  * **43 primary-source verified references** (all checked via live web search against publishers/arXiv/DOIs); **43/43 cited in text, 0 missing, 0 uncited**.
  * Corrected known traps: STFAR = Liu et al., *ESWA* 2026 (`10.1016/j.eswa.2026.132594`); AETTA = Lee et al., CVPR 2024; AMROD = Cao et al., *ESWA* 2026 (`10.1016/j.eswa.2026.133055`); Dynamic Dual Teaching = Zhang, Zhang, Liu, *IVC* Vol. 163, 105740 (2025); Jhawar & Wang = arXiv:2609.11235 (2026).
* **Tables & Vector Figures:**
  * `manuscript/tables/`: `table1_protocol.tex`, `table2_diagnostics.tex`, `table3_pofa.tex`, `table3_pofa.md`, `tables_manifest.json` (all generated programmatically from `verified_report_data.json`, SHA-256 locked).
  * `manuscript/figures/`: `fig1_overview` through `fig8_pofa_evaluation` in PDF, SVG, and 300-DPI PNG + `fig_manifest.json`. All 8 figures and all 18 compiled PDF pages visually inspected for label overlap, clipping, and readability.
* **Supplementary Material (`manuscript/supplement/supplement.pdf`):**
  * Compiled cleanly from `supplement.md` via `build_supplement_pdf.py` (**0 LaTeX errors**).

---

## 4. Round-2 Deep-Review Fixes (Post-`afe5b0c` Audit)

| Finding | Fix Applied & Verified |
|---|---|
| **P0-1: `render_fig2a_desktop.py` called non-existent `apply_variant` with silent fallback** | Rewritten to call exact `scripts/fg_bg_mask_controls.py:intervene_ctrl(bgr, gt_boxes, variant, image_id=img_id)`, assert `mean_abs_bgr_diff > 1.0` for non-`none` variants, and emit `fig2a_provenance.json` recording `vis_conf_thres=0.25` vs. COCOeval `0.001`. Unit-tested in `manuscript/scripts/test_manuscript_audit.py`. |
| **P0-2: `audit_desktop_raw.py` lacked numerical cross-checking, `--out`/`--strict`, and Suite D** | Upgraded to paper-grade numerical acceptance verifier (`--out`, `--strict`, non-zero exit on `FAIL`/`MISSING`), reconciling all 62 instances (Exp 4 dev 21 + Exp 5 Suites A–C 41 + Suite D N=64) against `verified_report_data.json`, separating Stage-1 physics-gate rejections vs. Stage-2 feedback abstentions, computing offline `phys_only_a025` & safe-oracle decision regret, and auditing exact AntMoving 174-image exclusions + full BDD100K all-split prefix overlap. |
| **P1-1: Abstention vs. Stage-1 early exit & theoretical vs. measured compute** | Section 6.2–6.3, Fig. 7, and Table 4 explicitly separate Stage-1 early exit from Stage-2 fallback `keep`, and distinguish theoretical short-circuit forward-pass counts (`32` vs. up to `384`) from experimental logging runs and unmeasured GPU wall-clock latency. |
| **P1-2: Bootstrap `p < 0.0005` & N=32 vs. N=64 scope** | Replaced `p < 0.0005` with exact 95% paired group-bootstrap CIs and zero-sign-reversal reporting across 2,000 replicates; kept N=32 development CIs strictly separated from descriptive N=64 extension averages; reported BDD100K source protection as both `$74.9\%$` relative and `$0.365\text{ pp}$` absolute. |
| **P1-3: 6 mechanistic over-interpretations & gain concentration** | Converged all 6 wording rows (sampling non-support, tentative channel-balance compatibility, count expansion vs. discrimination, privileged-GT control, matched-only selection bias avoidance, separate-protocol counterexample) and explicitly disclosed `~74%` AntMoving YOLOv8n gain concentration + `9/9` synthetic BDD activations. |
| **Narrative, Tables, Figures, Bibliography, Supplement PDF** | Unified around 3-question scientific architecture (`Q1 Representation → Q2 Intervention → Q3 Decision`), tightened Abstract to $\le 250$ words, split dense Table 1 into Dataset Table 1 + Protocol Table 2, refreshed Figs. 1 & 7, completed CVPR/NeurIPS pages & DOIs (`ruan2024fully`, `wang2025sensitivity`, `lee2024aetta`, `schirmer2025monitoring`), and populated standalone numeric tables in `supplement.pdf` with zero right-margin clipping. |

---

## 5. Round-3 Adversarial Audit Fixes (Post-`d94ece5` Audit)

| Finding | Fix Applied & Verified |
|---|---|
| **P0-1: Strict audit silently skipped missing Suite D / N=64 and ignored split/manifest corruption** | Hardened `audit_desktop_raw.py` (v2): builds explicit expected acceptance sets (`41` blind + `21` Suite D across all 5 `REQUIRED_N64_MAP` actions + POFA/phys/out), enforces exact counts & all 7 metrics per policy, validates JSON/CSV parseability, and turns AntMoving duplicate/cross-split IDs and BDD100K train/val/calib prefix leaks into hard `FAIL` checks. Verified with the exact Round-3 adversarial counterexample in `test_manuscript_audit.py`. |
| **P0-2: Safe oracle counted unsafe positive actions as safe capture and produced negative regret** | Rewrote `_compute_decision_analysis` with mutually exclusive taxonomy checking safety FIRST (`unsafe_intervention` vs. `safe_opportunity_captured` / `safe_opportunity_missed` / `correct_abstention` / `unproductive_intervention`); computes safe-subset regret strictly over safe instances ($R_i \ge 0$). Verified with the exact Round-3 `keep / a025(+1,-3) / a050(+0.5,0)` counterexample. |
| **Round-3 §3.1–3.2: Conditional Stage-2 evaluation & physics-gate opportunity confusion matrix** | Added 3-subset comparison (`all_instances`, `stage1_passed_subset`, `disagreement_vs_phys_a050` & `disagreement_vs_phys_a025`) and physics-gate confusion matrix against $Y_i = \mathbf{1}[\exists a \in \mathcal{A}_5 : \Delta\mathrm{AP}_t(a) > 0 \land \text{is\_safe}(a)]$ directly into `audit_desktop_raw.py` (zero GPU needed on desktop). |
| **Priority 1C: Actual RTX 4090 runtime/VRAM profiling script** | Added `manuscript/scripts/benchmark_pofa_runtime_desktop.py` separating offline setup, Stage-1 physics gate, Stage-2 pool $\mathcal{A}_5$ feedback, single-frame inference latency, and peak VRAM. |
| **P2: Conclusion & `Monitoring Risks` wording, Fig. 2(a) provenance gate, contact/version hygiene, Supplement float hole** | Converged Conclusion (Sec. 8.4) and Sec. 2.3/8.2 to *"empirically risk-sensitive selective normalization policy"* (contrasting with formal confidence-sequence monitoring); removed desktop-script placeholder text from Fig. 2(a) & caption and added `--submission-mode` provenance gate to `generate_figures.py`; moved institutional `\ead` to frontmatter and separated experimental freeze `1c0690b` from manuscript archive in Data Availability; switched Supplement tables to `\begin{table}[H]` (`float` package) eliminating the Page-5 whitespace hole. |

---

## 6. Pending Desktop Workstation Verification (Zero Retraining Required)

1. `python manuscript/scripts/audit_desktop_raw.py --strict --out manuscript/data/desktop_raw_audit.json`
2. `python manuscript/scripts/render_fig2a_desktop.py && python manuscript/scripts/generate_figures.py --submission-mode`
3. `python manuscript/scripts/benchmark_pofa_runtime_desktop.py --dataset bdd100k --run-dir runs/p2_bdd100k_r640/none_s42`
