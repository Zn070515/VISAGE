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

## 4. Pending Desktop Workstation Upgrades (Zero Retraining Required)

Because raw `runs/`, `data/`, and `*.pt` artifacts reside on the author's desktop workstation rather than this laptop, all 36 claims in `manuscript/evidence_ledger.csv` are honestly stamped `verified_report_and_code`. Running the two shipped scripts on the desktop upgrades them to raw-artifact SHA-256 verified:

1. `python manuscript/scripts/audit_desktop_raw.py --out manuscript/desktop_raw_audit.json` — hashes raw JSON outputs, verifies exact per-instance action counts (`14/41`), reconciles the AntMoving 174-image archive difference, and verifies BDD100K `fe189115` overlap.
2. `python manuscript/scripts/render_fig2a_desktop.py` — replaces the Fig. 2(a) schematic panel with a deterministically chosen median-area AntMoving `val` sample visually separating GT boxes from predicted detections (zero fabricated imagery).
