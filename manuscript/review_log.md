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

## 6. Round-5 RTX 4090 Desktop Evidence-Closure Verification (100% Completed)

All five zero-retraining desktop evidence-closure runs executed cleanly on the user's NVIDIA RTX 4090 workstation (`PC-20260713XXQG`), copied to `manuscript/data/` and `manuscript/figures/`, and integrated end-to-end into `main.pdf`, `supplement.pdf`, and `evidence_ledger.csv`:

| Desktop Verification Run | Artifact | Verified Outcome |
|---|---|---|
| **1. Strict raw-artifact audit** (`audit_desktop_raw.py --strict`) | `manuscript/data/desktop_raw_audit.json` | **`21/21` artifacts present, `PASS=144, FAIL=0, MISSING=0`**. Verified exact Stage-1/Stage-2 split (`14` active / `24` Stage-1 / `3` Stage-2 on Blind 41), `100%` Stage-1 precision (`26/26`), Safe-Oracle safe-subset regret (`0.485 / 0.795 pp`), `phys_only_a025` (`0/62` neg, `0/62` viol), post-hoc simple proxy baselines, AntMoving `172 weak_edge + 2 invalid` exclusions, and BDD100K `fe189115` (`id_test` only, 4 frames). Upgraded C29–C36 in `evidence_ledger.csv` to `verified_raw_artifacts`. |
| **2. Real Fig. 2(a) & vertical-stack Fig. 2** (`render_fig2a_desktop.py` + `generate_figures.py --submission-mode`) | `manuscript/figures/fig2a_real_panel.png`, `fig2a_provenance.json`, `fig2_color_counterfactuals.{pdf,svg,png}` | Deterministic median-area `bear_white` `val` sample (`multi_v2_0340.jpg`, `1,080 px^2` over 162 candidates) via exact `intervene_ctrl`: `none` (`0.66`), `bg_gray`/`bg_gray_soft` (`0` preds), `bg_gray_dilate` (`0.54` rescue), `gray_random_boxes` (`0.68` + spurious `0.34`). Full-width 2-row Fig. 2 visually verified. |
| **3. RTX 4090 runtime & per-stage peak VRAM** (`benchmark_pofa_runtime_desktop.py --require-cuda`) | `manuscript/data/desktop_runtime_profile.json` | BDD100K $R=640$ (`pre640_none_s42`, batch 32): offline `10.221 s` (`1,380.1 MB`); Stage-1 early exit **`0.031 s`** (`1,368.3 MB`); full Stage-1+2 **`1.371 s`** (`1,368.3 MB`); fixed $N=64$ `0.063 s` (`1,373.4 MB`); post-adapt single-frame `4.211 ms` raw / `4.623 ms` fwd+NMS (`48.4 MB`). |
| **4. BDD100K Suite C 2,000-rep paired group bootstrap** (`exp5_bdd_source_bootstrap.py`) | `manuscript/data/bdd_suite_c_bootstrap_2000.json` | Shared `id_test` (`5,258` imgs, `3,451` groups; max parity error vs. `pycocotools.COCOeval` $= 5.55\times 10^{-17}$): `POFA-v1 − phys_only_a050` source AP = **`+0.3643 pp`, 95% CI `[+0.3344, +0.4038] pp`, `0/2,000` sign reversals** (`74.9%` relative reduction); vs. `phys_only_a025` `+0.0057 pp [-0.0058, +0.0182]`. |
| **5. Fair-protocol external DUA ($N=64$, CVPR 2022)** (`exp5_dua_baseline.py --suites A,B,C,D`) | `manuscript/data/exp5_dua_baseline_results.json` | All 62 instances (`mom_init=0.1`, `decay=0.94`, `min_mom=0.005`, bs$=4$, all BN layers; `0.163 s` mean adapt): Dev 21 `+0.973 / -1.350 / wc -1.936` (`9/21` neg, `13` viol); Blind 41 `+1.715 / -1.839 / wc -0.865` (`10/41` neg, `25` viol; `19/62` neg & `38/62` viol total). |
| **6. Institutional contact & submission hygiene** | `assemble_manuscript.py`, `submission_guide_ivc.md` | Confirmed official institutional email `302025510036@zjut.edu.cn` embedded in `\ead{...}` and submission guide; zero placeholder strings remain. |

---

## 7. Round-6 Pre-Submission Quality Control (Post-`bb2a624` Audit Fixes)

| Finding | Fix Applied & Verified |
|---|---|
| **P0: BDD100K split audit compared namespaced `group_id` instead of raw 8-hex `prefix`**, causing contradictory wording in Sec. 3.1 / Table 1 | Fixed `audit_bdd_all_splits_overlap` in `audit_desktop_raw.py` to extract raw `prefix` via `_extract_bdd_raw_prefix`, separately verify cross-split `image_id`, namespaced `group_id`, train/val/calib raw-prefix disjointness, train/calib-vs-eval raw-prefix disjointness, and transparently disclose official `id_test`/`venue_night` shared raw prefixes (`209`). Added exact adversarial regression test (`train/abcd1234` vs `val/daytime/abcd1234` → `FAIL`; `val/daytime/efgh5678` vs `val/night/efgh5678` → counted) in `test_manuscript_audit.py`. Corrected Sec. 3.1, Table 1, and Supplement S4.4 using `prepare_bdd100k.py`'s full-dataset audit (`fe189115` sole official train/val overlap; appears strictly in `id_test`, 4 frames, zero train/val/calib leakage). |
| **P1: Audit scope clarity & unified closure verification** | Explicitly distinguished the `144` prior raw-artifact checks (`desktop_raw_audit.json`) from the newly added DUA-N64, BDD bootstrap, RTX 4090 runtime, and Fig. 2(a) artifacts; added `audit_desktop_raw.py --verify-closure` (`PASS=18, FAIL=0, MISSING=0`) covering SHA-256 and numerical invariants of all 5 desktop closure artifacts locally. |
| **P1: Re-centered scientific framing, Abstract denominators & YOLOv8n `phys_only_a025` precision** | Fixed Abstract to separate 21 dev vs. 41 extension denominators cleanly ($\le 250$ words); fixed YOLOv8n `phys_only_a025` (`+2.823 / -0.145 pp`) distinct from `n64_a025` (`+2.863 / -0.165 pp`); documented that 100% of POFA-v1's net Stage-2 extension gain over `phys_only_a025` (`+0.095 pp` mean) originates from private AntMoving YOLOv8n (`+0.951 pp`), vs. `0.000` TiROD and `-0.036 pp` BDD100K; added Safe-Oracle `21/27` (`77.8%`) missed-opportunity rate, `51.0%` (`48.6%` blind) recall, and per-suite regret (TiROD `1.842 pp`, `11/12` missed); changed BDD `POFA − phys_only_a025` CI phrasing to "no reliable additional source-protection advantage detected". |
| **P1: `DUA-N64`, Runtime forward-pass/extrapolation & Bootstrap cache provenance** | Standardized `DUA-N64` naming and cleaned `exp5_dua_baseline.py` docstring (explicitly noting 16 raw batches of 4, no per-sample TTA aug., and one-step initial-momentum offset); added real forward-pass pre-hook counting `A` vs `B` in `benchmark_pofa_runtime_desktop.py`, scoped `31 ms`/`1.37 s` strictly to single BDD100K checkpoint (`pre640_none_s42`) with illustrative `~0.59 s` rate-weighted estimate, and stated "no additional architectural operations/parameters" for steady-state inference; added SHA-256 provenance sidecar validation to `exp5_bdd_source_bootstrap.py` `.npz` cache. |
| **P1: Fig. 8 readability & `phys_only_a025` per-suite contrast** | Zoomed Panels (a)–(b) onto the primary risk–gain comparison (off-scale `n64_std_bn` noted cleanly, eliminating long crossing leader lines) and upgraded Panel (c) to directly plot `phys_only_a025`, `POFA-v1`, `phys_only_a050`, and `DUA-N64` across all three extension suites. |

---

## 8. Round-7 Pre-Submission Delivery & Production-Pipeline Fixes (Post-`63d6c0c` Audit)

| Finding | Fix Applied & Verified |
|---|---|
| **P0-1: Page 14 of `main.pdf` truncated Section 7.2 Safe-Oracle paragraph via unescaped `%` in `**\`100\%$...**`; Section 5 left residual `**stop ...**`** | Fixed `sec7_eval.md` (`$100\%$ precision`, `$51.0\%$`, `$48.6\%$`), upgraded `assemble_manuscript.py` bold regex (`\*\*(.+?)\*\*` supporting nested `*italic*`), added a fail-fast post-assembly LaTeX integrity guard rejecting any residual `**`, backtick, or unescaped `%`, AND added automated compiled `main.pdf` text extraction verification (`CLOSURE_MAINPDF_NO_MD` + 8 mandatory key-phrase checks). Visually re-verified Page 10 & Page 14 of `main.pdf`. |
| **P0-2: BDD100K raw-prefix audit had silent-skip paths (missing eval splits / forged `prefix` column); `desktop_raw_audit.json` predated v4 fix** | Hardened `audit_bdd_all_splits_overlap` (v4) to require all 6 canonical splits, validate 8-hex prefix format, enforce strict cross-field consistency across `prefix`/`image_id`/`group_id`, and union all parsed prefix candidates so forged columns can never mask overlap. Added both counterexamples to `test_manuscript_audit.py`. Explicitly flagged v3 `desktop_raw_audit.json` via `--verify-closure` warning (4-second desktop CPU refresh next time workstation powers on). |
| **P1-1: `exp5_bdd_source_bootstrap.py` provenance check was unreachable for existing caches and referenced undefined `args.protocol_seed`** | Refactored into testable `build_pred_provenance` & `is_pred_cache_valid` called BEFORE `if not missing_jobs: continue`, using actual `protocol_seed`, `ckpt_sha256`, `split_sha256`, `exp5_sha256`, and `eval_ids_sha256`. Added stale-cache regression test in `test_manuscript_audit.py`. |
| **P1-2: Deep pre-submission quality gate (`--verify-closure`) & wording polish** | Deepened `--verify-closure` to re-aggregate all 62 raw `DUA-N64` instances from scratch, check all reported BDD Bootstrap CIs/reversals, cross-check frozen `manuscript/data/closure_checksums.json` SHA-256 digests, and verify extracted `main.pdf` text completeness. Updated "downgrades step size" → "selects a more conservative candidate action or abstains" in Sec. 7.2 & Supplement S4.4. |

---

## 9. Round-8 Cross-Platform Verification & Final Editorial Polish (Post-`9b1324f`)

- **Cross-platform LF-canonical SHA-256:** Upgraded `audit_desktop_raw.py` (`sha256_canonical`, `--update-checksums`) to normalize text/JSON line endings to LF (matching `.gitattributes` `eol=lf`) while hashing binary artifacts verbatim, eliminating Windows/Linux checksum drift.
- **PDF regex & KeyError fixes:** Replaced brittle literal `"100% precision"` matching with optional-whitespace regexes (`r"100\s*%\s*precision"`, etc.), enforced `MISSING` when no PDF extractor exists under `--require-v4`, and fixed `format_failed_checks` to read `formula`/`computed`/`paper_value` (eliminating `KeyError: 'expression'`).
- **BDD100K locked-split count & Bootstrap cache integrity:** Locked all 6 BDD100K split row counts (`22,700` total), intra-split uniqueness, `209` disclosed day/night shared prefixes, and `fe189115 == {"id_test": 4}` in `audit_bdd_all_splits_overlap`; added atomic write + `.npz` SHA-256 + `(N, 7)` `dets` validation in `exp5_bdd_source_bootstrap.py`.
- **Editorial tightening:** Trimmed Abstract to ~215 words (moving GPU latencies to Intro/Sec. 6.3) and scoped the Conclusion's strict-subset statement explicitly to the evaluated benchmarks and pool $\mathcal{A}_5$.
- **Remaining desktop CPU refresh (4 s, next power-on):** `git pull && .venv\Scripts\python.exe manuscript/scripts/audit_desktop_raw.py --strict --out manuscript/data/desktop_raw_audit.json && .venv\Scripts\python.exe manuscript/scripts/audit_desktop_raw.py --update-checksums --verify-closure --require-v4`.

---

## 10. Round-9 IVC Editorial Revision, Word-Count Compliance & Graphical Abstract

- **IVC Word-Count Window (`4,500–7,500` words):** Compressed prose cleanly from ~8,340 words to inside IVC's official `4,500–7,500`-word window while keeping Section 6's complete mathematical specification, thresholds, low-support fallback, and Algorithm 1 verbatim.
- **Reader-First Journal Prose & Unified Academic Naming:** Replaced raw code-key names (`phys_only_a025`, `n64_a025`, `out_only_uncond`, etc.) and internal project labels (`Gate 0`, `P0`, `Exp 1–5`, script filenames, stale header comments) in main prose with clean typographic names (`PhysGate-0.25`, `PhysGate-0.50`, `OutputOnly`, `Fixed-0.25`, `DUA-N64`, etc.), documented in Supplement S0 (`Code-Key Traceability Map`) for 100% repo traceability. Converted Section 7.2 & 8.3 bullet walls into flowing journal paragraphs, separated `8. Discussion` and `9. Conclusion`, and standardized bold vector/matrix mathematical notation.
- **IVC Submission Deliverables:** Generated mandatory landscape Graphical Abstract (`manuscript/figures/graphical_abstract.{png,pdf}`, `2656×1062 px`, 300 DPI, grounded in real extension risk--gain data), created `manuscript/figure_alt_texts.md` (short descriptions $\le 200$ chars), and updated the Elsevier generative-AI disclosure to accurately reflect full AI/agent participation under author review and responsibility.


---

## 11. Round-10 Stage-5 Pre-Submission Polish (Float Layout, Formal Math Algorithm 1, Visual Graphical Abstract & Scientific Depth)

- **Abstract & Introduction:** Rewrote Abstract to `197` words using a five-layer scientific-discovery arc (removing shorthand metric bundles and dense table summaries) and consolidated Section 1 by merging the research questions into a single narrative transition above one non-redundant list of three contributions.
- **Related Work, Protocol & Causal Precision (Sections 2–5):** Reorganized Section 2.2 by structural TTA assumptions; moved fine-grained split/tensor audit details (`fe189115`, `448/499` COCO tensor loading counts, quarantined frame counts) from Section 3 into Supplement S1.4; softened overstated causal phrases in Sections 4–5 (resolution ceiling $R=320$, feathered-mask boundary confound, unlabeled count-expansion proxy, 5-axis vs. 3-axis parameterization boundary, and non-exclusive Section 5 pivot).
- **Formal Math Algorithm 1 & Controlled Float Layout:** Replaced verbatim ASCII Algorithm 1 with a formal `booktabs` mathematical pseudocode float matching Section 6 symbols; added `placeins` and interleaved float emission near first mentions so Algorithm 1 sits cleanly inside Section 6, Table 4 and Fig. 8 appear inside Section 7, and zero floats drift into References.
- **Evaluation, Discussion & Conclusion (Sections 7–9):** Restructured Section 7.2 around three core empirical findings and the 4-way extension decision breakdown (`12` captured safe gains / `2` YOLOv8n violations / `21` missed safe opportunities / `6` correct abstentions); deepened Section 8 Discussion into mechanistic identifiability-vs.-utility and deployment-value-vs.-mean-AP analyses with four explicit measurement caveats and unambiguous violation attribution (`1` YOLO11n dev, `2` YOLOv8n ext); anchored Section 9 Conclusion on treating adaptation as a decision under uncertainty.
- **Visual Graphical Abstract:** Redesigned `manuscript/figures/graphical_abstract.{png,pdf}` into a 3-panel visual composition embedding real robotic counterfactual frames (`fig2a_real_panel.png`), a compact 2-stage flow diagram + 4-way Safe-Oracle horizontal bar (`12/2/21/6`), and the real 41-instance extension risk–gain frontier; updated `manuscript/figure_alt_texts.md`.


---

## 12. Round-11 Visual Conceptual & Architectural Schematics Upgrade (Figs. 1, 5 & 8)

- **Redesigned Fig. 1 (`fig1_overview`):** Replaced text-bullet boxes with a white-box frozen single-stage detector architecture map (`model.0.bn` Observe; `model.1.bn`/`model.2.cv1.bn` Observe+Adapt; 70 locked deeper BN layers; Pre-NMS raw head; Threshold+NMS funnel) directly connected to visual mechanism insets for Pre-NMS failure decoupling (localization collapse vs. class-score suppression), Fisher subspace overlap ($\theta_{\min}=14^\circ\text{--}25^\circ$), and selective normalization.
- **New Fig. 5 (`fig5_geometry_concept`):** Added a dedicated three-panel geometric schematic in Section 5 illustrating (a) Fisher-whitened photometric vs. luminance-matched nuisance subspace overlap ($\theta_{\min}$), (b) orthogonal vs. oblique deconfounding projection ($\mathbf{M}_B = \mathbf{I} - \mathbf{Q}_B\mathbf{Q}_B^\top$) with $N=32$ finite-sample noise amplification motivating $\lambda_{\mathrm{rel}}=0.05$, and (c) label-free cross-layer LOLO consistency separating aligned photometric shifts ($\cos\approx 0.96$) from confounded nights ($\cos\approx 0.35$). Renumbered downstream figures cleanly (`Figs. 6–9`) across Sections 5–7, captions, and `figure_alt_texts.md`.
- **Redesigned Fig. 8 (`fig7_pofa_pipeline`):** Replaced text-heavy boxes with a visual system architecture showing BN sites, stacked-frame disjoint unlabeled inputs, three red/green threshold gauge bars for Stage 1, five color-coded candidate action cards ($\mathcal{A}_5$), a visual unlabeled box-matching schematic illustrating unmatched $s_a\leftarrow 0.0$ bias elimination, three feasibility guard pills, and the constrained argmax selector with Stage-2 fallback.
- **Verified Layout & Closure:** Compiled cleanly at 18 pages (0 LaTeX errors, 0 overfull `\hbox`, zero float drift into References), visually verified across Pages 8–18 and all 3 PNG schematics, `audit_desktop_raw.py --verify-closure` `PASS=64, FAIL=0, MISSING=0`, and all unit tests passing.


---

## 13. Round-12 Final Bibliographic & Scientific-Precision Lock (Pre-Submission)

- **Direct-Peer Literature Alignment:** Added Doan et al. (`CVIU 2024`, DOI `10.1016/j.cviu.2023.103885`) to `references.bib`, Section 2.3, and Section 8.2, explicitly distinguishing *domain-gap triggering* for multi-thousand-iteration continual retraining from *intervention-reliability gating* for frozen-weight, small-budget one-shot BN updates.
- **Nine Scientific Wording Precision Fixes:** Updated Abstract (`225` words: `62 correlated model--target evaluations`, empirical `observes no target-domain AP regressions`, plus concise extension gain/coverage/opportunity numbers `+0.62 pp`, `34.1%` active, `2/41` violations, `21/27` missed safe opportunities); scoped Section 7.2 unconditional negative transfer strictly to tested rules and changed CI-spanning-zero phrasing to `no reliable aggregate BDD100K source-protection advantage is detected`; framed Section 8.1 background-elevation and cross-channel covariance mechanisms explicitly as plausible hypotheses consistent with the diagnostic evidence rather than directly proven filter/TP-FP mechanisms; corrected Section 8.2 source degradation wording to static daytime source splits.
- **Float Density Polish:** Capped `\setcounter{totalnumber}{2}` in `assemble_manuscript.py` so no page stacks three full-width floats together (separating Fig. 4, Table 3, and Fig. 5 cleanly).


---

## 14. Round-13 Information-Organization & Precision Lock (ICLR NLA Structural Comparison)

- **P0 Precision Fixes:** Resolved Fig. 9 Panel (c) & caption scope ambiguity (`+0.095 pp` mean across all 41 extension evaluations vs. `+0.951 pp` subset mean on the 5 AntMoving YOLOv8n evaluations); split TiROD negative transfer (`-5.80 pp`) from BDD100K night raw-score-lift vs. post-NMS AP loss (`-0.37 pp`) in the Abstract (`214` words) and attributed `0/62` zero target regressions to photometric gating shared by PhysGate-0.25 and POFA-v1.
- **Problem-Driven Fig. 1 & Hook-First Intro:** Redesigned Fig. 1 (`fig1_overview`) into a three-panel real-data empirical paradox teaser (AntMoving `+12.36 / -38.25 pp`, TiROD `-5.80 / -3.22 pp`, BDD100K night `↑ +3.7%` raw score `≠ ↓ -0.37 pp` AP) paired with the frozen-detector locus and scientific pivot; brought this concrete paradox directly into Section 1 paragraph 3 (`462` words).
- **Unified Section 5.3 & Formal Efficiency/Tiered Results Tables:** Unified Section 5.3's four structured-operator falsifications under a single scientific question; extracted RTX 4090 offline/online/inference measurements into a dedicated **Table 4** (`table_runtime.tex`) in Section 6.3; tiered **Table 5** (`table4_pofa.tex`) into a 6-row *Primary Risk--Gain Frontier* block above secondary ablations/controls; trimmed body prose by ~5.7% to `6,851` words (18 pages, 0 LaTeX errors, 0 overfull `\hbox`, `PASS=64, FAIL=0, MISSING=0`).


---

## 15. Final Pre-Freeze Precision Calibration (Submission Ready)

- Applied five final micro-calibrations before freezing main text for IVC submission: (1) Abstract phrasing `using limited unlabeled target data`; (2) Intro phrasing `the same type of early-BN intervention`; (3) Section 6.3 explicit disclosure that `≈ 590 ms` combines representative BDD100K timings with the overall 24/41 extension early-exit rate rather than timing all 41 evaluations; (4) split Section 7.2 Finding 2 into two lighter paragraphs trimming repeated Table 5 numbers; (5) calibrated Fig. 7 caption & alt text to explicitly name each operator's exact strong comparator (matched scalar, standard BN, global moments, inverted weights).
