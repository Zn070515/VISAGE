#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble `manuscript/main.tex` deterministically from `manuscript/sections/sec*.md`,
`manuscript/tables/table*.tex`, `manuscript/figures/fig*.pdf`, and `manuscript/references.bib`,
and print per-section IVC prose word counts.
"""
from __future__ import annotations
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEC_DIR = os.path.join(ROOT, "manuscript", "sections")
OUT_TEX = os.path.join(ROOT, "manuscript", "main.tex")


ALGORITHM_1_TEX = r"""
\begin{figure*}[!t]
\centering
\begin{minipage}{0.96\textwidth}
\footnotesize
\renewcommand{\arraystretch}{1.14}
\begin{tabular}{@{}p{\textwidth}@{}}
\toprule
\textbf{Algorithm 1.} Frozen POFA-v1 (short-circuiting one-shot deployment procedure). \\
\midrule
\textbf{Input:} Frozen detector $f_\theta$ with checkpoint BN state $\mathbf{s}_{\mathrm{ckpt}}$; offline source $(\mathbf{s}_{\mathrm{src}}, \mathbf{W})$, Jacobians $(\mathbf{A}, \mathbf{A}_3)$, luminance-matched nuisance basis $\mathbf{Q}_B$ ($N_{\mathrm{ref}}=192$); unlabeled target calibration $\mathbf{x}_t^{\mathrm{cal}}$ ($N_{\mathrm{cal}}=32$), disjoint target feedback $\mathbf{x}_t^{\mathrm{fb}}$ ($N_{\mathrm{fb}}=32$), and unlabeled source feedback $\mathbf{x}_s^{\mathrm{fb}}$ ($N_{\mathrm{sfb}}=32$). \\
\textbf{Output:} Selected action $a^*\in\mathcal{A}_5$ and updated BN buffers (or restored $\mathbf{s}_{\mathrm{ckpt}}$ if $a^*=\mathrm{Keep}$). \\[2pt]
\textbf{1:} Restore $\mathbf{s}_{\mathrm{ckpt}}$; measure exact $\mathbf{s}_{\mathrm{tgt}}$ on $\mathbf{x}_t^{\mathrm{cal}}$; set $\mathbf{d}_{\mathrm{pool}}=\mathbf{s}_{\mathrm{tgt}}-\mathbf{s}_{\mathrm{src}}$ and $\mathbf{d}_{\mathrm{ckpt}}=\mathbf{s}_{\mathrm{tgt}}-\mathbf{s}_{\mathrm{ckpt}}$. \\
\textbf{2:} Compute 5-axis $\mathrm{LOLO\_cos}(\ell)$ over $\mathcal{L}_{\mathrm{obs}}$, signed $\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}}$, and 3-axis oblique $\hat{\mathbf{u}}_{3,\mathrm{obl}}$; round to 4 decimals. \\
\textbf{3:} \textbf{if} $\min_{\ell\in\mathcal{L}_{\mathrm{obs}}}\mathrm{LOLO\_cos}(\ell) < 0.45$ \textbf{or} $\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}} > 0.10$ \textbf{or} $|\hat{u}_{\mathrm{exp}}| < 0.05$ \textbf{then} \\
\hspace*{1.8em}\textbf{return} $\mathrm{Keep}$ \hfill $\triangleright$ \textit{Stage-1 early exit ($\mathbf{s}_{\mathrm{ckpt}}$ restored; 32 forward passes)} \\
\textbf{4:} Construct candidate deltas $\Delta\mathbf{s}(a)$ for $a\in\mathcal{A}_5=\{\mathrm{Keep},\,\mathrm{Interp\text{-}0.25},\,\mathrm{Interp\text{-}0.50},\,\mathrm{SeqBN},\,\mathrm{PRBN\text{-}3ax}\}$ over $\mathcal{L}_{\mathrm{act}}=\{\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$ in log-variance coordinates (dual-layer $\mathrm{PRBN\text{-}3ax}$ uncapped). \\
\textbf{5:} Compute baseline detections $\mathcal{D}_0(\mathbf{x}_t^{\mathrm{fb}})$ and $\mathcal{D}_0(\mathbf{x}_s^{\mathrm{fb}})$; initialize feasible set $\mathcal{F}\leftarrow\{\mathrm{Keep}\}$. \\
\textbf{6:} \textbf{for each} $a\in\mathcal{A}_5\setminus\{\mathrm{Keep}\}$ \textbf{do} \\
\hspace*{1.8em}Restore $\mathbf{s}_{\mathrm{ckpt}}$; apply $\Delta\mathbf{s}(a)$; run inference on $\mathbf{x}_t^{\mathrm{fb}}$ and $\mathbf{x}_s^{\mathrm{fb}}$; compute rounded $(R_{\mathrm{tgt}},\, R_{\mathrm{src}},\, C_{0.05},\, \Delta s_{\mathrm{unc}},\, \|\Delta\mathbf{s}(a)\|_F)$. \\
\hspace*{1.8em}\textbf{if} $R_{\mathrm{tgt}}(a)\ge 0.80$ \textbf{and} $R_{\mathrm{src}}(a)\ge 0.92$ \textbf{and} $C_{0.05}(a)\le 1.35$ \textbf{then} $\mathcal{F}\leftarrow\mathcal{F}\cup\{a\}$. \\
\textbf{7:} Select $a^* = \arg\max_{a\in\mathcal{F}}\big(\Delta s_{\mathrm{unc}}(a),\; -\|\Delta\mathbf{s}(a)\|_F\big)$. \\
\textbf{8:} Restore $\mathbf{s}_{\mathrm{ckpt}}$; apply $\Delta\mathbf{s}(a^*)$; \textbf{return} $a^*$. \\
\bottomrule
\end{tabular}
\end{minipage}
\end{figure*}
"""


def count_ivc_prose_words(md_text: str) -> int:
    """Estimate IVC body prose word count (excluding algorithm blocks, display math, and citations)."""
    t = re.sub(r"```.*?```", " ", md_text, flags=re.S)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"\$\$.*?\$\$", " ", t, flags=re.S)
    t = re.sub(r"\\cite\{[^}]+\}", " ", t)
    t = re.sub(r"^##+\s+.*$", " ", t, flags=re.M)
    t = re.sub(r"^\*\*Keywords:\*\*.*$", " ", t, flags=re.M)
    t = re.sub(r"[#*`_]", " ", t)
    return len(t.split())


def _escape_code_text(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}")
             .replace("_", r"\_")
             .replace("%", r"\%")
             .replace("&", r"\&")
             .replace("#", r"\#")
             .replace("$", r"\$")
             .replace("−", "-")
             .replace("≥", ">=")
             .replace("≤", "<=")
             .replace("τ", "tau")
             .replace("×", "x")
             .replace("–", "--"))


def md_inline_to_latex(line: str) -> str:
    # Protect math spans ($...$ and $$...$$) and \cite{...}
    tokens = []
    def _save(m):
        tokens.append(m.group(0))
        return f"@@TOK{len(tokens)-1}@@"

    s = re.sub(r"\$\$.*?\$\$", _save, line)
    s = re.sub(r"\$(?:[^$\\]|\\.)+\$", _save, s)
    s = re.sub(r"\\cite\{[^}]+\}", _save, s)

    # Inline code `...` -> \texttt{...}
    def _code(m):
        tokens.append(r"\texttt{" + _escape_code_text(m.group(1)) + "}")
        return f"@@TOK{len(tokens)-1}@@"
    s = re.sub(r"`([^`]+)`", _code, s)

    # Escape special LaTeX chars in plain prose
    s = s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    s = s.replace("—", "---").replace("–", "--").replace("−", "$-$").replace("×", r"$\times$")
    s = s.replace("≥", r"$\ge$").replace("≤", r"$\le$").replace("≠", r"$\neq$")
    s = s.replace("±", r"$\pm$").replace("→", r"$\to$").replace("°", r"$^\circ$")

    # Bold **...** (allowing nested *italic* inside) and italic *...*
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\textit{\1}", s)

    # Restore protected tokens
    for i, tok in enumerate(tokens):
        s = s.replace(f"@@TOK{i}@@", tok)
    return s


def md_section_to_latex(md_text: str, float_injections: dict[str, str] | None = None) -> str:
    """Convert a Markdown section to LaTeX, optionally injecting floats right after matching heading substrings."""
    lines = md_text.splitlines()
    out = []
    in_ul = False
    in_ol = False
    in_code = False
    code_buf = []
    in_disp_math = False
    inject = float_injections or {}

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append(r"\end{itemize}")
            in_ul = False
        if in_ol:
            out.append(r"\end{enumerate}")
            in_ol = False

    for raw in lines:
        line = raw.rstrip()
        if line.strip() == "<!-- ALGORITHM_1 -->":
            close_lists()
            out.append(ALGORITHM_1_TEX)
            continue

        if line.startswith("```"):
            if not in_code:
                close_lists()
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append(r"\begin{figure*}[!t]")
                out.append(r"\centering")
                out.append(r"\begin{minipage}{0.96\textwidth}")
                out.append(r"\hrule\vspace{3pt}\footnotesize")
                out.append(r"\begin{verbatim}")
                out.extend(code_buf)
                out.append(r"\end{verbatim}")
                out.append(r"\vspace{-4pt}\hrule")
                out.append(r"\end{minipage}")
                out.append(r"\end{figure*}")
            continue
        if in_code:
            code_buf.append(line)
            continue

        if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            close_lists()
            out.append(r"\[" + line[2:-2].strip() + r"\]")
            continue
        if line.strip() == "$$":
            close_lists()
            out.append(r"\[" if not in_disp_math else r"\]")
            in_disp_math = not in_disp_math
            continue
        if in_disp_math:
            out.append(line)
            continue

        if not line.strip():
            close_lists()
            out.append("")
            continue

        m_h2 = re.match(r"^##\s+(?:\d+\.\s+)?(.+)$", line)
        m_h3 = re.match(r"^###\s+(?:\d+\.\d+\s+)?(.+)$", line)
        if m_h2:
            close_lists()
            title = md_inline_to_latex(m_h2.group(1).strip())
            out.append(rf"\section{{{title}}}")
            for key, flt in inject.items():
                if key in line:
                    out.append(flt)
            continue
        if m_h3:
            close_lists()
            title = md_inline_to_latex(m_h3.group(1).strip())
            out.append(rf"\subsection{{{title}}}")
            for key, flt in inject.items():
                if key in line:
                    out.append(flt)
            continue

        m_ul = re.match(r"^\*\s+(.+)$", line)
        m_ol = re.match(r"^\d+\.\s+(.+)$", line)
        if m_ul:
            if in_ol:
                out.append(r"\end{enumerate}"); in_ol = False
            if not in_ul:
                out.append(r"\begin{itemize}"); in_ul = True
            out.append(r"\item " + md_inline_to_latex(m_ul.group(1)))
            continue
        if m_ol:
            if in_ul:
                out.append(r"\end{itemize}"); in_ul = False
            if not in_ol:
                out.append(r"\begin{enumerate}"); in_ol = True
            out.append(r"\item " + md_inline_to_latex(m_ol.group(1)))
            continue

        close_lists()
        out.append(md_inline_to_latex(line))

    close_lists()
    return "\n".join(out)


def figure_block(stem: str, label: str, caption: str, width: str = r"\textwidth") -> str:
    return rf"""
\begin{{figure*}}[!t]
\centering
\includegraphics[width={width}]{{figures/{stem}.pdf}}
\caption{{{caption}}}
\label{{{label}}}
\end{{figure*}}
"""


def main():
    sec_files = [
        ("Abstract", "sec0_abstract.md", 210),
        ("1 Introduction", "sec1_intro.md", 550),
        ("2 Related Work", "sec2_related.md", 520),
        ("3 Protocol", "sec3_protocol.md", 750),
        ("4 Anatomy", "sec4_diagnosis.md", 980),
        ("5 Identifiability", "sec5_identifiability.md", 980),
        ("6 POFA-v1", "sec6_method.md", 860),
        ("7 Evaluation", "sec7_eval.md", 1020),
        ("8 Discussion", "sec8_discussion.md", 600),
        ("9 Conclusion", "sec9_conclusion.md", 160),
    ]

    raw = {}
    body_words = 0
    abs_words = 0
    print("=== IVC Prose Word-Count Audit (Target: 4,500–7,500 body; 190–220 Abstract) ===")
    for name, fn, target in sec_files:
        txt = open(os.path.join(SEC_DIR, fn), "r", encoding="utf-8").read()
        raw[fn] = txt
        w = count_ivc_prose_words(txt)
        if fn == "sec0_abstract.md":
            abs_words = w
        else:
            body_words += w
        print(f"  {name:18s}: {w:5d} words  (target ~{target})")
    print(f"  {'TOTAL BODY (S1-9)':18s}: {body_words:5d} words  (IVC window: 4500-7500)")
    print(f"  {'TOTAL INCL. ABS':18s}: {body_words + abs_words:5d} words")

    # Extract abstract paragraph & keywords
    abs_lines = [l for l in raw["sec0_abstract.md"].splitlines() if l.strip() and not l.startswith("##")]
    kw_line = ""
    abs_body = []
    for l in abs_lines:
        if l.startswith("**Keywords:**"):
            kw_line = l.replace("**Keywords:**", "").strip()
        else:
            abs_body.append(l)
    abstract_tex = md_inline_to_latex(" ".join(abs_body))
    kw_parts = [md_inline_to_latex(k.strip()) for k in kw_line.split(";") if k.strip()]
    kw_tex = " \\sep ".join(kw_parts)

    fig1 = figure_block("fig1_overview", "fig:overview",
                        "Empirical adaptation paradox motivating VISAGE (verified Table~3 measurements, with each BN protocol labeled explicitly). (a)~On AntMoving, scratch early-BN recalibration (\\texttt{model.0--4}) lifts target AP ($+12.36$\\,pp) while collapsing source AP ($-38.25$\\,pp). (b)~On TiROD high-illumination Domain~5 (5-fold OOF), early and single-layer BN trigger negative transfer across all 5/5 seeds ($-5.80$ and $-3.22$\\,pp; \\texttt{bucket} $21.4\\%\\to 6.1\\%$). (c)~On BDD100K night scenes, full single-layer \\texttt{model.1.bn} recalibration raises raw pre-NMS scores ($0.314\\to 0.326$) yet lowers post-NMS AP ($-0.37$\\,pp, 95\\% CI $[-0.62,-0.13]$). Bottom: frozen-detector intervention locus and scientific pivot toward selective adaptation.")
    fig2 = figure_block("fig2_color_counterfactuals", "fig:color_cf",
                        "Local chromatic context dependence on AntMoving validation (849 images, scratch full-RGB seed~42). (a)~Representative median-area \\texttt{bear\\_white} validation sample (\\texttt{multi\\_v2\\_0340.jpg}, $1{,}080\\,\\mathrm{px}^2$ ground-truth box over 162 candidates) under pre-letterbox counterfactual masks (dashed green: ground truth; solid orange: \\texttt{bear\\_white} predictions at $\\mathrm{conf}\\ge 0.25$): desaturating only the background (\\texttt{bg\\_gray}, \\texttt{bg\\_gray\\_soft}) eliminates detection, retaining a 25\\%-dilated RGB ring (\\texttt{bg\\_gray\\_dilate}) rescues it (0.54), and random non-target gray patches (\\texttt{gray\\_random\\_boxes}) preserve the true bear (0.68) while triggering a spurious 0.34 detection on a gray-on-blue patch. (b)~Dataset-level \\texttt{bear\\_white} and overall $\\mathrm{AP}_{50:95}$ across all eight deterministic color interventions.")
    fig3 = figure_block("fig3_prenms", "fig:prenms",
                        "Pre-NMS raw detection-head diagnostics before confidence thresholding and NMS. (a)~AntMoving \\texttt{bear\\_white} raw coverage (\\texttt{raw IoU$\\ge$0.5}) vs.\\ unconditional joint coverage (\\texttt{IoU$\\ge$0.5} and $s\\ge 0.25$) across 5 seeds, keeping full-1{,}124 and fixed-606 subsets separate. (b)~Conditional target-class score median $\\mathrm{score}_{\\mathrm{med}}$ on a log scale, illustrating $\\sim 40\\times$ recovery after single-layer \\texttt{model.1.bn} recalibration ($N=128$, $\\alpha=1.0$). (c)~BDD100K $R=640$ (3 seeds, all classes) replicating class-score suppression and raw-head BN lift.")
    fig4 = figure_block("fig4_bn_cross_domain", "fig:bn_cost",
                        "Cross-domain costs and label-free signatures of unconditional early-BN adaptation. (a)~Target vs.\\ source $\\Delta\\mathrm{AP}_{50:95}$ across AntMoving, TiROD~640 OOF, and BDD100K~640 (off-scale extreme points noted explicitly). (b)~Disjoint unlabeled safety observables ($N_{\\mathrm{cal}}=32$, $N_{\\mathrm{obs}}=224$, 3 seeds) separating positive, mixed/neutral, and variance-exploding negative regimes. (c)~Separate $N=32/224$ BDD100K night unlabeled detection-count expansion ratios.")
    fig5_concept = figure_block("fig5_geometry_concept", "fig:geometry_concept",
                        "Conceptual geometric mechanism of Section~5 in Fisher-whitened early-BN coordinates. (a)~Narrow principal angle $\\theta_{\\min}(\\mathbf{A}_w,\\mathbf{B})=14.1^\\circ$--$25.5^\\circ$ between photometric responses $\\mathcal{R}(\\mathbf{A}_w)$ and luminance-matched scene nuisances $\\mathcal{R}(\\mathbf{B})$ explains why $\\mathbf{B}$ absorbs $R^2_B=0.81$--$0.85$ even on pure darkening. (b)~Orthogonal projection leaks nuisance components along $\\mathbf{A}_w$, whereas oblique projection parallel to $\\mathbf{B}$ ($\\mathbf{M}_B=\\mathbf{I}-\\mathbf{Q}_B\\mathbf{Q}_B^\\top$) annihilates $\\mathbf{B}$ at the cost of finite-sample variance amplification on $N=32$ batches, motivating relative Tikhonov regularization ($\\lambda_{\\mathrm{rel}}=0.05$). (c)~Label-free Leave-One-Layer-Out (LOLO) consistency holds out each layer $\\ell\\in\\{\\mathrm{m0},\\mathrm{m1},\\mathrm{m2}\\}$, predicts $\\mathbf{A}_\\ell\\hat{\\mathbf{u}}_{-\\ell}$ from the other two layers, and separates aligned photometric shifts ($\\cos\\approx 0.96$) from confounded night shifts ($\\cos\\approx 0.35$).")
    fig6_quant = figure_block("fig5_geometry_oblique", "fig:geometry",
                        "Quantitative photometric response geometry and identification-vs.-control divergence. (a)~5-axis vs.\\ 3-axis condition numbers $\\mathrm{cond}(\\mathbf{A})$ and minimum principal angles $\\theta_{\\min}(\\mathbf{A}_w, \\mathbf{B})$ across the four seed-42 benchmark checkpoints. (b)~3-seed paired $\\min(\\mathrm{LOLO\\,cos})$ across 7 regimes; structurally shifted TiROD still yields high LOLO. (c)~2{,}000-rep paired group-bootstrap 95\\% CIs of 3-axis dual-layer Oblique minus Orthogonal $\\Delta\\mathrm{AP}$ (6/7 CIs exclude zero on both axes), contrasting with the separate 5-axis recovery benchmark where orthogonal achieves slightly lower $L_2$ error.")
    fig7_falsif = figure_block("fig6_falsification", "fig:falsification",
                        "Falsification of four structured BN/logit adaptation operators against their respective strong baselines and controls. (a)~Dual-layer PR-BN~v2 versus equal-norm matched scalar and fixed $\\alpha=0.25$ shrinkage over 21 development evaluations (3 seeds): beats full dual-layer replacement in 17/21, yet beats the exact Fisher-norm-matched scalar in only 5/21 and fixed $\\alpha=0.25$ in 2/21. (b--d)~Seed-42 stop-gate ablations across 7 regimes testing logit/2D-CFAR debiasing against standard single-layer BN (7/7 worse), foreground BN (including privileged ground-truth control) against global BN moments (6/7 fail), and channel-wise purity weighting against norm-matched scalar and inverted ($1-w_c$) controls (6/7 fail).")
    fig8_pofa = figure_block("fig7_pofa_pipeline", "fig:pofa_pipeline",
                        "Visual architecture of frozen POFA-v1 over \\texttt{model.0.bn} (observe) and \\texttt{model.1.bn}/\\texttt{model.2.cv1.bn} (observe and adapt). Left: offline source cache and three strictly disjoint unlabeled input batches. Center: three-criterion Stage-1 photometric consistency gate with visual pass/reject thresholds and short-circuiting Stage-1 early exit (31\\,ms on a representative BDD100K $R=640$ checkpoint). Right: five-action candidate pool $\\mathcal{A}_5$, unlabeled greedy box-matching schematic (assigning $s_a\\leftarrow 0.0$ to unmatched baseline boxes to avoid matched-only bias), three feasibility guards defining $\\mathcal{F}$, and constrained selection with explicit Stage-2 fallback to Keep (1.37\\,s full Stage-1+2; 4.62\\,ms post-adaptation single-frame inference plus NMS).")
    fig9_eval = figure_block("fig8_pofa_evaluation", "fig:pofa_eval",
                        "Multi-objective risk--gain--cost comparison of frozen POFA-v1 against post-hoc conservative PhysGate-0.25, ablations, fixed-budget DUA-N64~\\cite{mirza2022dua}, and equal-target-budget ($N=64$) unconditional controls. (a)~Development set ($n=21$, 3 datasets; zoomed to primary policies, off-scale Fixed-StdBN and remaining controls in Table~5). (b)~Frozen extension ($n=41$ correlated evaluations across Suites~A--C): PhysGate-0.25 (0/41 neg, 0v), POFA-v1 (14 active / 24 Stage-1 / 3 Stage-2 abstentions; 0/41 neg, 2v), and PhysGate-0.50 (0/41 neg, 1v) trace a conservative frontier, whereas unconditional Fixed-0.25, Fixed-0.50, and DUA-N64 trade higher raw target AP for 5/41, 7/41, and 10/41 negative regressions (4, 12, and 25 violations). (c)~Per-suite extension breakdown contrasting PhysGate-0.25, POFA-v1, PhysGate-0.50, and DUA-N64: POFA-v1's net Stage-2 target increment over PhysGate-0.25 averages $+0.095$\\,pp across all 41 extension evaluations, originating entirely on the 5 private AntMoving YOLOv8n evaluations ($+0.951$\\,pp subset mean; $0.000$\\,pp on TiROD; $-0.036$\\,pp on BDD100K), while cutting BDD100K source loss by 74.9\\% vs.\\ PhysGate-0.50 ($+0.3643$\\,pp, 2{,}000-rep paired 95\\% CI $[+0.3344,+0.4038]$).")

    # Interleave floats near first reference to prevent queue drift across sections / into References
    s1_tex = md_section_to_latex(raw["sec1_intro.md"], {"## 1.": fig1})
    s2_tex = md_section_to_latex(raw["sec2_related.md"])
    s3_tex = md_section_to_latex(raw["sec3_protocol.md"], {
        "### 3.1": r"\input{tables/table1_datasets.tex}",
        "### 3.2": r"\input{tables/table2_protocol.tex}",
    })
    s4_tex = md_section_to_latex(raw["sec4_diagnosis.md"], {
        "### 4.1": fig2,
        "### 4.2": fig3,
        "### 4.3": fig4 + "\n" + r"\input{tables/table3_diagnostics.tex}",
    })
    s5_tex = md_section_to_latex(raw["sec5_identifiability.md"], {
        "### 5.1": fig5_concept,
        "### 5.2": fig6_quant,
        "### 5.3": fig7_falsif,
    })
    s6_tex = md_section_to_latex(raw["sec6_method.md"], {
        "### 6.1": fig8_pofa,
        "### 6.3": r"\input{tables/table_runtime.tex}",
    })
    s7_tex = md_section_to_latex(raw["sec7_eval.md"], {
        "### 7.1": r"\input{tables/table4_pofa.tex}",
        "### 7.2": fig9_eval,
    })
    s8_tex = md_section_to_latex(raw["sec8_discussion.md"])
    s9_tex = md_section_to_latex(raw["sec9_conclusion.md"])

    tex = rf"""% Official Elsevier elsarticle layout targeting Image and Vision Computing (IVC)
% For single-column double-spaced peer review submission, swap to:
% \documentclass[review,12pt]{{elsarticle}}
\documentclass[preprint,5p,times,twocolumn]{{elsarticle}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{multirow}}
\usepackage{{array}}
\usepackage{{xcolor}}
\usepackage{{url}}
\usepackage{{placeins}}
\usepackage[colorlinks=true,citecolor=blue!60!black,linkcolor=blue!60!black,urlcolor=blue!60!black]{{hyperref}}

% Controlled two-column float placement parameters (prevents float drift into References)
\renewcommand{{\topfraction}}{{0.92}}
\renewcommand{{\dbltopfraction}}{{0.92}}
\renewcommand{{\bottomfraction}}{{0.80}}
\renewcommand{{\textfraction}}{{0.06}}
\renewcommand{{\floatpagefraction}}{{0.75}}
\renewcommand{{\dblfloatpagefraction}}{{0.75}}
\setcounter{{topnumber}}{{2}}
\setcounter{{dbltopnumber}}{{2}}
\setcounter{{totalnumber}}{{2}}

\journal{{Image and Vision Computing}}

\begin{{document}}

\begin{{frontmatter}}

\title{{When Should a Frozen Object Detector Adapt? Photometric Consistency and Constrained Output Feedback under Domain Shift}}

\author[zjut]{{Xin Xu\corref{{cor1}}}}
\ead{{302025510036@zjut.edu.cn}}
\cortext[cor1]{{Corresponding author.}}
\affiliation[zjut]{{organization={{College of Information Engineering, Zhejiang University of Technology}},
            city={{Hangzhou}},
            country={{China}}}}

\begin{{abstract}}
{abstract_tex}
\end{{abstract}}

\begin{{keyword}}
{kw_tex}
\end{{keyword}}

\end{{frontmatter}}

{s1_tex}

{s2_tex}

{s3_tex}

{s4_tex}

{s5_tex}

\FloatBarrier
{s6_tex}

{s7_tex}

{s8_tex}

{s9_tex}

\FloatBarrier
\section*{{CRediT authorship contribution statement}}
\textbf{{Xin Xu:}} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing -- original draft, Writing -- review \& editing, Visualization.

\section*{{Funding}}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\section*{{Acknowledgments}}
The author thanks Jin Cao, Yuchen Luo, and Tianxiong Li from the Intelligent Car Competition team at Zhejiang University of Technology for their contributions to the robotic hardware platform, camera acquisition software, and data collection infrastructure used to acquire the AntMoving dataset.

\section*{{Declaration of competing interest}}
The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{{Declaration of generative AI and AI-assisted technologies in the writing process}}
During the preparation of this work, the author used generative AI assistants and coding agents (ChatGPT, Gemini, and Antigravity) to assist with iterative experimental design discussions, code implementation and auditing, statistical verification scripting, literature verification, and drafting and revising English manuscript prose. After using these tools, the author reviewed, verified, and edited all code, results, and text as needed and takes full responsibility for the content of the published article.

\section*{{Data availability}}
All experimental training, diagnostic, bootstrap, and frozen POFA-v1 evaluation scripts correspond to the frozen experimental code release (\texttt{{1c0690b}}) in the VISAGE repository, while the reproducible manuscript-generation, table/figure, and raw-artifact verification scripts reside under \texttt{{manuscript/}} in the final publication archive. Public benchmarks TiROD~\cite{{pasti2026tirod}} and BDD100K~\cite{{yu2020bdd100k}} are used under their respective public research licenses. The private AntMoving robotic dataset is retained internally and is not publicly released without explicit authorization.

\section*{{Appendix A. Supplementary data}}
Supplementary material associated with this article---including complete training recipes, exact mathematical formulations for local Fisher coordinates and oblique projection, extended per-regime bootstrap tables, and the full 36-claim traceability ledger---is provided in the accompanying Supplementary Material (\texttt{{supplement.pdf}}).

\bibliographystyle{{elsarticle-num}}
\bibliography{{references}}
\end{{document}}
"""

    # Strict post-assembly LaTeX integrity guard: fail fast on residual Markdown or unescaped %
    bad_lines = []
    in_verb = False
    for ln_no, ln in enumerate(tex.splitlines(), 1):
        if r"\begin{verbatim}" in ln:
            in_verb = True
            continue
        if r"\end{verbatim}" in ln:
            in_verb = False
            continue
        if in_verb or ln.lstrip().startswith("%"):
            continue
        if "**" in ln or "`" in ln:
            bad_lines.append((ln_no, "residual_markdown", ln[:140]))
        elif re.search(r"(?<!\\)%", ln) and not ln.rstrip().endswith("{%"):
            bad_lines.append((ln_no, "unescaped_percent", ln[:140]))
    if bad_lines:
        msg = "\n".join(f"  L{n} [{kind}]: {txt}" for n, kind, txt in bad_lines)
        raise RuntimeError(f"LaTeX integrity check failed in {OUT_TEX}:\n{msg}")

    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"\nAssembled LaTeX manuscript (0 stray markdown/percent issues) -> {OUT_TEX}")


if __name__ == "__main__":
    main()
