#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble `manuscript/main.tex` deterministically from `manuscript/sections/sec*.md`,
`manuscript/tables/table*.tex`, `manuscript/figures/fig*.pdf`, and `manuscript/references.bib`,
and print per-section word counts against the PAPER_OUTLINE.md budget.
"""
from __future__ import annotations
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEC_DIR = os.path.join(ROOT, "manuscript", "sections")
OUT_TEX = os.path.join(ROOT, "manuscript", "main.tex")


def count_ivc_prose_words(md_text: str) -> int:
    """Estimate IVC body prose word count (excluding fenced algorithm blocks, display math, and citations)."""
    t = re.sub(r"```.*?```", " ", md_text, flags=re.S)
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


def md_section_to_latex(md_text: str, extra_floats: dict[str, str] | None = None) -> str:
    lines = md_text.splitlines()
    out = []
    in_ul = False
    in_ol = False
    in_code = False
    code_buf = []
    in_disp_math = False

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
        if line.startswith("```"):
            if not in_code:
                close_lists()
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append(r"\begin{figure*}[t]")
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
            continue
        if m_h3:
            close_lists()
            title = md_inline_to_latex(m_h3.group(1).strip())
            out.append(rf"\subsection{{{title}}}")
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
\begin{{figure*}}[t]
\centering
\includegraphics[width={width}]{{figures/{stem}.pdf}}
\caption{{{caption}}}
\label{{{label}}}
\end{{figure*}}
"""


def main():
    sec_files = [
        ("Abstract", "sec0_abstract.md", 210),
        ("1 Introduction", "sec1_intro.md", 600),
        ("2 Related Work", "sec2_related.md", 550),
        ("3 Protocol", "sec3_protocol.md", 800),
        ("4 Anatomy", "sec4_diagnosis.md", 1000),
        ("5 Identifiability", "sec5_identifiability.md", 1000),
        ("6 POFA-v1", "sec6_method.md", 900),
        ("7 Evaluation", "sec7_eval.md", 1150),
        ("8 Discussion", "sec8_discussion.md", 500),
        ("9 Conclusion", "sec9_conclusion.md", 160),
    ]

    raw = {}
    body_words = 0
    abs_words = 0
    print("=== IVC Prose Word-Count Audit (Target: 4,500–7,500 body; <=250 Abstract) ===")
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
                        "Three-question scientific architecture of VISAGE linking representation failure anatomy (Q1, Section~4), photometric identifiability and operator falsification (Q2, Section~5), and risk-sensitive selective adaptation (Q3, Sections~6--7). Conceptual diagram only.")
    fig2 = figure_block("fig2_color_counterfactuals", "fig:color_cf",
                        "Local chromatic context dependence on AntMoving \\texttt{val} (849 images, scratch \\texttt{rgb\\_full} seed~42). (a)~Representative median-area \\texttt{bear\\_white} validation sample (\\texttt{multi\\_v2\\_0340.jpg}, $1{,}080\\,\\mathrm{px}^2$ GT box over 162 candidates) under pre-letterbox counterfactual masks (dashed green: GT; solid orange: \\texttt{bear\\_white} predictions at $\\mathrm{conf}\\ge 0.25$): desaturating only the background (\\texttt{bg\\_gray}, \\texttt{bg\\_gray\\_soft}) eliminates detection, retaining a 25\\%-dilated RGB ring (\\texttt{bg\\_gray\\_dilate}) rescues it (0.54), and random non-GT gray patches (\\texttt{gray\\_random\\_boxes}) preserve the true bear (0.68) while triggering a spurious 0.34 detection on a gray-on-blue patch. (b)~Dataset-level \\texttt{bear\\_white} and overall $\\mathrm{AP}_{50:95}$ across all eight deterministic color interventions.")
    fig3 = figure_block("fig3_prenms", "fig:prenms",
                        "Pre-NMS raw detection-head diagnostics before confidence thresholding and NMS. (a)~AntMoving \\texttt{bear\\_white} raw coverage (\\texttt{raw IoU$\\ge$0.5}) vs.\\ unconditional joint coverage (\\texttt{IoU$\\ge$0.5} and $s\\ge 0.25$) across 5 seeds, keeping full-1{,}124 and fixed-606 subsets separate. (b)~Conditional target-class score median $\\mathrm{score}_{\\mathrm{med}}$ on a log scale, illustrating $\\sim 40\\times$ recovery after single-layer \\texttt{model.1.bn} recalibration ($N=128$, $\\alpha=1.0$). (c)~BDD100K $R=640$ (3 seeds, all classes) replicating class-score suppression and raw-head BN lift.")
    fig4 = figure_block("fig4_bn_cross_domain", "fig:bn_cost",
                        "Cross-domain costs and label-free signatures of unconditional early-BN adaptation. (a)~Target vs.\\ source $\\Delta\\mathrm{AP}_{50:95}$ across AntMoving, TiROD~640 OOF, and BDD100K~640 (off-scale extreme points noted explicitly). (b)~Disjoint unlabeled safety observables ($N_{\\mathrm{cal}}=32$, $N_{\\mathrm{obs}}=224$, 3 seeds) separating positive, mixed/neutral, and variance-exploding negative regimes. (c)~Separate $N=32/224$ BDD100K night unlabeled detection-count expansion ratios.")
    fig5 = figure_block("fig5_geometry_oblique", "fig:geometry",
                        "Photometric response geometry and identification-vs.-control divergence. (a)~5-axis vs.\\ 3-axis condition numbers $\\mathrm{cond}(\\mathbf{A})$ and minimum principal angles $\\theta_{\\min}(\\mathbf{A}_w, \\mathbf{B})$ across the four seed-42 benchmark checkpoints; even on pure synthetic darkening (BDD \\texttt{synth\\_055}), luminance-matched $\\mathbf{B}$ absorbs $R^2_B=0.807$--$0.852$ orthogonal projection energy. (b)~3-seed paired $\\min(\\mathrm{LOLO\\,cos})$ across 7 regimes; structurally shifted TiROD still yields high LOLO. (c)~2{,}000-rep paired group-bootstrap 95\\% CIs of 3-axis dual-layer Oblique minus Orthogonal $\\Delta\\mathrm{AP}$ (6/7 CIs exclude zero on both axes), contrasting with the separate 5-axis recovery benchmark where orthogonal achieves slightly lower $L_2$ error.")
    fig6 = figure_block("fig6_falsification", "fig:falsification",
                        "Falsification of four structured BN/logit adaptation operators against uniform scalar shrinkage. (a)~Dual-layer PR-BN~v2 win counts over 21 development instances (3 seeds): beats full dual-layer replacement in 17/21, yet beats an exact Fisher-norm-matched scalar in only 5/21 and fixed $\\alpha=0.25$ in 2/21. (b--d)~Seed-42 stop-gate ablations across 7 regimes falsifying logit/2D-CFAR debiasing (7/7 worse than standard BN), foreground BN including privileged-GT control (6/7 fail), and channel-wise purity weighting against matched-norm and inverted ($1-w_c$) controls (6/7 fail).")
    fig7 = figure_block("fig7_pofa_pipeline", "fig:pofa_pipeline",
                        "Two-stage decision flowchart of frozen POFA-v1 over \\texttt{model.1.bn} and \\texttt{model.2.cv1.bn}, showing both abstention pathways (Stage-1 early exit vs.\\ Stage-2 constraint/tie-break fallback) alongside RTX~4090 latencies profiled on a representative BDD100K $R=640$ checkpoint (31\\,ms Stage-1 early exit vs.\\ 1.37\\,s full Stage-1+2 vs.\\ 63\\,ms Fixed-0.25; 4.62\\,ms post-adaptation single-frame inference plus NMS).")
    fig8 = figure_block("fig8_pofa_evaluation", "fig:pofa_eval",
                        "Multi-objective risk--gain--cost comparison of frozen POFA-v1 against post-hoc conservative PhysGate-0.25, ablations, fixed-budget DUA-N64~\\cite{mirza2022dua}, and equal-target-budget ($N=64$) unconditional controls. (a)~Development set ($n=21$, 3 datasets; zoomed to primary policies, off-scale Fixed-StdBN and remaining controls in Table~4). (b)~Frozen extension ($n=41$ correlated instances across Suites~A--C): PhysGate-0.25 (0/41 neg, 0v), POFA-v1 (14 active / 24 Stage-1 / 3 Stage-2 abstentions; 0/41 neg, 2v), and PhysGate-0.50 (0/41 neg, 1v) trace a conservative frontier, whereas unconditional Fixed-0.25, Fixed-0.50, and DUA-N64 trade higher raw target AP for 5/41, 7/41, and 10/41 negative regressions (4, 12, and 25 violations). (c)~Per-suite extension breakdown contrasting PhysGate-0.25, POFA-v1, PhysGate-0.50, and DUA-N64: POFA-v1's net Stage-2 target increment over PhysGate-0.25 ($+0.95$\\,pp) originates entirely on private AntMoving YOLOv8n (0.00\\,pp on TiROD, $-0.04$\\,pp on BDD100K), while reducing BDD100K source loss vs.\\ PhysGate-0.50 ($+0.364$\\,pp, 2{,}000-rep paired 95\\% CI $[+0.334,+0.404]$).")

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
\usepackage[colorlinks=true,citecolor=blue!60!black,linkcolor=blue!60!black,urlcolor=blue!60!black]{{hyperref}}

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

{md_section_to_latex(raw["sec1_intro.md"])}
{fig1}

{md_section_to_latex(raw["sec2_related.md"])}

{md_section_to_latex(raw["sec3_protocol.md"])}
\input{{tables/table1_datasets.tex}}
\input{{tables/table2_protocol.tex}}

{md_section_to_latex(raw["sec4_diagnosis.md"])}
{fig2}
{fig3}
{fig4}
\input{{tables/table3_diagnostics.tex}}

{md_section_to_latex(raw["sec5_identifiability.md"])}
{fig5}
{fig6}

{md_section_to_latex(raw["sec6_method.md"])}
{fig7}

{md_section_to_latex(raw["sec7_eval.md"])}
\input{{tables/table4_pofa.tex}}
{fig8}

{md_section_to_latex(raw["sec8_discussion.md"])}

{md_section_to_latex(raw["sec9_conclusion.md"])}

\section*{{CRediT authorship contribution statement}}
\textbf{{Xin Xu:}} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing -- original draft, Writing -- review \& editing, Visualization.

\section*{{Declaration of competing interest}}
The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{{Declaration of generative AI and AI-assisted technologies in the writing process}}
During the preparation of this work, the author used generative AI assistants and coding agents (ChatGPT, Gemini, and Antigravity) to assist with iterative experimental design discussions, code implementation and auditing, statistical verification scripting, literature verification, and drafting and revising English manuscript prose. After using these tools, the author reviewed, verified, and edited all code, results, and text as needed and takes full responsibility for the content of the published article.

\section*{{Data availability}}
All experimental training, diagnostic, bootstrap, and frozen POFA-v1 evaluation scripts correspond to the frozen experimental code release (\texttt{{1c0690b}}) in the VISAGE repository, while the reproducible manuscript-generation, table/figure, and raw-artifact verification scripts reside under \texttt{{manuscript/}} in the final publication archive. Public benchmarks TiROD~\cite{{pasti2026tirod}} and BDD100K~\cite{{yu2020bdd100k}} are used under their respective public research licenses. The private AntMoving robotic dataset is retained internally and is not publicly released without explicit authorization.

\section*{{Appendix A. Supplementary data}}
Supplementary material associated with this article—including complete training recipes, exact mathematical formulations for local Fisher coordinates and oblique projection, extended per-regime bootstrap tables, and the full 36-claim traceability ledger—is provided in the accompanying Supplementary Material (\texttt{{supplement.pdf}}).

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
