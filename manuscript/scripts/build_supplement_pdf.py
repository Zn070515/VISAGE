#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert `manuscript/supplement/supplement.md` into clean LaTeX (`supplement.tex`)
ready for pdflatex compilation into `manuscript/supplement/supplement.pdf`.
"""
from __future__ import annotations
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "manuscript", "scripts"))
from assemble_manuscript import md_inline_to_latex  # noqa: E402

SUP_MD = os.path.join(ROOT, "manuscript", "supplement", "supplement.md")
SUP_TEX = os.path.join(ROOT, "manuscript", "supplement", "supplement.tex")


def sup_inline(text: str) -> str:
    # Protect math spans and inline code before replacing Unicode Greek / escaping _
    tokens = []
    def _save(m):
        tokens.append(m.group(0))
        return f"@@STOK{len(tokens)-1}@@"
    s = re.sub(r"\$\$.*?\$\$", _save, text)
    s = re.sub(r"\$(?:[^$\\]|\\.)+\$", _save, s)
    s = re.sub(r"`([^`]+)`", _save, s)
    s = s.replace("_", r"\_")
    for i, tok in enumerate(tokens):
        s = s.replace(f"@@STOK{i}@@", tok)
    out = md_inline_to_latex(s)
    # Replace any remaining Unicode Greek/math outside math mode
    repls = {
        "σ": r"$\sigma$", "α": r"$\alpha$", "Δ": r"$\Delta$", "ε": r"$\epsilon$",
        "λ": r"$\lambda$", "ρ": r"$\rho$", "τ": r"$\tau$", "θ": r"$\theta$",
        "μ": r"$\mu$", "·": r"$\cdot$", "∈": r"$\in$", "∨": r"$\lor$",
    }
    # Apply only outside \texttt{...} and $...$
    toks2 = []
    def _save2(m):
        toks2.append(m.group(0))
        return f"@@MTOK{len(toks2)-1}@@"
    out = re.sub(r"\$(?:[^$\\]|\\.)+\$", _save2, out)
    out = re.sub(r"\\texttt\{[^}]*\}", _save2, out)
    for k, v in repls.items():
        out = out.replace(k, v)
    for i, tok in enumerate(toks2):
        # inside \texttt, use ASCII fallbacks for Δ/α/σ
        clean_tok = tok.replace("Δ", "d").replace("α", "a").replace("σ", "s").replace("·", ".").replace("∨", " OR ")
        out = out.replace(f"@@MTOK{i}@@", clean_tok)
    return out


def md_to_latex_with_tables(md_text: str) -> str:
    lines = md_text.splitlines()
    out = []
    i = 0
    in_ul = False
    in_ol = False
    in_disp = False
    in_code = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append(r"\end{itemize}"); in_ul = False
        if in_ol:
            out.append(r"\end{enumerate}"); in_ol = False

    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("```"):
            close_lists()
            if not in_code:
                out.append(r"\begingroup\footnotesize\begin{verbatim}")
                in_code = True
            else:
                out.append(r"\end{verbatim}\endgroup")
                in_code = False
            i += 1
            continue
        if in_code:
            out.append(line)
            i += 1
            continue
        if line.startswith("# "):
            i += 1
            continue
        if line.strip() == "---":
            close_lists()
            out.append(r"\medskip\hrule\medskip")
            i += 1
            continue
        if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            close_lists()
            out.append(r"\[" + line[2:-2].strip() + r"\]")
            i += 1
            continue
        if line.strip() == "$$":
            close_lists()
            out.append(r"\[" if not in_disp else r"\]")
            in_disp = not in_disp
            i += 1
            continue
        if in_disp:
            out.append(line)
            i += 1
            continue

        # Markdown pipe table
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            close_lists()
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            ncols = len(header)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            col_spec = "l" + "l" * (ncols - 1)
            out.append(r"\begin{table}[H]")
            out.append(r"\centering\scriptsize")
            out.append(r"\resizebox{\textwidth}{!}{%")
            out.append(rf"\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}")
            out.append(r"\toprule")
            out.append(" & ".join(r"\textbf{" + sup_inline(c) + "}" for c in header) + r" \\")
            out.append(r"\midrule")
            for row in rows:
                padded = row + [""] * max(0, ncols - len(row))
                out.append(" & ".join(sup_inline(c) for c in padded[:ncols]) + r" \\")
            out.append(r"\bottomrule")
            out.append(r"\end{tabular}}")
            out.append(r"\end{table}")
            continue

        if not line.strip():
            close_lists()
            out.append("")
            i += 1
            continue

        m2 = re.match(r"^##\s+(.+)$", line)
        m3 = re.match(r"^###\s+(.+)$", line)
        if m2:
            close_lists()
            out.append(rf"\section*{{{sup_inline(m2.group(1))}}}")
            i += 1
            continue
        if m3:
            close_lists()
            out.append(rf"\subsection*{{{sup_inline(m3.group(1))}}}")
            i += 1
            continue

        m_ul = re.match(r"^[-*]\s+(.+)$", line)
        m_ol = re.match(r"^\d+\.\s+(.+)$", line)
        if m_ul:
            if in_ol:
                out.append(r"\end{enumerate}"); in_ol = False
            if not in_ul:
                out.append(r"\begin{itemize}"); in_ul = True
            out.append(r"\item " + sup_inline(m_ul.group(1)))
            i += 1
            continue
        if m_ol:
            if in_ul:
                out.append(r"\end{itemize}"); in_ul = False
            if not in_ol:
                out.append(r"\begin{enumerate}"); in_ol = True
            out.append(r"\item " + sup_inline(m_ol.group(1)))
            i += 1
            continue

        close_lists()
        out.append(sup_inline(line))
        i += 1

    close_lists()
    return "\n".join(out)


def main():
    md_text = open(SUP_MD, "r", encoding="utf-8").read()
    body = md_to_latex_with_tables(md_text)
    tex = rf"""\documentclass[10pt]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage[margin=0.8in]{{geometry}}
\usepackage{{times}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{float}}
\usepackage{{xcolor}}
\usepackage[colorlinks=true,citecolor=blue!60!black,linkcolor=blue!60!black,urlcolor=blue!60!black]{{hyperref}}

\title{{\textbf{{Supplementary Material: When Should a Frozen Object Detector Adapt?\\Photometric Consistency and Constrained Output Feedback under Domain Shift}}}}
\author{{Xin Xu --- College of Information Engineering, Zhejiang University of Technology}}
\date{{\small Companion to \textit{{Image and Vision Computing}} Submission --- Experimental Freeze \texttt{{1c0690b}}}}

\begin{{document}}
\sloppy
\maketitle
{body}
\end{{document}}
"""
    with open(SUP_TEX, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Generated {SUP_TEX}")


if __name__ == "__main__":
    main()
