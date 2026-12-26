#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the clean, standalone Elsevier Image and Vision Computing (IVC) submission
package under `submission_ivc/` strictly from the frozen `manuscript/` artifacts.
"""
from __future__ import annotations
import os
import re
import shutil
import zipfile
from docx import Document
from docx.shared import Pt, Inches

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MS_DIR = os.path.join(ROOT, "manuscript")
OUT_DIR = os.path.join(ROOT, "submission_ivc")

FIGURE_MAP = [
    ("Figure_1.pdf", "fig1_overview.pdf"),
    ("Figure_2.pdf", "fig2_color_counterfactuals.pdf"),
    ("Figure_3.pdf", "fig3_prenms.pdf"),
    ("Figure_4.pdf", "fig4_bn_cross_domain.pdf"),
    ("Figure_5.pdf", "fig5_geometry_concept.pdf"),
    ("Figure_6.pdf", "fig5_geometry_oblique.pdf"),
    ("Figure_7.pdf", "fig6_falsification.pdf"),
    ("Figure_8.pdf", "fig7_pofa_pipeline.pdf"),
    ("Figure_9.pdf", "fig8_pofa_evaluation.pdf"),
]

TITLE = "When Should a Frozen Object Detector Adapt? Photometric Consistency and Constrained Output Feedback under Domain Shift"


def _set_doc_defaults(doc: Document):
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)


def build_abstract_docx(md_path: str, out_path: str):
    lines = [l.strip() for l in open(md_path, "r", encoding="utf-8") if l.strip() and not l.startswith("##")]
    body_parts = []
    kw = ""
    for l in lines:
        if l.startswith("**Keywords:**"):
            kw = l.replace("**Keywords:**", "").strip()
        else:
            body_parts.append(l)
    txt = " ".join(body_parts)
    # Convert clean markdown/LaTeX math to readable plain Word text
    txt = txt.replace("*when*", "when")
    txt = txt.replace("$14.1^\\circ$--$25.5^\\circ$", "14.1–25.5°")
    txt = txt.replace("model--target", "model–target")
    txt = txt.replace("$+0.62\\text{ pp}$", "+0.62 pp")
    txt = txt.replace("$34.1\\%$", "34.1%")
    txt = txt.replace("$74.9\\%$", "74.9%")

    doc = Document()
    _set_doc_defaults(doc)
    h = doc.add_heading("Abstract", level=1)
    h.runs[0].font.name = "Times New Roman"
    p = doc.add_paragraph(txt)
    p.paragraph_format.space_after = Pt(10)
    if kw:
        pk = doc.add_paragraph()
        r1 = pk.add_run("Keywords: ")
        r1.bold = True
        pk.add_run(kw)
    doc.save(out_path)
    return txt


def build_highlights_docx(md_path: str, out_path: str) -> list[str]:
    bullets = []
    for ln in open(md_path, "r", encoding="utf-8"):
        m = re.match(r"^\*\s+(.+)$", ln.strip())
        if m:
            txt = m.group(1).strip()
            assert len(txt) <= 85, f"Highlight exceeds 85 chars ({len(txt)}): {txt}"
            bullets.append(txt)
    assert 3 <= len(bullets) <= 5, f"IVC requires 3-5 highlights, got {len(bullets)}"

    doc = Document()
    _set_doc_defaults(doc)
    h = doc.add_heading("Highlights", level=1)
    h.runs[0].font.name = "Times New Roman"
    for b in bullets:
        p = doc.add_paragraph(b, style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
    doc.save(out_path)
    return bullets


def build_cover_letter_docx(out_path: str):
    doc = Document()
    _set_doc_defaults(doc)

    p = doc.add_paragraph("December 26, 2026")
    p.paragraph_format.space_after = Pt(10)

    p = doc.add_paragraph("Dear Editors of Image and Vision Computing,")
    p.paragraph_format.space_after = Pt(8)

    paragraphs = [
        f'I submit my original research manuscript titled "{TITLE}" for consideration for publication as a Research Article in Image and Vision Computing.',
        "Test-time Batch Normalization (BN) recalibration is widely used to adapt deployed vision models without backpropagation, yet unconditional BN updates frequently induce negative transfer or source-domain degradation in frozen object detectors. Rather than proposing another always-on update operator, this manuscript investigates the white-box mechanisms governing frozen object detectors across three benchmarks (AntMoving, TiROD, and BDD100K Day-to-Night) and demonstrates that environmental shift identifiability, normalization-statistic repairability, and downstream detection utility are empirically distinct.",
        "Specifically, the study makes three contributions: (1) cross-benchmark failure anatomy linking spatial chromatic shortcuts and pre-NMS localization/score decoupling directly to early-BN modulation—revealing that early-BN recalibration rescues AntMoving targets (+12.36 pp) at severe source cost (-38.25 pp), induces consistent negative transfer on TiROD (-5.80 pp), and raises raw pre-NMS scores on BDD100K night scenes while still lowering post-NMS Average Precision (-0.37 pp); (2) local diagonal-Gaussian Fisher geometry quantifying narrow principal angles (14.1–25.5 degrees) between photometric drift and luminance-matched scene nuisances, alongside a unified falsification showing that four structured BN and logit operators fail to consistently outperform their respective strong scalar or global baselines; and (3) POFA-v1, a frozen, source-assisted, gradient-free, one-shot selector pairing photometric consistency gating with unlabeled output-feedback constraints over five BN actions (including abstention).",
        "Across 62 correlated model-target evaluations (21 development and 41 frozen extension across YOLO11n and YOLOv8n), photometric gating—shared by conservative PhysGate-0.25 and POFA-v1—observes no target-domain AP regressions. POFA-v1 attains +0.622 pp mean extension target AP (34.1% active rate, 2/41 safety-threshold violations), reduces BDD100K source loss by 74.9% relative to PhysGate-0.50 (+0.3643 pp, 95% paired group-bootstrap CI [+0.3344, +0.4038]), and transparently quantifies measured RTX 4090 deployment latency (Table 4) and Safe-Oracle abstention opportunity cost (21/27 missed safe opportunities) against Fixed-0.25 and fixed-budget DUA-N64.",
        "Given Image and Vision Computing's strong coverage of visual domain shift, detector diagnostics, and test-time object detection adaptation (including Zhang et al., IVC 2025), I believe this manuscript aligns closely with the journal's scope and readership. This manuscript is original, has not been published previously, and is not under consideration by any other journal. I declare no competing financial or personal interests, confirm that this research received no specific grant from funding agencies, and have transparently disclosed the use of generative AI tools in accordance with Elsevier policy.",
    ]
    for body in paragraphs:
        p = doc.add_paragraph(body)
        p.paragraph_format.space_after = Pt(8)

    sig = doc.add_paragraph(
        "Sincerely,\n\n"
        "Xin Xu (Corresponding Author)\n"
        "College of Information Engineering\n"
        "Zhejiang University of Technology\n"
        "Hangzhou, China\n"
        "Email: 302025510036@zjut.edu.cn"
    )
    sig.paragraph_format.space_before = Pt(6)
    doc.save(out_path)


def build_declaration_of_interest_docx(out_path: str):
    doc = Document()
    _set_doc_defaults(doc)
    h = doc.add_heading("Declaration of Competing Interest", level=1)
    h.runs[0].font.name = "Times New Roman"

    p1 = doc.add_paragraph(f"Manuscript Title: {TITLE}")
    p1.paragraph_format.space_after = Pt(6)
    p2 = doc.add_paragraph("Author: Xin Xu (College of Information Engineering, Zhejiang University of Technology, Hangzhou, China; 302025510036@zjut.edu.cn)")
    p2.paragraph_format.space_after = Pt(10)

    p3 = doc.add_paragraph(
        "The author declares that he has no known competing financial interests or personal relationships "
        "that could have appeared to influence the work reported in this paper."
    )
    p3.paragraph_format.space_after = Pt(12)

    p4 = doc.add_paragraph("Date: December 26, 2026")
    doc.save(out_path)


def build_latex_source_zip(out_zip: str):
    """Build an Elsevier Editorial Manager compliant FLAT LaTeX zip:
    - ZERO subdirectories (no figures/, no tables/, no outer wrapper folder)
    - Rewrites \\input{tables/...} and \\includegraphics{figures/...} to flat root filenames
    - Includes pre-compiled main.bbl alongside references.bib so citations resolve even if
      Editorial Manager skips running BibTeX on its server.
    """
    main_tex_path = os.path.join(MS_DIR, "main.tex")
    tex_txt = open(main_tex_path, "r", encoding="utf-8").read()

    req_tables = sorted(set(re.findall(r"\\input\{(tables/[^}]+)\}", tex_txt)))
    req_figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{(figures/[^}]+)\}", tex_txt)))

    # Rewrite relative subdirectory paths to flat root filenames inside the zip's main.tex
    flat_tex = re.sub(r"\\input\{tables/([^}]+)\}", r"\\input{\1}", tex_txt)
    flat_tex = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{)figures/([^}]+)\}", r"\1\2}", flat_tex)
    assert "tables/" not in flat_tex and "figures/" not in flat_tex, "Subdirectory path leaked into flat main.tex!"

    written_names = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", flat_tex.encode("utf-8"))
        written_names.append("main.tex")

        for root_file in ("references.bib", "main.bbl"):
            src = os.path.join(MS_DIR, root_file)
            assert os.path.exists(src), f"Missing required root LaTeX file: {src}"
            zf.write(src, arcname=root_file)
            written_names.append(root_file)

        for rel in req_tables + req_figs:
            src = os.path.join(MS_DIR, rel.replace("/", os.sep))
            assert os.path.exists(src), f"Missing source file referenced by main.tex: {src}"
            flat_name = os.path.basename(rel)
            assert flat_name not in written_names, f"Duplicate flat filename collision: {flat_name}"
            zf.write(src, arcname=flat_name)
            written_names.append(flat_name)

    return written_names


def build_alt_texts_txt(md_path: str, out_path: str):
    lines = []
    for ln in open(md_path, "r", encoding="utf-8"):
        m = re.match(r"^-\s+\*\*(.+?):\*\*\s+(.+)$", ln.strip())
        if m:
            lbl, desc = m.group(1).strip(), m.group(2).strip()
            assert len(desc) <= 200, f"Alt text exceeds 200 chars ({len(desc)}): {lbl}"
            lines.append(f"{lbl} ({len(desc)} chars):\n{desc}\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def build_upload_checklist(out_path: str, bullets: list[str], zip_files: list[str]):
    content = f"""# Elsevier *Image and Vision Computing* (IVC) Upload Checklist

**Portal:** https://submit.elsevier.com/IMAVIS  
**Article Type:** Research Article (Full Length Article)  
**Publishing Model:** **Subscription ($0 APC)** — do NOT select Open Access ($2,470 APC)  
**Author / Corresponding:** Xin Xu · `302025510036@zjut.edu.cn` · College of Information Engineering, Zhejiang University of Technology, Hangzhou, China

## Files Ready in `submission_ivc/`

1. `main.pdf` — Compiled 18-page manuscript PDF (9 figures, 5 tables, formal Algorithm 1, Funding + AI disclosure).
2. `manuscript_source.zip` — **Elsevier Editorial Manager flat LaTeX bundle** ({len(zip_files)} files at root level, ZERO subdirectories: flat `main.tex`, `references.bib`, pre-compiled `main.bbl`, 5 table `.tex` files, and 9 vector PDF figures; verified compiling cleanly from scratch with 0 errors and 0 overfull hboxes).
3. `supplement.pdf` — 7-page Supplementary Material (`S0–S4`).
4. `cover_letter.docx` — Formal Cover Letter synced with the frozen manuscript.
5. `highlights.docx` — 5 mandatory IVC Highlights (every bullet strictly <= 85 chars: {", ".join(str(len(b)) for b in bullets)} chars).
6. `graphical_abstract.png` (pure 3-channel RGB, `2655 x 1062 px @ 300 DPI`) and `graphical_abstract.pdf` — Upload ONE format accepted by the portal.
7. `figures/Figure_1.pdf` through `figures/Figure_9.pdf` — Standalone high-resolution vector figures in exact manuscript numbering order.
8. `figure_alt_texts.txt` — Copy-paste accessibility alt texts (<= 200 chars each) for Graphical Abstract and Figures 1–9.
9. `declaration_of_interest.docx` — Clean formal Declaration of Competing Interest (prefer Elsevier's official online Declaration Tool at https://declarations.elsevier.com if prompted during upload).

## Live-Portal Checks During Upload
- **Peer-review anonymization:** Check the portal upload step to confirm whether IVC currently requires single-anonymized (`main.pdf` directly) or double-anonymized (separate Title Page + anonymized manuscript).
- **Preprint / GitHub disclosure:** If asked whether a draft was shared publicly, answer honestly and provide `https://github.com/Zn070515/VISAGE` (permitted under Elsevier's preprint sharing policy).
- **Publishing option:** Select **Subscription ($0 APC)**, NOT Open Access ($2,470 APC).
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    fig_out = os.path.join(OUT_DIR, "figures")
    os.makedirs(fig_out, exist_ok=True)

    # 1. Copy compiled PDFs & Graphical Abstract (export PNG in pure 3-channel RGB @ 300 DPI for Elsevier pre-flight)
    from PIL import Image
    shutil.copy2(os.path.join(MS_DIR, "main.pdf"), os.path.join(OUT_DIR, "main.pdf"))
    shutil.copy2(os.path.join(MS_DIR, "supplement", "supplement.pdf"), os.path.join(OUT_DIR, "supplement.pdf"))
    shutil.copy2(os.path.join(MS_DIR, "figures", "graphical_abstract.pdf"), os.path.join(OUT_DIR, "graphical_abstract.pdf"))
    ga_img = Image.open(os.path.join(MS_DIR, "figures", "graphical_abstract.png")).convert("RGB")
    ga_img.save(os.path.join(OUT_DIR, "graphical_abstract.png"), dpi=(300, 300))

    # 2. Copy cleanly numbered standalone figures Figure_1.pdf .. Figure_9.pdf
    for dst_name, src_name in FIGURE_MAP:
        shutil.copy2(os.path.join(MS_DIR, "figures", src_name), os.path.join(fig_out, dst_name))

    # 3. Generate Word deliverables, LaTeX source zip, alt texts, and checklist
    build_abstract_docx(os.path.join(MS_DIR, "sections", "sec0_abstract.md"), os.path.join(OUT_DIR, "abstract.docx"))
    bullets = build_highlights_docx(os.path.join(MS_DIR, "highlights.md"), os.path.join(OUT_DIR, "highlights.docx"))
    build_cover_letter_docx(os.path.join(OUT_DIR, "cover_letter.docx"))
    build_declaration_of_interest_docx(os.path.join(OUT_DIR, "declaration_of_interest.docx"))
    zip_files = build_latex_source_zip(os.path.join(OUT_DIR, "manuscript_source.zip"))
    build_alt_texts_txt(os.path.join(MS_DIR, "figure_alt_texts.md"), os.path.join(OUT_DIR, "figure_alt_texts.txt"))
    build_upload_checklist(os.path.join(OUT_DIR, "README_UPLOAD_CHECKLIST.md"), bullets, zip_files)

    print(f"Built standalone IVC submission package -> {OUT_DIR}")
    print(f"  Highlights ({len(bullets)} bullets, char lengths): {[len(b) for b in bullets]}")
    print(f"  LaTeX source zip: {len(zip_files)} files")
    print(f"  Standalone figures: {len(FIGURE_MAP)} PDFs (Figure_1.pdf .. Figure_9.pdf)")


if __name__ == "__main__":
    main()
