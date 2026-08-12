"""
make_docx.py -- render the markdown report to Word.

Exists because the .docx handed to the supervisor kept drifting from
`docs/REPORT.md`: it was previously built by hand, so every report revision
needed the Word file rebuilt from memory and the two disagreed within a day.
This makes the markdown the single source and the .docx a build artefact.

Handles the subset of markdown the report actually uses: ATX headings, GFM
tables, fenced code blocks, bullet lists, ordered lists, horizontal rules,
images `![alt](path)`, and inline **bold** / *italic* / `code`. Anything else
passes through as body text.

Images are sized to the text width rather than their pixel dimensions, because
the telemetry figures are written at 140 dpi and would otherwise overflow the
page. A missing image file becomes a visible placeholder paragraph rather than
a crash -- a report that silently drops a figure is worse than one that says
the figure is missing.

Run:  python make_docx.py [--src docs/REPORT.md] [--out docs/Internship_Report_Ahmed_Awan_v3.docx]
"""
import os
import re
import argparse

from docx import Document
from docx.shared import Pt, Inches, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

BASE = os.path.dirname(os.path.abspath(__file__))

# **bold**, *italic*, `code` -- ordered so ** is consumed before *.
INLINE = re.compile(r"(\*\*.+?\*\*|(?<!\*)\*[^*]+?\*(?!\*)|`[^`]+?`)")


def add_runs(par, text):
    """Write `text` into `par`, honouring inline bold/italic/code."""
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            par.add_run(piece[2:-2]).bold = True
        elif piece.startswith("`") and piece.endswith("`"):
            r = par.add_run(piece[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0xB0, 0x30, 0x60)
        elif piece.startswith("*") and piece.endswith("*"):
            par.add_run(piece[1:-1]).italic = True
        else:
            par.add_run(piece)


def split_row(line):
    """Cells of a GFM table row, ignoring the outer pipes."""
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_separator(line):
    return bool(re.fullmatch(r"\|[\s:|-]+\|", line.strip()))


def emit_table(doc, rows):
    header, body = rows[0], rows[1:]
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(t.rows[0].cells, header):
        cell.paragraphs[0].text = ""
        add_runs(cell.paragraphs[0], text)
        for r in cell.paragraphs[0].runs:
            r.bold = True
    for row in body:
        cells = t.add_row().cells
        # Tolerate ragged rows rather than dying on one malformed line.
        for cell, text in zip(cells, row + [""] * (len(header) - len(row))):
            cell.paragraphs[0].text = ""
            add_runs(cell.paragraphs[0], text)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                for r in p.runs:
                    r.font.size = Pt(8.5)
    doc.add_paragraph()


def convert(src, out):
    with open(src, encoding="utf-8") as fh:
        lines = fh.read().split("\n")

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.8)
        s.top_margin = s.bottom_margin = Inches(0.8)

    i, pending = 0, []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # --- fenced code -------------------------------------------------
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run("\n".join(buf))
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
            continue

        # --- tables ------------------------------------------------------
        if stripped.startswith("|"):
            pending.append(split_row(stripped)) if not is_separator(stripped) else None
            i += 1
            if i >= len(lines) or not lines[i].strip().startswith("|"):
                if pending:
                    emit_table(doc, pending)
                pending = []
            continue

        # --- images -------------------------------------------------------
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if m:
            # NOT `src` -- that is convert()'s own parameter, the markdown
            # path, and rebinding it here would quietly corrupt it.
            alt, img = m.group(1), m.group(2)
            path = img if os.path.isabs(img) else os.path.join(BASE, img)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if os.path.exists(path):
                # 6.9in is the text width at the 0.8in margins set below.
                p.add_run().add_picture(path, width=Inches(6.9))
                if alt:
                    cap = doc.add_paragraph()
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = cap.add_run(alt)
                    r.italic = True
                    r.font.size = Pt(8.5)
            else:
                r = p.add_run(f"[missing figure: {img}]")
                r.italic = True
                r.font.color.rgb = RGBColor(0xC0, 0x30, 0x30)
            i += 1
            continue

        # --- headings ----------------------------------------------------
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            if level == 1:
                h = doc.add_heading("", level=0)
            else:
                h = doc.add_heading("", level=min(level - 1, 4))
            add_runs(h, text)
            i += 1
            continue

        # --- horizontal rule ---------------------------------------------
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            i += 1
            continue

        # --- lists --------------------------------------------------------
        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            add_runs(doc.add_paragraph(style="List Bullet"), m.group(1))
            i += 1
            continue
        m = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if m:
            add_runs(doc.add_paragraph(style="List Number"), m.group(1))
            i += 1
            continue

        # --- blockquote ----------------------------------------------------
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            add_runs(p, stripped.lstrip("> ").strip())
            for r in p.runs:
                r.italic = True
            i += 1
            continue

        # --- body paragraph: join wrapped lines ----------------------------
        if stripped:
            buf = [stripped]
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (not nxt or nxt.startswith(("|", "#", ">", "-", "*", "```"))
                        or re.match(r"^\d+\.\s", nxt)):
                    break
                buf.append(nxt)
                i += 1
            add_runs(doc.add_paragraph(), " ".join(buf))
            continue

        i += 1

    doc.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(BASE, "docs", "REPORT.md"))
    ap.add_argument("--out", default=os.path.join(
        BASE, "docs", "Internship_Report_Ahmed_Awan_v3.docx"))
    a = ap.parse_args()
    path = convert(a.src, a.out)
    print("  %s -> %s (%.0f KB)"
          % (os.path.basename(a.src), os.path.basename(path),
             os.path.getsize(path) / 1024))


if __name__ == "__main__":
    main()
