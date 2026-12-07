from __future__ import annotations

from pathlib import Path
import re

import pdfplumber
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "output/pdf/DQN_Architecture_Performance_Report.pdf"
FIGURES = ROOT / "reports/figures"
OUTPUT = ROOT / "output/docx/DQN_Architecture_Performance_Report_Editable.docx"
FIGURE_MAP = {
    9: [("Figure 1.", "network_parameters.png")],
    12: [("Figure 2.", "training_reward.png")],
    13: [("Figure 3.", "test_performance.png")],
    14: [("Figure 4.", "interaction_cost.png"), ("Figure 5.", "class_f1.png")],
}


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_native_table(doc, data):
    if not data or len(data[0]) < 2:
        return
    cols = max(map(len, data))
    table = doc.add_table(rows=1, cols=cols)
    table.style = "Table Grid"
    table.autofit = True
    for r_idx, row in enumerate(data):
        cells = table.rows[0].cells if r_idx == 0 else table.add_row().cells
        for c_idx in range(cols):
            value = row[c_idx] if c_idx < len(row) else ""
            cell = cells[c_idx]
            cell.text = (value or "").replace("\n", " ")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(7.7)
                    if r_idx == 0:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
            if r_idx == 0:
                shade(cell, "315B7D")
            elif r_idx % 2 == 0:
                shade(cell, "EEF3F7")
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def line_kind(text):
    t = text.strip()
    if not t or t.startswith("DQN ARCHITECTURES |") or re.fullmatch(r"Page \d+ of 15", t):
        return "skip"
    if re.match(r"^\d+\.\s+", t):
        return "h1"
    if t in {"Executive summary", "Research questions", "Formal task view", "Observed classifier result",
             "Interaction cycle", "Confusion matrix: actual class by predicted class", "Recommended next steps", "References"}:
        return "h2"
    if re.match(r"^Figure \d+\.", t):
        return "caption"
    if t.startswith("#") or t.startswith("python -m ") or t.startswith("--") or t.startswith("next_q =") or t.startswith("target_q =") or t.startswith("with torch") or t.startswith("next_action ="):
        return "code"
    if t.startswith(("def ", "class ", "import ", "from ", "for ", "if ", "return ", "    ", "with ")):
        return "code"
    return "body"


def add_text_line(doc, text, page_no):
    kind = line_kind(text)
    if kind == "skip":
        return
    if kind == "caption":
        for marker, filename in FIGURE_MAP.get(page_no, []):
            if text.startswith(marker):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.add_run().add_picture(str(FIGURES / filename), width=Cm(15.7))
                break
        p = doc.add_paragraph(text, style="Caption")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return
    p = doc.add_paragraph()
    if kind == "h1":
        p.style = "Heading 1"
        p.paragraph_format.keep_with_next = True
        p.add_run(text)
    elif kind == "h2":
        p.style = "Heading 2"
        p.paragraph_format.keep_with_next = True
        p.add_run(text)
    elif kind == "code":
        p.paragraph_format.left_indent = Cm(0.35)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text)
        run.font.name = "Consolas"
        run.font.size = Pt(7.5)
        run.font.color.rgb = RGBColor(32, 48, 64)
    else:
        p.style = "Normal"
        p.add_run(text)


def make_docx():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(1.55), Cm(1.35)
    sec.left_margin = sec.right_margin = Cm(1.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.2)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.05
    for style_name, size in (("Title", 23), ("Heading 1", 14), ("Heading 2", 10.5)):
        st = doc.styles[style_name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.color.rgb = RGBColor(49, 91, 125) if style_name != "Title" else RGBColor(34, 49, 63)
    doc.styles["Caption"].font.name = "Times New Roman"
    doc.styles["Caption"].font.size = Pt(8)
    doc.styles["Caption"].font.italic = True

    with pdfplumber.open(PDF) as pdf:
        for page_i, page in enumerate(pdf.pages):
            page_no = page_i + 1
            tables = page.find_tables()
            blocks = []
            for table in tables:
                extracted = table.extract()
                if extracted:
                    blocks.append((table.bbox[1], "table", extracted, table.bbox))
            table_boxes = [b[3] for b in blocks]
            for line in page.extract_text_lines():
                txt = line.get("text", "").strip()
                if not txt:
                    continue
                xmid = (line["x0"] + line["x1"]) / 2
                ymid = (line["top"] + line["bottom"]) / 2
                if any(x0 <= xmid <= x1 and y0 - 1 <= ymid <= y1 + 1 for x0, y0, x1, y1 in table_boxes):
                    continue
                blocks.append((line["top"], "text", txt, None))
            blocks.sort(key=lambda b: b[0])
            for _, kind, payload, _ in blocks:
                if kind == "table":
                    add_native_table(doc, payload)
                    continue
                text = payload
                # The supplied PDF's cover title and subtitle get native Word title styles.
                if page_no == 1 and text == "Deep Q-Network Architectures":
                    p = doc.add_paragraph(text, style="Title")
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif page_no == 1 and text.startswith("Implementation, agent comparison"):
                    p = doc.add_paragraph(text)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        run.font.size = Pt(13)
                elif page_no == 1 and text.startswith("Image-region selection"):
                    p = doc.add_paragraph(text)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    add_text_line(doc, text, page_no)
            if page_i < len(pdf.pages) - 1:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("DQN Architectures | Editable report  ·  Page ")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(make_docx())
