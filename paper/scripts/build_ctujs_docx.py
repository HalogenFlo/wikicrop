"""Build WikiCrop_KG_CTUJS_PhanA.docx strictly from the official CTUJS Phan A template.

Reads live content from:
  - paper/main.tex
  - paper/main.bbl
  - paper/ctujs_samples/ctujs_template_phan_a.docx (read-only template)
  - paper/figures/*.png

Writes:
  - paper/WikiCrop_KG_CTUJS_PhanA.docx
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r"C:\Users\Admin\Desktop\wikicrop\paper")
TEMPLATE_PATH = ROOT / "ctujs_samples" / "ctujs_template_phan_a.docx"
TEX_PATH = ROOT / "main.tex"
BBL_PATH = ROOT / "main.bbl"
FIG_DIR = ROOT / "figures"
OUT_PATH = ROOT / "WikiCrop_KG_CTUJS_PhanA.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
FONT_NAME = "Times New Roman"

# Page layout constants matching ctujs_template_phan_a.docx (19.0 x 27.0 cm)
PG_W = "10773"
PG_H = "15309"
MAR_TOP = "1418"
MAR_BOT = "1418"
MAR_LEFT = "1021"
MAR_RIGHT = "1021"
MAR_HDR = "851"
MAR_FTR = "851"
COL_SPACE = "454"  # 0.8 cm

# Cross-reference labels matching main.tex
FIG_NUMS = {
    "fig:v7_arch": "Hình 1",
    "fig:v7_graph": "Hình 2",
    "fig:neo4j_views": "Hình 3",
    "fig:v7_bench": "Hình 4",
    "fig:v7_qa_conv": "Hình 5",
    "fig:web_ui_demo": "Hình 6",
}
TAB_NUMS = {
    "tab:six_tiers": "Bảng 1",
    "tab:kg_evolution": "Bảng 2",
    "tab:blind_eval": "Bảng 3",
    "tab:slm_compact": "Bảng 4",
}


# ---------------------------------------------------------------------------
# Low-level XML helpers
# ---------------------------------------------------------------------------

def set_run_font(run, *, name: str = FONT_NAME, size_pt: float | None = None,
                 bold: bool | None = None, italic: bool | None = None,
                 superscript: bool = False, subscript: bool = False,
                 color_hex: str | None = None):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:cs"), name)
    rFonts.set(qn("w:eastAsia"), name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
        szCs = rPr.find(qn("w:szCs"))
        if szCs is None:
            szCs = OxmlElement("w:szCs")
            rPr.append(szCs)
        szCs.set(qn("w:val"), str(int(round(size_pt * 2))))
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if superscript:
        run.font.superscript = True
    if subscript:
        run.font.subscript = True
    if color_hex:
        run.font.color.rgb = RGBColor.from_string(color_hex)


def make_sect_pr(num_cols: int = 2, *, continuous: bool = True, include_hf=None) -> OxmlElement:
    sectPr = OxmlElement("w:sectPr")
    if include_hf:
        for el in include_hf:
            sectPr.append(copy.deepcopy(el))
    if continuous:
        t = OxmlElement("w:type")
        t.set(qn("w:val"), "continuous")
        sectPr.append(t)
    pgSz = OxmlElement("w:pgSz")
    pgSz.set(qn("w:w"), PG_W)
    pgSz.set(qn("w:h"), PG_H)
    pgSz.set(qn("w:code"), "150")
    sectPr.append(pgSz)
    pgMar = OxmlElement("w:pgMar")
    pgMar.set(qn("w:top"), MAR_TOP)
    pgMar.set(qn("w:right"), MAR_RIGHT)
    pgMar.set(qn("w:bottom"), MAR_BOT)
    pgMar.set(qn("w:left"), MAR_LEFT)
    pgMar.set(qn("w:header"), MAR_HDR)
    pgMar.set(qn("w:footer"), MAR_FTR)
    pgMar.set(qn("w:gutter"), "0")
    sectPr.append(pgMar)
    cols = OxmlElement("w:cols")
    if num_cols > 1:
        cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), COL_SPACE)
    sectPr.append(cols)
    docGrid = OxmlElement("w:docGrid")
    docGrid.set(qn("w:linePitch"), "360")
    sectPr.append(docGrid)
    return sectPr


def add_section_break(doc: docx.Document, prev_num_cols: int):
    """Insert a minimal-height paragraph ending the current section with `prev_num_cols`."""
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "0")
    sp.set(qn("w:after"), "0")
    sp.set(qn("w:line"), "20")
    sp.set(qn("w:lineRule"), "exact")
    pPr.append(sp)
    rPr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "2")
    rPr.append(sz)
    szCs = OxmlElement("w:szCs")
    szCs.set(qn("w:val"), "2")
    rPr.append(szCs)
    pPr.append(rPr)
    pPr.append(make_sect_pr(prev_num_cols, continuous=True))
    return p


def set_cell_borders(cell, *, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is not None:
        tcPr.remove(tcBorders)
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell_margins(cell, *, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcMar"))
    if old is not None:
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_width_dxa(cell, dxa: int):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcW"))
    if old is not None:
        tcPr.remove(old)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(dxa))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)


def set_table_fixed_widths(table, col_widths_dxa: list[int]):
    tblPr = table._tbl.tblPr
    old_w = tblPr.find(qn("w:tblW"))
    if old_w is not None:
        tblPr.remove(old_w)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(sum(col_widths_dxa)))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    old_layout = tblPr.find(qn("w:tblLayout"))
    if old_layout is not None:
        tblPr.remove(old_layout)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    tblGrid = table._tbl.find(qn("w:tblGrid"))
    if tblGrid is not None:
        table._tbl.remove(tblGrid)
    tblGrid = OxmlElement("w:tblGrid")
    for w in col_widths_dxa:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        tblGrid.append(gc)
    tblPr.addnext(tblGrid)


def remove_table_borders(table):
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    tblPr.append(tblBorders)


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


# ---------------------------------------------------------------------------
# OMML (Office Math) builders for display equations (1)-(5)
# ---------------------------------------------------------------------------

def _om_r(text: str, *, italic: bool = True, bold: bool = False, sz_half_pt: int = 18) -> str:
    if italic and bold:
        sty = '<m:rPr><m:sty m:val="bi"/></m:rPr>'
    elif bold:
        sty = '<m:rPr><m:sty m:val="b"/></m:rPr>'
    elif italic:
        sty = '<m:rPr><m:sty m:val="i"/></m:rPr>'
    else:
        sty = '<m:rPr><m:nor/><m:sty m:val="p"/></m:rPr>'
    w_i = "<w:i/>" if italic else '<w:i w:val="0"/>'
    w_b = "<w:b/>" if bold else ""
    escaped = (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return (
        f"<m:r>{sty}"
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/>'
        f'{w_b}{w_i}<w:sz w:val="{sz_half_pt}"/><w:szCs w:val="{sz_half_pt}"/></w:rPr>'
        f'<m:t xml:space="preserve">{escaped}</m:t></m:r>'
    )


def _om_sub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _om_sup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _om_subsup(base: str, sub: str, sup: str) -> str:
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"


def _om_frac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _om_hat(base: str) -> str:
    return f'<m:acc><m:accPr><m:chr m:val="\u0302"/></m:accPr><m:e>{base}</m:e></m:acc>'


def _om_norm2(expr: str) -> str:
    return _om_sub(
        f'<m:d><m:dPr><m:begChr m:val="\u2016"/><m:endChr m:val="\u2016"/></m:dPr><m:e>{expr}</m:e></m:d>',
        _om_r("2", italic=False),
    )


def _om_paren(expr: str) -> str:
    return f'<m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr><m:e>{expr}</m:e></m:d>'


def _build_equation_omml(label: str) -> list[OxmlElement]:
    """Return list of <m:oMath> XML elements (1 line or 2 lines for eq:hybrid)."""
    if label == "eq:r2":
        mu_hat = _om_hat(_om_r("μ", italic=True, bold=True))
        e_vec = _om_r("e", italic=True, bold=True)
        diff = e_vec + _om_r(" − ", italic=False) + _om_paren(e_vec + _om_r(" · ", italic=False) + mu_hat) + mu_hat
        lhs = _om_subsup(e_vec, _om_r("R2", italic=False), _om_r("′", italic=False))
        body = lhs + _om_r(" = ", italic=False) + _om_frac(diff, _om_norm2(diff))
        return [parse_xml(f'<m:oMath {nsdecls("m", "w")}>{body}</m:oMath>')]

    if label == "eq:tau":
        line1 = _om_sub(_om_r("τ", italic=True), _om_r("eff", italic=False)) + _om_paren(_om_r("q")) + _om_r(" = ", italic=False)
        arg = (
            _om_sub(_om_r("τ", italic=True), _om_r("cơ sở", italic=False))
            + _om_r(", ", italic=False)
            + _om_sub(_om_r("s", italic=True), _om_r("max", italic=False))
            + _om_paren(_om_r("q"))
            + _om_r("−", italic=False)
            + _om_sub(_om_r("δ", italic=True), _om_r("khoảng cách", italic=False))
        )
        line2 = _om_r("max", italic=False) + _om_paren(arg)
        return [
            parse_xml(f'<m:oMath {nsdecls("m", "w")}>{line1}</m:oMath>'),
            parse_xml(f'<m:oMath {nsdecls("m", "w")}>{line2}</m:oMath>'),
        ]

    if label == "eq:hybrid":
        line1 = (
            _om_sub(_om_r("S"), _om_r("lai", italic=False))
            + _om_paren(_om_r("u") + _om_r(", ", italic=False) + _om_r("q"))
            + _om_r(" = ", italic=False)
            + _om_r("α") + _om_r("cos", italic=False)
            + _om_paren(
                _om_sub(_om_r("e", bold=True), _om_r("q"))
                + _om_r(", ", italic=False)
                + _om_sub(_om_r("e", bold=True), _om_r("u"))
            )
        )
        line2 = (
            _om_r("+ ", italic=False)
            + _om_r("β")
            + _om_sub(_om_r("s"), _om_r("tên", italic=False))
            + _om_paren(_om_r("u") + _om_r(", ", italic=False) + _om_r("q"))
            + _om_r(" + ", italic=False)
            + _om_r("γ")
            + _om_sub(_om_r("s"), _om_r("quan hệ", italic=False))
            + _om_paren(_om_r("u") + _om_r(", ", italic=False) + _om_r("q"))
        )
        return [
            parse_xml(f'<m:oMath {nsdecls("m", "w")}>{line1}</m:oMath>'),
            parse_xml(f'<m:oMath {nsdecls("m", "w")}>{line2}</m:oMath>'),
        ]

    if label == "eq:f1ref":
        lhs = _om_sub(_om_r("F"), _om_r("1,từ chối", italic=False))
        r_dung = _om_sub(_om_r("R", italic=False), _om_r("đúng", italic=False))
        num = _om_r("2 · ", italic=False) + _om_r("P") + _om_r(" · ", italic=False) + r_dung
        den = _om_r("P") + _om_r(" + ", italic=False) + r_dung
        body = lhs + _om_r(" = ", italic=False) + _om_frac(num, den)
        return [parse_xml(f'<m:oMath {nsdecls("m", "w")}>{body}</m:oMath>')]

    if label == "eq:f1bal":
        lhs = _om_sub(_om_r("F"), _om_r("1,cân bằng", italic=False))
        r_dung = _om_sub(_om_r("R", italic=False), _om_r("đúng", italic=False))
        r_nham = _om_sub(_om_r("R", italic=False), _om_r("nhầm", italic=False))
        one_minus = _om_paren(_om_r("1 − ", italic=False) + r_nham)
        num = _om_r("2 · ", italic=False) + r_dung + _om_r(" · ", italic=False) + one_minus
        den = r_dung + _om_r(" + ", italic=False) + one_minus
        body = lhs + _om_r(" = ", italic=False) + _om_frac(num, den)
        return [parse_xml(f'<m:oMath {nsdecls("m", "w")}>{body}</m:oMath>')]

    raise ValueError(f"Unknown equation label: {label}")


def add_equation_block(doc: docx.Document, label: str, number: int):
    """Insert a borderless 2-column table inside a single column (~7.3 cm wide)."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(tbl)
    # 1 column width = (10773 - 1021 - 1021 - 454) / 2 = 4138 dxa (~7.3 cm)
    set_table_fixed_widths(tbl, [3700, 438])
    row = tbl.rows[0]
    set_row_cant_split(row)

    c_eq, c_num = row.cells[0], row.cells[1]
    set_cell_width_dxa(c_eq, 3700)
    set_cell_width_dxa(c_num, 438)
    set_cell_borders(c_eq)
    set_cell_borders(c_num)
    set_cell_margins(c_eq, top=40, bottom=40, left=0, right=40)
    set_cell_margins(c_num, top=40, bottom=40, left=20, right=0)
    c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    omaths = _build_equation_omml(label)
    p0 = c_eq.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(omaths) == 1 else WD_ALIGN_PARAGRAPH.LEFT
    p0.paragraph_format.space_before = Pt(1)
    p0.paragraph_format.space_after = Pt(1)
    p0.paragraph_format.first_line_indent = Pt(0)
    if len(omaths) > 1:
        p0.paragraph_format.left_indent = Cm(0.25)
    p0._p.append(omaths[0])

    for extra in omaths[1:]:
        px = c_eq.add_paragraph()
        px.alignment = WD_ALIGN_PARAGRAPH.LEFT
        px.paragraph_format.space_before = Pt(1)
        px.paragraph_format.space_after = Pt(1)
        px.paragraph_format.first_line_indent = Pt(0)
        px.paragraph_format.left_indent = Cm(0.65 if label == "eq:tau" else 1.05)
        px._p.append(extra)

    pn = c_num.paragraphs[0]
    pn.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    pn.paragraph_format.space_before = Pt(0)
    pn.paragraph_format.space_after = Pt(0)
    pn.paragraph_format.first_line_indent = Pt(0)
    rn = pn.add_run(f"({number})")
    set_run_font(rn, size_pt=9.5, italic=False)


# ---------------------------------------------------------------------------
# BibTeX / BBL parsing
# ---------------------------------------------------------------------------

def clean_latex_text(s: str) -> str:
    """Clean LaTeX escapes and braces inside bibliography strings."""
    s = s.replace("{\\DJ}", "Đ").replace("\\DJ ", "Đ").replace("\\DJ", "Đ")
    for pat, rep in [
        (r'\{\\"a\}', 'ä'), (r'\\"a', 'ä'),
        (r'\{\\"o\}', 'ö'), (r'\\"o', 'ö'),
        (r'\{\\"u\}', 'ü'), (r'\\"u', 'ü'),
        (r'\{\\"e\}', 'ë'), (r'\\"e', 'ë'),
        (r'\{\\"i\}', 'ï'), (r'\\"i', 'ï'),
        (r"\\'{e}", 'é'), (r"\\`{e}", 'è'),
        (r"\\'{a}", 'á'), (r"\\'{o}", 'ó'), (r"\\'{i}", 'í'), (r"\\'{u}", 'ú'),
        (r"\\~{n}", 'ñ'),
    ]:
        s = re.sub(pat, rep, s)
    s = s.replace("\\&", "&").replace("\\%", "%").replace("\\_", "_")
    s = s.replace("~", " ").replace("---", "—").replace("--", "–")
    s = s.replace("\\newblock", " ")
    # Remove single-layer protective braces around words
    while True:
        ns = re.sub(r"\{([^{}]*)\}", r"\1", s)
        if ns == s:
            break
        s = ns
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_bbl(bbl_path: Path) -> tuple[dict[str, tuple[str, str]], list[list[tuple[str, bool]]]]:
    """Return (cite_map, ref_entries).

    cite_map: {key: (label, year)}
    ref_entries: list of bibliography items, each a list of (text, is_italic) segments.
    """
    raw = bbl_path.read_text(encoding="utf-8")
    m = re.search(r"\\begin\{thebibliography\}\{.*?\}(.*?)\\end\{thebibliography\}", raw, re.S)
    if not m:
        raise ValueError("Cannot find thebibliography in main.bbl")
    body = m.group(1).strip()
    blocks = re.split(r"\\bibitem", body)[1:]

    cite_map: dict[str, tuple[str, str]] = {}
    ref_entries: list[list[tuple[str, bool]]] = []

    for blk in blocks:
        bm = re.match(r"\[(.*?)\]\{(.*?)\}(.*)", blk, re.S)
        if not bm:
            continue
        opt_label, key, content = bm.group(1).strip(), bm.group(2).strip(), bm.group(3).strip()
        if "," in opt_label:
            lbl, yr = opt_label.rsplit(",", 1)
            cite_map[key] = (clean_latex_text(lbl.strip()), yr.strip())
        else:
            cite_map[key] = (clean_latex_text(opt_label), "")

        # Flatten newlines inside entry
        content = re.sub(r"\s+", " ", content).replace("\\newblock ", "")
        # Extract URL cleanly (no trailing period)
        url = ""
        um = re.search(r"\\url\{([^}]+)\}\.?\s*$", content)
        if um:
            url = um.group(1).strip()
            content = content[: um.start()].strip()

        # Parse {\em ...} segments into (text, italic)
        segs: list[tuple[str, bool]] = []
        pos = 0
        for em in re.finditer(r"\{\\em\s+((?:[^{}]|\{[^{}]*\})*)\}", content):
            if em.start() > pos:
                segs.append((clean_latex_text(content[pos : em.start()]), False))
            segs.append((clean_latex_text(em.group(1)), True))
            pos = em.end()
        if pos < len(content):
            segs.append((clean_latex_text(content[pos:]), False))

        # Preserve proper spacing between segments
        out_segs: list[tuple[str, bool]] = []
        # Re-split raw without losing boundary spaces
        pos = 0
        for em in re.finditer(r"\{\\em\s+((?:[^{}]|\{[^{}]*\})*)\}", content):
            before = content[pos : em.start()]
            if before:
                lead = " " if before.startswith(" ") else ""
                trail = " " if before.endswith(" ") else ""
                cleaned = clean_latex_text(before)
                if cleaned:
                    out_segs.append((lead + cleaned + trail, False))
                elif lead or trail:
                    out_segs.append((" ", False))
            inner = clean_latex_text(em.group(1))
            if inner:
                out_segs.append((inner, True))
            pos = em.end()
        after = content[pos:]
        if after:
            lead = " " if after.startswith(" ") else ""
            cleaned = clean_latex_text(after)
            if cleaned:
                out_segs.append((lead + cleaned, False))

        if url:
            if out_segs and not out_segs[-1][0].endswith((" ", "\n")):
                out_segs.append((" ", False))
            out_segs.append((url, False))
        ref_entries.append(out_segs)

    return cite_map, ref_entries


# ---------------------------------------------------------------------------
# Inline LaTeX -> Word runs parser (supports text, citations, math)
# ---------------------------------------------------------------------------

def _extract_brace_arg(s: str, open_idx: int) -> tuple[str, int]:
    """Given s[open_idx] == '{', return (content, index_after_closing_brace)."""
    depth = 0
    i = open_idx
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] in "{}":
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i], i + 1
        i += 1
    raise ValueError(f"Unmatched brace at {open_idx}: {s[open_idx:open_idx+40]}")


def _emit_inline_math(p, expr: str, *, size_pt: float = 10.0, bold: bool = False):
    """Render simple inline LaTeX math expressions cleanly as formatted Word runs."""
    e = expr.strip()
    # Exact common mappings first
    exact = {
        r"^{\circ}": [("°", False, False, True)],
        r"\rightarrow": [("→", False, False, False)],
        r"\cdot": [("·", False, False, False)],
        r"\|\cdot\|_2": [("‖·‖", False, False, False), ("2", False, True, False)],
        r"\mathbf{e}": [("e", False, False, False, True)],
        r"\boldsymbol{\mu}": [("μ", True, False, False, True)],
        r"\hat{\boldsymbol{\mu}} = \boldsymbol{\mu}/\|\boldsymbol{\mu}\|_2": [
            ("μ\u0302", True, False, False, True),
            (" = ", False, False, False, False),
            ("μ", True, False, False, True),
            ("/‖", False, False, False, False),
            ("μ", True, False, False, True),
            ("‖", False, False, False, False),
            ("2", False, True, False, False),
        ],
        r"\mathbf{e}'_{\text{R2}}": [
            ("e", True, False, False, True),
            ("′", False, False, True, False),
            ("R2", False, True, False, False),
        ],
        r"s_{\max}(q)": [("s", True), ("max", False, True), ("(", False), ("q", True), (")", False)],
        r"\tau_{\text{eff}}(q)": [("τ", True), ("eff", False, True), ("(", False), ("q", True), (")", False)],
        r"\tau_{\text{cơ sở}}": [("τ", True), ("cơ sở", False, True)],
        r"\delta_{\text{khoảng cách}}": [("δ", True), ("khoảng cách", False, True)],
        r"S_{\text{lai}}(u,q)": [("S", True), ("lai", False, True), ("(", False), ("u", True), (", ", False), ("q", True), (")", False)],
        r"\mathbf{e}_q": [("e", True, False, False, True), ("q", True, True)],
        r"\mathbf{e}_u": [("e", True, False, False, True), ("u", True, True)],
        r"\cos(\mathbf{e}_q,\mathbf{e}_u)": [
            ("cos(", False), ("e", True, False, False, True), ("q", True, True),
            (", ", False), ("e", True, False, False, True), ("u", True, True), (")", False),
        ],
        r"s_{\text{tên}}(u,q)": [("s", True), ("tên", False, True), ("(", False), ("u", True), (", ", False), ("q", True), (")", False)],
        r"s_{\text{quan hệ}}(u,q)": [("s", True), ("quan hệ", False, True), ("(", False), ("u", True), (", ", False), ("q", True), (")", False)],
        r"\alpha, \beta, \gamma": [("α", True), (", ", False), ("β", True), (", ", False), ("γ", True)],
        r"\mathrm{R}_{\text{đúng}}": [("R", False), ("đúng", False, True)],
        r"\mathrm{R}_{\text{nhầm}}": [("R", False), ("nhầm", False, True)],
        r"F_1": [("F", True), ("1", False, True)],
        r"F_{1,\text{từ chối}}": [("F", True), ("1,từ chối", False, True)],
        r"F_{1,\text{cân bằng}}": [("F", True), ("1,cân bằng", False, True)],
        r"F_{1,\text{từ chối}} = 0,9831": [("F", True), ("1,từ chối", False, True), (" = 0,9831", False)],
        r"^{1}": [("1", False, False, True)],
        r"^{2}": [("2", False, False, True)],
        r"^{3}": [("3", False, False, True)],
        r"^{1,2}": [("1,2", False, False, True)],
        r"^{1,*}": [("1,*", False, False, True)],
    }
    if e in exact:
        for spec in exact[e]:
            txt = spec[0]
            it = spec[1] if len(spec) > 1 else False
            sub = spec[2] if len(spec) > 2 else False
            sup = spec[3] if len(spec) > 3 else False
            bld = spec[4] if len(spec) > 4 else bold
            r = p.add_run(txt)
            set_run_font(r, size_pt=size_pt, bold=bld, italic=it, subscript=sub, superscript=sup)
        return

    # Single-letter math variables (q, u, P)
    if re.fullmatch(r"[A-Za-z]", e):
        r = p.add_run(e)
        set_run_font(r, size_pt=size_pt, bold=bold, italic=True)
        return

    raise ValueError(f"Unhandled inline math: {expr!r}")


def add_latex_inline(
    p,
    text: str,
    cite_map: dict[str, tuple[str, str]],
    *,
    size_pt: float = 10.0,
    bold: bool = False,
    italic: bool = False,
):
    """Parse LaTeX inline markup and append formatted Word runs to paragraph `p`."""
    i = 0
    buf: list[str] = []

    def flush():
        if buf:
            s = "".join(buf)
            buf.clear()
            if s:
                r = p.add_run(s)
                set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)

    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "$":
            flush()
            j = text.find("$", i + 1)
            if j == -1:
                raise ValueError(f"Unclosed $ in: {text}")
            _emit_inline_math(p, text[i + 1 : j], size_pt=size_pt, bold=bold)
            i = j + 1
            continue
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt in "%$&_{}#":
                buf.append(nxt)
                i += 2
                continue
            if nxt == " ":
                buf.append(" ")
                i += 2
                continue
            cm = re.match(r"\\([a-zA-Z]+)", text[i:])
            if cm:
                cmd = cm.group(1)
                after_cmd = i + len(cm.group(0))
                if cmd == "dots":
                    buf.append("…")
                    i = after_cmd
                    continue
                if cmd == "textperthousand":
                    buf.append("‰")
                    if after_cmd < n and text[after_cmd : after_cmd + 1] == "\\":
                        i = after_cmd + 1
                    else:
                        i = after_cmd
                    continue
                if cmd == "textbf" and after_cmd < n and text[after_cmd] == "{":
                    flush()
                    inner, end_i = _extract_brace_arg(text, after_cmd)
                    add_latex_inline(p, inner, cite_map, size_pt=size_pt, bold=True, italic=italic)
                    i = end_i
                    continue
                if cmd == "textit" and after_cmd < n and text[after_cmd] == "{":
                    flush()
                    inner, end_i = _extract_brace_arg(text, after_cmd)
                    add_latex_inline(p, inner, cite_map, size_pt=size_pt, bold=bold, italic=True)
                    i = end_i
                    continue
                if cmd == "figref" and after_cmd < n and text[after_cmd] == "{":
                    flush()
                    key, end_i = _extract_brace_arg(text, after_cmd)
                    buf.append(FIG_NUMS[key])
                    i = end_i
                    continue
                if cmd == "tabref" and after_cmd < n and text[after_cmd] == "{":
                    flush()
                    key, end_i = _extract_brace_arg(text, after_cmd)
                    buf.append(TAB_NUMS[key])
                    i = end_i
                    continue
                if cmd == "citep" and after_cmd < n and text[after_cmd] == "{":
                    flush()
                    keys_s, end_i = _extract_brace_arg(text, after_cmd)
                    parts = []
                    for k in [x.strip() for x in keys_s.split(",") if x.strip()]:
                        lbl, yr = cite_map[k]
                        parts.append(f"{lbl}, {yr}")
                    buf.append("(" + "; ".join(parts) + ")")
                    i = end_i
                    continue
                if cmd == "citet" and after_cmd < n and text[after_cmd] == "{":
                    flush()
                    keys_s, end_i = _extract_brace_arg(text, after_cmd)
                    parts = []
                    for k in [x.strip() for x in keys_s.split(",") if x.strip()]:
                        lbl, yr = cite_map[k]
                        parts.append(f"{lbl} ({yr})")
                    buf.append("; ".join(parts))
                    i = end_i
                    continue
                raise ValueError(f"Unhandled LaTeX command \\{cmd} in: {text[i:i+40]}")
        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            buf.append("–")
            i += 2
            continue
        if ch == "~":
            buf.append(" ")
            i += 1
            continue
        buf.append(ch)
        i += 1
    flush()


# ---------------------------------------------------------------------------
# Styled paragraphs, tables, and figures builders
# ---------------------------------------------------------------------------

def add_body_para(doc: docx.Document, text: str, cite_map: dict, *, first_line: bool = True,
                  space_before_pt: float = 3.0, space_after_pt: float = 3.0):
    p = doc.add_paragraph(style="Text")
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(space_before_pt)
    pf.space_after = Pt(space_after_pt)
    pf.line_spacing = 1.05
    pf.first_line_indent = Cm(0.5) if first_line else Cm(0)
    add_latex_inline(p, text, cite_map, size_pt=10.0)
    return p


def add_list_item(doc: docx.Document, marker: str, text: str, cite_map: dict):
    p = doc.add_paragraph(style="Text")
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.left_indent = Cm(0.52)
    pf.first_line_indent = Cm(-0.34)
    pf.space_before = Pt(1.5)
    pf.space_after = Pt(2.0)
    pf.line_spacing = 1.05
    rm = p.add_run(f"{marker}\t" if marker.endswith(".") else f"{marker} ")
    set_run_font(rm, size_pt=10.0, bold=False)
    if marker.endswith("."):
        pf.tab_stops.add_tab_stop(Cm(0.52))
    add_latex_inline(p, text, cite_map, size_pt=10.0)
    return p


def add_heading_1(doc: docx.Document, title: str, *, numbered: bool = True):
    p = doc.add_paragraph(style="Heading 1")
    pPr = p._p.get_or_add_pPr()
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    if not numbered:
        numPr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        numId = OxmlElement("w:numId")
        numId.set(qn("w:val"), "0")
        numPr.append(ilvl)
        numPr.append(numId)
        pPr.append(numPr)
        pf.left_indent = Cm(0)
        pf.first_line_indent = Cm(0)
    else:
        pf.left_indent = Cm(0.95)
        pf.first_line_indent = Cm(-0.45)
    r = p.add_run(title.upper())
    set_run_font(r, size_pt=10.0, bold=True)
    return p


def add_heading_2(doc: docx.Document, title: str):
    p = doc.add_paragraph(style="Heading 2")
    pf = p.paragraph_format
    pf.left_indent = Cm(1.25)
    pf.first_line_indent = Cm(-0.75)
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(title)
    set_run_font(r, size_pt=10.0, bold=True, italic=False)
    return p


def add_table_caption(doc: docx.Document, number: int, caption_tex: str, cite_map: dict):
    p = doc.add_paragraph(style="Text")
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.space_before = Pt(4)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    r = p.add_run(f"Bảng {number}. ")
    set_run_font(r, size_pt=9.5, bold=True)
    add_latex_inline(p, caption_tex, cite_map, size_pt=9.5, bold=True)
    return p


def add_figure_caption(doc: docx.Document, number: int, caption_tex: str, cite_map: dict):
    p = doc.add_paragraph(style="Text")
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(3)
    pf.space_after = Pt(4)
    r = p.add_run(f"Hình {number}. ")
    set_run_font(r, size_pt=9.5, bold=True)
    add_latex_inline(p, caption_tex, cite_map, size_pt=9.5, bold=True)
    return p


def add_table_note(doc: docx.Document, note_tex: str, cite_map: dict):
    p = doc.add_paragraph(style="Note")
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(3)
    pf.space_after = Pt(3)
    r = p.add_run("Ghi chú: ")
    set_run_font(r, size_pt=9.0, italic=True, bold=False)
    add_latex_inline(p, note_tex, cite_map, size_pt=9.0, italic=True)
    return p


def _fill_cell(cell, text_tex: str, cite_map: dict, *, width_dxa: int, align, size_pt: float,
               bold: bool = False, italic: bool = False, margins=(45, 45, 70, 70)):
    set_cell_width_dxa(cell, width_dxa)
    set_cell_margins(cell, top=margins[0], bottom=margins[1], left=margins[2], right=margins[3])
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    if text_tex:
        add_latex_inline(p, text_tex, cite_map, size_pt=size_pt, bold=bold, italic=italic)


def _apply_booktabs_table_style(tbl, header_rows: int = 1):
    tbl.style = "table"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(tbl)
    n_rows = len(tbl.rows)
    for r_idx, row in enumerate(tbl.rows):
        set_row_cant_split(row)
        if r_idx < header_rows:
            set_row_header(row)
        top = ("single", 10, "000000") if r_idx == 0 else None
        bot = None
        if r_idx == header_rows - 1:
            bot = ("single", 6, "000000")
        elif r_idx == n_rows - 1:
            bot = ("single", 10, "000000")
        for cell in row.cells:
            set_cell_borders(cell, top=top, bottom=bot)


def add_fullwidth_table_1(doc: docx.Document, caption: str, cite_map: dict):
    add_section_break(doc, prev_num_cols=2)
    add_table_caption(doc, 1, caption, cite_map)
    # Total usable width = 10773 - 2042 = 8731 dxa (15.4 cm)
    widths = [1920, 2040, 1120, 3651]
    rows_data = [
        ("Tầng kiến trúc", "Loại nút chính", "Số lượng", "Vai trò chính"),
        ("Tầng 1: Văn bản gốc", "Bài viết / Đoạn văn", "435 / 5.130", "Lưu bài viết gốc, câu trích dẫn và vector tìm kiếm"),
        ("Tầng 2: Phân loại cây trồng", "Phân loại sinh học / Nhóm cây", "348 / 13", "Phân loại theo khoa học (Giới--Loài) và 13 nhóm cây"),
        ("Tầng 3: Cây và giống cây", "Cây / Phân nhóm / Giống", "155 / 224 / 687", "Quản lý từ loài cây xuống từng giống, tránh trùng tên"),
        ("Tầng 4: Khái niệm nông nghiệp", "12 nhóm khái niệm", "8.176", "Tính trạng, sâu bệnh, môi trường, vật tư, địa danh\\dots"),
        ("Tầng 5: Dữ kiện có ngữ cảnh", "Quan sát / Canh tác / Đặc trị", "14.204", "Lưu số liệu, kỹ thuật canh tác và đặc trị kèm điều kiện, nguồn"),
        ("Tầng 6: Nhóm chủ đề tổng hợp", "Cụm Louvain (cấp 0 / 1)", "204 / 59", "Gom nhóm nút liên quan để tóm tắt câu hỏi khái quát"),
    ]
    tbl = doc.add_table(rows=len(rows_data) + 1, cols=4)
    set_table_fixed_widths(tbl, widths)
    aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT]
    for r_idx, rdata in enumerate(rows_data):
        for c_idx, val in enumerate(rdata):
            _fill_cell(
                tbl.rows[r_idx].cells[c_idx],
                val,
                cite_map,
                width_dxa=widths[c_idx],
                align=aligns[c_idx],
                size_pt=8.4,
                bold=(r_idx == 0),
                margins=(34, 34, 65, 65),
            )
    # Summary row with merged cols 0..1
    last_r = tbl.rows[-1]
    merged = last_r.cells[0].merge(last_r.cells[1])
    _fill_cell(merged, "Tổng số khái niệm / Quan hệ đã kiểm chứng", cite_map,
               width_dxa=widths[0] + widths[1], align=WD_ALIGN_PARAGRAPH.LEFT, size_pt=8.4, bold=True, margins=(34, 34, 65, 65))
    _fill_cell(last_r.cells[2], "9.603 / 13.760", cite_map,
               width_dxa=widths[2], align=WD_ALIGN_PARAGRAPH.RIGHT, size_pt=8.4, bold=True, margins=(34, 34, 65, 65))
    _fill_cell(last_r.cells[3], "Gồm 28 loại quan hệ giữa cây, giống, sâu bệnh, vật tư và vùng trồng", cite_map,
               width_dxa=widths[3], align=WD_ALIGN_PARAGRAPH.LEFT, size_pt=8.4, margins=(34, 34, 65, 65))

    _apply_booktabs_table_style(tbl, header_rows=1)
    # Add midrule before last summary row
    for c in tbl.rows[-2].cells:
        set_cell_borders(c, bottom=("single", 4, "666666"))
    add_section_break(doc, prev_num_cols=1)


def add_fullwidth_table_2(doc: docx.Document, caption: str, cite_map: dict):
    add_section_break(doc, prev_num_cols=2)
    add_table_caption(doc, 2, caption, cite_map)
    widths = [3251, 1320, 1320, 1340, 1500]
    tbl = doc.add_table(rows=11, cols=5)
    set_table_fixed_widths(tbl, widths)

    hdr = ["Nhóm chỉ tiêu và chỉ số kiểm tra", "GĐ 1 (422 bài)", "GĐ 2 (435 bài)", "GĐ 3 (Làm sạch)", "GĐ 4 (Hoàn thiện)"]
    for ci, h in enumerate(hdr):
        _fill_cell(tbl.rows[0].cells[ci], h, cite_map, width_dxa=widths[ci],
                   align=WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.RIGHT,
                   size_pt=8.6, bold=True, margins=(50, 50, 65, 65))

    def _subhdr(r_idx: int, label: str):
        m = tbl.rows[r_idx].cells[0].merge(tbl.rows[r_idx].cells[4])
        _fill_cell(m, label, cite_map, width_dxa=sum(widths), align=WD_ALIGN_PARAGRAPH.LEFT,
                   size_pt=8.6, italic=True, margins=(45, 35, 65, 65))

    def _data(r_idx: int, vals: list[str], bold_last: bool = True):
        for ci, v in enumerate(vals):
            _fill_cell(
                tbl.rows[r_idx].cells[ci],
                v,
                cite_map,
                width_dxa=widths[ci],
                align=WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.RIGHT,
                size_pt=8.6,
                bold=(bold_last and ci == 4),
                margins=(40, 40, 65, 65),
            )

    _subhdr(1, "Quy mô kho ngữ liệu và đồ thị")
    _data(2, ["  Bài viết / Đoạn văn bản", "422 / 4.932", "435 / 5.130", "435 / 5.130", "435 / 5.130"])
    _data(3, ["  Khái niệm (cục bộ)", "9.445", "10.077", "9.606", "9.603"])
    _data(4, ["  Dữ kiện có ngữ cảnh (Tầng 5)", "13.816", "14.328", "14.204", "14.204"])
    _data(5, ["  Quan hệ ngữ nghĩa / Cụm Louvain", "12.424 / 147", "13.546 / 163", "13.551 / 282", "13.760 / 263"])
    _data(6, ["  Tổng nút / Cạnh trên Neo4j AuraDB", "28.763 / 101.373", "30.134 / 107.721", "29.658 / 106.536", "29.640 / 106.831"])
    _subhdr(7, "Chỉ số chất lượng và kiểm soát lỗi")
    _data(8, ["  Lỗi nghiêm trọng / Thiếu liên kết phân loại", "--", "965 / 669", "0 / 145", "0 / 36"])
    _data(9, ["  Mục nghi xung đột số liệu", "297", "302", "29", "32"])
    _data(10, ["  Lỗi cấu trúc đồ thị (SHACL)", "0", "0", "0", "0"])

    _apply_booktabs_table_style(tbl, header_rows=1)
    for c in tbl.rows[6].cells:
        set_cell_borders(c, bottom=("single", 4, "888888"))
    add_section_break(doc, prev_num_cols=1)


def add_fullwidth_table_3(doc: docx.Document, caption: str, note: str, cite_map: dict):
    add_section_break(doc, prev_num_cols=2)
    add_table_caption(doc, 3, caption, cite_map)
    widths = [3471, 1730, 1730, 1800]
    rows_data = [
        ("Chỉ số đánh giá", "Thuần vector", "Truy xuất lai", "Chênh lệch"),
        ("Tỷ lệ đạt toàn tập", "35,00\\%", "\\textbf{60,00\\%}", "+25,00 điểm \\%"),
        ("Nhóm câu hỏi trong kho", "28,57\\%", "\\textbf{54,29\\%}", "+25,71 điểm \\%"),
        ("Truy vấn 1 bước", "68,57\\%", "\\textbf{82,86\\%}", "+14,29 điểm \\%"),
        ("Truy vấn 2 bước", "16,67\\%", "\\textbf{63,33\\%}", "+46,66 điểm \\%"),
        ("Truy vấn 3 bước", "3,33\\%", "\\textbf{30,00\\%}", "+26,67 điểm \\%"),
        ("Điểm chính xác trung bình (thang 1--5)", "2,942", "\\textbf{3,900}", "+0,958 điểm"),
        ("Độ bám sát nguồn", "0,5017", "\\textbf{0,7729}", "+0,2712"),
        ("Tỷ lệ chặn đúng câu hỏi bẫy", "80,00\\%", "\\textbf{100,00\\%}", "+20,00 điểm \\%"),
        ("Điểm $F_{1,\\text{từ chối}}$ / $F_{1,\\text{cân bằng}}$", "0,4364 / 0,7652", "\\textbf{1,0000 / 1,0000}", "+0,5636 / +0,2348"),
    ]
    tbl = doc.add_table(rows=len(rows_data), cols=4)
    set_table_fixed_widths(tbl, widths)
    for r_idx, rdata in enumerate(rows_data):
        for c_idx, val in enumerate(rdata):
            align = (
                WD_ALIGN_PARAGRAPH.LEFT if c_idx in (0, 3) and r_idx > 0
                else (WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            )
            _fill_cell(
                tbl.rows[r_idx].cells[c_idx],
                val,
                cite_map,
                width_dxa=widths[c_idx],
                align=align,
                size_pt=8.8,
                bold=(r_idx == 0),
                margins=(42, 42, 70, 70),
            )
    _apply_booktabs_table_style(tbl, header_rows=1)
    for mr in (2, 5):
        for c in tbl.rows[mr].cells:
            set_cell_borders(c, bottom=("single", 4, "888888"))
    add_table_note(doc, note, cite_map)
    add_section_break(doc, prev_num_cols=1)


def add_fullwidth_table_4(doc: docx.Document, caption: str, note: str, cite_map: dict):
    add_section_break(doc, prev_num_cols=2)
    add_table_caption(doc, 4, caption, cite_map)
    widths = [2581, 1025, 1025, 1025, 1025, 1025, 1025]
    tbl = doc.add_table(rows=7, cols=7)
    set_table_fixed_widths(tbl, widths)

    # Row 0 & Row 1 merged headers
    m0 = tbl.rows[0].cells[0].merge(tbl.rows[1].cells[0])
    _fill_cell(m0, "Cấu hình đánh giá", cite_map, width_dxa=widths[0],
               align=WD_ALIGN_PARAGRAPH.LEFT, size_pt=8.4, bold=True, margins=(45, 45, 55, 55))
    m1 = tbl.rows[0].cells[1].merge(tbl.rows[0].cells[3])
    _fill_cell(m1, "Định tuyến & bảo toàn (%)", cite_map, width_dxa=sum(widths[1:4]),
               align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=8.4, bold=True, margins=(45, 35, 45, 45))
    m2 = tbl.rows[0].cells[4].merge(tbl.rows[0].cells[6])
    _fill_cell(m2, "Điểm chất lượng chấm mù (1–5)", cite_map, width_dxa=sum(widths[4:7]),
               align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=8.4, bold=True, margins=(45, 35, 45, 45))

    sub_hdrs = ["Chọn kiểu hỏi", "Số đoạn lấy", "Giữ số liệu", "Mạch lạc", "Sửa câu hỏi", "Chọn cách tìm"]
    for i, sh in enumerate(sub_hdrs, start=1):
        _fill_cell(tbl.rows[1].cells[i], sh, cite_map, width_dxa=widths[i],
                   align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=8.2, bold=True, margins=(35, 45, 40, 40))

    body_rows = [
        (["Quy tắc cố định (không AI)", "80,8", "48,3", "--*", "1,800", "2,817", "3,017"], False),
        (["Qwen2.5-0.5B (379 MB)", "92,5", "70,0", "87,9", "1,792", "2,575", "4,217"], False),
        (["Qwen3-1.7B (bản gốc)", "90,8", "62,5", "73,8", "1,800", "3,058", "3,975"], False),
        (["Qwen3-1.7B (tinh chỉnh bước 1)", "93,3", "92,5", "99,1", "2,392", "4,100", "4,533"], False),
        (["Qwen3-1.7B (tinh chỉnh chọn lọc)", "96,7", "96,7", "100,0", "2,392", "4,508", "4,617"], True),
    ]
    for offset, (vals, is_bold) in enumerate(body_rows):
        r_idx = 2 + offset
        for ci, v in enumerate(vals):
            _fill_cell(tbl.rows[r_idx].cells[ci], v, cite_map, width_dxa=widths[ci],
                       align=WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER,
                       size_pt=8.3, bold=is_bold, margins=(40, 40, 50, 50))

    _apply_booktabs_table_style(tbl, header_rows=2)
    # cmidrule under grouped header cols 1-3 and 4-6
    for ci in range(1, 7):
        set_cell_borders(tbl.rows[0].cells[ci], top=("single", 10, "000000"), bottom=("single", 4, "000000"))
    add_table_note(doc, note, cite_map)
    add_section_break(doc, prev_num_cols=1)


def add_fullwidth_figure(doc: docx.Document, number: int, img_name: str, caption: str,
                         cite_map: dict, *, width_cm: float = 15.0, border: bool = False):
    add_section_break(doc, prev_num_cols=2)
    img_path = FIG_DIR / img_name
    if border:
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_fixed_widths(tbl, [int(round((width_cm + 0.25) * 567))])
        c = tbl.rows[0].cells[0]
        set_cell_borders(
            c,
            top=("single", 4, "B0B0B0"),
            bottom=("single", 4, "B0B0B0"),
            left=("single", 4, "B0B0B0"),
            right=("single", 4, "B0B0B0"),
        )
        set_cell_margins(c, top=40, bottom=40, left=40, right=40)
        set_row_cant_split(tbl.rows[0])
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(img_path), width=Cm(width_cm))
    else:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(img_path), width=Cm(width_cm))
    add_figure_caption(doc, number, caption, cite_map)
    add_section_break(doc, prev_num_cols=1)


def add_fullwidth_figure_3(doc: docx.Document, caption: str, cite_map: dict):
    add_section_break(doc, prev_num_cols=2)
    # 2 side-by-side Neo4j Browser images matching main.tex (0.45 / 0.525)
    tbl = doc.add_table(rows=2, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(tbl)
    w_left, w_gap, w_right = 4030, 220, 4481
    set_table_fixed_widths(tbl, [w_left, w_gap, w_right])

    bdr = ("single", 4, "C0C0C0")
    for ci, (w, img_name, img_w_cm) in enumerate([
        (w_left, "fig_neo4j_taxonomy_real.png", 6.85),
        (w_gap, "", 0),
        (w_right, "fig_neo4j_agronomic_real.png", 7.65),
    ]):
        c = tbl.rows[0].cells[ci]
        set_cell_width_dxa(c, w)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_with_next = True
        if img_name:
            set_cell_borders(c, top=bdr, bottom=bdr, left=bdr, right=bdr)
            set_cell_margins(c, top=40, bottom=40, left=40, right=40)
            p.add_run().add_picture(str(FIG_DIR / img_name), width=Cm(img_w_cm))
        else:
            set_cell_borders(c)
            set_cell_margins(c, top=0, bottom=0, left=0, right=0)

    sub_caps = [
        (w_left, "(a) Cây phân cấp thực vật học từ Giới xuống Ngành, Lớp, Bộ, Họ, Phân họ, Chi, Loài, Dưới loài và Cây trồng"),
        (w_gap, ""),
        (w_right, "(b) Cây phân cấp nông học từ Nhóm cây xuống Cây trồng, Phân nhóm, Giống cây, dữ kiện năng suất và nguồn trích"),
    ]
    for ci, (w, scap) in enumerate(sub_caps):
        c = tbl.rows[1].cells[ci]
        set_cell_width_dxa(c, w)
        set_cell_borders(c)
        set_cell_margins(c, top=35, bottom=10, left=20, right=20)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_with_next = True
        if scap:
            r = p.add_run(scap)
            set_run_font(r, size_pt=8.5, italic=False)

    set_row_cant_split(tbl.rows[0])
    set_row_cant_split(tbl.rows[1])
    add_figure_caption(doc, 3, caption, cite_map)
    add_section_break(doc, prev_num_cols=1)


# ---------------------------------------------------------------------------
# Front matter & metadata extraction
# ---------------------------------------------------------------------------

def extract_macro(tex: str, name: str) -> str:
    idx = tex.find(f"\\{name}{{")
    if idx == -1:
        raise ValueError(f"Macro \\{name} not found in main.tex")
    brace_start = idx + len(name) + 1
    content, _ = _extract_brace_arg(tex, brace_start)
    return content.strip()


def clear_paragraph(p):
    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)


def update_header_footer(doc: docx.Document):
    """Update journal issue label in header to match main.tex."""
    for sec in doc.sections[:1]:
        for p in sec.header.paragraphs:
            clear_paragraph(p)
            r1 = p.add_run("Tạp chí Khoa học Đại học Cần Thơ\t\t")
            set_run_font(r1, size_pt=8.5, italic=True)
            r2 = p.add_run("Tập …, Số … A (202…): trang–trang")
            set_run_font(r2, size_pt=8.5, italic=True)


def populate_front_matter(doc: docx.Document, tex: str, cite_map: dict):
    title_vi = extract_macro(tex, "ctutitlevi")
    title_en = extract_macro(tex, "ctutitleen")
    doi = extract_macro(tex, "ctudoi")
    corresponding = extract_macro(tex, "ctucorresponding")
    abstract_vi = extract_macro(tex, "ctuabstractvi")
    keywords_vi = extract_macro(tex, "ctukeywordsvi")
    abstract_en = extract_macro(tex, "ctuabstracten")
    keywords_en = extract_macro(tex, "ctukeywordsen")

    # Body paragraphs before section break [8]:
    # [0] banner image, [1] DOI, [2] Title, [3] Author, [4..6] Author Note, [7] Front-matter table, [8] sectPr
    p_doi = doc.paragraphs[1]
    clear_paragraph(p_doi)
    p_doi.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p_doi.add_run(f"DOI:{doi}")
    set_run_font(r, size_pt=10.0, italic=True)

    p_title = doc.paragraphs[2]
    clear_paragraph(p_title)
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(4)
    r = p_title.add_run(title_vi)
    set_run_font(r, size_pt=12.0, bold=True)

    p_authors = doc.paragraphs[3]
    clear_paragraph(p_authors)
    p_authors.paragraph_format.space_before = Pt(2)
    p_authors.paragraph_format.space_after = Pt(1)
    add_latex_inline(
        p_authors,
        extract_macro(tex, "ctuauthorsvi"),
        cite_map,
        size_pt=10.0,
        bold=False,
    )

    # Replace Author Note lines [4], [5], insert one more before [6] (*Tác giả liên hệ)
    affils_vi = [
        ("1", "Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ, Việt Nam"),
        ("2", "Trung tâm Công nghệ Phần mềm, Đại học Cần Thơ, Việt Nam"),
        ("3", "Trường Nông nghiệp, Đại học Cần Thơ, Việt Nam"),
    ]
    for idx, (num, text) in enumerate(affils_vi[:2]):
        p = doc.paragraphs[4 + idx]
        clear_paragraph(p)
        p.paragraph_format.space_before = Pt(0.5)
        p.paragraph_format.space_after = Pt(0.5)
        rs = p.add_run(num)
        set_run_font(rs, size_pt=9.2, italic=True, superscript=True)
        rt = p.add_run(text)
        set_run_font(rt, size_pt=9.2, italic=True)

    # Insert 3rd affiliation before paragraph [6]
    p_corr = doc.paragraphs[6]
    p_aff3 = p_corr.insert_paragraph_before(style="Author Note")
    p_aff3.paragraph_format.space_before = Pt(0.5)
    p_aff3.paragraph_format.space_after = Pt(0.5)
    rs3 = p_aff3.add_run("3")
    set_run_font(rs3, size_pt=9.2, italic=True, superscript=True)
    rt3 = p_aff3.add_run(affils_vi[2][1])
    set_run_font(rt3, size_pt=9.2, italic=True)

    clear_paragraph(p_corr)
    p_corr.paragraph_format.space_before = Pt(1)
    p_corr.paragraph_format.space_after = Pt(4)
    rc1 = p_corr.add_run("*Tác giả liên hệ (Corresponding author): ")
    set_run_font(rc1, size_pt=9.2, italic=True)
    rc2 = p_corr.add_run(corresponding)
    set_run_font(rc2, size_pt=9.2, italic=True)

    # Front-matter table (Article Information | TÓM TẮT / ABSTRACT)
    t0 = doc.tables[0]
    c_left, c_right = t0.rows[0].cells[0], t0.rows[0].cells[1]

    # Populate left cell cleanly
    for p in list(c_left.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    pl = c_left.paragraphs[0]
    clear_paragraph(pl)
    pl.paragraph_format.space_before = Pt(4)
    pl.paragraph_format.space_after = Pt(4)
    pl.paragraph_format.first_line_indent = Pt(0)
    r = pl.add_run("Thông tin chung (Article Information)")
    set_run_font(r, size_pt=9.5, bold=True, italic=True)

    p_dates = c_left.add_paragraph()
    p_dates.paragraph_format.space_before = Pt(4)
    p_dates.paragraph_format.space_after = Pt(6)
    p_dates.paragraph_format.line_spacing = 1.1
    for line_i, line_txt in enumerate([
        "Nhận bài (Received): dd/mm/yyyy",
        "Sửa bài (Revised): dd/mm/yyyy",
        "Duyệt đăng (Accepted): dd/mm/yyyy",
    ]):
        if line_i > 0:
            p_dates.add_run().add_break()
        rl = p_dates.add_run(line_txt)
        set_run_font(rl, size_pt=9.5, italic=True)

    p_ten = c_left.add_paragraph()
    p_ten.paragraph_format.space_before = Pt(4)
    p_ten.paragraph_format.space_after = Pt(6)
    p_ten.paragraph_format.line_spacing = 1.1
    rt1 = p_ten.add_run("Title: ")
    set_run_font(rt1, size_pt=9.5, bold=True, italic=True)
    rt2 = p_ten.add_run(title_en)
    set_run_font(rt2, size_pt=9.5, italic=True)

    p_aen = c_left.add_paragraph()
    p_aen.paragraph_format.space_before = Pt(4)
    p_aen.paragraph_format.space_after = Pt(6)
    p_aen.paragraph_format.line_spacing = 1.1
    ra1 = p_aen.add_run("Author(s): ")
    set_run_font(ra1, size_pt=9.5, bold=True, italic=True)
    add_latex_inline(p_aen, extract_macro(tex, "ctuauthorsen"), cite_map, size_pt=9.5, italic=True)

    p_afen = c_left.add_paragraph()
    p_afen.paragraph_format.space_before = Pt(4)
    p_afen.paragraph_format.space_after = Pt(4)
    p_afen.paragraph_format.line_spacing = 1.1
    raf1 = p_afen.add_run("Affiliation(s): ")
    set_run_font(raf1, size_pt=9.5, bold=True, italic=True)
    add_latex_inline(p_afen, extract_macro(tex, "ctuaffilen"), cite_map, size_pt=9.5, italic=True)

    # Populate right cell cleanly
    for p in list(c_right.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    pr0 = c_right.paragraphs[0]
    pr0.style = "Subtitle"
    clear_paragraph(pr0)
    pr0.paragraph_format.space_before = Pt(2)
    pr0.paragraph_format.space_after = Pt(2)
    pr0.paragraph_format.first_line_indent = Cm(0.25)
    rr0 = pr0.add_run("TÓM TẮT")
    set_run_font(rr0, size_pt=9.5, bold=True)

    p_abvi = c_right.add_paragraph(style="Abstract")
    p_abvi.paragraph_format.left_indent = Cm(0.25)
    p_abvi.paragraph_format.space_before = Pt(0)
    p_abvi.paragraph_format.space_after = Pt(3)
    p_abvi.paragraph_format.line_spacing = 1.0
    p_abvi.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_latex_inline(p_abvi, abstract_vi, cite_map, size_pt=9.2, italic=True)

    p_kwvi = c_right.add_paragraph(style="Abstract")
    p_kwvi.paragraph_format.left_indent = Cm(0.25)
    p_kwvi.paragraph_format.space_before = Pt(0)
    p_kwvi.paragraph_format.space_after = Pt(4)
    p_kwvi.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rk1 = p_kwvi.add_run("Từ khóa: ")
    set_run_font(rk1, size_pt=9.0, bold=True, italic=True)
    rk2 = p_kwvi.add_run(keywords_vi)
    set_run_font(rk2, size_pt=9.0, italic=True)

    p_ab_title = c_right.add_paragraph(style="Subtitle")
    p_ab_title.paragraph_format.space_before = Pt(2)
    p_ab_title.paragraph_format.space_after = Pt(2)
    p_ab_title.paragraph_format.first_line_indent = Cm(0.25)
    rra = p_ab_title.add_run("ABSTRACT")
    set_run_font(rra, size_pt=9.5, bold=True)

    p_aben = c_right.add_paragraph(style="Abstract")
    p_aben.paragraph_format.left_indent = Cm(0.25)
    p_aben.paragraph_format.space_before = Pt(0)
    p_aben.paragraph_format.space_after = Pt(3)
    p_aben.paragraph_format.line_spacing = 1.0
    p_aben.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_latex_inline(p_aben, abstract_en, cite_map, size_pt=9.2, italic=True)

    p_kwen = c_right.add_paragraph(style="Abstract")
    p_kwen.paragraph_format.left_indent = Cm(0.25)
    p_kwen.paragraph_format.space_before = Pt(0)
    p_kwen.paragraph_format.space_after = Pt(2)
    p_kwen.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rke1 = p_kwen.add_run("Keywords: ")
    set_run_font(rke1, size_pt=9.0, bold=True, italic=True)
    rke2 = p_kwen.add_run(keywords_en)
    set_run_font(rke2, size_pt=9.0, italic=True)

    # Keep thin horizontal divider below banner table like template
    set_cell_margins(c_left, top=40, bottom=60, left=0, right=120)
    set_cell_margins(c_right, top=40, bottom=60, left=80, right=80)
    # Remove any top/left/right borders, keep bottom border clean
    set_cell_borders(c_left, bottom=("single", 8, "000000"))
    set_cell_borders(c_right, bottom=("single", 8, "000000"))


def clear_template_body_after_front_matter(doc: docx.Document):
    """Delete all template instructions after the page-1 section break, preserving final sectPr."""
    body = doc.element.body
    children = list(body)
    break_idx = None
    for idx, child in enumerate(children):
        if child.tag == qn("w:p") and child.xpath("./w:pPr/w:sectPr"):
            break_idx = idx
            break
    if break_idx is None:
        raise ValueError("Cannot locate page-1 section break in template")

    # Remove everything strictly between break_idx and final w:sectPr
    for child in children[break_idx + 1 : -1]:
        body.remove(child)

    # Replace final sectPr with clean 2-column CTUJS body section
    final_sect = body[-1]
    if final_sect.tag == qn("w:sectPr"):
        body.remove(final_sect)
    body.append(make_sect_pr(num_cols=2, continuous=True))


# ---------------------------------------------------------------------------
# Main body converter: parses main.tex sequentially
# ---------------------------------------------------------------------------

def convert_main_body(doc: docx.Document, tex: str, cite_map: dict, ref_entries: list):
    start_m = re.search(r"\\makectufrontmatter\s*\\begin\{multicols\}\{2\}", tex)
    end_m = re.search(r"\\ctubibliography\{references\}", tex)
    if not start_m or not end_m:
        raise ValueError("Cannot find body bounds in main.tex")
    body = tex[start_m.end() : end_m.start()]

    # Remove LaTeX comment lines
    lines = []
    for ln in body.splitlines():
        if ln.lstrip().startswith("%"):
            continue
        lines.append(ln)
    body = "\n".join(lines)

    # Remove multicols wrappers and minipage wrappers (we track figures/tables/equations directly)
    eq_counter = 0
    pos = 0
    n = len(body)

    def _emit_paragraph_text(chunk: str):
        chunk = chunk.strip()
        if not chunk:
            return
        # Handle inline display-break wrappers we leave stripped
        add_body_para(doc, chunk, cite_map, first_line=True)

    # Tokenize major blocks sequentially
    block_pattern = re.compile(
        r"(\\section\{.*?\})"
        r"|(\\subsection\{.*?\})"
        r"|(\\begin\{enumerate\}.*?\\end\{enumerate\})"
        r"|(\\begin\{itemize\}.*?\\end\{itemize\})"
        r"|(\\begin\{equation\}.*?\\end\{equation\})"
        r"|(\\noindent\\begin\{minipage\}\{\\textwidth\}.*?\\end\{minipage\})"
        r"|(\\ctuacknowledgments\{)"
        r"|(\\end\{multicols\})"
        r"|(\\begin\{multicols\}\{2\})"
        r"|(\\vspace\{[^}]*\})",
        re.S,
    )

    for m in block_pattern.finditer(body):
        if m.start() > pos:
            pre = body[pos : m.start()].strip()
            for para_txt in re.split(r"\n\s*\n", pre):
                _emit_paragraph_text(re.sub(r"\s+", " ", para_txt))
        pos = m.end()
        tok = m.group(0)

        if tok.startswith("\\end{multicols}") or tok.startswith("\\begin{multicols}") or tok.startswith("\\vspace{"):
            continue

        if tok.startswith("\\section{"):
            title, _ = _extract_brace_arg(tok, len("\\section"))
            add_heading_1(doc, title, numbered=True)
            continue

        if tok.startswith("\\subsection{"):
            title, _ = _extract_brace_arg(tok, len("\\subsection"))
            add_heading_2(doc, title)
            continue

        if tok.startswith("\\begin{enumerate}"):
            inner = re.sub(r"\\begin\{enumerate\}(?:\[[^\]]*\])?|\\end\{enumerate\}", "", tok)
            items = [it.strip() for it in re.split(r"\\item\s+", inner) if it.strip()]
            for idx, it in enumerate(items, start=1):
                add_list_item(doc, f"{idx}.", re.sub(r"\s+", " ", it), cite_map)
            continue

        if tok.startswith("\\begin{itemize}"):
            inner = re.sub(r"\\begin\{itemize\}(?:\[[^\]]*\])?|\\end\{itemize\}", "", tok)
            items = [it.strip() for it in re.split(r"\\item\s+", inner) if it.strip()]
            for it in items:
                add_list_item(doc, "•", re.sub(r"\s+", " ", it), cite_map)
            continue

        if tok.startswith("\\begin{equation}"):
            eq_counter += 1
            lm = re.search(r"\\label\{([^}]+)\}", tok)
            if not lm:
                raise ValueError(f"Equation without label: {tok}")
            add_equation_block(doc, lm.group(1), eq_counter)
            continue

        if tok.startswith("\\noindent\\begin{minipage}"):
            lm = re.search(r"\\label\{([^}]+)\}", tok)
            label = lm.group(1) if lm else ""
            cm = re.search(r"\\caption\{", tok)
            # Get outer caption (last \caption{ for figure 3 which has 2 subcaptions)
            all_caps = [x.end() - 1 for x in re.finditer(r"\\caption\{", tok)]
            cap_text, _ = _extract_brace_arg(tok, all_caps[-1])
            cap_text = re.sub(r"\s+", " ", cap_text).strip()
            nm = re.search(r"\\ctunote\{", tok)
            note_text = ""
            if nm:
                note_text, _ = _extract_brace_arg(tok, nm.end() - 1)
                note_text = re.sub(r"\s+", " ", note_text).strip()

            if label == "fig:v7_arch":
                add_fullwidth_figure(doc, 1, "fig1_candidates_v2/v4_cards_pdf_match.png", cap_text, cite_map, width_cm=14.8)
            elif label == "tab:six_tiers":
                add_fullwidth_table_1(doc, cap_text, cite_map)
            elif label == "fig:v7_graph":
                add_fullwidth_figure(doc, 2, "fig1_v7_graph_coverage.png", cap_text, cite_map, width_cm=14.8)
            elif label == "tab:kg_evolution":
                add_fullwidth_table_2(doc, cap_text, cite_map)
            elif label == "fig:neo4j_views":
                add_fullwidth_figure_3(doc, cap_text, cite_map)
            elif label == "tab:blind_eval":
                add_fullwidth_table_3(doc, cap_text, note_text, cite_map)
            elif label == "fig:v7_bench":
                add_fullwidth_figure(doc, 4, "fig2_v7_retrieval_benchmark.png", cap_text, cite_map, width_cm=15.0)
            elif label == "fig:v7_qa_conv":
                add_fullwidth_figure(doc, 5, "fig3_v7_qa_convergence.png", cap_text, cite_map, width_cm=14.6)
            elif label == "fig:web_ui_demo":
                add_fullwidth_figure(doc, 6, "fig_ui_wikicrop_v7.png", cap_text, cite_map, width_cm=14.8, border=True)
            elif label == "tab:slm_compact":
                add_fullwidth_table_4(doc, cap_text, note_text, cite_map)
            else:
                raise ValueError(f"Unhandled minipage label: {label}")
            continue

        if tok.startswith("\\ctuacknowledgments{"):
            # Extract full brace content from original body
            brace_idx = m.end() - 1
            ack_text, end_i = _extract_brace_arg(body, brace_idx)
            add_heading_1(doc, "LỜI CẢM TẠ", numbered=False)
            add_body_para(doc, re.sub(r"\s+", " ", ack_text).strip(), cite_map, first_line=True)
            # Advance regex skip manually by storing remaining after end_i
            rest = body[end_i:].strip()
            if rest:
                for para_txt in re.split(r"\n\s*\n", rest):
                    _emit_paragraph_text(re.sub(r"\s+", " ", para_txt))
            pos = len(body)
            break

    if pos < len(body):
        tail = body[pos:].strip()
        for para_txt in re.split(r"\n\s*\n", tail):
            _emit_paragraph_text(re.sub(r"\s+", " ", para_txt))

    # References (unnumbered heading + hanging-indent entries from main.bbl)
    add_heading_1(doc, "TÀI LIỆU THAM KHẢO", numbered=False)
    for segs in ref_entries:
        p = doc.add_paragraph(style="References")
        pf = p.paragraph_format
        pf.left_indent = Cm(0.65)
        pf.first_line_indent = Cm(-0.65)
        pf.space_before = Pt(0)
        pf.space_after = Pt(3)
        pf.line_spacing = 1.05
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for txt, is_it in segs:
            r = p.add_run(txt)
            set_run_font(r, size_pt=9.0, italic=is_it)


def main():
    tex = TEX_PATH.read_text(encoding="utf-8")
    cite_map, ref_entries = parse_bbl(BBL_PATH)
    print(f"Loaded {len(cite_map)} citation keys and {len(ref_entries)} bibliography entries from main.bbl")

    doc = docx.Document(str(TEMPLATE_PATH))
    populate_front_matter(doc, tex, cite_map)
    clear_template_body_after_front_matter(doc)
    convert_main_body(doc, tex, cite_map, ref_entries)

    doc.save(str(OUT_PATH))
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
