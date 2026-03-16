"""
Generate energy_model_report.docx
Run inside the project venv:  python3 generate_report_docx.py
"""
from docx import Document
from docx.shared import Pt, RGBColor, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from datetime import date
import copy

OUTPUT = "energy_model_report.docx"

# ── Colours ────────────────────────────────────────────────────────────────────
C_RED       = RGBColor(0xC8, 0x10, 0x2E)
C_NAVYDARK  = RGBColor(0x1F, 0x38, 0x64)
C_DARKGREY  = RGBColor(0x2C, 0x2C, 0x2C)
C_MIDGREY   = RGBColor(0x5A, 0x5A, 0x5A)
C_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
C_GREEN     = RGBColor(0x1A, 0x6B, 0x3C)

HEX_TBLHEAD  = "1F3864"
HEX_ALTROW   = "EBF0F7"
HEX_WHITE    = "FFFFFF"
HEX_GREENBOX = "E8F5EE"
HEX_GRENBDR  = "1A6B3C"
HEX_AMBERBOX = "FFF8E1"
HEX_AMBBDR   = "7B4F00"
HEX_LIGHTGR  = "F2F2F2"

# ── Low-level XML helpers ──────────────────────────────────────────────────────
def set_cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    # remove existing shd if any
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    tcPr.append(shd)

def set_cell_borders(cell, color="CCCCCC"):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"),   "single")
        el.set(qn("w:sz"),    "4")
        el.set(qn("w:color"), color)
        tcBorders.append(el)
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    tcPr.append(tcBorders)

def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom),
                      ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"),    str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcPr.append(tcMar)

def set_para_spacing(para, before=0, after=60):
    pPr = para._p.get_or_add_pPr()
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:before"), str(before))
    spacing.set(qn("w:after"),  str(after))
    pPr.append(spacing)

def add_horizontal_rule(doc, color="C8102E", thickness=12):
    """Add a coloured bottom-border rule via paragraph border."""
    p = doc.add_paragraph()
    set_para_spacing(p, before=60, after=80)
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"),   "single")
    bottom.set(qn("w:sz"),    str(thickness))
    bottom.set(qn("w:color"), color)
    bottom.set(qn("w:space"), "1")
    pBdr.append(bottom)
    pPr.append(pBdr)
    return p

def add_super(run_text, para):
    run = para.add_run(run_text)
    run.font.superscript = True
    return run

def add_sub(run_text, para):
    run = para.add_run(run_text)
    run.font.subscript = True
    return run

# ── Style helpers ──────────────────────────────────────────────────────────────
def style_run(run, bold=False, italic=False, size=10,
              color=None, font="Calibri"):
    run.bold  = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = font
    if color:
        run.font.color.rgb = color

def add_heading1(doc, text):
    add_horizontal_rule(doc)
    p = doc.add_paragraph()
    set_para_spacing(p, before=120, after=80)
    run = p.add_run(text)
    style_run(run, bold=True, size=14, color=C_RED)
    return p

def add_heading2(doc, text):
    p = doc.add_paragraph()
    set_para_spacing(p, before=100, after=50)
    run = p.add_run(text)
    style_run(run, bold=True, size=11, color=C_NAVYDARK)
    return p

def add_body(doc, text, italic=False, justify=True):
    p = doc.add_paragraph()
    set_para_spacing(p, before=0, after=60)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    style_run(run, italic=italic, size=10, color=C_DARKGREY)
    return p

def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    set_para_spacing(p, before=0, after=40)
    run = p.add_run(text)
    style_run(run, size=10, color=C_DARKGREY)
    return p

def add_caption(doc, text):
    p = doc.add_paragraph()
    set_para_spacing(p, before=20, after=80)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    style_run(run, italic=True, size=9, color=C_MIDGREY)
    return p

def add_spacer(doc, height_pt=6):
    p = doc.add_paragraph()
    set_para_spacing(p, before=0, after=0)
    pPr = p._p.get_or_add_pPr()
    spacing = pPr.find(qn("w:spacing"))
    if spacing is None:
        spacing = OxmlElement("w:spacing")
        pPr.append(spacing)
    spacing.set(qn("w:line"),     str(int(height_pt * 20)))
    spacing.set(qn("w:lineRule"), "exact")
    return p

# ── Table builder ──────────────────────────────────────────────────────────────
def add_metric_table(doc, headers, rows, col_widths_cm):
    """
    headers: list of strings
    rows: list of lists of strings
    col_widths_cm: list of floats (cm)
    """
    ncols = len(headers)
    nrows = len(rows)
    tbl   = doc.add_table(rows=1 + nrows, cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style     = "Table Grid"

    # header row
    hrow = tbl.rows[0]
    for j, h in enumerate(headers):
        cell = hrow.cells[j]
        cell.width = Cm(col_widths_cm[j])
        set_cell_bg(cell, HEX_TBLHEAD)
        set_cell_borders(cell, "4472C4")
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_para_spacing(p, before=40, after=40)
        run = p.add_run(h)
        style_run(run, bold=True, size=9, color=C_WHITE)

    # data rows
    for i, row in enumerate(rows):
        drow = tbl.rows[i + 1]
        bg   = HEX_ALTROW if i % 2 == 0 else HEX_WHITE
        for j, val in enumerate(row):
            cell = drow.cells[j]
            cell.width = Cm(col_widths_cm[j])
            set_cell_bg(cell, bg)
            set_cell_borders(cell)
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT
                           if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            set_para_spacing(p, before=30, after=30)
            run = p.add_run(val)
            style_run(run, size=9, color=C_DARKGREY)

    # fix column widths via XML
    tbl_xml = tbl._tbl
    tblPr = tbl_xml.find(qn("w:tblPr"))
    if tblPr is None:
        tblPr = OxmlElement("w:tblPr")
        tbl_xml.insert(0, tblPr)
    tblW = OxmlElement("w:tblW")
    total_dxa = int(sum(col_widths_cm) / 2.54 * 1440)
    tblW.set(qn("w:w"),    str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    return tbl

def add_info_box(doc, paragraphs_data, bg=HEX_GREENBOX, border_color=HEX_GRENBDR,
                 text_color=None):
    """
    paragraphs_data: list of (text, bold) tuples
    """
    tbl  = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    set_cell_bg(cell, bg)
    set_cell_margins(cell, top=100, bottom=100, left=140, right=140)

    # Add border via tcBorders
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"),   "single")
        el.set(qn("w:sz"),    "12")
        el.set(qn("w:color"), border_color)
        tcBorders.append(el)
    tcPr.append(tcBorders)

    # remove default empty paragraph first, add content
    for i, (text, bold) in enumerate(paragraphs_data):
        if i == 0:
            p = cell.paragraphs[0]
        else:
            p = cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        set_para_spacing(p, before=0, after=40 if i < len(paragraphs_data)-1 else 0)
        run = p.add_run(text)
        tc_color = text_color or (C_GREEN if bg == HEX_GREENBOX
                                  else RGBColor(0x7B, 0x4F, 0x00))
        style_run(run, bold=bold, size=10, color=tc_color)

    return tbl

# ── Document setup ─────────────────────────────────────────────────────────────
doc = Document()

# Page size A4, 2.5cm margins
section = doc.sections[0]
section.page_width  = Cm(21.0)
section.page_height = Cm(29.7)
section.left_margin   = Cm(2.5)
section.right_margin  = Cm(2.5)
section.top_margin    = Cm(2.5)
section.bottom_margin = Cm(2.5)

# Header
header = section.header
hp = header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("Isuzu Electric Truck MDP — Energy Consumption Model Report")
style_run(hr, size=8, color=C_MIDGREY)

# Footer with page number
footer = section.footer
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = fp.add_run("Page ")
style_run(fr, size=8, color=C_MIDGREY)
# page number field
fldChar1 = OxmlElement("w:fldChar")
fldChar1.set(qn("w:fldCharType"), "begin")
instrText = OxmlElement("w:instrText")
instrText.text = "PAGE"
fldChar2 = OxmlElement("w:fldChar")
fldChar2.set(qn("w:fldCharType"), "end")
run_pn = fp.add_run()
run_pn._r.append(fldChar1)
run_pn._r.append(instrText)
run_pn._r.append(fldChar2)
style_run(run_pn, size=8, color=C_MIDGREY)

# ══════════════════════════════════════════════════════════════════════════════
#  TITLE BLOCK
# ══════════════════════════════════════════════════════════════════════════════
add_spacer(doc, 20)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
set_para_spacing(p, before=0, after=60)
run = p.add_run("Isuzu Electric Truck MDP")
style_run(run, bold=True, size=22, color=C_DARKGREY)

add_horizontal_rule(doc, color="C8102E", thickness=16)

p = doc.add_paragraph()
set_para_spacing(p, before=0, after=40)
run = p.add_run("Energy Consumption Model — Development Report")
style_run(run, size=13, color=C_MIDGREY)

p = doc.add_paragraph()
set_para_spacing(p, before=0, after=120)
run = p.add_run(
    f"Date: {date.today().strftime('%d %B %Y')}    |    "
    "Module: Regression & Physics-Informed Modelling    |    "
    "Author: Energy Consumption Sub-team"
)
style_run(run, size=9, color=C_MIDGREY)

# ══════════════════════════════════════════════════════════════════════════════
#  ABSTRACT
# ══════════════════════════════════════════════════════════════════════════════
add_heading1(doc, "Abstract")
add_body(doc,
    "This report documents the iterative development of regression-based energy "
    "consumption models for an Isuzu electric truck fleet simulation. "
    "Starting from a baseline quadratic model (B), we systematically introduced "
    "physically motivated interaction terms, corrected an erroneous grade-energy "
    "formulation, and added air-density coupling to arrive at Model E — a "
    "physics-informed regression whose test MAE falls to 0.064 kWh. "
    "Across all model generations we verify the absence of overfitting using "
    "held-out test metrics, 5-fold cross-validation, and a monotone decrease in "
    "test error as model complexity grows. "
    "We also explain why the near-perfect accuracy of Models D and E is an "
    "expected consequence of model-generator alignment rather than memorisation, "
    "and we discuss the caveats that apply when transferring these results to "
    "real-world fleet data."
)

# ══════════════════════════════════════════════════════════════════════════════
#  1. INTRODUCTION
# ══════════════════════════════════════════════════════════════════════════════
add_heading1(doc, "1.  Introduction")
add_body(doc,
    "Accurate per-trip energy prediction is essential for EV fleet dispatching, "
    "range assurance, and infrastructure planning. "
    "Our team was tasked with building a regression model that maps measurable "
    "trip attributes — speed, temperature, payload weight, altitude change — "
    "to consumed energy (kWh). "
    "Training data were produced by a physics-based simulator (Demir et al. 2012 "
    "framework) under two sampling regimes: "
    "(i) independent uniform random sampling, used as a clean baseline, and "
    "(ii) correlated sampling that mirrors real dispatch patterns "
    "(longer trips at higher average speeds, distance-speed r = +0.58). "
    "The primary metric throughout is Mean Absolute Error (MAE); "
    "MSE, RMSE, MAPE, and R\u00b2 are reported for completeness."
)
add_body(doc,
    "The report is structured as follows: Section 2 traces the model evolution "
    "from B through E; Section 3 presents the full quantitative results; "
    "Section 4 analyses the Phase 3 cross-scenario comparison; "
    "Section 5 addresses the overfitting question in detail; "
    "Section 6 explains the near-perfect accuracy of the physics-aligned models; "
    "and Section 7 states conclusions and limitations."
)

# ══════════════════════════════════════════════════════════════════════════════
#  2. MODEL DEVELOPMENT
# ══════════════════════════════════════════════════════════════════════════════
add_heading1(doc, "2.  Model Development Journey")
add_body(doc,
    "Each model generation was motivated by a specific physics argument or "
    "diagnostic finding. No model replaces its predecessor — all six are retained "
    "so that the improvement from each change can be isolated."
)

# ── 2.1 Model B ───────────────────────────────────────────────────────────────
add_heading2(doc, "2.1  Model B — Baseline Quadratic")
add_body(doc,
    "Model B is a standard polynomial regression. "
    "It predicts energy per km and multiplies by trip distance:"
)
p = doc.add_paragraph()
set_para_spacing(p, before=20, after=20)
p.paragraph_format.left_indent = Cm(1.0)
run = p.add_run("E = (b")
style_run(run, size=10, color=C_DARKGREY)
add_sub("0", p)
r = p.add_run(" + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("1", p)
r = p.add_run("v + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("2", p)
r = p.add_run("T + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("3", p)
r = p.add_run("W + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("4", p)
r = p.add_run("\u0394h + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("5", p)
r = p.add_run("v")
style_run(r, size=10, color=C_DARKGREY)
add_super("2", p)
r = p.add_run(") \u00d7 d")
style_run(r, size=10, color=C_DARKGREY)

add_body(doc,
    "where v = average speed (km/h), T = temperature (\u00b0C), "
    "W = weight (tonnes), \u0394h = altitude difference (m), d = distance (km). "
    "The quadratic speed term b\u2085v\u00b2 captures aerodynamic drag that grows with v\u00b2. "
    "Both MSE-minimising (OLS via curve_fit) and MAE-minimising "
    "(LAD via Nelder-Mead) variants are trained. "
    "5-fold cross-validation is used throughout to assess generalisation."
)

# ── 2.2 Model C ───────────────────────────────────────────────────────────────
add_heading2(doc, "2.2  Model C — Ideal Speed Parameterisation")
add_body(doc,
    "Motivated by EV efficiency curves that peak at a certain cruising speed, "
    "Model C re-expresses the speed terms around a learned ideal speed v*:"
)
p = doc.add_paragraph()
set_para_spacing(p, before=20, after=20)
p.paragraph_format.left_indent = Cm(1.0)
run = p.add_run("E = (c")
style_run(run, size=10, color=C_DARKGREY)
add_sub("0", p)
r = p.add_run(" + c")
style_run(r, size=10, color=C_DARKGREY)
add_sub("1", p)
r = p.add_run("(v \u2212 v*) + c")
style_run(r, size=10, color=C_DARKGREY)
add_sub("2", p)
r = p.add_run("T + c")
style_run(r, size=10, color=C_DARKGREY)
add_sub("3", p)
r = p.add_run("W + c")
style_run(r, size=10, color=C_DARKGREY)
add_sub("4", p)
r = p.add_run("\u0394h + c")
style_run(r, size=10, color=C_DARKGREY)
add_sub("5", p)
r = p.add_run("(v \u2212 v*)")
style_run(r, size=10, color=C_DARKGREY)
add_super("2", p)
r = p.add_run(") \u00d7 d")
style_run(r, size=10, color=C_DARKGREY)

add_body(doc,
    "v* is a free parameter learned from data. "
    "The model converged to v* \u2248 44 km/h, consistent with the simulator's physics. "
    "On correlated data, Model C produces metrics identical to Model B "
    "because the shift only re-centres the polynomial — it does not add "
    "new explanatory power for grade energy."
)

# ── 2.3 Models B+ and C+ ──────────────────────────────────────────────────────
add_heading2(doc, "2.3  Models B+ and C+ — First-Order Interaction Terms")
add_body(doc,
    "The Model Diagnostics Report identified weight as the feature most "
    "correlated with prediction error (r = +0.29). "
    "Following Demir et al., grade energy scales as E_grade \u221d m\u00b7g\u00b7sin(\u03b8), "
    "so a weight\u00d7altitude interaction is physically justified. "
    "A speed\u00d7altitude coupling is also added to capture the interaction "
    "between grade and aerodynamic load:"
)
p = doc.add_paragraph()
set_para_spacing(p, before=20, after=20)
p.paragraph_format.left_indent = Cm(1.0)
r = p.add_run("B+:  E = (... + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("6", p)
r = p.add_run("(W\u00d7\u0394h) + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("7", p)
r = p.add_run("(v\u00d7\u0394h)) \u00d7 d")
style_run(r, size=10, color=C_DARKGREY)

add_body(doc,
    "Test MAE falls from 1.50 kWh (B) to 1.15 kWh (B+) — a 23% reduction. "
    "However, multiplying W\u00d7\u0394h by d inside the per-km formula means the "
    "grade energy contribution scales with distance, which is physically incorrect "
    "(grade energy depends only on \u0394h, not on how far the truck travelled while climbing). "
    "This error is corrected in Model D."
)

# ── 2.4 Model D ───────────────────────────────────────────────────────────────
add_heading2(doc, "2.4  Model D — Physically Correct Grade Interaction")
add_body(doc,
    "The fix is to use road grade = \u0394h / d (metres per km) inside the per-km energy "
    "term, so that b\u2086\u00d7(W\u00d7grade)\u00d7d = b\u2086\u00d7W\u00d7\u0394h — "
    "a quantity independent of distance, exactly as physics requires:"
)
p = doc.add_paragraph()
set_para_spacing(p, before=20, after=20)
p.paragraph_format.left_indent = Cm(1.0)
r = p.add_run("grade = \u0394h / d")
style_run(r, size=10, color=C_DARKGREY)

p = doc.add_paragraph()
set_para_spacing(p, before=4, after=20)
p.paragraph_format.left_indent = Cm(1.0)
r = p.add_run("E = (... + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("6", p)
r = p.add_run("(W\u00d7grade) + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("7", p)
r = p.add_run("(v\u00d7grade)) \u00d7 d")
style_run(r, size=10, color=C_DARKGREY)

add_body(doc,
    "This single correction produces a dramatic improvement: "
    "test MAE drops from 1.15 kWh (B+) to 0.169 kWh (D) — an 85% reduction. "
    "The result confirms that the flawed B+ formulation was the primary source "
    "of residual error on correlated data."
)

# ── 2.5 Model E ───────────────────────────────────────────────────────────────
add_heading2(doc, "2.5  Model E — Air Density Interactions")
add_body(doc,
    "Aerodynamic drag force F_aero = \u00bd\u00b7C_d\u00b7\u03c1(T, alt)\u00b7A\u00b7v\u00b2 "
    "depends on air density \u03c1, which decreases with temperature and altitude. "
    "Model E adds two interaction terms that approximate this dependence:"
)
p = doc.add_paragraph()
set_para_spacing(p, before=20, after=20)
p.paragraph_format.left_indent = Cm(1.0)
r = p.add_run("E = (Model D terms + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("8", p)
r = p.add_run("(v")
style_run(r, size=10, color=C_DARKGREY)
add_super("2", p)
r = p.add_run("\u00d7T) + b")
style_run(r, size=10, color=C_DARKGREY)
add_sub("9", p)
r = p.add_run("(v")
style_run(r, size=10, color=C_DARKGREY)
add_super("2", p)
r = p.add_run("\u00d7alt_m)) \u00d7 d")
style_run(r, size=10, color=C_DARKGREY)

add_body(doc,
    "where alt_m is the absolute altitude (m above sea level). "
    "Test MAE further falls from 0.169 kWh (D) to 0.064 kWh (E) — a 62% additional reduction. "
    "R\u00b2 reaches 0.9999, which we discuss in Section 6."
)

# ── Evolution table ────────────────────────────────────────────────────────────
add_heading2(doc, "Model Evolution Summary")
add_spacer(doc, 8)
add_metric_table(doc,
    ["Model", "New Terms Added", "Physical Motivation", "Test MAE (kWh)", "\u0394 vs Prev."],
    [
        ["B",  "Quadratic baseline",                        "Polynomial approximation",          "1.4997", "\u2014"],
        ["B+", "W\u00d7\u0394h,  v\u00d7\u0394h",          "Grade energy \u221d mass\u00d7height","1.1525", "\u221223%"],
        ["C",  "Ideal speed v*",                            "EV efficiency curve",               "1.4997", "\u2014"],
        ["C+", "W\u00d7\u0394h,  v\u00d7\u0394h",          "Same as B+",                        "1.1525", "\u221223%"],
        ["D",  "W\u00d7(\u0394h/d),  v\u00d7(\u0394h/d)",  "Distance-independent grade energy", "0.1690", "\u221285%"],
        ["E",  "v\u00b2\u00d7T,  v\u00b2\u00d7alt_m",      "Air density \u03c1(T, alt) on drag", "0.0643", "\u221262%"],
    ],
    [1.2, 4.4, 5.0, 2.4, 2.0]
)
add_caption(doc, "Table 1 — Model architecture evolution and test MAE on correlated data (MSE-trained).")

# ══════════════════════════════════════════════════════════════════════════════
#  3. QUANTITATIVE RESULTS
# ══════════════════════════════════════════════════════════════════════════════
add_heading1(doc, "3.  Quantitative Results")

add_heading2(doc, "3.1  Comparison Summary — Correlated Data (MSE-trained)")
add_spacer(doc, 8)
add_metric_table(doc,
    ["Model", "Test MSE", "Test MAE", "Test MAPE", "Test R\u00b2"],
    [
        ["B:  Quadratic",                          "3.8456", "1.4997", "29.70%", "0.9652"],
        ["B+: Quadratic + W\u00d7\u0394h + v\u00d7\u0394h", "2.2319","1.1525","20.35%","0.9798"],
        ["C:  Ideal Speed",                        "3.8456", "1.4997", "29.70%", "0.9652"],
        ["C+: Ideal Speed + W\u00d7\u0394h + v\u00d7\u0394h","2.2319","1.1525","20.35%","0.9798"],
        ["D:  B + W\u00d7(\u0394h/d) + v\u00d7(\u0394h/d)",  "0.0768","0.1690","2.37%", "0.9993"],
        ["E:  D + v\u00b2\u00d7T + v\u00b2\u00d7alt_m",      "0.0111","0.0643","1.15%", "0.9999"],
    ],
    [6.0, 2.2, 2.2, 2.2, 2.2]
)
add_caption(doc, "Table 2 — All models on correlated test data, MSE-trained variants.")

add_heading2(doc, "3.2  Train / Test / CV Metrics — Anti-Overfitting Evidence")
add_spacer(doc, 8)
add_metric_table(doc,
    ["Model", "Train MAE", "Test MAE", "Gap", "CV Train MAE", "CV Test MAE", "CV Std (Test)"],
    [
        ["B",  "1.3690", "1.4997", "+0.131", "1.3665\u00b10.043", "1.3921\u00b10.112", "\u00b10.112"],
        ["B+", "1.0968", "1.1525", "+0.056", "1.0956\u00b10.020", "1.1130\u00b10.048", "\u00b10.048"],
        ["D",  "0.1553", "0.1690", "+0.014", "0.1554\u00b10.010", "0.1600\u00b10.024", "\u00b10.024"],
        ["E",  "0.0566", "0.0643", "+0.008", "0.0566\u00b10.002", "0.0592\u00b10.006", "\u00b10.006"],
    ],
    [1.5, 2.0, 2.0, 1.6, 2.4, 2.4, 2.4]
)
add_caption(doc,
    "Table 3 — Train/Test gaps and 5-fold cross-validation MAE (kWh). "
    "All gaps are small; CV test values closely mirror CV train values."
)

add_heading2(doc, "3.3  Loss Function Comparison — MSE vs MAE Training (Model E)")
add_spacer(doc, 8)
add_metric_table(doc,
    ["Training Loss", "Test MAE", "Test MSE", "RMSE", "R\u00b2"],
    [
        ["MSE (OLS / curve_fit)", "0.0643", "0.0111", "0.1054", "0.9999"],
        ["MAE (LAD / Nelder-Mead)", "0.0545", "0.0134", "0.1158", "0.9999"],
    ],
    [4.6, 2.2, 2.2, 2.2, 2.2]
)
add_caption(doc,
    "Table 4 — Effect of loss function on Model E. "
    "MAE-training achieves lower test MAE; MSE-training achieves lower test MSE "
    "— both outcomes are expected and confirm consistent optimiser behaviour."
)

# ══════════════════════════════════════════════════════════════════════════════
#  4. PHASE 3 CROSS-SCENARIO COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
doc.add_page_break()
add_heading1(doc, "4.  Phase 3 Cross-Scenario Comparison")
add_body(doc,
    "Phase 3 evaluates five data/model combinations to disentangle the effect of "
    "data regime (random vs correlated) from model architecture. "
    "Each scenario is trained with both MSE and MAE loss."
)
add_spacer(doc, 8)
add_metric_table(doc,
    ["Scenario", "Description", "Loss", "Test MAE", "Test MSE", "RMSE", "R\u00b2"],
    [
        ["S1", "Random + B  (baseline)",              "MSE", "1.0092", "1.8354", "1.3548", "0.9947"],
        ["S1", "Random + B  (baseline)",              "MAE", "1.0144", "1.8645", "1.3655", "0.9946"],
        ["S2", "Correlated + B  (no interaction)",    "MSE", "1.4997", "3.8456", "1.9610", "0.9652"],
        ["S2", "Correlated + B  (no interaction)",    "MAE", "1.4327", "3.9954", "1.9988", "0.9639"],
        ["S3", "Correlated + B+  (W\u00d7\u0394h)",  "MSE", "1.1525", "2.2319", "1.4940", "0.9798"],
        ["S3", "Correlated + B+  (W\u00d7\u0394h)",  "MAE", "1.1235", "2.3600", "1.5362", "0.9787"],
        ["S4", "Correlated + D  (W\u00d7\u0394h/d)", "MSE", "0.1690", "0.0768", "0.2772", "0.9993"],
        ["S4", "Correlated + D  (W\u00d7\u0394h/d)", "MAE", "0.1622", "0.0981", "0.3132", "0.9991"],
        ["S5", "Correlated + E  (D + aero)",          "MSE", "0.0643", "0.0111", "0.1054", "0.9999"],
        ["S5", "Correlated + E  (D + aero)",          "MAE", "0.0545", "0.0134", "0.1158", "0.9999"],
    ],
    [1.0, 5.0, 1.3, 1.8, 1.8, 1.8, 1.8]
)
add_caption(doc, "Table 5 — Phase 3 full comparison. MSE and MAE training variants shown for each scenario.")

add_heading2(doc, "4.1  Improvement Chain (MSE-trained, Test MAE)")
add_spacer(doc, 8)
add_metric_table(doc,
    ["Step", "Scenario", "Test MAE (kWh)", "Change vs Prev.", "Change vs S1"],
    [
        ["Baseline",          "S1 — Random + B",                      "1.0092", "\u2014",       "\u2014"],
        ["Correlated data",   "S2 — Correlated + B",                  "1.4997", "+0.4905",  "+0.4905"],
        ["Add interactions",  "S3 — Correlated + B+  (W\u00d7\u0394h)","1.1525","\u22120.3472","+0.1433"],
        ["Fix grade formula", "S4 — Correlated + D   (W\u00d7\u0394h/d)","0.1690","\u22120.9835","\u22120.8402"],
        ["Add air density",   "S5 — Correlated + E   (D + aero)",     "0.0643", "\u22120.1047","\u22120.9449"],
    ],
    [3.0, 5.4, 2.4, 2.4, 2.4]
)
add_caption(doc,
    "Table 6 — Cumulative improvement chain. "
    "The largest single gain comes from correcting the grade formula (S3\u2192S4: \u22120.98 kWh)."
)

add_heading2(doc, "4.2  Key Observations")
add_bullet(doc,
    "S1\u2192S2 (+0.49 kWh): correlated data alone worsens performance because "
    "multicollinearity limits isolation of individual predictors.")
add_bullet(doc,
    "S2\u2192S3 (\u22120.35 kWh): adding W\u00d7\u0394h and v\u00d7\u0394h helps, "
    "but the distance-scaling flaw in B+ caps the gain.")
add_bullet(doc,
    "S3\u2192S4 (\u22120.98 kWh): the largest jump — fixing the grade formula "
    "removes a systematic physics error that dominated residuals.")
add_bullet(doc,
    "S4\u2192S5 (\u22120.10 kWh): air density coupling provides a further "
    "marginal but meaningful improvement, especially at high speed.")
add_bullet(doc,
    "Overall S1\u2192S5 (\u22120.94 kWh): the final physics-informed model "
    "outperforms the cleaner random-data baseline by a factor of 16.")

# ══════════════════════════════════════════════════════════════════════════════
#  5. OVERFITTING ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
doc.add_page_break()
add_heading1(doc, "5.  Overfitting Analysis")
add_body(doc,
    "When Models D and E achieve R\u00b2 > 0.999, a natural concern is whether this "
    "reflects memorisation of training data. We present four independent lines of "
    "evidence that it does not."
)

add_heading2(doc, "Evidence 1 — Train / Test Gap Is Negligible")
add_body(doc,
    "Overfitting produces a large gap between training and test performance. "
    "The observed absolute gaps are:"
)
add_spacer(doc, 8)
add_metric_table(doc,
    ["Model", "Train MAE", "Test MAE", "Gap (kWh)", "Gap (%)"],
    [
        ["B",  "1.3690", "1.4997", "0.131", "9.6%"],
        ["B+", "1.0968", "1.1525", "0.056", "5.1%"],
        ["D",  "0.1553", "0.1690", "0.014", "8.8%"],
        ["E",  "0.0566", "0.0643", "0.008", "13.7%"],
    ],
    [2.4, 2.4, 2.4, 2.8, 2.4]
)
add_caption(doc,
    "Table 7 — Train/test MAE gaps. All gaps are small in absolute terms; "
    "Model E's 0.008 kWh gap is the smallest of all models."
)
add_body(doc,
    "None of these gaps exhibit the hallmark of overfitting: "
    "a training error near zero with a test error that diverges. "
    "A badly overfit Model E would show train MAE \u2248 0.005 but test MAE \u2248 0.30 "
    "— that is not observed here."
)

add_heading2(doc, "Evidence 2 — 5-Fold Cross-Validation Confirms Stability")
add_body(doc,
    "A single train/test split could be a lucky partition. "
    "Cross-validation uses five different splits; consistently low CV test "
    "scores rule out chance artefacts:"
)
add_spacer(doc, 8)
add_metric_table(doc,
    ["Model", "CV Train MAE", "CV Test MAE", "Test Std", "Verdict"],
    [
        ["B",  "1.3665", "1.3921", "\u00b10.112", "Stable"],
        ["B+", "1.0956", "1.1130", "\u00b10.048", "Stable"],
        ["D",  "0.1554", "0.1600", "\u00b10.024", "Very stable"],
        ["E",  "0.0566", "0.0592", "\u00b10.006", "Very stable"],
    ],
    [2.2, 2.6, 2.6, 2.6, 2.8]
)
add_caption(doc,
    "Table 8 — 5-fold CV results. Low standard deviations confirm consistent "
    "performance across all folds, not an artefact of one split."
)
add_body(doc,
    "If Model E had memorised the training set, its CV test MAE would vary widely "
    "across folds (because each fold exposes different unseen data). "
    "The observed std of \u00b10.006 kWh is among the strongest evidence against overfitting."
)

add_heading2(doc, "Evidence 3 — Test Error Decreases Monotonically with Model Complexity")
add_body(doc,
    "Classical overfitting follows a U-shaped generalisation curve: test error "
    "first falls, then rises as parameters are added. "
    "The observed trajectory shows no upturn:"
)
add_bullet(doc, "B      \u2192  1.4997 kWh")
add_bullet(doc, "B+     \u2192  1.1525 kWh  (\u221223%)")
add_bullet(doc, "D      \u2192  0.1690 kWh  (\u221285%)")
add_bullet(doc, "E      \u2192  0.0643 kWh  (\u221262%)")
add_body(doc,
    "Test MAE falls at every step. If any model were overfitting, adding further "
    "parameters would cause test error to rebound — this is not observed."
)

add_heading2(doc, "Evidence 4 — MSE and MAE Loss Functions Agree")
add_body(doc,
    "Two entirely independent optimisers (OLS curve_fit for MSE; "
    "Nelder-Mead for MAE) produce consistent test metrics with "
    "differences of \u22640.01 kWh. "
    "An overfit model is typically sensitive to the training loss, "
    "as small changes in objective alter which samples are memorised. "
    "Here, both losses converge to the same qualitative conclusion, "
    "confirming generalisation rather than memorisation."
)
add_spacer(doc, 10)
add_info_box(doc, [
    ("Conclusion on Overfitting:  ", True),
    ("All four lines of evidence — small train/test gap, stable 5-fold CV, "
     "monotone test-error decrease, and loss-function consistency — confirm that "
     "no meaningful overfitting is present across the full model family.",
     False),
])

# ══════════════════════════════════════════════════════════════════════════════
#  6. WHY D AND E ACHIEVE NEAR-PERFECT ACCURACY
# ══════════════════════════════════════════════════════════════════════════════
doc.add_page_break()
add_heading1(doc, "6.  Why Models D and E Achieve Near-Perfect Accuracy")
add_body(doc,
    "Models D and E achieve R\u00b2 > 0.999 and MAPE < 2.5%. "
    "On real-world data such accuracy would almost certainly indicate overfitting. "
    "Here it does not — and the reason lies in the relationship between "
    "the model structure and the data-generating process."
)

add_heading2(doc, "6.1  The Data Are Synthetically Generated")
add_body(doc,
    "All training and test records are produced by a deterministic "
    "physics simulator (Demir et al. 2012 framework). "
    "Unlike a real vehicle, the simulator has no sensor noise, "
    "no driver-behaviour variance, no HVAC transients, no road-surface "
    "friction variability, and no battery-temperature hysteresis. "
    "The energy label for each record is the exact arithmetic output of "
    "a set of equations — not a measurement. "
    "Low noise in labels inherently permits low-MAE regression."
)

add_heading2(doc, "6.2  Model Structure Progressively Recovers the Generator")
add_body(doc,
    "The simulator computes energy from three physical components:"
)
add_bullet(doc, "Rolling resistance: \u221d W (weight)")
add_bullet(doc, "Grade energy: \u221d W \u00d7 g \u00d7 \u0394h (independent of distance)")
add_bullet(doc, "Aerodynamic drag: \u221d \u03c1(T, alt) \u00d7 v\u00b2 \u00d7 d")
add_body(doc,
    "Model D explicitly encodes grade energy independence from distance "
    "via the grade = \u0394h/d term. "
    "Model E additionally encodes the air density dependence on temperature "
    "and altitude via v\u00b2\u00d7T and v\u00b2\u00d7alt_m. "
    "At each step the regression functional form becomes more congruent with "
    "the simulator's own equations. "
    "The high accuracy is therefore better described as structure recovery — "
    "the model has learned to replicate the physics — "
    "rather than memorising individual data points."
)

add_heading2(doc, "6.3  Independent Test Set and Cross-Validation Still Validate")
add_body(doc,
    "Even though the accuracy is extraordinary, all evaluations use data "
    "that was never seen during training: "
    "a dedicated held-out test split (20% of records) and five independent "
    "CV folds. "
    "The high accuracy persists on all of these, confirming that the model "
    "generalises correctly to unseen simulator outputs."
)

add_heading2(doc, "6.4  Limitations and Real-World Caution")
add_spacer(doc, 8)
add_info_box(doc, [
    ("Important caveat:  ", True),
    ("The strong generalisation performance confirms the absence of overfitting "
     "within the simulated data setting. However, because both training and test "
     "sets are generated from the same physics-based simulator, the near-perfect "
     "fit in Models D and E likely reflects alignment with the simulation\u2019s "
     "underlying structure rather than guaranteed real-world performance.", False),
    ("", False),
    ("Real Isuzu truck data would introduce: sensor noise (\u00b12\u20135%), "
     "driver variability, HVAC loads, stop-and-go patterns, payload uncertainty, "
     "battery temperature effects, and road surface friction. "
     "A model retrained on real fleet data would be expected to show higher MAE, "
     "though the physics interaction terms in D and E would still provide a "
     "better structural prior than the baseline Model B.", False),
    ("", False),
    ("Note on regenerative braking:  ", True),
    ("The simulator uses regen = 0.5 (50% energy recovery on braking). "
     "Isuzu\u2019s electric platform may not support regenerative braking. "
     "This inflates simulated energy values relative to a non-regen vehicle. "
     "Because all models are trained and evaluated on the same data, "
     "comparative results remain valid; however, absolute energy values would "
     "need recalibration for a real non-regen drivetrain.", False),
], bg=HEX_AMBERBOX, border_color=HEX_AMBBDR)

# ══════════════════════════════════════════════════════════════════════════════
#  7. CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════════════
doc.add_page_break()
add_heading1(doc, "7.  Conclusions")
add_spacer(doc, 8)

add_info_box(doc, [
    ("Finding 1 — Physics-informed interaction terms substantially improve accuracy.  ", True),
    ("The introduction of W\u00d7(\u0394h/d) and v\u00d7(\u0394h/d) in Model D "
     "reduces test MAE by 85% relative to Model B+ and 89% relative to the "
     "no-interaction baseline (B). Air density terms in Model E yield a further 62% reduction.", False),
    ("", False),
    ("Finding 2 — Correct grade formulation is critical.  ", True),
    ("Model B+ used W\u00d7\u0394h\u00d7d, making grade energy scale with distance — "
     "a physics error. Correcting to W\u00d7\u0394h via the grade = \u0394h/d "
     "reparameterisation was responsible for the largest single performance jump.", False),
    ("", False),
    ("Finding 3 — No overfitting is detected.  ", True),
    ("Across all six model variants, train/test gaps are small (\u22640.13 kWh), "
     "5-fold CV test MAE closely follows CV train MAE, test error decreases "
     "monotonically as model complexity grows, and both MSE- and MAE-trained "
     "variants agree on test performance. All four criteria are inconsistent with memorisation.", False),
    ("", False),
    ("Finding 4 — Near-perfect accuracy reflects structure recovery, not overfitting.  ", True),
    ("Models D and E progressively replicate the physics of the data generator. "
     "The resulting R\u00b2 > 0.999 is the expected outcome of aligning model "
     "functional form with a noise-free simulator, not of memorising training samples.", False),
    ("", False),
    ("Finding 5 — Both loss functions produce consistent generalisation.  ", True),
    ("MSE-training achieves lower test MSE; MAE-training achieves lower test MAE. "
     "Neither optimiser shows pathological behaviour, confirming that the choice "
     "of loss function influences which error norm is optimised but not overall model generalisation.", False),
])

add_spacer(doc, 14)
add_heading2(doc, "Recommended Next Steps")
add_bullet(doc,
    "Validate Model E on real Isuzu fleet telematics data to quantify "
    "the simulation-to-reality gap.")
add_bullet(doc,
    "Retrain with regen = 0 in the simulator to obtain energy predictions "
    "consistent with a non-regenerative drivetrain.")
add_bullet(doc,
    "Consider Gaussian Process or ensemble wrappers around Model E to produce "
    "prediction intervals alongside point estimates.")
add_bullet(doc,
    "Apply L1 regularisation (already implemented) to identify which interaction "
    "terms remain significant on real-world data where collinearity patterns may differ.")

add_spacer(doc, 20)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_para_spacing(p, before=0, after=0)
run = p.add_run("\u2014 End of Report \u2014")
style_run(run, italic=True, size=9, color=C_MIDGREY)

# ── Save ───────────────────────────────────────────────────────────────────────
doc.save(OUTPUT)
print(f"Saved: {OUTPUT}")
