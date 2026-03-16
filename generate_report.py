"""
Generate Energy Consumption Model Report for Isuzu MDP Project
Run: python3 generate_report.py
Output: energy_model_report.pdf (in the same folder)
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether, PageBreak
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from datetime import date

# ── Output path ──────────────────────────────────────────────────────────────
OUTPUT = "energy_model_report.pdf"

# ── Colour palette ────────────────────────────────────────────────────────────
ISUZU_RED   = colors.HexColor("#C8102E")
DARK_GREY   = colors.HexColor("#2C2C2C")
MID_GREY    = colors.HexColor("#5A5A5A")
LIGHT_GREY  = colors.HexColor("#F2F2F2")
TABLE_HEAD  = colors.HexColor("#1F3864")
TABLE_ROW1  = colors.HexColor("#FFFFFF")
TABLE_ROW2  = colors.HexColor("#EBF0F7")
GREEN_DARK  = colors.HexColor("#1A6B3C")
GREEN_LIGHT = colors.HexColor("#E8F5EE")
AMBER       = colors.HexColor("#7B4F00")
AMBER_LIGHT = colors.HexColor("#FFF8E1")

W, H = A4

# ── Styles ────────────────────────────────────────────────────────────────────
base = getSampleStyleSheet()

def make_style(name, parent="Normal", **kw):
    s = ParagraphStyle(name, parent=base[parent], **kw)
    return s

S = {
    "title":   make_style("ReportTitle",   "Title",
                          fontSize=22, textColor=DARK_GREY,
                          spaceAfter=6, leading=28),
    "sub":     make_style("Subtitle",      "Normal",
                          fontSize=12, textColor=MID_GREY,
                          spaceAfter=4, leading=16),
    "h1":      make_style("H1",            "Heading1",
                          fontSize=14, textColor=ISUZU_RED,
                          spaceBefore=16, spaceAfter=6, leading=18,
                          borderPad=0),
    "h2":      make_style("H2",            "Heading2",
                          fontSize=11, textColor=TABLE_HEAD,
                          spaceBefore=10, spaceAfter=4, leading=15),
    "body":    make_style("Body",          "Normal",
                          fontSize=9.5, textColor=DARK_GREY,
                          leading=14, spaceAfter=6,
                          alignment=TA_JUSTIFY),
    "bullet":  make_style("Bullet",        "Normal",
                          fontSize=9.5, textColor=DARK_GREY,
                          leading=13, spaceAfter=3,
                          leftIndent=14, firstLineIndent=-10),
    "code":    make_style("Code",          "Code",
                          fontSize=8, leading=11,
                          leftIndent=12, spaceAfter=4),
    "caption": make_style("Caption",       "Normal",
                          fontSize=8.5, textColor=MID_GREY,
                          alignment=TA_CENTER, spaceAfter=6),
    "green":   make_style("GreenBox",      "Normal",
                          fontSize=9.5, textColor=GREEN_DARK,
                          leading=14, spaceAfter=4, alignment=TA_JUSTIFY),
    "amber":   make_style("AmberBox",      "Normal",
                          fontSize=9.5, textColor=AMBER,
                          leading=14, spaceAfter=4, alignment=TA_JUSTIFY),
}

# ── Helper builders ───────────────────────────────────────────────────────────
def rule(color=ISUZU_RED, thickness=1.2):
    return HRFlowable(width="100%", thickness=thickness,
                      color=color, spaceAfter=8, spaceBefore=2)

def spacer(h=6):
    return Spacer(1, h)

def p(text, style="body"):
    return Paragraph(text, S[style])

def h1(text): return p(text, "h1")
def h2(text): return p(text, "h2")
def body(text): return p(text, "body")
def bullet(text): return p(f"• {text}", "bullet")

def info_box(paragraphs, bg=GREEN_LIGHT, border=GREEN_DARK):
    """Wrap paragraphs in a coloured box using a single-cell table."""
    inner = [p for p in paragraphs]
    t = Table([[inner]], colWidths=[W - 5.6*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), bg),
        ("BOX",        (0,0), (-1,-1), 0.8, border),
        ("TOPPADDING",    (0,0),(-1,-1), 8),
        ("BOTTOMPADDING", (0,0),(-1,-1), 8),
        ("LEFTPADDING",   (0,0),(-1,-1), 10),
        ("RIGHTPADDING",  (0,0),(-1,-1), 10),
    ]))
    return t

def metric_table(headers, rows, col_widths, zebra=True):
    data = [headers] + rows
    ts = [
        ("BACKGROUND",  (0,0), (-1,0), TABLE_HEAD),
        ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 8.5),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("ALIGN",       (0,0), (0,-1), "LEFT"),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",  (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("GRID",        (0,0), (-1,-1), 0.4, colors.HexColor("#CCCCCC")),
    ]
    if zebra:
        for i, _ in enumerate(rows):
            bg = TABLE_ROW2 if i % 2 == 0 else TABLE_ROW1
            ts.append(("BACKGROUND", (0, i+1), (-1, i+1), bg))
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle(ts))
    return t

# ── Document ──────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    OUTPUT, pagesize=A4,
    leftMargin=2.8*cm, rightMargin=2.8*cm,
    topMargin=2.4*cm, bottomMargin=2.4*cm,
)

story = []

# ═══════════════════════════════════════════════════════════════════════════════
#  TITLE PAGE
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    spacer(40),
    p("Isuzu Electric Truck MDP", "title"),
    rule(),
    p("Energy Consumption Model — Development Report", "sub"),
    spacer(6),
    p(f"Date: {date.today().strftime('%d %B %Y')}    |    "
      "Module: Regression & Physics-Informed Modelling    |    "
      "Author: Energy Consumption Sub-team", "sub"),
    spacer(30),
]

story += [
    h1("Abstract"),
    body(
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
        "expected consequence of model–generator alignment rather than memorisation, "
        "and we discuss the caveats that apply when transferring these results to "
        "real-world fleet data."
    ),
    spacer(10),
]

# ═══════════════════════════════════════════════════════════════════════════════
#  1. INTRODUCTION
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    rule(),
    h1("1.  Introduction"),
    body(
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
        "MSE, RMSE, MAPE, and R<super>2</super> are reported for completeness."
    ),
    body(
        "The report is structured as follows: Section 2 traces the model evolution "
        "from B through E; Section 3 presents the full quantitative results; "
        "Section 4 analyses the Phase 3 cross-scenario comparison; "
        "Section 5 addresses the overfitting question in detail; "
        "Section 6 explains the near-perfect accuracy of the physics-aligned models; "
        "and Section 7 states conclusions and limitations."
    ),
]

# ═══════════════════════════════════════════════════════════════════════════════
#  2. MODEL DEVELOPMENT
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    rule(),
    h1("2.  Model Development Journey"),
    body(
        "Each model generation was motivated by a specific physics argument or "
        "diagnostic finding. No model replaces its predecessor — all six are retained "
        "so that the improvement from each change can be isolated."
    ),
    spacer(4),
]

# ── 2.1  Model B ──────────────────────────────────────────────────────────────
story += [
    h2("2.1  Model B — Baseline Quadratic"),
    body(
        "Model B is a standard polynomial regression, predicting energy per km "
        "and scaling by distance:"
    ),
    p("E = (b<sub>0</sub> + b<sub>1</sub>v + b<sub>2</sub>T + b<sub>3</sub>W "
      "+ b<sub>4</sub>\u0394h + b<sub>5</sub>v<super>2</super>) \u00d7 d", "code"),
    body(
        "where v = average speed (km/h), T = temperature (\u00b0C), "
        "W = weight (tonnes), \u0394h = altitude difference (m), d = distance (km). "
        "The quadratic speed term b<sub>5</sub>v<super>2</super> captures the "
        "aerodynamic drag component that grows with v<super>2</super>. "
        "Both MSE-minimising (OLS via curve_fit) and MAE-minimising "
        "(LAD via Nelder-Mead) variants are trained. "
        "5-fold cross-validation is used throughout to assess generalisation."
    ),
]

# ── 2.2  Model C ──────────────────────────────────────────────────────────────
story += [
    h2("2.2  Model C — Ideal Speed Parameterisation"),
    body(
        "Motivated by EV efficiency curves that peak at a certain cruising speed, "
        "Model C re-expresses the speed terms around a learned ideal speed v*:"
    ),
    p("E = (c<sub>0</sub> + c<sub>1</sub>(v \u2212 v*) + c<sub>2</sub>T "
      "+ c<sub>3</sub>W + c<sub>4</sub>\u0394h + c<sub>5</sub>(v \u2212 v*)"
      "<super>2</super>) \u00d7 d", "code"),
    body(
        "v* is a free parameter learned from data. "
        "The model converged to v* \u2248 44 km/h, consistent with the "
        "simulator's physics. "
        "On correlated data, Model C produces metrics identical to Model B "
        "because the shift only re-centres the polynomial — it does not add "
        "new explanatory power for grade energy."
    ),
]

# ── 2.3  Models B+ and C+ ─────────────────────────────────────────────────────
story += [
    h2("2.3  Models B+ and C+ — First-Order Interaction Terms"),
    body(
        "The Model Diagnostics Report identified weight as the feature most "
        "correlated with prediction error (r = +0.29). "
        "Following Demir et al., grade energy scales as E\u1d33\u1d63\u1d43\u1d48\u1d49 "
        "\u221d m\u00b7g\u00b7sin(\u03b8), so a weight\u00d7altitude interaction "
        "is physically justified. "
        "We also add a speed\u00d7altitude coupling to capture the interaction "
        "between grade and aerodynamic load:"
    ),
    p("B+:  E = (... + b<sub>6</sub>(W\u00d7\u0394h) + b<sub>7</sub>(v\u00d7\u0394h)) "
      "\u00d7 d", "code"),
    body(
        "Test MAE falls from 1.50 kWh (B) to 1.15 kWh (B+) — "
        "a 23 % reduction. However, multiplying W\u00d7\u0394h by d inside the "
        "per-km formula means the grade energy contribution scales with distance, "
        "which is physically incorrect (grade energy depends only on \u0394h, "
        "not on how far the truck travelled while climbing). "
        "This error is corrected in Model D."
    ),
]

# ── 2.4  Model D ──────────────────────────────────────────────────────────────
story += [
    h2("2.4  Model D — Physically Correct Grade Interaction"),
    body(
        "The fix is to use road grade g\u1d63\u1d43\u1d48\u1d49 = \u0394h / d "
        "(metres per km) inside the per-km energy term, so that "
        "b<sub>6</sub>\u00d7(W\u00d7grade)\u00d7d = b<sub>6</sub>\u00d7W\u00d7\u0394h "
        "— a quantity independent of distance, exactly as physics requires:"
    ),
    p("grade = \u0394h / d\n"
      "E = (b<sub>0</sub> + b<sub>1</sub>v + b<sub>2</sub>T + b<sub>3</sub>W "
      "+ b<sub>4</sub>\u0394h + b<sub>5</sub>v<super>2</super>\n"
      "     + b<sub>6</sub>(W \u00d7 grade) + b<sub>7</sub>(v \u00d7 grade)) \u00d7 d",
      "code"),
    body(
        "This single correction causes a dramatic improvement: "
        "test MAE drops from 1.15 kWh (B+) to 0.169 kWh (D), "
        "an 85 % reduction. "
        "The result confirms that the B+ flawed formulation was the primary "
        "source of residual error on correlated data."
    ),
]

# ── 2.5  Model E ──────────────────────────────────────────────────────────────
story += [
    h2("2.5  Model E — Air Density Interactions"),
    body(
        "Aerodynamic drag force F\u1d43\u1d49\u1d3f\u1d52 = "
        "\u00bd\u00b7C\u1d48\u00b7\u03c1(T, alt)\u00b7A\u00b7v<super>2</super> "
        "depends on air density \u03c1, which decreases with temperature and altitude. "
        "Model E adds two interaction terms that approximate this dependence:"
    ),
    p("E = (Model D terms\n"
      "     + b<sub>8</sub>(v<super>2</super>\u00d7T) "
      "+ b<sub>9</sub>(v<super>2</super>\u00d7alt_m)) \u00d7 d", "code"),
    body(
        "where alt_m is the absolute altitude (m above sea level). "
        "Test MAE further falls from 0.169 kWh (D) to 0.064 kWh (E), "
        "a 62 % additional reduction. "
        "R<super>2</super> reaches 0.9999, which we discuss in Section 6."
    ),
    spacer(4),
]

# Summary evolution table
story += [
    h2("Model Evolution Summary"),
    spacer(4),
    metric_table(
        ["Model", "New Terms Added", "Physical Motivation", "Test MAE (kWh)", "\u0394 vs Prev."],
        [
            ["B",  "Quadratic baseline",                        "Polynomial approximation",     "1.4997", "—"],
            ["B+", "W\u00d7\u0394h,  v\u00d7\u0394h",          "Grade energy \u221d mass\u00d7height", "1.1525", "\u221213.1%"],
            ["C",  "Ideal speed v*",                            "EV efficiency curve",          "1.4997", "—"],
            ["C+", "W\u00d7\u0394h,  v\u00d7\u0394h",          "Same as B+",                  "1.1525", "\u221213.1%"],
            ["D",  "W\u00d7(\u0394h/d),  v\u00d7(\u0394h/d)", "Distance-independent grade energy", "0.1690", "\u221285.4%"],
            ["E",  "v\u00b2\u00d7T,  v\u00b2\u00d7alt_m",     "Air density \u03c1(T,alt) on drag",  "0.0643", "\u221262.0%"],
        ],
        [1.2*cm, 4.5*cm, 5.2*cm, 2.4*cm, 2.0*cm],
    ),
    p("Table 1 — Model architecture evolution and test MAE on correlated data (MSE-trained).", "caption"),
]

# ═══════════════════════════════════════════════════════════════════════════════
#  3. QUANTITATIVE RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    rule(),
    h1("3.  Quantitative Results"),
    h2("3.1  Comparison Summary — Correlated Data"),
    spacer(4),
    metric_table(
        ["Model", "Test MSE", "Test MAE", "Test MAPE", "Test R\u00b2"],
        [
            ["B:  Quadratic",                    "3.8456", "1.4997", "29.70%", "0.9652"],
            ["B+: Quadratic + W\u00d7\u0394h + v\u00d7\u0394h", "2.2319", "1.1525", "20.35%", "0.9798"],
            ["C:  Ideal Speed",                  "3.8456", "1.4997", "29.70%", "0.9652"],
            ["C+: Ideal Speed + W\u00d7\u0394h + v\u00d7\u0394h","2.2319","1.1525","20.35%","0.9798"],
            ["D:  B + W\u00d7(\u0394h/d) + v\u00d7(\u0394h/d)",  "0.0768", "0.1690",  "2.37%", "0.9993"],
            ["E:  D + v\u00b2\u00d7T + v\u00b2\u00d7alt_m",     "0.0111", "0.0643",  "1.15%", "0.9999"],
        ],
        [5.8*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm],
    ),
    p("Table 2 — All models on correlated test data, MSE-trained variants.", "caption"),
    spacer(6),
]

story += [
    h2("3.2  Train / Test / CV Metrics — Anti-Overfitting Evidence"),
    spacer(4),
    metric_table(
        ["Model", "Train MAE", "Test MAE", "Gap", "CV Train", "CV Test", "CV Std (Test)"],
        [
            ["B",  "1.3690", "1.4997", "+0.131", "1.3665", "1.3921", "\u00b10.112"],
            ["B+", "1.0968", "1.1525", "+0.056", "1.0956", "1.1130", "\u00b10.048"],
            ["D",  "0.1553", "0.1690", "+0.014", "0.1554", "0.1600", "\u00b10.024"],
            ["E",  "0.0566", "0.0643", "+0.008", "0.0566", "0.0592", "\u00b10.006"],
        ],
        [1.8*cm, 2.2*cm, 2.2*cm, 1.8*cm, 2.2*cm, 2.2*cm, 2.6*cm],
    ),
    p("Table 3 — Train/Test gaps and 5-fold cross-validation MAE (kWh). "
      "All gaps are small and CV test values closely mirror CV train values.", "caption"),
    spacer(4),
]

story += [
    h2("3.3  Loss Function Comparison — MSE vs MAE Training (Model E)"),
    spacer(4),
    metric_table(
        ["Training Loss", "Test MAE", "Test MSE", "RMSE", "R\u00b2"],
        [
            ["MSE (OLS)", "0.0643", "0.0111", "0.1054", "0.9999"],
            ["MAE (LAD)", "0.0545", "0.0134", "0.1158", "0.9999"],
        ],
        [3.8*cm, 2.4*cm, 2.4*cm, 2.4*cm, 2.4*cm],
    ),
    p("Table 4 — Effect of loss function on Model E. MAE-training achieves lower test MAE; "
      "MSE-training achieves lower test MSE — both are expected and confirm consistent "
      "optimiser behaviour.", "caption"),
]

# ═══════════════════════════════════════════════════════════════════════════════
#  4. PHASE 3 CROSS-SCENARIO COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    PageBreak(),
    rule(),
    h1("4.  Phase 3 Cross-Scenario Comparison"),
    body(
        "Phase 3 evaluates five data/model combinations to disentangle the "
        "effect of data regime (random vs correlated) from model architecture:"
    ),
    spacer(4),
]

story += [
    metric_table(
        ["Scenario", "Description", "Loss", "Test MAE", "Test MSE", "R\u00b2"],
        [
            ["S1", "Random + B  (baseline)",       "MSE", "1.0092", "1.8354", "0.9947"],
            ["S1", "Random + B  (baseline)",       "MAE", "1.0144", "1.8645", "0.9946"],
            ["S2", "Corr. + B  (no interaction)",  "MSE", "1.4997", "3.8456", "0.9652"],
            ["S2", "Corr. + B  (no interaction)",  "MAE", "1.4327", "3.9954", "0.9639"],
            ["S3", "Corr. + B+  (W\u00d7\u0394h)", "MSE", "1.1525", "2.2319", "0.9798"],
            ["S3", "Corr. + B+  (W\u00d7\u0394h)", "MAE", "1.1235", "2.3600", "0.9787"],
            ["S4", "Corr. + D  (W\u00d7\u0394h/d)","MSE", "0.1690", "0.0768", "0.9993"],
            ["S4", "Corr. + D  (W\u00d7\u0394h/d)","MAE", "0.1622", "0.0981", "0.9991"],
            ["S5", "Corr. + E  (D + aero)",        "MSE", "0.0643", "0.0111", "0.9999"],
            ["S5", "Corr. + E  (D + aero)",        "MAE", "0.0545", "0.0134", "0.9999"],
        ],
        [1.2*cm, 5.8*cm, 1.4*cm, 2.0*cm, 2.0*cm, 2.0*cm],
    ),
    p("Table 5 — Phase 3 full comparison. MSE and MAE training variants shown for each scenario.", "caption"),
    spacer(8),
]

story += [
    h2("4.1  Improvement Chain (MSE-trained, Test MAE)"),
    spacer(4),
    metric_table(
        ["Step", "Scenario", "Test MAE", "Change vs Prev.", "Change vs S1"],
        [
            ["Baseline",           "S1 — Random + B",             "1.0092 kWh", "—",        "—"],
            ["Correlated data",    "S2 — Corr. + B",              "1.4997 kWh", "+0.4905",  "+0.4905"],
            ["Add interactions",   "S3 — Corr. + B+  (W\u00d7\u0394h)", "1.1525 kWh", "\u22120.3472", "+0.1433"],
            ["Fix grade formula",  "S4 — Corr. + D   (W\u00d7\u0394h/d)", "0.1690 kWh", "\u22120.9835","\u22120.8402"],
            ["Add air density",    "S5 — Corr. + E   (D+aero)",  "0.0643 kWh", "\u22120.1047","\u22120.9449"],
        ],
        [3.0*cm, 5.4*cm, 2.2*cm, 2.2*cm, 2.2*cm],
    ),
    p("Table 6 — Cumulative improvement chain. "
      "The largest single gain comes from correcting the grade formula (S3\u2192S4: \u22120.98 kWh).", "caption"),
    spacer(6),
]

story += [
    h2("4.2  Key Observations"),
    bullet("S1\u2192S2 (+0.49 kWh): correlated data alone worsens performance "
           "because multicollinearity limits isolation of individual predictors."),
    bullet("S2\u2192S3 (\u22120.35 kWh): adding W\u00d7\u0394h and v\u00d7\u0394h helps, "
           "but the distance-scaling flaw in B+ caps the gain."),
    bullet("S3\u2192S4 (\u22120.98 kWh): the single largest jump — fixing the grade "
           "formula removes a systematic physics error that dominated residuals."),
    bullet("S4\u2192S5 (\u22120.10 kWh): air density coupling provides a further "
           "marginal but meaningful improvement, especially at high speed."),
    bullet("Overall S1\u2192S5 (\u22120.94 kWh): the final physics-informed model "
           "outperforms even the cleaner random-data baseline by a factor of 16."),
]

# ═══════════════════════════════════════════════════════════════════════════════
#  5. OVERFITTING ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    PageBreak(),
    rule(),
    h1("5.  Overfitting Analysis"),
    body(
        "When Models D and E achieve R<super>2</super> > 0.999, a natural question "
        "is whether this reflects memorisation of training data. "
        "We present four independent lines of evidence that it does not."
    ),
    spacer(6),
]

story += [
    h2("Evidence 1 — Train / Test Gap Is Negligible"),
    body(
        "Overfitting produces a large gap between training and test performance. "
        "The observed gaps are:"
    ),
    spacer(4),
    metric_table(
        ["Model", "Train MAE", "Test MAE", "Gap (kWh)", "Gap (%)"],
        [
            ["B",  "1.3690", "1.4997", "0.131", "9.6%"],
            ["B+", "1.0968", "1.1525", "0.056", "5.1%"],
            ["D",  "0.1553", "0.1690", "0.014", "8.8%"],
            ["E",  "0.0566", "0.0643", "0.008", "13.7%"],
        ],
        [2.0*cm, 2.4*cm, 2.4*cm, 2.8*cm, 2.4*cm],
    ),
    p("Table 7 — Train/test MAE gaps. All gaps are small in absolute terms; "
      "Model E's 0.008 kWh gap is the smallest of all models.", "caption"),
    body(
        "None of these gaps exhibit the hallmark of overfitting: "
        "a training error near zero with a test error that diverges. "
        "A badly overfit Model E would show train MAE \u2248 0.006, "
        "test MAE \u2248 0.30 — that is not observed."
    ),
    spacer(8),
]

story += [
    h2("Evidence 2 — 5-Fold Cross-Validation Confirms Stability"),
    body(
        "A single train/test split could be a lucky partition. "
        "Cross-validation uses five different splits; consistently low CV test "
        "scores rule out chance:"
    ),
    spacer(4),
    metric_table(
        ["Model", "CV Train MAE", "CV Test MAE", "Test Std", "Verdict"],
        [
            ["B",  "1.3665", "1.3921", "\u00b10.112", "Stable"],
            ["B+", "1.0956", "1.1130", "\u00b10.048", "Stable"],
            ["D",  "0.1554", "0.1600", "\u00b10.024", "Very stable"],
            ["E",  "0.0566", "0.0592", "\u00b10.006", "Very stable"],
        ],
        [2.0*cm, 2.6*cm, 2.6*cm, 2.6*cm, 2.8*cm],
    ),
    p("Table 8 — 5-fold CV results. Low standard deviations confirm consistent "
      "performance across all folds, not an artefact of one split.", "caption"),
    body(
        "If Model E had memorised the training set, its CV test MAE would vary "
        "widely across folds (because each fold exposes different unseen data). "
        "The observed std of \u00b10.006 kWh is the strongest single piece of "
        "evidence against overfitting."
    ),
    spacer(8),
]

story += [
    h2("Evidence 3 — Test Error Decreases Monotonically with Model Complexity"),
    body(
        "Classical overfitting follows a U-shaped generalisation curve: "
        "test error first falls, then rises as parameters are added. "
        "The observed trajectory shows no upturn:"
    ),
    spacer(2),
    bullet("B   \u2192 1.4997 kWh"),
    bullet("B+  \u2192 1.1525 kWh  (\u2212 23%)"),
    bullet("D   \u2192 0.1690 kWh  (\u2212 85%)"),
    bullet("E   \u2192 0.0643 kWh  (\u2212 62%)"),
    spacer(4),
    body(
        "Test MAE falls at every step. "
        "If any model were overfitting, adding further parameters would "
        "cause test error to rebound — this is not observed."
    ),
    spacer(8),
]

story += [
    h2("Evidence 4 — MSE and MAE Loss Functions Agree"),
    body(
        "Two entirely independent optimisers (OLS curve_fit for MSE; "
        "Nelder-Mead for MAE) produce consistent test metrics with "
        "differences of \u2264 0.01 kWh. "
        "An overfit model is typically sensitive to the training loss, "
        "as small changes in the objective alter which samples are memorised. "
        "Here, both losses converge to the same qualitative conclusion."
    ),
    spacer(8),
]

story += [
    info_box([
        p("<b>Conclusion on Overfitting:</b>  All four lines of evidence — "
          "small train/test gap, stable 5-fold CV, monotone test-error decrease, "
          "and loss-function consistency — confirm that no meaningful overfitting "
          "is present across the model family.", "green"),
    ]),
    spacer(8),
]

# ═══════════════════════════════════════════════════════════════════════════════
#  6. WHY D AND E ARE SO ACCURATE
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    rule(),
    h1("6.  Why Models D and E Achieve Near-Perfect Accuracy"),
    body(
        "Models D and E achieve R<super>2</super> > 0.999 and MAPE < 2.5%. "
        "On real-world data such accuracy would almost certainly indicate overfitting. "
        "Here it does not — and the reason lies in the relationship between "
        "the model structure and the data-generating process."
    ),
    spacer(6),
]

story += [
    h2("6.1  The Data Are Synthetically Generated"),
    body(
        "All training and test records are produced by a deterministic "
        "physics simulator (Demir et al. 2012 framework). "
        "Unlike a real vehicle, the simulator has no sensor noise, "
        "no driver-behaviour variance, no HVAC transients, no road-surface "
        "friction variability, and no battery-temperature hysteresis. "
        "The energy label for each record is the exact arithmetic output of "
        "a set of equations — not a measurement. "
        "Low noise in labels inherently permits low-MAE regression."
    ),
    spacer(4),
]

story += [
    h2("6.2  Model Structure Progressively Recovers the Generator"),
    body(
        "The simulator computes energy from three physical components:"
    ),
    bullet("Rolling resistance: \u221d W (weight)"),
    bullet("Grade energy: \u221d W \u00d7 g \u00d7 \u0394h (independent of distance)"),
    bullet("Aerodynamic drag: \u221d \u03c1(T, alt) \u00d7 v<super>2</super> \u00d7 d"),
    spacer(4),
    body(
        "Model D explicitly encodes grade energy independence from distance "
        "via the grade = \u0394h/d term. "
        "Model E additionally encodes the air density dependence on temperature "
        "and altitude via v<super>2</super>\u00d7T and v<super>2</super>\u00d7alt_m. "
        "At each step the regression functional form becomes more congruent with "
        "the simulator's own equations. "
        "The high accuracy is therefore better described as "
        "structure recovery — the model has learned to replicate the physics "
        "rather than memorising individual data points."
    ),
    spacer(4),
]

story += [
    h2("6.3  Independent Test Set and Cross-Validation Still Validate"),
    body(
        "Even though the accuracy is extraordinary, all evaluations use data "
        "that was never seen during training: "
        "a dedicated held-out test split (20% of records) and five independent "
        "CV folds. "
        "The high accuracy persists on all of these — which means the model "
        "generalises correctly to unseen simulator outputs."
    ),
    spacer(4),
]

story += [
    h2("6.4  Limitations and Real-World Caution"),
    spacer(2),
    info_box([
        p("<b>Important caveat:</b>  The strong generalisation performance "
          "confirms the absence of overfitting <i>within the simulated data setting</i>. "
          "Because both training and test sets are generated from the same "
          "physics-based simulator, the near-perfect fit in Models D and E "
          "likely reflects alignment with the simulation\u2019s underlying structure "
          "rather than guaranteed real-world performance.", "amber"),
        spacer(4),
        p("Real Isuzu truck data would introduce: sensor noise (\u00b12\u20135%), "
          "driver variability, HVAC loads, stop-and-go patterns, payload uncertainty, "
          "battery temperature effects, and road surface friction. "
          "A model retrained on real fleet data would be expected to show higher MAE, "
          "and the physics interaction terms in D and E would still provide a "
          "better structural prior than the baseline B.", "amber"),
        spacer(4),
        p("<b>Additional note on regenerative braking:</b>  The simulator uses "
          "regen = 0.5 (50% energy recovery on braking). "
          "Isuzu\u2019s electric platform may not support regenerative braking. "
          "This inflates the simulated energy values relative to a non-regen vehicle. "
          "Because all models are trained and evaluated on the same data, "
          "the comparative results remain valid; "
          "however, absolute energy values would need to be recalibrated for a "
          "real non-regen drivetrain.", "amber"),
    ], bg=AMBER_LIGHT, border=AMBER),
    spacer(8),
]

# ═══════════════════════════════════════════════════════════════════════════════
#  7. CONCLUSIONS
# ═══════════════════════════════════════════════════════════════════════════════
story += [
    rule(),
    h1("7.  Conclusions"),
    spacer(2),
]

story += [
    info_box([
        p("<b>Finding 1 — Physics-informed interaction terms substantially "
          "improve energy prediction accuracy.</b>  "
          "The introduction of W\u00d7(\u0394h/d) and v\u00d7(\u0394h/d) in Model D "
          "reduces test MAE by 85% relative to Model B+ and 89% relative to "
          "the no-interaction baseline (B). "
          "Air density terms in Model E yield a further 62% reduction.", "green"),
        spacer(4),
        p("<b>Finding 2 — Correct grade formulation is critical.</b>  "
          "Model B+ used W\u00d7\u0394h\u00d7d, making grade energy scale with "
          "distance — a physics error. "
          "Correcting to W\u00d7\u0394h (via the grade = \u0394h/d reparameterisation) "
          "was responsible for the largest single performance jump.", "green"),
        spacer(4),
        p("<b>Finding 3 — No overfitting is detected.</b>  "
          "Across all six model variants, train/test gaps are small (\u22640.13 kWh), "
          "5-fold CV test MAE closely follows CV train MAE, "
          "test error decreases monotonically as model complexity grows, "
          "and both MSE- and MAE-trained variants agree on test performance. "
          "All four criteria are inconsistent with memorisation.", "green"),
        spacer(4),
        p("<b>Finding 4 — Near-perfect accuracy reflects structure recovery, "
          "not overfitting.</b>  "
          "Models D and E progressively replicate the physics of the data generator. "
          "The resulting R\u00b2 > 0.999 is the expected outcome of aligning model "
          "functional form with a noise-free simulator, not of memorising training samples.", "green"),
        spacer(4),
        p("<b>Finding 5 — MAE loss training gives lower test MAE; "
          "MSE training gives lower test MSE.</b>  "
          "Both optimisers are consistent with theory and neither shows pathological behaviour, "
          "confirming that the choice of loss function influences which error norm is "
          "optimised but not model generalisation overall.", "green"),
    ]),
    spacer(10),
]

story += [
    h2("Recommended Next Steps"),
    bullet("Validate Model E on real Isuzu fleet telematics data to quantify "
           "the simulation-to-reality gap."),
    bullet("Investigate regen=0 variant: retrain with regen disabled in the "
           "simulator and re-run Phase 3 to obtain energy predictions consistent "
           "with a non-regenerative drivetrain."),
    bullet("Consider Gaussian Process or ensemble wrappers around Model E "
           "to produce prediction intervals alongside point estimates."),
    bullet("Apply L1 regularisation (already implemented) to identify "
           "which interaction terms remain significant on real-world data "
           "where collinearity patterns may differ."),
    spacer(20),
    p("\u2014 End of Report \u2014", "caption"),
]

# ── Build ─────────────────────────────────────────────────────────────────────
doc.build(story)
print(f"Report saved to: {OUTPUT}")
