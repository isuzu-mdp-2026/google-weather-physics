#!/usr/bin/env python3
"""Generate the concise English Energy Phase 0 review report."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "enhanced_training_results.json"
SENSITIVITY = ROOT / "analysis" / "results" / "model_e_sensitivity.json"
OUTPUT = ROOT / "docs" / "energy" / "Energy_Phase0_Review_Report_EN.docx"

NAVY = "17324D"
BLUE = "1F6FEB"
LIGHT_BLUE = "EAF2FB"
LIGHT_GRAY = "F2F4F7"
AMBER = "FFF4CE"
RED = "FDECEC"
GREEN = "E8F5E9"
WHITE = "FFFFFF"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=110, bottom=90, end=110) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_run_font(run, size=10.5, bold=False, color=None, name="Arial") -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Page ")
    set_run_font(run, 9, color="667085")
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def add_title(doc, text: str, subtitle: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(65)
    p.paragraph_format.space_after = Pt(14)
    set_run_font(p.add_run(text), 25, bold=True, color=NAVY)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(30)
    set_run_font(p.add_run(subtitle), 12, color="475467")


def add_heading(doc, text: str, level=1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(5)
    set_run_font(p.add_run(text), 16 if level == 1 else 12, bold=True, color=NAVY if level == 1 else BLUE)
    if level == 1:
        p_pr = p._p.get_or_add_pPr()
        borders = OxmlElement("w:pBdr")
        border = OxmlElement("w:bottom")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "8")
        border.set(qn("w:space"), "4")
        border.set(qn("w:color"), BLUE)
        borders.append(border)
        p_pr.append(borders)


def add_body(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.16
    set_run_font(p.add_run(text))


def add_bullet(doc, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.2)
    set_run_font(p.add_run(text), 10.2)


def add_callout(doc, title: str, text: str, fill: str = LIGHT_BLUE) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    set_cell_margins(cell, 130, 160, 130, 160)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    set_run_font(p.add_run(title + "  "), 10.5, bold=True, color=NAVY)
    set_run_font(p.add_run(text), 10.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_table(doc, headers: list[str], rows: list[list[str]], widths=None) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False if widths else True
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        set_cell_shading(cell, NAVY)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(header), 9.5, bold=True, color=WHITE)
        if widths:
            cell.width = Cm(widths[idx])
    for row_idx, values in enumerate(rows):
        cells = table.add_row().cells
        for idx, value in enumerate(values):
            set_cell_margins(cells[idx])
            if row_idx % 2:
                set_cell_shading(cells[idx], LIGHT_GRAY)
            set_run_font(cells[idx].paragraphs[0].add_run(str(value)), 9.2)
            if widths:
                cells[idx].width = Cm(widths[idx])
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_code(doc, code: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F6F8FA")
    set_cell_margins(cell, 110, 150, 110, 150)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    for idx, line in enumerate(code.splitlines()):
        if idx:
            p.add_run().add_break()
        set_run_font(p.add_run(line), 8.6, name="Courier New")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def main() -> None:
    model_data = json.loads(RESULTS.read_text(encoding="utf-8"))
    sensitivity = json.loads(SENSITIVITY.read_text(encoding="utf-8"))
    metrics = model_data["model_e_aero_density"]["test_metrics"]
    baseline = sensitivity["baseline"]

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(1.65)
    section.bottom_margin = Cm(1.55)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)
    section.footer_distance = Cm(0.65)
    add_page_number(section.footer.paragraphs[0])
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    normal.font.size = Pt(10.5)

    add_title(doc, "Energy Phase 0 Review", "Model E, Traffic Effects, and Routing Integration")
    add_callout(doc, "Audience", "Energy lead; prepared for the Phase 0 status briefing and mentor review.")
    add_body(doc, f"Date: {date.today().isoformat()}    Branch: google_maps    Status: 71 tests passed; changes are not committed.")
    add_body(doc, "Phase 0 completed four non-EB deliverables: Model E assumptions documentation, traffic-pattern energy research, Model E sensitivity analysis, and a traffic-data availability assessment. The EB risk table and production backend integration were outside this work package.")
    add_callout(doc, "Bottom line", "Model E reproduces the synthetic PhysicsModel well in typical conditions, but it is not yet validated against real Isuzu data and has structural weaknesses on downhill, low-speed, and stop-and-go segments.", GREEN)

    add_heading(doc, "1. Model E Position and Current Results")
    add_body(doc, "Model E is a lightweight regression surrogate for PhysicsModel. PhysicsModel first generates synthetic segment-energy labels from assumed vehicle parameters; Model E then learns those outputs. High test accuracy therefore demonstrates simulator fidelity, not real-vehicle accuracy.")
    add_table(doc, ["Metric", "Current result", "Correct interpretation"], [
        ["MAE", f"{metrics['mae']:.4f} kWh", "Mean absolute error per synthetic route segment"],
        ["MAPE", f"{metrics['mape']:.2f}%", "Percentage error relative to synthetic PhysicsModel labels"],
        ["R²", f"{metrics['r2']:.6f}", "Fit within the same simulation structure; not field validation"],
    ], [3.0, 3.2, 10.0])
    add_body(doc, "Inputs are distance, average speed, ambient temperature, gross vehicle weight, net elevation change, and baseline elevation, with speed-squared, weight-by-grade, and air-density interactions.")
    add_bullet(doc, "Confirmed specifications: curb weight 3,454 kg and GVWR 8,845 kg.")
    add_bullet(doc, "Estimated parameters: Cd 0.7, frontal area 7 m², drivetrain efficiency 0.92, accessory power 10 kW, and regen factor 0.5.")
    add_bullet(doc, "Data basis: 597 synthetic training samples and 297 synthetic test samples; no real Isuzu telemetry.")

    doc.add_page_break()
    add_heading(doc, "2. Sensitivity and Traffic Findings")
    add_body(doc, "The analysis evaluated 184 points using one-variable sweeps, ±10% local perturbations, and interaction grids. Model E and PhysicsModel were evaluated together at every point without retraining.")
    add_table(doc, ["Baseline condition", "Model E", "PhysicsModel", "Difference"], [[
        "48.3 km / 60 km/h / 20°C / 6.5 t / level road",
        f"{baseline['model_e_kwh']:.3f} kWh",
        f"{baseline['physics_kwh']:.3f} kWh",
        f"{baseline['surrogate_minus_physics_kwh']:+.3f} kWh",
    ]], [7.5, 3.0, 3.2, 2.6])
    add_body(doc, "Local sensitivity near the baseline ranks as distance > speed > weight > net elevation change > temperature > baseline elevation. This is a local ranking, not a universal feature-importance result.")
    add_heading(doc, "Three critical limitations", level=2)
    add_callout(doc, "Downhill behavior", "For a 5 km segment at −4% grade, Model E predicts −1.0 kWh while PhysicsModel returns its nonnegative floor of 0. The symmetric linear grade term needs a piecewise regen treatment or an explicit safety floor.", RED)
    add_callout(doc, "Low-speed error", "At 15 km/h, Model E underpredicts PhysicsModel by about 29%. Time-based accessory energy scales approximately with distance/speed, which the current quadratic speed term does not represent well at very low speed.", AMBER)
    add_callout(doc, "Traffic proxy failure", "Increasing travel time by 30% or 80% at fixed distance makes Model E predict about 7%–8% less energy. Average speed captures lower aerodynamic drag but misses acceleration cycles, braking, idling, HVAC/ePTO, and regen events.", AMBER)
    add_body(doc, "Traffic affects energy through kinetic-energy cycling, extra time-dependent auxiliary load, and changes in aerodynamic drag. Equal average speeds can hide very different speed traces and energy use. Empty-to-GVWR loading increases baseline energy by about 20.6%; −15°C to 42°C changes output by only about 8.2% because HVAC and battery thermal management are absent.")

    doc.add_page_break()
    add_heading(doc, "3. Routing Integration Architecture")
    add_callout(doc, "Key distinction", "Google OR-Tools and Google Maps Platform are separate products. OR-Tools chooses the visit order from our integer cost matrix; Google Maps supplies road attributes and produces the drivable route geometry.")
    add_table(doc, ["Step", "Owner", "Output"], [
        ["1", "Google Routes API", "Pairwise road distance, duration, traffic context, and available toll data"],
        ["2", "Project energy/cost logic", "Energy and price for each directed origin–destination arc"],
        ["3", "Project cost aggregation", "A scaled integer custom cost matrix"],
        ["4", "Google OR-Tools", "Lowest-cost feasible stop sequence under fleet constraints"],
        ["5", "Google Routes API", "Final drivable road route and map geometry for the ordered stops"],
    ], [1.2, 4.5, 10.0])
    add_body(doc, "Example: a matrix entry of 430 may represent $4.30 after multiplying dollar costs by 100. Scaling preserves cents while meeting the routing solver's integer arc-cost interface. Costs are directional when traffic, grade, or tolls differ by direction.")
    add_code(doc, "cost_matrix = [[0, 430, 310],\n               [430, 0, 280],\n               [310, 280, 0]]\n\ndef cost_callback(from_index, to_index):\n    return cost_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]\n\ncallback_index = routing.RegisterTransitCallback(cost_callback)\nrouting.SetArcCostEvaluatorOfAllVehicles(callback_index)")
    add_body(doc, "The resulting solution may be Depot → C → A → B → Depot. OR-Tools identifies this sequence and its objective value; it does not by itself determine street-by-street navigation. The ordered stops are then sent back to the Routes API to obtain the actual roadway path.")
    add_callout(doc, "Design implication", "The energy team owns the arc-level energy/price calculation and scaling rules. The routing team owns OR-Tools constraints and optimization. The map integration owns API requests, route attributes, and final geometry.", GREEN)

    add_heading(doc, "4. Traffic Data Availability")
    add_body(doc, "Phase 0 recommends Google Routes API for route-level traffic context. The existing Distance Matrix API is in Legacy status, so new integration should target Routes API rather than extend the older interface.")
    add_bullet(doc, "Available: distance, traffic-aware duration, staticDuration, fallbackInfo, and derived time difference, congestion ratio, and average speed.")
    add_bullet(doc, "Unavailable: second-by-second speed, stop count, idle time, acceleration, actual regen events, and historical replay for past DRIVE trips.")
    add_bullet(doc, "Traffic-aware polylines provide NORMAL/SLOW/TRAFFIC_JAM categories rather than numerical segment speeds.")
    add_callout(doc, "Live smoke test", "A Cerritos-to-Anaheim request succeeded on 2026-09-15 with complete fields and no fallback. Its congestion ratio was 0.895, confirming that traffic-aware duration can be shorter than staticDuration; the derived traffic time difference must therefore be treated as signed.", GREEN)
    add_body(doc, "TomTom, HERE, and public traffic datasets can add numerical segment speeds or historical road conditions, but they cannot replace vehicle-level stop, acceleration, and battery-energy measurements. Isuzu GPS/CAN/telematics should be the primary Phase 1 source.")

    doc.add_page_break()
    add_heading(doc, "5. Conclusions and Phase 1 Priorities")
    add_table(doc, ["Priority", "Action", "Purpose"], [
        ["1", "Confirm regen, Cd, frontal area, drivetrain efficiency, and accessory power with the sponsor", "Reduce core PhysicsModel uncertainty"],
        ["2", "Acquire ≥1 Hz GPS/CAN, SOC, battery power, ambient temperature, and payload data", "Create real traffic-energy labels"],
        ["3", "Add piecewise downhill/regen logic and a low-speed 1/v accessory term", "Correct negative output and low-speed bias"],
        ["4", "Add stop count, idle time, PKE/NKE, and related traffic features", "Represent dynamics hidden by average speed"],
        ["5", "Define and validate the directed energy/price cost matrix used by OR-Tools", "Connect energy prediction to route-order optimization"],
        ["6", "Revalidate on independent real routes and traffic conditions", "Move from simulator fidelity to real-world accuracy"],
    ], [1.5, 9.0, 5.7])
    add_callout(doc, "Briefing message", "Phase 0's main result is not the high R² alone. It is the identification of Model E's operating boundary, its failure modes, the data required for traffic-aware energy prediction, and the interface by which energy cost will influence OR-Tools route ordering.")
    add_heading(doc, "Scope Note", level=2)
    add_body(doc, "This phase did not change the Model E training formula, integrate Google Routes into the production backend, implement the OR-Tools custom objective, use real Isuzu data, or complete the EB risk table. Current outputs are research, validation, architecture clarification, and a feasibility probe.")
    add_heading(doc, "References", level=2)
    add_bullet(doc, "Internal: docs/energy/model_e_assumptions.md")
    add_bullet(doc, "Internal: docs/energy/model_e_sensitivity.md")
    add_bullet(doc, "Internal: docs/energy/traffic_effects_on_energy.md")
    add_bullet(doc, "Internal: docs/energy/traffic_data_availability.md")
    add_bullet(doc, "Google OR-Tools, Vehicle Routing Problem: https://developers.google.com/optimization/routing/vrp")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"Report saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
