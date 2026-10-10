#!/usr/bin/env python3
"""Generate the bilingual Driver Profile + Traffic NN briefing materials."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from energy_model.model_f import DRIVER_PROFILES
from generate_phase0_energy_report_docx import (
    AMBER,
    BLUE,
    GREEN,
    LIGHT_BLUE,
    LIGHT_GRAY,
    NAVY,
    WHITE,
    add_body,
    add_bullet,
    add_callout,
    add_code,
    add_heading,
    add_page_number,
    add_table,
    add_title,
    set_cell_margins,
    set_cell_shading,
    set_run_font,
)


ARTIFACT = ROOT / "model_e_profile_results.json"
OUTPUT_DIR = ROOT / "docs" / "energy"
EN_REPORT = OUTPUT_DIR / "Driver_Profile_Traffic_NN_Report_EN.docx"
EN_SCRIPT = OUTPUT_DIR / "driver_profile_traffic_nn_script_en.md"
ZH_REPORT = OUTPUT_DIR / "Driver_Profile_Traffic_NN_Report_ZH.docx"
REPORT_DATE = datetime.now(ZoneInfo("America/Detroit")).date().isoformat()

GOOGLE_TRAFFIC_URL = (
    "https://developers.google.com/maps/documentation/routes/traffic_on_polylines"
)
GOOGLE_MODEL_URL = (
    "https://developers.google.com/maps/documentation/routes/traffic-model"
)

PROFILE_ORDER = ("eco", "normal", "aggressive")
PROFILE_LABELS = {"eco": "Eco", "normal": "Normal", "aggressive": "Aggressive"}

FEATURE_LABELS = {
    "distance_miles": "Distance",
    "average_speed_mph_distance_miles": "Average speed × distance",
    "temperature_delta_f_distance_miles": "Temperature delta × distance",
    "weight_klb_distance_miles": "Weight × distance",
    "aero_speed_squared_mph2_distance_miles": "Aerodynamic speed² × distance",
    "aero_speed_squared_temperature_delta_distance": "Aero speed² × temperature × distance",
    "aero_speed_squared_altitude_kft_distance": "Aero speed² × altitude × distance",
    "weight_klb_elevation_gain_kft": "Weight × cumulative climb",
    "weight_klb_elevation_loss_kft": "Weight × cumulative descent",
    "positive_acceleration_work_kwh": "Positive acceleration work",
}

FEATURE_FORMULAS_ZH = {
    "distance_miles": ("d", "基础距离项；吸收未被其他特征单独表达的随距离增长部分。"),
    "average_speed_mph_distance_miles": ("v̄d", "平均速度与距离项；和空气阻力项一起描述速度影响。"),
    "temperature_delta_f_distance_miles": ("(T−68)d", "温度相对 68 °F 的路线级修正。"),
    "weight_klb_distance_miles": ("mₖd", "重量与距离项，主要近似滚动负载。"),
    "aero_speed_squared_mph2_distance_miles": ("v²ₐₑᵣₒd", "空气阻力主项，其中 v²ₐₑᵣₒ = Σ(v³Δt)/Σ(vΔt)。"),
    "aero_speed_squared_temperature_delta_distance": ("v²ₐₑᵣₒ(T−68)d", "空气密度与温度的交互修正。"),
    "aero_speed_squared_altitude_kft_distance": ("v²ₐₑᵣₒh₀d", "空气密度与基准海拔的交互修正。"),
    "weight_klb_elevation_gain_kft": ("mₖG", "累计上坡；上坡需要额外重力势能。"),
    "weight_klb_elevation_loss_kft": ("mₖL", "累计下坡 relief；只减少牵引需求，不代表 regen。"),
    "positive_acceleration_work_kwh": ("Eₐcc,+", "所有正加速机械功；与 PKE 和频繁重新起步直接相关。"),
}


def load_artifact() -> dict:
    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    if artifact.get("status") != "accepted_synthetic":
        raise ValueError("expected an accepted Model E-Profile synthetic artifact")
    if tuple(artifact.get("profile_names", ())) != PROFILE_ORDER:
        raise ValueError("unexpected driver-profile order")
    return artifact


def fmt_coefficient(value: float) -> str:
    value = float(value)
    if value != 0 and abs(value) < 1e-4:
        return f"{value:.6e}"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def set_document_defaults(doc: Document, *, compact: bool = False) -> None:
    section = doc.sections[0]
    margin = 1.05 if compact else 1.55
    section.top_margin = Cm(margin)
    section.bottom_margin = Cm(margin)
    section.left_margin = Cm(1.25 if compact else 1.7)
    section.right_margin = Cm(1.25 if compact else 1.7)
    section.header_distance = Cm(0.42)
    section.footer_distance = Cm(0.5)
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    normal.font.size = Pt(8.2 if compact else 10.2)
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(
        header.add_run("Driver-Aware Energy Modeling | Google Traffic + K⁺ NN"),
        7.3 if compact else 8.5,
        color="667085",
    )
    add_page_number(section.footer.paragraphs[0])


def add_hyperlink(paragraph, text: str, url: str, *, size: float = 8.5) -> None:
    relationship_id = paragraph.part.relate_to(
        url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), BLUE)
    properties.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.append(underline)
    size_node = OxmlElement("w:sz")
    size_node.set(qn("w:val"), str(int(size * 2)))
    properties.append(size_node)
    run.append(properties)
    text_node = OxmlElement("w:t")
    text_node.text = text
    run.append(text_node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def compact_heading(doc: Document, text: str, *, size: float = 10.3) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(1.5)
    set_run_font(paragraph.add_run(text), size, bold=True, color=NAVY)


def compact_body(doc: Document, text: str, *, size: float = 7.7) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.line_spacing = 0.94
    set_run_font(paragraph.add_run(text), size)


def compact_code(doc: Document, text: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F6F8FA")
    set_cell_margins(cell, 45, 90, 45, 90)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 0.9
    for index, line in enumerate(text.splitlines()):
        if index:
            paragraph.add_run().add_break()
        set_run_font(paragraph.add_run(line), 6.9, name="Courier New")


def compact_table(
    doc: Document, headers: list[str], rows: list[list[str]], widths: list[float]
) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        set_cell_shading(cell, NAVY)
        set_cell_margins(cell, 35, 55, 35, 55)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        cell.width = Cm(widths[index])
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        set_run_font(paragraph.add_run(header), 6.9, bold=True, color=WHITE)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for index, value in enumerate(values):
            if row_index % 2:
                set_cell_shading(cells[index], LIGHT_GRAY)
            set_cell_margins(cells[index], 30, 50, 30, 50)
            cells[index].width = Cm(widths[index])
            cells[index].paragraphs[0].paragraph_format.space_after = Pt(0)
            set_run_font(cells[index].paragraphs[0].add_run(str(value)), 6.7)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 0.2


def add_small_source(doc: Document, label: str, url: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(1.5)
    set_run_font(paragraph.add_run(label + ": "), 8.2, bold=True, color=NAVY)
    add_hyperlink(paragraph, url, url, size=8.2)


def behavior_rows() -> list[list[str]]:
    profiles = [DRIVER_PROFILES[name] for name in PROFILE_ORDER]
    return [
        ["Desired/free-flow speed ratio", *[f"{p.speed_ratio_mean:.2f}" for p in profiles]],
        ["Acceleration (mph/s)", *[f"{p.acceleration_mphps_mean:.2f}" for p in profiles]],
        ["Deceleration (mph/s)", *[f"{p.deceleration_mphps_mean:.2f}" for p in profiles]],
        ["Coast lead (s)", *[f"{p.coast_lead_seconds_mean:.0f}" for p in profiles]],
        ["Speed-noise SD (mph)", *[f"{p.speed_noise_mph:.1f}" for p in profiles]],
    ]


def metric_rows(artifact: dict) -> list[list[str]]:
    labels = {
        "shared_model_e_driver": "Shared linear",
        "independent_profile_linear": "Three independent models",
        "partial_pooled_profile_linear": "Partial-pooled tables",
        "small_nn": "Existing energy NN benchmark",
    }
    rows = []
    for name in labels:
        metric = artifact["test_benchmarks"][name]["overall"]
        rows.append([
            labels[name],
            f"{metric['mae']:.3f}",
            f"{metric['rmse']:.3f}",
            f"{metric['mape']:.2f}%",
        ])
    return rows


def generate_english_report(artifact: dict) -> None:
    doc = Document()
    set_document_defaults(doc, compact=True)
    doc.core_properties.title = (
        "Driver-Specific Energy Prediction with Google Traffic and a Traffic-Conditioned Neural Network"
    )
    doc.core_properties.subject = "One-page mentor briefing"
    doc.core_properties.author = "Energy Modeling Team"

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(1)
    set_run_font(
        title.add_run(
            "Driver-Specific Energy Prediction with Google Traffic and a Traffic-Conditioned Neural Network"
        ),
        15.5,
        bold=True,
        color=NAVY,
    )
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(3)
    set_run_font(
        subtitle.add_run(
            f"One-page mentor briefing | {REPORT_DATE} | Public units: mile, mph, °F, lb, ft, and kWh"
        ),
        7.5,
        color="667085",
    )

    compact_heading(doc, "Current three-profile model")
    compact_body(
        doc,
        "Model E-Profile uses the same ten route features for Eco, Normal, and Aggressive driving, but selects one of three partial-pooled coefficient tables. A shared Ridge model captures common route physics; strongly regularized profile deltas capture only small behavior-specific residuals. The coefficient differences are synthetic behavior effects—not different rolling resistance, drag, gravity, or drivetrain efficiency.",
    )
    compact_code(
        doc,
        "βprofile = βshared + Δβprofile\n"
        "Epropulsion = max(0, Σ βprofile,j xj)\n"
        "Etotal = Epropulsion + (Pbase + PePTO + PHVAC) × time_hours",
    )
    compact_table(
        doc,
        ["Behavior parameter", "Eco", "Normal", "Aggressive"],
        behavior_rows(),
        [6.0, 3.3, 3.3, 3.3],
    )

    tables = artifact["coefficient_tables"]
    selected = (
        "aero_speed_squared_mph2_distance_miles",
        "weight_klb_elevation_gain_kft",
        "weight_klb_elevation_loss_kft",
        "positive_acceleration_work_kwh",
    )
    compact_table(
        doc,
        ["Selected coefficient", "Eco", "Normal", "Aggressive"],
        [
            [FEATURE_LABELS[name], *[fmt_coefficient(tables[p][name]) for p in PROFILE_ORDER]]
            for name in selected
        ],
        [7.2, 3.0, 3.0, 3.0],
    )
    compact_body(
        doc,
        "The clearest profile residual is positive acceleration work: 0.814409, 0.816915, and 0.819038. The larger behavior effect comes from the trace itself: speed preference changes average and aerodynamic speed, while acceleration, braking, coasting, and speed noise change PKE and positive acceleration work. The negative descent coefficient is downhill relief, not regeneration.",
    )

    compact_heading(doc, "Google traffic and the proposed K⁺ network")
    compact_body(
        doc,
        "Google Routes v2 supplies traffic-aware duration, static duration, route geometry, and NORMAL/SLOW/TRAFFIC_JAM polyline intervals, but not measured second-by-second mph. The proposed small network therefore belongs before the energy model: it converts traffic, time, road context, and driver class into possible motion patterns. It separates steady crawling from repeated stop-and-go and predicts a positive-acceleration-intensity distribution, K⁺ = Σmax(Δv²,0)/distance. A sampled K⁺ constrains a speed trace; Model F or Model E-Profile then calculates propulsion. K⁺ is not an extra energy multiplier.",
    )
    compact_code(
        doc,
        "z ~ Bernoulli(pstop-go)\n"
        "log K⁺ | z ~ Normal(μz, σz²)\n"
        "Google traffic → K⁺/regime → speed trace → energy model → auxiliaries",
    )

    compact_heading(doc, "Held-out synthetic comparison and next step")
    compact_table(
        doc,
        ["Model", "MAE (kWh)", "RMSE", "MAPE"],
        metric_rows(artifact),
        [7.0, 3.0, 3.0, 3.0],
    )
    compact_body(
        doc,
        "The existing energy NN has slightly lower MAE but worse RMSE, MAPE, and bias, so it remains a benchmark. The new traffic NN is only a proposal and should run in shadow mode. Promotion requires at least 200 trips with saved historical Google snapshots and held-out improvements in both PKE and energy error. Model F remains the default; profile-linear tables must be refitted if the accepted NN changes the trace distribution.",
    )
    source = doc.add_paragraph()
    source.paragraph_format.space_before = Pt(1)
    source.paragraph_format.space_after = Pt(0)
    set_run_font(source.add_run("Google sources: "), 6.8, bold=True, color=NAVY)
    add_hyperlink(source, "traffic-aware polylines", GOOGLE_TRAFFIC_URL, size=6.8)
    set_run_font(source.add_run("; "), 6.8)
    add_hyperlink(source, "traffic models", GOOGLE_MODEL_URL, size=6.8)

    doc.save(EN_REPORT)


def english_script_text(artifact: dict) -> str:
    partial = artifact["test_benchmarks"]["partial_pooled_profile_linear"]["overall"]
    return f"""# Three-Minute Presentation Script

Good morning. Our current model separates driver behavior from vehicle physics.

We use three behavior classes: Eco, Normal, and Aggressive. Eco drivers have a lower target-speed ratio, slower acceleration, earlier coasting, and less speed variation. Aggressive drivers are closer to the available speed limit, accelerate and brake more strongly, coast later, and have more speed variation. These settings first create different speed traces.

For the route-level linear model, all three classes use the same ten features, including distance, average speed, aerodynamic speed, weight, cumulative climbing and descent, and positive acceleration work. We first fit a shared Ridge model and then fit strongly regularized profile residuals. This produces three coefficient tables without pretending that the truck has different drag or rolling resistance for different drivers.

The clearest coefficient difference is the positive-acceleration-work term. It is 0.814 for Eco, 0.817 for Normal, and 0.819 for Aggressive. However, most of the behavioral difference comes from the feature values, not from this small coefficient change. An aggressive trace normally has higher PKE, more positive acceleration work, and sometimes higher aerodynamic work.

On the held-out synthetic test, the partial-pooled model has an MAE of {partial['mae']:.3f} kilowatt-hours and a MAPE of {partial['mape']:.2f} percent. Three completely independent profile models perform worse, which supports partial pooling. Our existing small neural-network benchmark has slightly lower MAE, but worse RMSE, MAPE, and bias, so it is not the deployed energy model.

The next question is how to represent real traffic. Google Routes provides traffic-aware duration, static duration, the route polyline, and NORMAL, SLOW, or TRAFFIC_JAM intervals. It does not provide the truck's second-by-second speed. Therefore, we still need to generate possible speed traces.

The proposed neural network predicts traffic-conditioned positive acceleration intensity, which we call K-plus. It also predicts whether a congested segment is steady crawling or stop-and-go. This distinction matters because two trips can both average ten miles per hour. A steady crawl has low acceleration demand, while repeated zero-to-twenty-mile-per-hour cycles require new kinetic energy every time. With zero regenerative braking, the braking loss is not recovered.

The neural network will not replace Model F. It will generate possible traffic and driver traces first. Model F, or the three-profile linear model, will then calculate propulsion, and base electronics, ePTO, and HVAC will still be added as power times duration.

Initially, the new network should run only in shadow mode. We should compare it with the current rule-based generator and require at least two hundred real trips with saved Google traffic snapshots before considering deployment. This keeps the model physically interpretable while allowing traffic-dependent driving behavior to become more realistic.
"""


def generate_english_script(artifact: dict) -> int:
    text = english_script_text(artifact)
    word_count = len(re.findall(r"\b[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*\b", text))
    if not 350 <= word_count <= 450:
        raise ValueError(f"English script has {word_count} words; expected 350–450")
    EN_SCRIPT.write_text(text, encoding="utf-8")
    return word_count


def add_zh_page_heading(doc: Document, number: str, title: str) -> None:
    add_heading(doc, f"{number} {title}")


def generate_chinese_report(artifact: dict) -> None:
    doc = Document()
    set_document_defaults(doc)
    doc.core_properties.title = "三类驾驶行为系数、Google Traffic 与 K⁺ 神经网络融合说明"
    doc.core_properties.subject = "详细中文技术报告"
    doc.core_properties.author = "Energy Modeling Team"

    add_title(
        doc,
        "三类驾驶行为系数、Google Traffic 与 K⁺ 神经网络融合说明",
        "Model E-Profile 当前结果与 Traffic-Conditioned NN 后续方案",
    )
    add_body(doc, f"报告日期：{REPORT_DATE}　公共单位：mile、mph、°F、lb、ft、kWh、kWh/mile")
    add_callout(
        doc,
        "核心结论",
        "Eco、Normal、Aggressive 的差异首先体现在速度轨迹和回归输入项中，三张系数表只表达强正则化后的少量 profile residual。拟议中的 K⁺ 神经网络负责把 Google 的粗粒度交通信息转换成可能的爬行或起停轨迹，不直接替代 Model F，也不直接乘到能耗结果上。",
        GREEN,
    )
    add_zh_page_heading(doc, "1.", "当前预测系统与 Propulsion Energy")
    add_body(
        doc,
        "当前系统先根据历史速度轨迹把司机归为 Eco、Normal 或 Aggressive，再结合路线、交通、海拔、温度和重量生成该类司机可能的速度轨迹。速度轨迹可以送入逐时间步物理模型 Model F，也可以提取十个路线特征后送入 Model E-Profile。",
    )
    add_code(
        doc,
        "历史司机轨迹 → Eco / Normal / Aggressive\n"
        "Google route + traffic + elevation → possible speed traces\n"
        "speed trace → Model F or Model E-Profile → propulsion kWh\n"
        "total kWh = propulsion + Base + ePTO + HVAC",
    )
    add_body(
        doc,
        "Propulsion energy 是电池为了让车辆沿路线运动而提供的能量，包括滚动、空气阻力、上坡和正加速需求。Base electronics、ePTO 和 HVAC 是时间型辅助负载，不让回归系数间接猜测，而是在 propulsion 之后按照 kW × hours 精确相加。",
    )
    add_code(
        doc,
        "βp = βshared + Δβp\n"
        "Epropulsion,p = max(0, Σj βp,j xj)\n"
        "Etotal = Epropulsion,p + (Pbase + PePTO + PHVAC)t/3600",
    )
    add_callout(
        doc,
        "不要误读三张表",
        "三张表不表示 Eco、Normal、Aggressive 使用不同的 Cr、Cd、重力或 drivetrain efficiency。它们是在相同车辆物理假设下，对三种 synthetic driving distribution 的路线级线性近似。",
        AMBER,
    )

    doc.add_page_break()
    add_zh_page_heading(doc, "2.", "十个输入项和三张完整系数表")
    add_body(
        doc,
        "设 d 为距离，v̄ 为平均速度，T−68 为温度相对 68 °F 的差，mₖ 为千磅单位重量，h₀ 为千英尺基准海拔，G/L 为累计上升/下降千英尺。空气阻力速度使用 v²ₐₑᵣₒ = Σ(v³Δt)/Σ(vΔt)，因此能识别相同平均速度下的速度波动。",
    )
    add_table(
        doc,
        ["输入项", "计算形式", "含义"],
        [
            [FEATURE_LABELS[name], FEATURE_FORMULAS_ZH[name][0], FEATURE_FORMULAS_ZH[name][1]]
            for name in artifact["feature_names"]
        ],
        [5.1, 3.1, 8.5],
    )
    add_heading(doc, "2.1 当前 Eco / Normal / Aggressive coefficient tables", level=2)
    tables = artifact["coefficient_tables"]
    add_table(
        doc,
        ["Feature", "Coefficient units", "Eco", "Normal", "Aggressive"],
        [
            [
                FEATURE_LABELS[name],
                artifact["coefficient_units"][name],
                *[fmt_coefficient(tables[p][name]) for p in PROFILE_ORDER],
            ]
            for name in artifact["feature_names"]
        ],
        [5.2, 4.0, 2.4, 2.4, 2.4],
    )
    add_body(
        doc,
        "累计下降系数为负，是因为下坡会减轻当时的牵引需求；它不是电池回收能量。regen 固定为零，负牵引功率不会变成负电池能耗。原始线性 propulsion 预测也会在零处截断。",
    )
    add_body(
        doc,
        "平均速度项为负也不能解释成“开得越快越省电”。它和正的空气阻力项、重量项、时长以及加速项一起工作。回归系数是联合拟合的路线级修正，不是可以逐个独立测量的物理常数。",
    )

    doc.add_page_break()
    add_zh_page_heading(doc, "3.", "三类 Behavior、Partial Pooling 与当前结果")
    add_table(
        doc,
        ["Behavior parameter", "Eco", "Normal", "Aggressive", "主要影响"],
        [
            [*behavior_rows()[0], "平均速度、空气阻力、时长"],
            [*behavior_rows()[1], "PKE、正加速功"],
            [*behavior_rows()[2], "制动形状与再次起步"],
            [*behavior_rows()[3], "提前滑行或晚刹车"],
            [*behavior_rows()[4], "速度波动、PKE、空气阻力"],
        ],
        [4.7, 2.2, 2.2, 2.4, 5.2],
    )
    add_body(
        doc,
        "行为参数先改变轨迹。Speed ratio 会改变平均速度和空气阻力速度；加速度和速度扰动会改变 PKE 与 positive acceleration work；减速度和提前滑行会改变接近停车点的轨迹形状以及下一次重新起步的需求。交通事件的位置和数量仍由路线与交通决定，不能因为司机更 aggressive 就凭空增加堵车。",
    )
    add_heading(doc, "3.1 为什么使用 partial pooling", level=2)
    add_body(
        doc,
        f"第一步使用全部司机样本拟合 shared Ridge，当前 shared alpha 为 {artifact['shared_alpha']:.0f}。第二步分别对三类司机的 shared residual 拟合 delta Ridge，当前 delta alpha 为 {artifact['profile_delta_alpha']:.0f}。强正则化允许三张表不同，又避免三个独立模型追随 synthetic noise。",
    )
    acceleration = "positive_acceleration_work_kwh"
    add_callout(
        doc,
        "最清楚的 profile residual",
        f"Positive-acceleration shared coefficient 是 {artifact['shared_coefficients'][acceleration]:.6f}；"
        f"Eco、Normal、Aggressive delta 分别是 {artifact['profile_deltas']['eco'][acceleration]:+.6f}、"
        f"{artifact['profile_deltas']['normal'][acceleration]:+.6f}、"
        f"{artifact['profile_deltas']['aggressive'][acceleration]:+.6f}。最终 coefficient 从 Eco 的 "
        f"{tables['eco'][acceleration]:.6f}，到 Normal 的 {tables['normal'][acceleration]:.6f}，"
        f"再到 Aggressive 的 {tables['aggressive'][acceleration]:.6f}。但是主要行为差异仍然来自 Aggressive 轨迹本身通常有更高的 PKE 和正加速功。",
        LIGHT_BLUE,
    )
    add_body(
        doc,
        "其他 distance、weight、aerodynamic 和 elevation coefficients 也存在很小的 profile difference。这些差异来自各 profile 的 synthetic feature distribution、特征相关性以及 residual fitting，不能解释为司机改变了车辆物理参数。",
    )
    add_table(
        doc,
        ["Held-out synthetic model", "MAE (kWh)", "RMSE", "MAPE", "解释"],
        [
            [*row, explanation]
            for row, explanation in zip(
                metric_rows(artifact),
                [
                    "所有 profile 共用一张表",
                    "更容易过拟合 profile noise",
                    "当前正式三表方案",
                    "仅 nonlinear benchmark",
                ],
            )
        ],
        [5.2, 2.3, 2.3, 2.2, 5.0],
    )
    add_body(
        doc,
        "现有 NN benchmark 的 MAE 略低，但 RMSE、MAPE 和 signed bias 更差，所以没有替代线性表。Model F 在同一 synthetic physics labels 上接近零误差只表示 simulator consistency，不是现实车辆验证。",
    )
    add_body(
        doc,
        "训练数据包含 800 个 route groups、3 个 profiles、每类 2 个 realizations，共 4,800 条独立 propulsion traces。路线按 560/120/120 划分，HVAC 的四个档位不重复进入 propulsion fitting。",
    )

    doc.add_page_break()
    add_zh_page_heading(doc, "4.", "Google Traffic、持续慢行与频繁起停")
    add_body(
        doc,
        "当前系统使用 Google Routes API v2 computeRoutes，并请求 TRAFFIC_AWARE_OPTIMAL、BEST_GUESS 和 TRAFFIC_ON_POLYLINE。主要字段包括 distance、traffic-aware duration、staticDuration、polyline，以及 NORMAL、SLOW、TRAFFIC_JAM 区间。Elevation API 再沿路线补充海拔。",
    )
    add_code(
        doc,
        "origin + destination + departure time\n"
        "        ↓\n"
        "Google distance / duration / staticDuration / traffic intervals\n"
        "        ↓\n"
        "elevation + traffic-conditioned speed traces\n"
        "        ↓\n"
        "Model F or Model E-Profile",
    )
    add_body(
        doc,
        "Google 的 traffic-aware polyline 只提供交通类别，不提供车辆真实逐秒 mph。因此 Google 负责给路线边界、总时间和拥堵位置，轨迹生成器负责在这些约束内产生可能的逐秒驾驶行为。BEST_GUESS 是主预测；OPTIMISTIC 和 PESSIMISTIC 应单独作为 traffic sensitivity，不能混进 driver-behavior P10–P90。",
    )
    add_heading(doc, "4.1 相同低平均速度不代表相同能耗", level=2)
    add_table(
        doc,
        ["情景", "速度行为", "PKE / propulsion", "时间型负载"],
        [
            ["Steady crawl", "持续约 10 mph，几乎不完全停车", "低 PKE、低空气阻力", "行驶时间长，因此 Base/ePTO/HVAC 增加"],
            ["Stop-and-go", "0–20 mph 反复起步和制动", "每次重新加速都增加正加速功", "同样可能具有很长时长"],
        ],
        [3.2, 5.0, 4.5, 4.7],
    )
    add_body(
        doc,
        "因为 regen 为零，制动时损失的动能不会回到电池。刹车本身不产生负 propulsion，但下一次重新加速又需要电池能量。因此仅使用平均速度或一个 TRAFFIC_JAM 标签，无法区分 steady crawl 和 stop-and-go。",
    )
    add_heading(doc, "4.2 不同交通状态下的司机差异", level=2)
    add_table(
        doc,
        ["Traffic state", "交通控制", "Behavior 如何体现"],
        [
            ["NORMAL", "速度上限接近 free flow", "Speed ratio 差异最明显；Aggressive 的空气阻力与加速需求通常更高。"],
            ["SLOW / steady", "低速上限占主导", "三类速度差缩小；Eco 更早滑行，辅助负载受时长主导。"],
            ["SLOW / waves", "共享的局部减速波", "事件相同，但三类的响应加速度、滑行和速度波动不同。"],
            ["JAM / stop-go", "共享队列波与停车位置", "Aggressive 更快利用空隙，但不能突破交通上限；PKE 差异仍然存在。"],
        ],
        [3.5, 5.2, 8.6],
    )
    add_small_source(doc, "Google traffic-aware polyline", GOOGLE_TRAFFIC_URL)
    add_small_source(doc, "Google traffic models", GOOGLE_MODEL_URL)

    doc.add_page_break()
    add_zh_page_heading(doc, "5.", "拟议的 K⁺ 两成分神经网络")
    add_body(
        doc,
        "新 NN 不直接预测 total kWh，也不替代物理模型。它放在 Google traffic 和速度轨迹之间，预测当前交通更像平稳爬行还是反复起停，以及该司机在这种条件下的正加速强度。",
    )
    add_code(
        doc,
        "K⁺ = Σ max(vᵢ₊₁² − vᵢ², 0) / distance\n"
        "Eaccel,mechanical = 0.5 × mass × distance × K⁺\n\n"
        "z ~ Bernoulli(pstop-go)\n"
        "log K⁺ | z ~ Normal(μz, σz²)",
    )
    add_table(
        doc,
        ["Network block", "Input", "Output / reason"],
        [
            ["Traffic encoder: 12 tanh units", "Traffic category、duration/staticDuration、road context、time of day", "学习交通上下文"],
            ["Stop-go head", "只读取 traffic context", "p(stop-go)；避免把堵车归因给司机"],
            ["K⁺ head: 8 tanh units", "Traffic latent + Eco/Normal/Aggressive", "μ/σ for crawl and stop-go"],
            ["Trace constructor", "共享事件 + sampled K⁺ + profile acceleration/coast", "生成满足距离和 Google duration 的速度轨迹"],
        ],
        [4.1, 7.0, 6.2],
    )
    add_heading(doc, "5.1 数据与 shadow rollout", level=2)
    add_bullet(doc, "用 800 条基础路线扩展成 Normal smooth/interrupted、Slow crawl/wave、Jam crawl/stop-go 六种交通 realization，共 14,400 条 profile traces。")
    add_bullet(doc, "NN 训练只使用独立轨迹，不复制 HVAC rows；继续按 route_id 分组拆分。")
    add_bullet(doc, "Synthetic time of day 随机化，因此 synthetic 模型不能声称学到了真实时间规律。")
    add_bullet(doc, "初期 NN 只在 shadow mode 运行；正式结果仍来自当前 rule-based trajectory generator。")
    add_bullet(doc, "至少收集 200 趟带预测时 Google snapshot 的真实轨迹，再比较 PKE 和 end-to-end energy error。")
    add_bullet(doc, "若 NN 轨迹通过验收，Model F 可直接使用；三张 profile-linear coefficients 必须在新轨迹分布上重新拟合。")
    add_heading(doc, "5.2 限制与下一步", level=2)
    add_callout(
        doc,
        "必须保留的限制说明",
        "当前 driver distributions、三张 coefficient tables 和 NN labels 都来自 synthetic simulator。Monte Carlo 区间只表示模拟的驾驶和交通变化，不是完整现实误差。Google category 也不能替代真实车辆速度、CAN、HVAC、ePTO 和 battery telemetry。",
        AMBER,
    )
    add_body(
        doc,
        "建议下一步同步保存：driver ID/class、预测时 Google snapshot、timestamp、speed mph、GPS/elevation、gross weight、temperature、HVAC、ePTO 和实际 battery kWh。历史行程不能用今天的实时交通替代。验收必须按 route_id 分组，并保证测试行程的 driver classification 只使用该行程以前的数据。",
    )
    add_body(
        doc,
        "最终定位是：Google 描述路线和宏观交通，K⁺ NN 描述交通条件下可能出现的微观驾驶动态，Model F 或三张 profile-linear tables 负责能耗，辅助负载继续独立相加。这样既能表达不同 driver behavior，又不会丢掉物理可解释性。",
    )

    doc.save(ZH_REPORT)


def main() -> None:
    artifact = load_artifact()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_english_report(artifact)
    words = generate_english_script(artifact)
    generate_chinese_report(artifact)
    print(f"Wrote {EN_REPORT}")
    print(f"Wrote {EN_SCRIPT} ({words} words)")
    print(f"Wrote {ZH_REPORT}")


if __name__ == "__main__":
    main()
