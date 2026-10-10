#!/usr/bin/env python3
"""Generate a concise English briefing on Model E-Driver and Model F."""
from __future__ import annotations

import csv
from datetime import date
import json
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from generate_phase0_energy_report_docx import (
    AMBER,
    GREEN,
    LIGHT_BLUE,
    add_body,
    add_bullet,
    add_callout,
    add_code,
    add_heading,
    add_page_number,
    add_table,
    add_title,
)


ROOT = Path(__file__).resolve().parent.parent
MODEL_F_RESULTS = ROOT / "model_f_results.json"
MODEL_E_DRIVER_RESULTS = ROOT / "model_e_driver_results.json"
SYNTHETIC_DATA = ROOT / "analysis" / "results" / "model_f_synthetic_data.csv"
OUTPUT = ROOT / "docs" / "energy" / "Model_E_Model_F_Driver_Aware_Briefing_EN.docx"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_example_rows() -> tuple[list[dict], list[dict]]:
    wanted_routes = {"route_0156", "route_0372", "route_0017", "route_0403"}
    rows = []
    with SYNTHETIC_DATA.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["route_id"] in wanted_routes
                and row["hvac_mode"] == "off"
                and row["realization_id"].endswith("_0")
            ):
                rows.append(row)
    cross_class = []
    for route_id in ("route_0156", "route_0372", "route_0017"):
        cross_class.append(next(
            row for row in rows
            if row["route_id"] == route_id and row["driver_profile"] == "normal"
        ))
    paired = sorted(
        (row for row in rows if row["route_id"] == "route_0403"),
        key=lambda row: ("eco", "normal", "aggressive").index(row["driver_profile"]),
    )
    return cross_class, paired


def fmt(value, digits=2) -> str:
    return f"{float(value):.{digits}f}"


def fmt_coefficient(value) -> str:
    number = float(value)
    if number != 0.0 and abs(number) < 1e-4:
        return f"{number:.6e}"
    return f"{number:.7f}".rstrip("0").rstrip(".")


def main() -> None:
    model_f = load_json(MODEL_F_RESULTS)
    model_e = load_json(MODEL_E_DRIVER_RESULTS)
    cross_class, paired = load_example_rows()

    e_metrics = model_e["test_metrics"]["overall"]
    e_coefficients = model_e["coefficients"]
    e_units = model_e["coefficient_units"]
    e_bootstrap = model_e["coefficient_bootstrap_95pct"]
    comparison = model_e["comparison_on_identical_test_rows"]
    baseline_metrics = comparison["average_speed_model_e_style_baseline"]
    f_metrics = comparison["model_f"]
    f_coefficient = model_f["coefficients"]["positive_tractive_work_kwh"]
    plausibility = model_f["plausibility_checks"]

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(1.55)
    section.bottom_margin = Cm(1.45)
    section.left_margin = Cm(1.75)
    section.right_margin = Cm(1.75)
    section.footer_distance = Cm(0.6)
    add_page_number(section.footer.paragraphs[0])
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    normal.font.size = Pt(10.5)

    doc.core_properties.title = "Driver-Aware EV Energy Modeling Update"
    doc.core_properties.subject = "Model E-Driver, Model F, and synthetic driving data"
    doc.core_properties.author = "Energy Modeling Team"
    doc.core_properties.keywords = "EV energy; driver behavior; physics model; synthetic data"

    add_title(
        doc,
        "Driver-Aware EV Energy Modeling Update",
        "Model E-Driver, Model F v2, Synthetic Data, and Current Results",
    )
    add_callout(
        doc,
        "Purpose",
        "A concise mentor briefing on how driver behavior was added, why interval-level physics is needed, and what the current synthetic results do—and do not—show.",
        LIGHT_BLUE,
    )
    add_body(doc, f"Date: {date.today().isoformat()}    Units: miles, mph, °F, lb, ft, kWh, and kWh/mile")
    add_callout(
        doc,
        "Bottom line",
        "Model E-Driver is a substantially better route-summary regression than an average-speed baseline. Model F v2 is the preferred physics-first implementation because it applies the no-regeneration rule at every time step, then uses one shared calibration coefficient for all drivers.",
        GREEN,
    )
    add_table(doc, ["Key item", "Current value", "Interpretation"], [
        ["Synthetic route groups", "800", "Shared across all driver profiles and model comparisons"],
        ["Unique propulsion traces", "4,800", "800 routes × 3 profiles × 2 realizations"],
        ["HVAC evaluation scenarios", "19,200", "Four HVAC modes; not duplicated in propulsion fitting"],
        ["Model E-Driver test MAE", f"{e_metrics['mae']:.3f} kWh", "Against the common synthetic physics labels"],
        ["Model F shared coefficient", f"{f_coefficient:.7f}", "Battery kWh per positive wheel-work kWh"],
    ], [4.3, 3.2, 9.2])

    doc.add_page_break()
    add_heading(doc, "1. Model E Update: From Average Speed to Driver-Aware Route Summaries")
    add_body(
        doc,
        "The historical Model E is a lightweight linear surrogate, but average speed alone cannot distinguish steady driving from repeated acceleration and braking. It can also produce physically impossible negative energy on sufficiently steep downhill segments. The updated experiment, called Model E-Driver, keeps a shared linear regression while replacing the weakest route-summary terms.",
    )
    add_table(doc, ["Earlier limitation", "Model E-Driver update", "Reason"], [
        ["Average-speed squared", "Use distance-weighted aerodynamic speed squared", "Preserves the v³ integral that drives aerodynamic energy"],
        ["Net elevation only", "Separate cumulative elevation gain and loss", "An up-and-down route is not equivalent to a flat route"],
        ["No acceleration term", "Add positive acceleration work", "Captures repeated kinetic-energy demand"],
        ["Auxiliary energy embedded in regression", "Add base, ePTO, and HVAC as kW × hours", "Keeps time-based loads exact and interpretable"],
        ["Possible negative propulsion", "Apply a nonnegative propulsion floor", "Total battery energy cannot be negative"],
    ], [4.0, 5.4, 7.3])
    add_code(doc, "v_aero² = Σ(v³ Δt) / Σ(v Δt)\n\nE_propulsion = max(0, Σ β_j x_j)\nE_total = E_propulsion + (P_base + P_ePTO + P_HVAC) × time")
    add_body(
        doc,
        "Eco, Normal, and Aggressive do not receive separate energy coefficients. Their different speed targets, acceleration, braking, coasting, and speed variability change the continuous route features supplied to one common model. This reduces the risk of learning traffic or route differences as driver identity.",
    )
    add_callout(
        doc,
        "Interpretation",
        "Model E-Driver remains a regression surrogate. Its coefficients are joint corrections and should not be read as independently measured vehicle constants.",
        AMBER,
    )

    add_heading(doc, "1.1 Current Model E-Driver Equation and Coefficients", level=2)
    add_body(
        doc,
        "Define d = distance in miles, v̄ = average speed in mph, ΔT = temperature − 68 °F, w = gross weight in klb, q = v_aero² in mph², h₀ = baseline altitude in kft, G/L = cumulative elevation gain/loss in kft, and K⁺ = positive acceleration work in mechanical kWh.",
    )
    add_code(doc, (
        "E_prop,raw [kWh] =\n"
        f"  {e_coefficients['distance_miles']:.10f} d\n"
        f"{e_coefficients['average_speed_mph_distance_miles']:+.10f} (v̄ d)\n"
        f"{e_coefficients['temperature_delta_f_distance_miles']:+.10f} (ΔT d)\n"
        f"{e_coefficients['weight_klb_distance_miles']:+.10f} (w d)\n"
        f"{e_coefficients['aero_speed_squared_mph2_distance_miles']:+.10f} (q d)\n"
        f"{e_coefficients['aero_speed_squared_temperature_delta_distance']:+.12f} (q ΔT d)\n"
        f"{e_coefficients['aero_speed_squared_altitude_kft_distance']:+.12f} (q h₀ d)\n"
        f"{e_coefficients['weight_klb_elevation_gain_kft']:+.10f} (w G)\n"
        f"{e_coefficients['weight_klb_elevation_loss_kft']:+.10f} (w L)\n"
        f"{e_coefficients['positive_acceleration_work_kwh']:+.10f} K⁺\n\n"
        "E_propulsion = max(0, E_prop,raw)"
    ))
    e_roles = {
        "distance_miles": "Reference-condition distance term",
        "average_speed_mph_distance_miles": "Linear speed correction",
        "temperature_delta_f_distance_miles": "Non-aerodynamic temperature residual",
        "weight_klb_distance_miles": "Weight / rolling-resistance proxy",
        "aero_speed_squared_mph2_distance_miles": "Aerodynamic main effect",
        "aero_speed_squared_temperature_delta_distance": "Air-density temperature interaction",
        "aero_speed_squared_altitude_kft_distance": "Air-density altitude interaction",
        "weight_klb_elevation_gain_kft": "Cumulative uphill term",
        "weight_klb_elevation_loss_kft": "Cumulative downhill relief",
        "positive_acceleration_work_kwh": "Positive kinetic-work term",
    }
    add_table(doc, ["Feature", "Coefficient", "Coefficient units", "Role"], [
        [
            name,
            fmt_coefficient(e_coefficients[name]),
            e_units[name],
            e_roles[name],
        ]
        for name in model_e["feature_names"]
    ], [5.0, 2.5, 4.4, 4.9])
    add_body(
        doc,
        f"Fit settings: Ridge alpha = {model_e['ridge_alpha']:.1f}, fit_intercept = False, scaler = StandardScaler(with_mean=False). Coefficients are shared by all driver profiles. The 200-route-bootstrap intervals are stored in the model artifact; for example, the positive-acceleration coefficient median is {e_bootstrap['positive_acceleration_work_kwh']['median']:.3f} with a 95% interval of {e_bootstrap['positive_acceleration_work_kwh']['p2_5']:.3f}–{e_bootstrap['positive_acceleration_work_kwh']['p97_5']:.3f}.",
    )

    add_heading(doc, "2. Model F v2: Interval-Level Physics with No Regeneration")
    add_body(
        doc,
        "Model F first generates a one-second speed and elevation trace, converts all values to SI units, and calculates tractive force at each interval.",
    )
    add_code(doc, (
        "T_K = (T_°F − 32) × 5/9 + 273.15\n"
        "P(h) = P_sea (1 − 2.25577×10⁻⁵ h_m)^5.25588\n"
        "ρ = P(h) / (R_air T_K)\n\n"
        "F = m a + m g C_r cos(θ) + m g sin(θ) + 0.5 ρ C_d A v²\n"
        "P_wheel,+ = max(F v, 0)\n"
        "W_positive [kWh] = Σ(P_wheel,+ Δt) / 3,600,000\n"
        f"E_propulsion = max(0, {f_coefficient:.10f} × W_positive)\n\n"
        "E_base = 5 t_hours    E_ePTO = 5 t_hours\n"
        "E_HVAC = P_HVAC t_hours\n"
        "E_total = E_propulsion + E_base + E_ePTO + E_HVAC"
    ))
    add_table(doc, ["Driving condition", "Physics effect", "Model F treatment"], [
        ["Uphill", "m g sin(θ) is positive", "Adds propulsion work"],
        ["Downhill", "m g sin(θ) is negative", "Reduces current tractive demand, but never creates battery energy"],
        ["Acceleration", "m a is positive", "Adds kinetic-energy demand"],
        ["Braking/deceleration", "m a is negative", "Propulsion is floored at zero when total tractive power is negative"],
        ["Stopped or braking", "Propulsion may be zero", "Base, ePTO, and HVAC continue to consume energy"],
    ], [3.7, 5.0, 8.0])
    add_body(
        doc,
        "The interval-level max is essential. A route may be net downhill while still containing starts, level sections, or short climbs. Summing signed work for the entire route before applying max(0, …) can incorrectly erase those positive-energy events.",
    )
    add_callout(
        doc,
        "Shared coefficient and the 0.92 assumption",
        f"The fitted coefficient is {f_coefficient:.7f}, approximately 1/0.92. Here 0.92 is an uncalibrated drivetrain-efficiency assumption inherited from the earlier physics model—not a measured Isuzu value. The coefficient means that 1 kWh of positive wheel work requires about {f_coefficient:.3f} kWh from the battery under the synthetic assumptions.",
        AMBER,
    )
    vehicle = model_f["vehicle_config"]
    add_heading(doc, "2.1 Current Model F Coefficient and Physics Parameters", level=2)
    add_table(doc, ["Symbol / item", "Current value", "Role", "Status"], [
        ["g", "9.81 m/s²", "Gravity", "Physical constant"],
        ["R_air", "287.05 J/(kg·K)", "Specific gas constant for dry air", "Physical constant"],
        ["P_sea", "101,325 Pa", "Sea-level pressure", "Physical constant"],
        ["C_d", fmt(vehicle["drag_coefficient"], 2), "Drag coefficient", "Estimated / uncalibrated"],
        ["A", f"{fmt(vehicle['frontal_area_m2'], 1)} m²", "Frontal area", "Estimated / uncalibrated"],
        ["C_r", fmt(vehicle["rolling_resistance"], 3), "Rolling resistance", "Tire-class assumption"],
        ["η_drive", fmt(vehicle["drivetrain_efficiency"], 2), "Wheel/battery efficiency assumption", "Uncalibrated"],
        ["β_drive", fmt_coefficient(f_coefficient), "Battery kWh per wheel-work kWh", "Fitted to synthetic labels; ≈ 1/η"],
        ["P_base", f"{fmt(vehicle['base_aux_kw'], 1)} kW", "Base electronics", "Uncalibrated assumption"],
        ["P_ePTO", f"{fmt(vehicle['epto_kw'], 1)} kW", "ePTO load", "Uncalibrated assumption"],
        ["P_HVAC", "0 / 2 / 4 / 6 kW", "Off / Eco / Normal / Max", "Scenario assumption"],
        ["η_regen", fmt(vehicle["regen_efficiency"], 1), "Regenerative-braking return", "Fixed at zero"],
    ], [3.1, 3.6, 5.1, 5.0])
    f_interval = model_f["coefficient_bootstrap_95pct"]["positive_tractive_work_kwh"]
    add_body(
        doc,
        f"Model F fit settings: positive-constrained Ridge, fit_intercept = False, alpha = {model_f['ridge_alpha']:.0e}. The 200-route-bootstrap coefficient median is {f_interval['median']:.10f}, with a 95% interval of {f_interval['p2_5']:.10f}–{f_interval['p97_5']:.10f}. This extremely narrow synthetic interval reflects the shared formula, not real-world parameter certainty.",
    )

    doc.add_page_break()
    add_heading(doc, "3. How the Synthetic Data Were Generated")
    add_body(
        doc,
        "The purpose of the synthetic data is to test model structure before driver-level vehicle telemetry is available. Route conditions determine distance, free-flow speed, stop events, traffic state, weight, temperature, altitude, and elevation profile. Driver profiles change only how the same route is driven.",
    )
    add_table(doc, ["Route class", "Share", "Distance", "Free-flow speed", "Stops per mile"], [
        ["Urban", "40%", "1–20 mi", "15–35 mph", "0.40–1.60"],
        ["Suburban", "35%", "5–60 mi", "30–50 mph", "0.08–0.55"],
        ["Highway", "25%", "15–180 mi", "45–62 mph", "0–0.08"],
    ], [3.0, 2.0, 3.2, 4.0, 4.2])
    add_body(doc, "Other sampled ranges: gross weight 7,616–19,500 lb; temperature 5–108 °F; baseline altitude 0–1,640 ft; grades limited to ±4%; elevation nodes approximately every 0.15 mile.")
    add_table(doc, ["Behavior parameter", "Eco", "Normal", "Aggressive"], [
        ["Target/free-flow speed ratio", "0.90 ± 0.03", "0.97 ± 0.02", "1.00 ± 0.02"],
        ["Acceleration", "1.23 ± 0.22 mph/s", "2.01 ± 0.34 mph/s", "2.91 ± 0.45 mph/s"],
        ["Deceleration", "1.34 ± 0.22 mph/s", "2.13 ± 0.34 mph/s", "3.24 ± 0.56 mph/s"],
        ["Coast lead", "8.0 ± 1.5 s", "5.0 ± 1.0 s", "2.0 ± 0.5 s"],
        ["Speed-noise SD", "0.3 mph", "0.6 mph", "1.2 mph"],
    ], [5.5, 3.7, 3.7, 3.7])
    add_body(
        doc,
        "The 800 route groups are split by route_id into 560 training, 120 validation, and 120 final-test routes. Every profile, realization, and HVAC version of the same route stays in the same split. Ridge tuning uses five-fold GroupKFold inside the training routes, and coefficients are checked with 200 route-level bootstrap samples.",
    )

    add_heading(doc, "4. Examples of Generated Records", level=1)
    add_body(doc, "The table below shows three actual Normal-driver, HVAC-Off records from the generated dataset.")
    add_table(doc, ["Class / traffic", "Distance", "Avg speed", "Weight", "Net elev.", "PKE", "Total kWh"], [
        [
            f"{row['route_class'].title()} / {row['traffic_state'].replace('_', ' ').title()}",
            f"{fmt(row['distance_miles'])} mi",
            f"{fmt(row['average_speed_mph'])} mph",
            f"{float(row['gross_weight_lb']):,.0f} lb",
            f"{float(row['net_elevation_ft']):+,.0f} ft",
            fmt(row["pke_mps2"], 3),
            fmt(row["physics_total_kwh"]),
        ]
        for row in cross_class
    ], [3.8, 2.3, 2.5, 2.6, 2.4, 1.8, 2.1])
    add_body(doc, "The next table holds the route fixed and changes only the driver realization. HVAC is Off, while base electronics and ePTO total 10 kW.")
    add_table(doc, ["Profile", "Avg speed", "Duration", "PKE", "Propulsion", "Total"], [
        [
            row["driver_profile"].title(),
            f"{fmt(row['average_speed_mph'])} mph",
            f"{float(row['duration_seconds']) / 60:.1f} min",
            fmt(row["pke_mps2"], 3),
            f"{fmt(row['physics_propulsion_kwh'])} kWh",
            f"{fmt(row['physics_total_kwh'])} kWh",
        ]
        for row in paired
    ], [3.0, 2.8, 2.7, 2.2, 3.4, 3.2])
    add_callout(
        doc,
        "Why total energy need not rank strictly by profile",
        "On this route, Aggressive uses more propulsion energy, while Eco takes longer and therefore accumulates more base/ePTO energy. Driver behavior changes propulsion and duration simultaneously; HVAC remains an independent setting.",
        LIGHT_BLUE,
    )

    doc.add_page_break()
    add_heading(doc, "5. Current Results")
    add_body(doc, "All values below use the same 720 held-out synthetic traces and the same no-regeneration physics labels.")
    add_table(doc, ["Model", "MAE", "RMSE", "MAPE", "Meaning"], [
        [
            "Average-speed Model E-style baseline",
            f"{baseline_metrics['mae']:.3f} kWh",
            f"{baseline_metrics['rmse']:.3f} kWh",
            f"{baseline_metrics['mape']:.3f}%",
            "Misses speed variation and acceleration",
        ],
        [
            "Model E-Driver",
            f"{e_metrics['mae']:.3f} kWh",
            f"{e_metrics['rmse']:.3f} kWh",
            f"{e_metrics['mape']:.3f}%",
            "71.4% lower MAE than the baseline",
        ],
        [
            "Model F v2",
            "≈ 0",
            "≈ 0",
            "≈ 0%",
            "Simulator consistency, not real-world accuracy",
        ],
    ], [4.5, 2.3, 2.3, 2.2, 5.4])
    add_body(
        doc,
        "Model F v1 previously had 0.238 kWh overall MAE and 0.203 kWh Urban MAE because it summed signed route components before flooring propulsion. Model F v2 applies the floor per interval. In the known net-downhill urban example, propulsion changed from an incorrect 0 kWh to 1.646 kWh, matching the interval-level physics calculation.",
    )
    add_table(doc, ["Sanity check", "Current result", "Use"], [
        ["Normal / flat / HVAC Off sweep", f"Median {plausibility['normal_flat_hvac_off_sweep']['median']:.3f} kWh/mi", "Inside the 0.85–1.30 reference band"],
        ["All generated driver/HVAC scenarios", f"Median {plausibility['all_generated_scenarios']['p50_kwh_per_mile']:.3f} kWh/mi", "Full scenario distribution; P10–P90 is 0.813–1.462"],
        ["Anaheim reference", "33.8 kWh / 37 mi = 0.914 kWh/mi", "Plausibility anchor only; route covariates unavailable"],
        ["Negative total energy", "0 cases", "Required physical check"],
        ["Automated tests", "100 passed", "Units, physics, leakage, serialization, and regression checks"],
    ], [5.0, 5.2, 6.5])
    add_callout(
        doc,
        "Do not over-interpret the near-zero Model F synthetic error",
        "Positive wheel work and the synthetic label use the same force integration. This verifies implementation consistency. It does not validate Cd, frontal area, rolling resistance, auxiliary power, driver distributions, or the 0.92 efficiency assumption.",
        AMBER,
    )

    add_heading(doc, "6. Recommendation and Next Step")
    add_bullet(doc, "Use Model F v2 as the primary driver-aware simulation path.")
    add_bullet(doc, "Retain Model E-Driver as an interpretable route-summary benchmark and ablation model.")
    add_bullet(doc, "Keep HVAC independent from driver profiles and continue adding it as kW × hours.")
    add_bullet(doc, "Treat 0.92 efficiency, Cd, frontal area, rolling resistance, and auxiliary loads as uncalibrated assumptions.")
    add_bullet(doc, "Collect synchronized speed, elevation, gross weight, ambient temperature, HVAC state, ePTO state, and battery-energy telemetry.")
    add_bullet(doc, "With real data, refit the shared wheel-work coefficient and report external held-out error by route class and driver behavior.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
