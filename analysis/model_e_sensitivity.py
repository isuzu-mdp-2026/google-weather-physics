#!/usr/bin/env python3
"""Model E sensitivity analysis (Energy Phase 0, 8 h task).

Deterministic, one-at-a-time and pairwise sweeps of the trained Model E
surrogate around a fixed baseline, plus three average-speed traffic proxies.
Nothing is refitted; the coefficients are read from the training results JSON.

Usage:
    python analysis/model_e_sensitivity.py \
        --coefficients enhanced_training_results.json \
        --output-dir analysis/results \
        --docs-out docs/energy/model_e_sensitivity.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from energy_model import MI2KM, COEFFICIENT_KEYS, domain_violations, load_model_e, predict_model_e  # noqa: E402
from train_regression_enhanced import PhysicsModel  # noqa: E402

# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------
BASELINE = {
    "distance_km": 48.3,
    "avg_speed_kmh": 60.0,
    "temperature_c": 20.0,
    "weight_tonnes": 6.5,
    "altitude_diff_m": 0.0,
    "altitude_m": 100.0,
}

SWEEPS = {
    "avg_speed_kmh": [15, 25, 35, 50, 60, 75, 88, 100],
    "temperature_c": [-15, 0, 10, 20, 35, 42],
    "weight_tonnes": [3.45, 5.0, 6.5, 7.5, 8.85],
    "grade_pct": [-4, -2, 0, 2, 4],          # converted to altitude_diff_m
    "altitude_m": [0, 100, 250, 500],
    "distance_mi": [1, 10, 30, 80, 180],     # converted to distance_km
}

#: Supplementary in-domain grade sweep. At the 48.3 km baseline a 4 % grade
#: means ±1932 m of net climb, far outside the ±200 m the model was trained
#: on, so the same grades are repeated on a 5 km leg where 4 % = 200 m.
GRADE_SWEEP_SHORT_LEG_KM = 5.0

INTERACTIONS = [
    ("avg_speed_kmh", "temperature_c"),
    ("avg_speed_kmh", "weight_tonnes"),
    ("weight_tonnes", "grade_pct"),
    ("avg_speed_kmh", "altitude_m"),
]

#: Traffic proxies: same distance, travel time scaled → average speed.
#: These are average-speed proxies only; they cannot represent stop-and-go.
TRAFFIC_PROXIES = [
    ("free_flow", 1.00, "static (free-flow) duration; congestion ratio 1.00"),
    ("moderate_congestion", 1.30, "traffic duration = 1.30 × static duration"),
    ("severe_congestion", 1.80, "traffic duration = 1.80 × static duration"),
]

ELASTICITY_STEP = 0.10   # ±10 % of the baseline value


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # pragma: no cover - git absent
        return "unknown"


def resolve_point(**overrides) -> dict:
    """Apply overrides (which may use grade_pct / distance_mi) to the baseline."""
    p = dict(BASELINE)
    if "distance_mi" in overrides:
        p["distance_km"] = float(overrides.pop("distance_mi")) * MI2KM
    for k, v in overrides.items():
        if k == "grade_pct":
            continue
        p[k] = float(v)
    if "grade_pct" in overrides:
        p["altitude_diff_m"] = float(overrides["grade_pct"]) / 100.0 * p["distance_km"] * 1000.0
    return p


def physics_kwh(point: dict, physics: PhysicsModel) -> float:
    cargo_kg = max(point["weight_tonnes"] * 1000.0 - physics.curb_kg, 0.0)
    r = physics.compute(
        point["distance_km"], point["avg_speed_kmh"], point["temperature_c"],
        cargo_kg, point["altitude_diff_m"], point["altitude_m"],
    )
    return float(r["energy_kwh"])


def evaluate(point: dict, coefs, physics: PhysicsModel, base_kwh: float | None = None) -> dict:
    kwh = predict_model_e(
        point["distance_km"], point["avg_speed_kmh"], point["temperature_c"],
        point["weight_tonnes"], point["altitude_diff_m"], point["altitude_m"], coefs,
    )
    miles = point["distance_km"] / MI2KM
    viol = domain_violations(
        point["distance_km"], point["avg_speed_kmh"], point["temperature_c"],
        point["weight_tonnes"], point["altitude_diff_m"], point["altitude_m"],
    )
    row = {
        **point,
        "distance_mi": miles,
        "grade_pct": point["altitude_diff_m"] / (point["distance_km"] * 1000.0) * 100.0,
        "model_e_kwh": kwh,
        "model_e_kwh_per_mile": kwh / miles,
        "physics_kwh": physics_kwh(point, physics),
        "finite": math.isfinite(kwh),
        "negative": kwh < 0,
        "in_domain": not viol,
        "domain_violations": viol,
    }
    row["physics_kwh_per_mile"] = row["physics_kwh"] / miles
    row["surrogate_minus_physics_kwh"] = kwh - row["physics_kwh"]
    if base_kwh is not None:
        row["abs_change_kwh"] = kwh - base_kwh
        row["pct_change"] = (kwh - base_kwh) / base_kwh * 100.0
    return row


def term_contributions(point: dict, coefs) -> list[dict]:
    """Per-term contribution to e/km and to segment kWh at a point. This is
    what separates 'small coefficient' from 'small effect'."""
    d, v, t, w, dh, alt = (
        point["distance_km"], point["avg_speed_kmh"], point["temperature_c"],
        point["weight_tonnes"], point["altitude_diff_m"], point["altitude_m"],
    )
    grade = dh / d
    regressors = [1.0, v, t, w, dh, v ** 2, w * grade, v * grade, v ** 2 * t, v ** 2 * alt]
    out = []
    for key, b, x in zip(COEFFICIENT_KEYS, coefs, regressors):
        out.append({
            "term": key,
            "coefficient": b,
            "regressor_value": x,
            "e_per_km_contribution": b * x,
            "segment_kwh_contribution": b * x * d,
        })
    return out


def local_elasticities(coefs, physics: PhysicsModel) -> list[dict]:
    """Central-difference elasticity at the baseline using ±10 % steps.

    For variables whose baseline is 0 (altitude_diff_m) the step is ±10 % of
    the training-domain half-range (±20 m) and a semi-elasticity
    (kWh per metre) is reported alongside the normalised value.
    """
    base = evaluate(BASELINE, coefs, physics)
    e0 = base["model_e_kwh"]
    rows = []
    for var in ["avg_speed_kmh", "temperature_c", "weight_tonnes", "altitude_diff_m",
                "altitude_m", "distance_km"]:
        x0 = BASELINE[var]
        if x0 != 0:
            step = abs(x0) * ELASTICITY_STEP
            x_ref = abs(x0)
        else:
            step = 200.0 * ELASTICITY_STEP
            x_ref = 200.0
        lo = evaluate(resolve_point(**{var: x0 - step}), coefs, physics)["model_e_kwh"]
        hi = evaluate(resolve_point(**{var: x0 + step}), coefs, physics)["model_e_kwh"]
        d_kwh = hi - lo
        rows.append({
            "variable": var,
            "baseline_value": x0,
            "step": step,
            "kwh_at_minus_step": lo,
            "kwh_at_plus_step": hi,
            "delta_kwh_over_2steps": d_kwh,
            "derivative_kwh_per_unit": d_kwh / (2 * step),
            "normalized_sensitivity": (d_kwh / e0) / (2 * step / x_ref),
            "abs_effect_of_10pct_step_kwh": abs(d_kwh) / 2.0,
        })
    rows.sort(key=lambda r: -r["abs_effect_of_10pct_step_kwh"])
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank
    return rows


def traffic_proxies(coefs, physics: PhysicsModel) -> list[dict]:
    base = evaluate(BASELINE, coefs, physics)
    static_h = BASELINE["distance_km"] / BASELINE["avg_speed_kmh"]
    rows = []
    for name, ratio, note in TRAFFIC_PROXIES:
        dur_h = static_h * ratio
        v = BASELINE["distance_km"] / dur_h
        r = evaluate(resolve_point(avg_speed_kmh=v), coefs, physics, base["model_e_kwh"])
        rows.append({
            "scenario": name,
            "congestion_ratio": ratio,
            "static_duration_min": static_h * 60,
            "traffic_duration_min": dur_h * 60,
            "delay_min": (dur_h - static_h) * 60,
            "note": note,
            "caveat": "average-speed proxy only; stop-and-go, idling and regen events are not represented",
            **r,
        })
    return rows


# --------------------------------------------------------------------------
# Main analysis
# --------------------------------------------------------------------------
def run(coef_path: Path) -> dict:
    model = load_model_e(coef_path)
    coefs = model["coefficients"]
    physics = PhysicsModel()

    base = evaluate(BASELINE, coefs, physics)
    e0 = base["model_e_kwh"]

    sweeps = {}
    for var, values in SWEEPS.items():
        sweeps[var] = [
            {"sweep_variable": var, "sweep_value": val,
             **evaluate(resolve_point(**{var: val}), coefs, physics, e0)}
            for val in values
        ]
    # supplementary in-domain grade sweep on a short leg
    short = resolve_point(distance_km=GRADE_SWEEP_SHORT_LEG_KM)
    short_base = evaluate(short, coefs, physics)["model_e_kwh"]
    sweeps["grade_pct_short_leg"] = [
        {"sweep_variable": "grade_pct_short_leg", "sweep_value": g,
         **evaluate(resolve_point(distance_km=GRADE_SWEEP_SHORT_LEG_KM, grade_pct=g),
                    coefs, physics, short_base)}
        for g in SWEEPS["grade_pct"]
    ]

    interactions = {}
    for a, b in INTERACTIONS:
        grid = []
        for va in SWEEPS[a]:
            for vb in SWEEPS[b]:
                r = evaluate(resolve_point(**{a: va, b: vb}), coefs, physics, e0)
                grid.append({"var_a": a, "value_a": va, "var_b": b, "value_b": vb, **r})
        interactions[f"{a}__x__{b}"] = grid

    all_rows = [base] + [r for rows in sweeps.values() for r in rows] \
        + [r for g in interactions.values() for r in g]
    out_of_domain = [r for r in all_rows if not r["in_domain"]]
    non_finite = [r for r in all_rows if not r["finite"]]
    negative = [r for r in all_rows if r["negative"]]

    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "coefficients_file": str(coef_path),
            "coefficients_sha256": _sha256(coef_path),
            "coefficients": model["coefficients_named"],
            "model_e_test_metrics": model["test_metrics"],
            "physics_reference_params": {
                "Cd": physics.Cd, "A_m2": physics.A, "Cr": physics.Cr, "mu_tf": physics.mu_tf,
                "P_acc_kW": physics.P_acc, "curb_kg": physics.curb_kg, "regen": physics.regen,
            },
            "baseline": BASELINE,
            "sweeps": SWEEPS,
            "grade_sweep_short_leg_km": GRADE_SWEEP_SHORT_LEG_KM,
            "elasticity_step_fraction": ELASTICITY_STEP,
            "traffic_proxies": [{"scenario": n, "congestion_ratio": r, "note": note}
                                for n, r, note in TRAFFIC_PROXIES],
            "note": "No refitting. Model E is evaluated as trained; out-of-domain points are flagged, not clipped.",
        },
        "baseline": base,
        "term_contributions_at_baseline": term_contributions(BASELINE, coefs),
        "one_at_a_time": sweeps,
        "local_elasticities": local_elasticities(coefs, physics),
        "interactions": interactions,
        "traffic_proxies": traffic_proxies(coefs, physics),
        "summary": {
            "n_points": len(all_rows),
            "n_out_of_domain": len(out_of_domain),
            "n_non_finite": len(non_finite),
            "n_negative": len(negative),
            "negative_points": [
                {k: r[k] for k in ("distance_km", "avg_speed_kmh", "temperature_c",
                                   "weight_tonnes", "altitude_diff_m", "altitude_m",
                                   "model_e_kwh", "physics_kwh", "in_domain")}
                for r in negative
            ],
            "out_of_domain_points": [
                {k: r[k] for k in ("distance_km", "avg_speed_kmh", "temperature_c",
                                   "weight_tonnes", "altitude_diff_m", "altitude_m",
                                   "model_e_kwh", "domain_violations")}
                for r in out_of_domain
            ],
        },
    }


# --------------------------------------------------------------------------
# Output writers
# --------------------------------------------------------------------------
CSV_FIELDS = [
    "section", "sweep_variable", "sweep_value", "var_a", "value_a", "var_b", "value_b",
    "scenario", "congestion_ratio",
    "distance_km", "distance_mi", "avg_speed_kmh", "temperature_c", "weight_tonnes",
    "altitude_diff_m", "grade_pct", "altitude_m",
    "model_e_kwh", "model_e_kwh_per_mile", "abs_change_kwh", "pct_change",
    "physics_kwh", "physics_kwh_per_mile", "surrogate_minus_physics_kwh",
    "in_domain", "domain_violations",
]


def write_csv(result: dict, path: Path) -> None:
    rows = [{"section": "baseline", **result["baseline"]}]
    for var, sweep in result["one_at_a_time"].items():
        rows += [{"section": "one_at_a_time", **r} for r in sweep]
    for key, grid in result["interactions"].items():
        rows += [{"section": f"interaction:{key}", **r} for r in grid]
    rows += [{"section": "traffic_proxy", **r} for r in result["traffic_proxies"]]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["domain_violations"] = "; ".join(r.get("domain_violations", []))
            w.writerow(r)


def _f(x, nd=3):
    return f"{x:.{nd}f}"


def _md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _flag(r):
    out = "" if r["in_domain"] else " ⚠"
    if r.get("negative"):
        out += " ❌"
    return out


def write_markdown(result: dict, path: Path, json_rel: str, csv_rel: str) -> None:
    m = result["metadata"]
    b = result["baseline"]
    L = []
    L.append("# Model E Sensitivity Analysis\n")
    L.append("*Generated by `analysis/model_e_sensitivity.py` — do not edit numbers by hand. "
             "Re-run the script to refresh.*\n")
    L.append("## 1. Provenance\n")
    L.append(_md_table(["Item", "Value"], [
        ["Generated (UTC)", m["generated_at"]],
        ["Git commit", f"`{m['git_commit']}`"],
        ["Coefficient source", f"`{Path(m['coefficients_file']).name}` (sha256 `{m['coefficients_sha256'][:16]}…`)"],
        ["Model E test MAE (segment kWh)", _f(m["model_e_test_metrics"].get("mae", float("nan")), 4)],
        ["Model E test MAPE", _f(m["model_e_test_metrics"].get("mape", float("nan")), 2) + " %"],
        ["Raw data", f"`{json_rel}`, `{csv_rel}`"],
        ["Refitting", "none — coefficients used exactly as trained"],
    ]))
    L.append("\n> **Reading this report.** Model E is a regression surrogate of the physics "
             "model in `train_regression_enhanced.py`; the `physics_kwh` columns show the "
             "physics model at the same inputs so surrogate error and physical sensitivity "
             "can be told apart. Rows marked ⚠ are outside the training domain "
             "(see `docs/energy/model_e_assumptions.md` §5); their predictions are "
             "extrapolations and must not be quoted as model capability. Rows marked ❌ "
             "are negative energy predictions, which are physically impossible.\n")

    L.append("## 2. Baseline scenario\n")
    L.append(_md_table(["Input", "Value"], [
        ["Distance", f"{b['distance_km']:.1f} km ({b['distance_mi']:.1f} mi)"],
        ["Average speed", f"{b['avg_speed_kmh']:.0f} km/h"],
        ["Temperature", f"{b['temperature_c']:.0f} °C"],
        ["Gross weight", f"{b['weight_tonnes']:.2f} t"],
        ["Net elevation change", f"{b['altitude_diff_m']:.0f} m"],
        ["Baseline altitude", f"{b['altitude_m']:.0f} m"],
        ["**Model E energy**", f"**{b['model_e_kwh']:.3f} kWh** ({b['model_e_kwh_per_mile']:.3f} kWh/mile)"],
        ["Physics model energy", f"{b['physics_kwh']:.3f} kWh ({b['physics_kwh_per_mile']:.3f} kWh/mile)"],
        ["Surrogate − physics", f"{b['surrogate_minus_physics_kwh']:+.3f} kWh"],
    ]))

    L.append("\n### 2.1 Term contributions at the baseline\n")
    L.append("Coefficient magnitude alone says nothing about influence: the regressor "
             "scale matters. This table shows each term's actual contribution.\n")
    tc = result["term_contributions_at_baseline"]
    L.append(_md_table(["Term", "Coefficient", "Regressor value", "e/km contribution (kWh/km)", "Segment kWh"], [
        [f"`{t['term']}`", f"{t['coefficient']:.4e}", f"{t['regressor_value']:.4g}",
         f"{t['e_per_km_contribution']:+.4f}", f"{t['segment_kwh_contribution']:+.3f}"]
        for t in tc
    ]))

    L.append("\n## 3. One-at-a-time sweeps\n")
    titles = {
        "avg_speed_kmh": ("Average speed", "km/h"),
        "temperature_c": ("Temperature", "°C"),
        "weight_tonnes": ("Gross weight", "t"),
        "grade_pct": ("Average grade at the 48.3 km baseline distance", "%"),
        "grade_pct_short_leg": (f"Average grade on a {GRADE_SWEEP_SHORT_LEG_KM:.0f} km leg (in-domain check)", "%"),
        "altitude_m": ("Baseline altitude", "m"),
        "distance_mi": ("Distance (Δh = 0)", "mi"),
    }
    for var, sweep in result["one_at_a_time"].items():
        title, unit = titles[var]
        L.append(f"\n### 3.{list(result['one_at_a_time']).index(var) + 1} {title}\n")
        if var == "grade_pct":
            L.append("At 48.3 km even a 2 % average grade implies ±966 m of net climb, "
                     "whereas training data was capped at ±200 m. Every non-zero row here is "
                     "out of domain; see the short-leg sweep below for in-domain grades.\n")
        rows = []
        for r in sweep:
            rows.append([
                f"{r['sweep_value']:g} {unit}{_flag(r)}",
                _f(r["model_e_kwh"]), _f(r["model_e_kwh_per_mile"]),
                f"{r['abs_change_kwh']:+.3f}", f"{r['pct_change']:+.1f} %",
                _f(r["physics_kwh"]), f"{r['surrogate_minus_physics_kwh']:+.3f}",
            ])
        L.append(_md_table(["Value", "Model E kWh", "kWh/mile", "Δ kWh vs base", "Δ %",
                            "Physics kWh", "Surrogate − physics"], rows))

    L.append("\n## 4. Local sensitivity ranking (±10 % around the baseline)\n")
    L.append("Normalised sensitivity = (ΔE/E) / (Δx/x). For net elevation change the "
             "baseline is 0 m, so the step is ±20 m (10 % of the ±200 m training cap) "
             "and the ratio is taken against 200 m.\n")
    el = result["local_elasticities"]
    L.append(_md_table(["Rank", "Variable", "Baseline", "Step", "kWh change for +1 step",
                        "Derivative (kWh / unit)", "Normalised sensitivity"], [
        [r["rank"], f"`{r['variable']}`", f"{r['baseline_value']:g}", f"±{r['step']:.3g}",
         f"{r['abs_effect_of_10pct_step_kwh']:.3f}", f"{r['derivative_kwh_per_unit']:+.4g}",
         f"{r['normalized_sensitivity']:+.3f}"]
        for r in el
    ]))

    L.append("\n## 5. Interaction grids (Model E kWh/mile)\n")
    for key, grid in result["interactions"].items():
        a, bname = key.split("__x__")
        ta, ua = titles[a][0].split(" at ")[0], titles[a][1]
        tb, ub = titles[bname][0].split(" at ")[0].split(" on ")[0], titles[bname][1]
        L.append(f"\n### {ta} × {tb}\n")
        if bname == "grade_pct" or a == "grade_pct":
            L.append("Grades are applied at the 48.3 km baseline distance; non-zero grades "
                     "are therefore out of domain (⚠).\n")
        cols = sorted({r["value_b"] for r in grid})
        rows_a = sorted({r["value_a"] for r in grid})
        lookup = {(r["value_a"], r["value_b"]): r for r in grid}
        rows = []
        for va in rows_a:
            rows.append([f"{va:g} {ua}"] + [
                f"{lookup[(va, vb)]['model_e_kwh_per_mile']:.3f}{_flag(lookup[(va, vb)])}"
                for vb in cols
            ])
        L.append(_md_table([f"{ta} \\ {tb}"] + [f"{c:g} {ub}" for c in cols], rows))

    L.append("\n## 6. Traffic proxies (average-speed only)\n")
    L.append("Distance fixed at the baseline; travel time is scaled by a congestion ratio "
             "(traffic duration ÷ static duration, as returned by Google Routes API "
             "`duration` / `staticDuration`) and the average speed is derived from it. "
             "**This only moves the model along its average-speed axis.** Stop-and-go "
             "acceleration, idling with accessories on, and regenerative braking events are "
             "not represented, so these numbers are a lower bound on how congestion can "
             "change energy, not an estimate of it.\n")
    L.append(_md_table(["Scenario", "Congestion ratio", "Static → traffic duration",
                        "Derived avg speed", "Model E kWh", "kWh/mile", "Δ vs free-flow",
                        "Physics kWh"], [
        [r["scenario"], f"{r['congestion_ratio']:.2f}",
         f"{r['static_duration_min']:.1f} → {r['traffic_duration_min']:.1f} min",
         f"{r['avg_speed_kmh']:.1f} km/h{_flag(r)}", _f(r["model_e_kwh"]),
         _f(r["model_e_kwh_per_mile"]), f"{r['pct_change']:+.1f} %", _f(r["physics_kwh"])]
        for r in result["traffic_proxies"]
    ]))

    s = result["summary"]
    L.append("\n## 7. Domain and validity flags\n")
    L.append(_md_table(["Check", "Result"], [
        ["Points evaluated", s["n_points"]],
        ["Non-finite predictions", s["n_non_finite"]],
        ["Negative predictions (❌)", s["n_negative"]],
        ["Out-of-domain points (⚠)", s["n_out_of_domain"]],
    ]))
    if s["negative_points"]:
        L.append("\nNegative predictions (physics model clamps at 0 kWh; Model E has no such clamp):\n")
        L.append(_md_table(["km", "km/h", "°C", "t", "Δh m", "alt m", "Model E kWh", "Physics kWh", "In domain?"], [
            [f"{r['distance_km']:.1f}", f"{r['avg_speed_kmh']:.1f}", f"{r['temperature_c']:.0f}",
             f"{r['weight_tonnes']:.2f}", f"{r['altitude_diff_m']:.0f}", f"{r['altitude_m']:.0f}",
             f"{r['model_e_kwh']:.3f}", f"{r['physics_kwh']:.3f}", "yes" if r["in_domain"] else "no ⚠"]
            for r in s["negative_points"]
        ]))
    if s["out_of_domain_points"]:
        L.append("\nOut-of-domain points and why:\n")
        seen = set()
        rows = []
        for r in s["out_of_domain_points"]:
            key = tuple(round(r[k], 6) for k in ("distance_km", "avg_speed_kmh", "temperature_c",
                                                  "weight_tonnes", "altitude_diff_m", "altitude_m"))
            if key in seen:
                continue
            seen.add(key)
            rows.append([f"{r['distance_km']:.1f}", f"{r['avg_speed_kmh']:.1f}", f"{r['temperature_c']:.0f}",
                         f"{r['weight_tonnes']:.2f}", f"{r['altitude_diff_m']:.0f}", f"{r['altitude_m']:.0f}",
                         f"{r['model_e_kwh']:.3f}", "; ".join(r["domain_violations"])])
        L.append(_md_table(["km", "km/h", "°C", "t", "Δh m", "alt m", "Model E kWh", "Reason"], rows))

    L.append("\n## 8. Interpretation notes\n")
    top = el[0]
    L.append(f"- **Largest local driver:** `{top['variable']}` "
             f"(normalised sensitivity {top['normalized_sensitivity']:+.2f}). "
             "Distance is trivially near-proportional because energy is modelled per km.")
    speed_rows = result["one_at_a_time"]["avg_speed_kmh"]
    vmin = min(speed_rows, key=lambda r: r["model_e_kwh"])
    L.append(f"- **Speed is U-shaped:** the lowest segment energy in the sweep is at "
             f"{vmin['sweep_value']:g} km/h ({vmin['model_e_kwh']:.3f} kWh). Below that, "
             "the fixed accessory load dominates because the trip takes longer; above it, "
             "aerodynamic drag (∝ v²) dominates.")
    tr = result["one_at_a_time"]["temperature_c"]
    L.append(f"- **Temperature effect is small in Model E:** {tr[0]['sweep_value']:g} °C → "
             f"{tr[-1]['sweep_value']:g} °C changes energy by "
             f"{tr[-1]['model_e_kwh'] - tr[0]['model_e_kwh']:+.3f} kWh "
             f"({(tr[-1]['model_e_kwh'] - tr[0]['model_e_kwh']) / tr[0]['model_e_kwh'] * 100:+.1f} %). "
             "This is only the air-density effect on drag. The physics model has **no HVAC "
             "or battery-thermal term**, so real cold-weather penalties (typically 20–40 % "
             "range loss, see `traffic_effects_on_energy.md`) are absent from both models.")
    wr = result["one_at_a_time"]["weight_tonnes"]
    L.append(f"- **Weight:** empty ({wr[0]['sweep_value']:g} t) → GVWR ({wr[-1]['sweep_value']:g} t) "
             f"adds {wr[-1]['model_e_kwh'] - wr[0]['model_e_kwh']:+.3f} kWh "
             f"({(wr[-1]['model_e_kwh'] - wr[0]['model_e_kwh']) / wr[0]['model_e_kwh'] * 100:+.1f} %) "
             "on a flat leg — rolling resistance only. On grades the weight effect is "
             "larger (see the weight × grade grid).")
    gs = {r["sweep_value"]: r for r in result["one_at_a_time"]["grade_pct_short_leg"]}
    up = gs[4]["model_e_kwh"] - gs[0]["model_e_kwh"]
    down = gs[0]["model_e_kwh"] - gs[-4]["model_e_kwh"]
    L.append(f"- **Grade (in-domain, {GRADE_SWEEP_SHORT_LEG_KM:.0f} km leg):** −4 % → +4 % spans "
             f"{gs[-4]['model_e_kwh']:.3f} → {gs[4]['model_e_kwh']:.3f} kWh. The response is "
             f"**linear and symmetric** (+4 %: {up:+.3f} kWh, −4 %: {-down:+.3f} kWh) because every "
             "grade term in Model E is linear in Δh. The physics model is asymmetric (regen = 0.5 "
             "recovers only half of the downhill energy and electrical power is clamped at ≥ 0), "
             f"so at −4 % the physics model gives {gs[-4]['physics_kwh']:.3f} kWh while Model E "
             f"gives {gs[-4]['model_e_kwh']:.3f} kWh — a **negative, physically impossible** value "
             "inside the training domain. Downhill legs steeper than about −2 % must be treated "
             "as unreliable until the surrogate gets a clamp or a piecewise grade term.")
    sp = result["one_at_a_time"]["avg_speed_kmh"]
    worst = max(sp, key=lambda r: abs(r["surrogate_minus_physics_kwh"]))
    L.append(f"- **Low-speed underprediction:** the largest surrogate − physics gap in the speed "
             f"sweep is at {worst['sweep_value']:g} km/h "
             f"({worst['surrogate_minus_physics_kwh']:+.3f} kWh, "
             f"{worst['surrogate_minus_physics_kwh'] / worst['physics_kwh'] * 100:+.0f} % of physics). "
             "Accessory energy is P_acc·d/v — hyperbolic in speed — and a quadratic in v cannot "
             "follow it; the synthetic data also rarely pairs very low speeds with 48 km legs. "
             "Urban stop-and-go averages (15–25 km/h) are therefore the least trustworthy region "
             "of Model E, which matters directly for congestion modelling.")
    ar = result["one_at_a_time"]["altitude_m"]
    L.append(f"- **Baseline altitude (0 → 500 m):** {ar[-1]['model_e_kwh'] - ar[0]['model_e_kwh']:+.3f} kWh "
             "— negligible for Southern California delivery routes.")
    L.append("- **Coefficient size ≠ sensitivity.** `b9(v²×alt_m)` is ~1e-8 but multiplies a "
             "regressor of order 1e6 at highway speed; `b2(T)` is ~1e-4 and multiplies a "
             "regressor of order 10. See §2.1 before interpreting any coefficient.")
    L.append("- **Traffic:** with distance fixed, congestion moves Model E along the "
             "average-speed axis only. Any Phase 1 traffic feature must therefore be "
             "validated against a speed trace or telemetry, not against Model E itself.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coefficients", default=str(ROOT / "enhanced_training_results.json"))
    ap.add_argument("--output-dir", default=str(ROOT / "analysis" / "results"))
    ap.add_argument("--docs-out", default=str(ROOT / "docs" / "energy" / "model_e_sensitivity.md"))
    args = ap.parse_args(argv)

    coef_path = Path(args.coefficients)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_out = Path(args.docs_out)
    docs_out.parent.mkdir(parents=True, exist_ok=True)

    result = run(coef_path)
    json_path = out_dir / "model_e_sensitivity.json"
    csv_path = out_dir / "model_e_sensitivity.csv"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(result, csv_path)

    def rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT))
        except ValueError:
            return str(p)

    write_markdown(result, docs_out, rel(json_path), rel(csv_path))

    s = result["summary"]
    print(f"Model E sensitivity: {s['n_points']} points, "
          f"{s['n_out_of_domain']} out-of-domain, {s['n_non_finite']} non-finite")
    print(f"  baseline: {result['baseline']['model_e_kwh']:.3f} kWh "
          f"({result['baseline']['model_e_kwh_per_mile']:.3f} kWh/mile)")
    print(f"  wrote {json_path}, {csv_path}, {docs_out}")
    return 0 if s["n_non_finite"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
