#!/usr/bin/env python3
"""Test the regression and the network on LA / Orange County traffic (Isuzu POC package).

For each trip: pick a day, a departure time and two road edges, plan the fastest
route with the forecast issued at departure (what a truck knows when it leaves), then
for each driver:

  truth     drive the route on the measured speeds -> speed trace -> physics energy
            (the "true" answer) and both models' predictions from that trace
  forecast  build the same trip from the forecast speeds -> both models' predictions,
            i.e. what we could have said before leaving

Stops: at each traffic light the truck stops with an assumed probability per turn and
waits so the average delay matches the package (see ``energy_model.la_traffic``).
Roads are flat (no elevation in the package).

    python analysis/la_traffic_energy_test.py --trips 300
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from energy_model.energy_nn import load_energy_nn  # noqa: E402
from energy_model.energy_nn import predict_propulsion_from_features as network_propulsion  # noqa: E402
from energy_model.la_traffic import (  # noqa: E402
    DAYS,
    DEFAULT_PACKAGE,
    WEEKEND_DAYS,
    ForecastDay,
    draw_light_stops,
    fastest_route,
    load_ground_truth,
    load_network,
    route_lights,
    route_speed_profile,
)
from energy_model.model_e_profile import load_model_e_profile  # noqa: E402
from energy_model.model_e_profile import predict_propulsion_from_features as regression_propulsion  # noqa: E402
from energy_model.model_f import DRIVER_PROFILES, sample_driver_behavior, simulate_trace_physics  # noqa: E402
from energy_model.segment_traffic import generate_segment_speed_trace  # noqa: E402
from train_driver_model import _mean_behavior  # noqa: E402

RESULTS = ROOT / "analysis" / "results"
ALTITUDE_FT = 50.0             # the area is near sea level and the package has no elevation
WEIGHT_RANGE_LB = (7_624.0, 19_500.0)  # same range as the training trips
TEMPERATURE_RANGE_F = (50.0, 80.0)     # LA in November
MIN_TRIP_MILES = 2.0
PEAK_HOURS = (7, 8, 16, 17, 18)


def _drive(profile, behavior, stops, waits, seed, scale, temp_f, weight_lb):
    seconds, speeds, _, _, _ = generate_segment_speed_trace(
        profile, behavior, seed=seed, stop_positions_miles=stops,
        stop_durations_seconds=waits, speed_scale=scale,
    )
    elevation = np.full_like(seconds, ALTITUDE_FT)
    return simulate_trace_physics(seconds, speeds, elevation, temp_f, weight_lb, hvac_mode="off")


def _predict(physics, temp_f, weight_lb, driver, regression, network):
    accessories = physics.base_aux_kwh + physics.epto_kwh + physics.hvac_kwh
    f = physics.features
    reg = regression_propulsion(f, temp_f, weight_lb, ALTITUDE_FT, driver, regression)[0] + accessories
    net = network_propulsion(f, temp_f, weight_lb, ALTITUDE_FT, driver, network)[0] + accessories
    return reg, net


def _scale(profile, stops, waits):
    """Speed scale that makes a Normal driver match the profile's travel time."""
    return generate_segment_speed_trace(
        profile, _mean_behavior("normal"), stop_positions_miles=stops, stop_durations_seconds=waits
    )[4]["speed_scale"]


def _errors(rows, column):
    true = np.array([r["physics_total_kwh"] for r in rows])
    pred = np.array([r[column] for r in rows])
    pct = (pred - true) / true * 100
    return {
        "n": len(rows),
        "mae_kwh": round(float(np.mean(np.abs(pred - true))), 3),
        "mape": round(float(np.mean(np.abs(pct))), 2),
        "mean_signed_pct": round(float(np.mean(pct)), 2),
        "p90_abs_pct": round(float(np.percentile(np.abs(pct), 90)), 2),
    }


def summarize(rows):
    groups = {"all": rows}
    for driver in DRIVER_PROFILES:
        groups[driver] = [r for r in rows if r["driver_profile"] == driver]
    groups["weekday"] = [r for r in rows if not r["weekend"]]
    groups["weekend"] = [r for r in rows if r["weekend"]]
    groups["peak"] = [r for r in rows if r["peak"]]
    groups["off_peak"] = [r for r in rows if not r["peak"]]
    columns = {
        "regression_truth": "regression_truth_kwh",
        "network_truth": "network_truth_kwh",
        "regression_forecast": "regression_forecast_kwh",
        "network_forecast": "network_forecast_kwh",
        "physics_forecast": "physics_forecast_kwh",
    }
    return {
        name: {label: _errors(group, column) for label, column in columns.items()}
        for name, group in groups.items() if group
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trips", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--regression", type=Path, default=ROOT / "model_e_profile_results_city.json")
    parser.add_argument("--network", type=Path, default=ROOT / "energy_nn_results.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "la_traffic_energy_test.csv")
    args = parser.parse_args()

    import pandas as pd

    regression = load_model_e_profile(args.regression)
    network = load_energy_nn(args.network)
    road = load_network(args.package)
    usable = np.flatnonzero(~road.is_virtual)
    rng = np.random.default_rng(args.seed)
    truth = {day: load_ground_truth(day, args.package) for day in DAYS}
    forecasts: dict[str, ForecastDay] = {}

    rows, trip = [], 0
    while trip < args.trips:
        day = str(rng.choice(DAYS))
        minute = int(rng.integers(6 * 12, 20 * 12)) * 5  # 06:00 to 19:55
        departure = pd.Timestamp(day) + pd.Timedelta(minutes=minute)
        if day not in forecasts:
            forecasts[day] = ForecastDay(day, args.package)
        forecast = forecasts[day].issued_at(departure)
        departure_s = departure.value / 1e9
        origin, destination = (int(e) for e in rng.choice(usable, 2, replace=False))
        route = fastest_route(road, origin, destination, departure_s, forecast)
        if route is None:
            continue
        true_profile = route_speed_profile(road, route, departure_s, truth[day], source="la_ground_truth")
        if true_profile.distance_miles < MIN_TRIP_MILES:
            continue
        lights = route_lights(road, route)
        stops, waits = draw_light_stops(lights, true_profile.distance_miles, rng)
        true_profile = replace(true_profile, duration_seconds=true_profile.duration_seconds + sum(waits))
        plan_profile = route_speed_profile(road, route, departure_s, forecast,
                                           stop_waits_s=waits, source="la_forecast")
        true_scale, plan_scale = _scale(true_profile, stops, waits), _scale(plan_profile, stops, waits)
        temp_f = float(rng.uniform(*TEMPERATURE_RANGE_F))
        weight_lb = float(rng.uniform(*WEIGHT_RANGE_LB))
        trip += 1
        for driver in DRIVER_PROFILES:
            behavior = sample_driver_behavior(driver, rng)
            seed = int(rng.integers(0, 2**31 - 1))
            actual = _drive(true_profile, behavior, stops, waits, seed, true_scale, temp_f, weight_lb)
            planned = _drive(plan_profile, behavior, stops, waits, seed, plan_scale, temp_f, weight_lb)
            reg_truth, net_truth = _predict(actual, temp_f, weight_lb, driver, regression, network)
            reg_plan, net_plan = _predict(planned, temp_f, weight_lb, driver, regression, network)
            f = actual.features
            rows.append({
                "trip": trip, "day": day, "weekend": day in WEEKEND_DAYS,
                "departure": str(departure), "peak": departure.hour in PEAK_HOURS,
                "driver_profile": driver, "edges": len(route), "lights": len(lights), "stops": len(stops),
                "distance_miles": round(f.distance_miles, 3),
                "duration_min": round(f.duration_seconds / 60, 2),
                "planned_duration_min": round(planned.features.duration_seconds / 60, 2),
                "average_speed_mph": round(f.average_speed_mph, 2),
                "gross_weight_lb": round(weight_lb), "temperature_f": round(temp_f, 1),
                "physics_total_kwh": round(actual.total_kwh, 4),
                "physics_kwh_per_mile": round(actual.total_kwh / f.distance_miles, 4),
                "regression_truth_kwh": round(reg_truth, 4),
                "network_truth_kwh": round(net_truth, 4),
                "physics_forecast_kwh": round(planned.total_kwh, 4),
                "regression_forecast_kwh": round(reg_plan, 4),
                "network_forecast_kwh": round(net_plan, 4),
            })
        if trip % 50 == 0:
            print(f"{trip} trips", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "trips": args.trips, "rows": len(rows), "seed": args.seed,
        "regression": args.regression.name, "network": args.network.name,
        "distance_miles": {q: round(float(np.percentile([r["distance_miles"] for r in rows], p)), 2)
                           for q, p in (("p10", 10), ("median", 50), ("p90", 90))},
        "average_speed_mph_median": round(float(np.median([r["average_speed_mph"] for r in rows])), 1),
        "kwh_per_mile_median": round(float(np.median([r["physics_kwh_per_mile"] for r in rows])), 3),
        "errors_vs_physics_on_measured_traffic": summarize(rows),
    }
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "errors_vs_physics_on_measured_traffic"}))
    print(f"{'group':<10}{'model':<22}{'MAPE':>7}{'bias':>8}{'p90':>7}")
    for group in ("all", "eco", "normal", "aggressive", "weekday", "weekend", "peak", "off_peak"):
        for label, e in summary["errors_vs_physics_on_measured_traffic"][group].items():
            print(f"{group:<10}{label:<22}{e['mape']:>6.2f}%{e['mean_signed_pct']:>7.2f}%{e['p90_abs_pct']:>6.2f}%")
    print(f"saved {args.output} and {summary_path.name}")


if __name__ == "__main__":
    main()
