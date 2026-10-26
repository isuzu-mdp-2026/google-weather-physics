#!/usr/bin/env python3
"""Run one trip end to end and compare the physics answer with both models.

  1. Settings      pick a route, traffic level, driver, load, temperature
  2. Speed trace   the simulator turns them into speed at every second
  3. Physics       the Model F physics turns the trace into energy (the "true" answer)
  4. Save a row    settings + energy, one row per driver, to a CSV

It also asks the regression (Model E-Profile) and the neural network for their
answers on the same trip, so you can see how close each one gets to the physics.

By default the route is made up: traffic is a label, and stops and hills are
random draws from fixed seeds, so every run gives the same numbers.

With ``--snapshot file.json`` the route comes from a saved HERE or TomTom speed
profile instead (see ``analysis/segment_traffic_probe.py``): real distance,
real speeds along the road, and real hills when the provider returns them.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from energy_model.energy_nn import load_energy_nn
from energy_model.energy_nn import predict_propulsion_from_features as network_propulsion
from energy_model.model_e_profile import load_model_e_profile
from energy_model.model_e_profile import predict_propulsion_from_features as regression_propulsion
from energy_model.segment_traffic import RouteSpeedProfile, generate_segment_speed_trace
from energy_model.model_f import (
    DRIVER_PROFILES,
    HVAC_MODES,
    PLAUSIBILITY_BAND_KWH_PER_MILE,
    generate_route_events,
    simulate_trace_physics,
    synthesize_speed_trace,
)
from train_driver_model import _elevation_profile, _mean_behavior


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "analysis" / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--distance", type=float, default=30.0, help="route length, miles")
    parser.add_argument("--free-flow", type=float, default=50.0, help="empty-road speed, mph")
    parser.add_argument("--traffic", choices=("free_flow", "moderate", "congested"), default="moderate")
    parser.add_argument("--stops-per-mile", type=float, default=0.15)
    parser.add_argument("--weight-lb", type=float, default=12000.0, help="gross weight, lb")
    parser.add_argument("--temp-f", type=float, default=65.0)
    parser.add_argument("--altitude-ft", type=float, default=840.0, help="starting altitude, ft")
    parser.add_argument("--hvac", choices=tuple(HVAC_MODES), default="off")
    parser.add_argument("--drivers", nargs="+", choices=tuple(DRIVER_PROFILES),
                        default=["eco", "normal", "aggressive"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--snapshot", type=Path, help="saved HERE/TomTom speed profile (JSON)")
    parser.add_argument("--wobble", choices=("leg", "per_second"), default="per_second",
                        help="made-up route only; a snapshot route always uses per_second")
    parser.add_argument("--regression", type=Path, default=ROOT / "model_e_profile_results_city.json",
                        help="regression results JSON (default: trained with city trips)")
    parser.add_argument("--network", type=Path, help="network results JSON (default: energy_nn_results.json)")
    parser.add_argument("--tag", help="extra name for the output files")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-save", action="store_true", help="print only; write no files")
    args = parser.parse_args()

    profile = scale = None
    if args.snapshot:
        # 1. Settings -> the route: a saved provider profile (speeds along a real road).
        with open(args.snapshot, "r", encoding="utf-8") as handle:
            profile = RouteSpeedProfile.from_dict(json.load(handle))
        # One speed scale for all drivers, set so a Normal driver matches the provider's travel time.
        scale = generate_segment_speed_trace(profile, _mean_behavior("normal"))[4]["speed_scale"]
        args.distance, stops = profile.distance_miles, []
        args.traffic = profile.source
    else:
        # 1. Settings -> the route: random stops (with wait times) and random hills.
        rng = np.random.default_rng(args.seed)
        stops, waits = generate_route_events(args.distance, args.stops_per_mile, args.traffic, rng)
        hill_miles, hill_ft = _elevation_profile(args.distance, args.altitude_ft, rng)

    regression = load_model_e_profile(args.regression)
    network = load_energy_nn(args.network)
    low, high = PLAUSIBILITY_BAND_KWH_PER_MILE

    free_flow_text = "provider speeds" if profile else f"free-flow {args.free_flow:g} mph"
    print(f"Trip: {args.distance:.1f} mi, {free_flow_text}, {args.traffic} traffic, "
          f"{len(stops)} stops, {args.weight_lb:,.0f} lb, {args.temp_f:g} F, HVAC {args.hvac}")
    print(f"{'driver':<11}{'time':>8}{'avg mph':>9}{'physics':>10}{'kWh/mi':>8}"
          f"{'regression':>12}{'network':>10}  plausible?")

    rows, traces = [], {}
    for driver in args.drivers:
        # 2. Speed trace: the driver's habits + the route -> speed at every second.
        behavior = _mean_behavior(driver)
        if profile:
            seconds, speeds, miles, elevation_ft, _ = generate_segment_speed_trace(
                profile, behavior, seed=args.seed, speed_scale=scale
            )
        else:
            seconds, speeds, miles = synthesize_speed_trace(
                args.distance, args.free_flow, behavior, traffic_state=args.traffic,
                stop_positions_miles=stops, stop_durations_seconds=waits,
                rng=np.random.default_rng(args.seed), wobble=args.wobble,
            )
            elevation_ft = np.interp(miles, hill_miles, hill_ft)
        start_ft = float(elevation_ft[0])
        traces[driver] = (seconds, speeds, miles, elevation_ft)

        # 3. Physics: forces at every second, summed into energy (the true answer).
        physics = simulate_trace_physics(
            seconds, speeds, elevation_ft, args.temp_f, args.weight_lb, hvac_mode=args.hvac
        )
        accessories = physics.base_aux_kwh + physics.epto_kwh + physics.hvac_kwh
        f = physics.features

        # The regression and the network predict propulsion only; accessories are added exactly.
        reg_total = regression_propulsion(f, args.temp_f, args.weight_lb, start_ft,
                                          driver, regression)[0] + accessories
        net_total = network_propulsion(f, args.temp_f, args.weight_lb, start_ft,
                                       driver, network)[0] + accessories
        per_mile = physics.total_kwh / f.distance_miles
        ok = "yes" if low <= per_mile <= high else f"NO (band {low}-{high})"
        print(f"{driver:<11}{f.duration_seconds / 60:>6.1f}m{f.average_speed_mph:>9.1f}"
              f"{physics.total_kwh:>8.2f}kWh{per_mile:>8.3f}"
              f"{reg_total:>10.2f}kWh{net_total:>8.2f}kWh  {ok}")

        # 4. One row per driver: the settings plus the energy.
        rows.append({
            "driver_profile": driver, "distance_miles": round(f.distance_miles, 3),
            "free_flow_speed_mph": "" if profile else args.free_flow, "traffic_state": args.traffic,
            "stops": len(stops), "gross_weight_lb": args.weight_lb, "temperature_f": args.temp_f,
            "start_altitude_ft": round(start_ft, 1), "hvac_mode": args.hvac, "seed": args.seed,
            "duration_seconds": round(f.duration_seconds, 1),
            "average_speed_mph": round(f.average_speed_mph, 2),
            "elevation_gain_ft": round(f.elevation_gain_ft, 1),
            "elevation_loss_ft": round(f.elevation_loss_ft, 1),
            "physics_propulsion_kwh": round(physics.propulsion_kwh, 4),
            "accessories_kwh": round(accessories, 4),
            "physics_total_kwh": round(physics.total_kwh, 4),
            "physics_kwh_per_mile": round(per_mile, 4),
            "regression_total_kwh": round(reg_total, 4),
            "network_total_kwh": round(net_total, 4),
        })

    if args.no_save:
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = args.snapshot.stem if args.snapshot else "synthetic"  # keeps the two kinds of trip apart
    if args.tag:
        tag = f"{tag}_{args.tag}"
    csv_path = RESULTS / f"one_trip_{tag}_energy.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {csv_path.relative_to(ROOT)}")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=False,
                                 gridspec_kw={"height_ratios": [3, 1.4]})
        for driver, (seconds, speeds, _, _) in traces.items():
            axes[0].plot(seconds / 60.0, speeds, label=driver, linewidth=1.2)
        axes[0].set_ylabel("speed (mph)")
        axes[0].set_xlabel("time (minutes)")
        axes[0].set_title(f"Speed trace, {args.distance:.1f} mi, {args.traffic} traffic, {len(stops)} stops")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        _, _, miles, elevation_ft = next(iter(traces.values()))
        axes[1].plot(miles, elevation_ft, color="tab:brown")
        axes[1].set_ylabel("elevation (ft)")
        axes[1].set_xlabel("distance (miles)")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        png_path = RESULTS / f"one_trip_{tag}_speed_trace.png"
        fig.savefig(png_path, dpi=130)
        print(f"saved {png_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
