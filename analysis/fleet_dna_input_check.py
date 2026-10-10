"""Summarize public Fleet DNA driving inputs against Model E's synthetic inputs.

The Fleet DNA CSVs contain one row per vehicle day, whereas Model E trains on
synthetic route segments. These summaries are descriptive and must not be used
as energy-validation scores or treated as matched observations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_regression_enhanced import generate_correlated_data  # noqa: E402

MI_TO_KM = 1.60934
SOURCES = {
    "trucks": "https://www.nlr.gov/media/docs/libraries/transportation/csv/data_for_fleet_dna_delivery_trucks.csv",
    "vans": "https://www.nlr.gov/media/docs/libraries/transportation/csv/data_for_fleet_dna_delivery_vans.csv",
}
METRICS = {
    "total_average_speed_kmh": ("total_average_speed", MI_TO_KM),
    "driving_average_speed_kmh": ("driving_average_speed", MI_TO_KM),
    "recorded_distance_km_per_vehicle_day": ("group_ttl_distance", MI_TO_KM),
    "stops_per_mile": ("stops_per_mile", 1.0),
    "acceleration_events_per_mile": ("acceleration_events_per_mile", 1.0),
    "percent_zero_speed": ("percent_zero", 1.0),
    "collected_vs_real_time_ratio": ("collected_vs_real_time_ratio", 1.0),
}


def distribution(values: list[float]) -> dict:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return {"n": 0, "p10": None, "p50": None, "p90": None}
    p10, p50, p90 = np.percentile(x, [10, 50, 90])
    return {"n": int(x.size), "p10": round(float(p10), 3),
            "p50": round(float(p50), 3), "p90": round(float(p90), 3)}


def read_category(path: Path, category: str) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"class_id", "vid", "fuel_id"} | {name for name, _ in METRICS.values()}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{category} CSV is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    class5 = [r for r in rows if r["class_id"] == "5"]
    metrics = {}
    for output_name, (column, factor) in METRICS.items():
        values = []
        for row in class5:
            try:
                value = float(row[column]) * factor
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        metrics[output_name] = distribution(values)

    speeds = []
    for row in class5:
        try:
            value = float(row["total_average_speed"]) * MI_TO_KM
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            speeds.append(value)

    return {
        "source_url": SOURCES[category],
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "all_vehicle_days": len(rows),
        "class5_vehicle_days": len(class5),
        "class5_vehicles": len({r["vid"] for r in class5}),
        "class5_fuel_ids": dict(sorted(Counter(r["fuel_id"] for r in class5).items())),
        "class5_metrics": metrics,
        "class5_share_total_speed_below_15_kmh": round(sum(x < 15 for x in speeds) / len(speeds), 4) if speeds else None,
        "class5_share_total_speed_below_25_kmh": round(sum(x < 25 for x in speeds) / len(speeds), 4) if speeds else None,
    }


def summarize(trucks_csv: Path, vans_csv: Path, n_synthetic: int, seed: int) -> dict:
    records = generate_correlated_data(n_synthetic, seed)
    speeds = [r["avg_speed_kmh"] for r in records]
    return {
        "method": "Fleet DNA Class 5 vehicle-day summaries versus Model E synthetic route segments; descriptive only",
        "units_note": "Fleet DNA speeds/distances converted from mph/miles to km/h/km; stop and acceleration rates remain per mile",
        "trucks": read_category(trucks_csv, "trucks"),
        "vans": read_category(vans_csv, "vans"),
        "synthetic": {
            "seed": seed,
            "requested_n": n_synthetic,
            "generated_n": len(records),
            "distance_km_per_segment": distribution([r["distance_km"] for r in records]),
            "avg_speed_kmh_per_segment": distribution(speeds),
            "share_speed_below_25_kmh": round(sum(x < 25 for x in speeds) / len(speeds), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trucks-csv", type=Path, required=True)
    parser.add_argument("--vans-csv", type=Path, required=True)
    parser.add_argument("--synthetic-n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Write JSON here; otherwise print it")
    args = parser.parse_args()
    if args.synthetic_n <= 0:
        parser.error("--synthetic-n must be positive")
    result = summarize(args.trucks_csv, args.vans_csv, args.synthetic_n, args.seed)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
