#!/usr/bin/env python3
"""Build three-class driver profiles and a real-data Model F correction.

Input JSON may be either a list of trip objects or ``{"trips": [...]}``.
Each trip follows ``energy_model.driver_history.HistoricalTrip.from_dict``.
Invalid correction labels are rejected and reported; they are never floored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from energy_model.driver_correction import (
    fit_correction_model,
    make_correction_record,
    save_correction_artifact,
)
from energy_model.driver_history import (
    HistoricalTrip,
    build_driver_classifications,
    save_driver_classifications,
)
from energy_model.model_f import load_model_f


ROOT = Path(__file__).resolve().parent
DEFAULT_PROFILES = ROOT / "driver_classifications.json"
DEFAULT_CORRECTION = ROOT / "driver_correction_results.json"


def load_trips(path: str | Path) -> list[HistoricalTrip]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("trips") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("history JSON must be a trip list or {'trips': [...]} object")
    return [HistoricalTrip.from_dict(row) for row in rows]


def train(
    trips: list[HistoricalTrip],
    *,
    model_f_path: str | Path | None = None,
    seed: int = 42,
) -> tuple[dict, dict, list[dict]]:
    model = load_model_f(model_f_path)
    classifications = build_driver_classifications(trips)
    records = []
    rejected = []
    for trip in trips:
        profile = classifications[trip.driver_id].driver_profile
        try:
            records.append(make_correction_record(trip, driver_profile=profile, model_f=model))
        except (ValueError, TypeError) as exc:
            rejected.append({"trip_id": trip.trip_id, "reason": str(exc)})
    correction = fit_correction_model(records, seed=seed)
    correction["rejected_trip_count"] = len(rejected)
    correction["rejected_trips"] = rejected
    profile_artifact = {
        "profiles": {driver_id: value.to_dict() for driver_id, value in classifications.items()}
    }
    return profile_artifact, correction, rejected


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="historical trip JSON")
    parser.add_argument("--profiles-output", default=str(DEFAULT_PROFILES))
    parser.add_argument("--correction-output", default=str(DEFAULT_CORRECTION))
    parser.add_argument("--model-f", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    trips = load_trips(args.input)
    profile_artifact, correction, rejected = train(
        trips, model_f_path=args.model_f, seed=args.seed
    )
    # Use the versioned helper rather than the convenience wrapper above so
    # profile artifacts retain the classifier version at the top level.
    classifications = build_driver_classifications(trips)
    save_driver_classifications(args.profiles_output, classifications)
    save_correction_artifact(args.correction_output, correction)
    print(
        json.dumps(
            {
                "trip_count": len(trips),
                "driver_count": len(profile_artifact["profiles"]),
                "accepted_correction_trips": correction["training_trip_count"],
                "rejected_correction_trips": len(rejected),
                "selected_correction_model": correction["selected_model"],
                "correction_status": correction["status"],
                "profiles_output": str(Path(args.profiles_output).resolve()),
                "correction_output": str(Path(args.correction_output).resolve()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
