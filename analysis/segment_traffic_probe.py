#!/usr/bin/env python3
"""Fetch one route's per-segment traffic speeds from HERE or TomTom and save it.

    export HERE_API_KEY="..."        # or TOMTOM_API_KEY; read from the environment only
    python analysis/segment_traffic_probe.py --provider here \\
        --origin "42.2808,-83.7430" --destination "42.3314,-83.0458" \\
        --save here_ann_arbor_detroit.json
    python simulate_one_trip.py --snapshot here_ann_arbor_detroit.json

``--dry-run`` prints the request with the key hidden and makes no call.
Save the profile when you fetch it: these endpoints do not replay past traffic.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from energy_model.segment_traffic import (  # noqa: E402
    HERE_KEY_ENV,
    TOMTOM_KEY_ENV,
    TrafficProviderError,
    build_here_routes_request,
    build_tomtom_route_request,
    fetch_here_route_profile,
    fetch_tomtom_route_profile,
)

LB_TO_KG = 0.45359237


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=("here", "tomtom"), required=True)
    parser.add_argument("--origin", required=True, help='"lat,lng"')
    parser.add_argument("--destination", required=True, help='"lat,lng"')
    parser.add_argument("--departure-time", help="RFC 3339 time; default is now")
    parser.add_argument("--weight-lb", type=float, help="gross weight, for truck routing")
    parser.add_argument("--save", type=Path, help="write the speed profile to this JSON file")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    weight_kg = None if args.weight_lb is None else args.weight_lb * LB_TO_KG
    here = args.provider == "here"
    key_env = HERE_KEY_ENV if here else TOMTOM_KEY_ENV
    try:
        if args.dry_run:
            build = build_here_routes_request if here else build_tomtom_route_request
            url, params = build(args.origin, args.destination, "REDACTED",
                                departure_time=args.departure_time, gross_weight_kg=weight_kg)
            print(json.dumps({"url": url, "params": params, "key_env": key_env,
                              "key_is_set": bool(os.environ.get(key_env))}, indent=2))
            return 0
        fetch = fetch_here_route_profile if here else fetch_tomtom_route_profile
        profile = fetch(args.origin, args.destination,
                        departure_time=args.departure_time, gross_weight_kg=weight_kg)
    except TrafficProviderError as error:
        print(json.dumps({"error": error.code, "message": error.message}), file=sys.stderr)
        return 1

    speeds = [segment.current_mph for segment in profile.segments]
    free_flow = profile.free_flow_duration_seconds
    print(json.dumps({
        "source": profile.source,
        "requested_at": profile.requested_at,
        "distance_miles": round(profile.distance_miles, 2),
        "duration_min": round(profile.duration_seconds / 60.0, 1),
        "free_flow_duration_min": None if free_flow is None else round(free_flow / 60.0, 1),
        "congestion_ratio": None if not free_flow else round(profile.duration_seconds / free_flow, 3),
        "segments": len(profile.segments),
        "segment_speed_mph_min_max": [round(min(speeds), 1), round(max(speeds), 1)],
        "has_elevation": len(profile.elevation_ft) >= 2,
        "warnings": list(profile.warnings),
    }, indent=2))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as handle:
            json.dump(profile.to_dict(), handle, indent=2)
            handle.write("\n")
        print(f"saved {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
