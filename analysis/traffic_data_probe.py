#!/usr/bin/env python3
"""Non-production traffic data probe — Google Routes API (computeRoutes).

Feasibility probe for the traffic-data availability assessment. It asks the
Routes API for one origin→destination drive with TRAFFIC_AWARE_OPTIMAL
routing and reports the route-level quantities Model E could consume:
distance, traffic-aware duration, static duration, delay, congestion ratio
and the two implied average speeds.

    python analysis/traffic_data_probe.py \
        --origin "33.8583,-118.0939" --destination "33.8366,-117.9143" \
        --departure-time now

Rules:
  * The API key is read only from GOOGLE_MAPS_API_KEY. It is never printed.
  * --dry-run prints the redacted request and exits without a network call.
  * Missing key, HTTP 403/429, timeouts, missing fields and fallback routing
    all produce explicit, distinct errors / flags.
  * CI uses parse_routes_response() with mock payloads; no paid call is made.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
FIELD_MASK = ",".join([
    "routes.distanceMeters",
    "routes.duration",
    "routes.staticDuration",
    "routes.routeLabels",
    "fallbackInfo",
])
ENV_KEY = "GOOGLE_MAPS_API_KEY"
DEFAULT_TIMEOUT_S = 15.0


class ProbeError(Exception):
    """Raised for every failure mode with a machine-readable ``code``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------
# Request construction
# --------------------------------------------------------------------------
def parse_latlng(text: str) -> dict:
    try:
        lat_s, lng_s = [p.strip() for p in text.split(",")]
        lat, lng = float(lat_s), float(lng_s)
    except (ValueError, AttributeError) as exc:
        raise ProbeError("bad_coordinates", f"expected 'lat,lng', got {text!r}") from exc
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        raise ProbeError("bad_coordinates", f"coordinates out of range: {text!r}")
    return {"location": {"latLng": {"latitude": lat, "longitude": lng}}}


def resolve_departure_time(text: str, now: datetime | None = None) -> str | None:
    """'now' → None (API default = now); 'now+30m'/'now+2h' → future RFC3339;
    any RFC3339 string is passed through after checking it is not in the past
    (the Routes API rejects past departure times for traffic-aware requests)."""
    now = now or datetime.now(timezone.utc)
    text = (text or "now").strip()
    if text == "now":
        return None
    if text.startswith("now+"):
        amount, unit = text[4:-1], text[-1]
        try:
            n = float(amount)
        except ValueError as exc:
            raise ProbeError("bad_departure_time", f"cannot parse {text!r}") from exc
        delta = {"m": timedelta(minutes=n), "h": timedelta(hours=n), "d": timedelta(days=n)}.get(unit)
        if delta is None:
            raise ProbeError("bad_departure_time", f"unit must be m/h/d in {text!r}")
        return (now + delta).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ProbeError("bad_departure_time", f"not RFC3339: {text!r}") from exc
    if parsed.tzinfo is None:
        raise ProbeError("bad_departure_time", "departure time must carry a timezone")
    if parsed < now - timedelta(minutes=1):
        raise ProbeError("bad_departure_time",
                         "departure time is in the past; Routes API cannot replay historical traffic")
    return parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_request(origin: str, destination: str, departure_time: str = "now",
                  traffic_model: str = "BEST_GUESS", now: datetime | None = None) -> dict:
    if traffic_model not in ("BEST_GUESS", "PESSIMISTIC", "OPTIMISTIC"):
        raise ProbeError("bad_traffic_model", f"unknown trafficModel {traffic_model!r}")
    body = {
        "origin": parse_latlng(origin),
        "destination": parse_latlng(destination),
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_AWARE_OPTIMAL",
        "trafficModel": traffic_model,
        "computeAlternativeRoutes": False,
        "units": "METRIC",
    }
    dep = resolve_departure_time(departure_time, now)
    if dep:
        body["departureTime"] = dep
    return body


def redacted_request(body: dict) -> dict:
    return {
        "url": ROUTES_URL,
        "headers": {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": "<redacted; read from $" + ENV_KEY + ">",
            "X-Goog-FieldMask": FIELD_MASK,
        },
        "json": body,
    }


# --------------------------------------------------------------------------
# Response parsing (pure — used by tests with mock payloads)
# --------------------------------------------------------------------------
def _parse_duration(value, field: str) -> float:
    """Routes API durations are strings like '1234s' (or '1234.5s')."""
    if value is None:
        raise ProbeError("missing_field", f"response is missing '{field}'")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.endswith("s"):
        try:
            return float(value[:-1])
        except ValueError:
            pass
    raise ProbeError("bad_field", f"cannot parse {field}={value!r} as a duration")


def parse_routes_response(payload: dict, requested_at: str | None = None,
                          source: str = "google_routes") -> dict:
    """Normalise a computeRoutes payload into the probe's standard record."""
    if not isinstance(payload, dict):
        raise ProbeError("bad_response", "response body is not a JSON object")
    if "error" in payload:
        err = payload["error"] or {}
        raise ProbeError("api_error", f"API error {err.get('code')}: {err.get('status')} {err.get('message')}")
    routes = payload.get("routes")
    if not routes:
        raise ProbeError("no_route", "response contains no routes")
    route = routes[0]

    distance_m = route.get("distanceMeters")
    if distance_m is None:
        raise ProbeError("missing_field", "response is missing 'routes[0].distanceMeters'")
    distance_m = float(distance_m)
    duration_s = _parse_duration(route.get("duration"), "routes[0].duration")
    static_s = _parse_duration(route.get("staticDuration"), "routes[0].staticDuration")
    if distance_m <= 0 or duration_s <= 0 or static_s <= 0:
        raise ProbeError("bad_field", "distance and durations must be positive")

    fallback = payload.get("fallbackInfo") or {}
    fallback_used = bool(fallback)
    hours = duration_s / 3600.0
    static_hours = static_s / 3600.0
    return {
        "source": source,
        "requested_at": requested_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "distance_m": distance_m,
        "duration_s": duration_s,
        "static_duration_s": static_s,
        "traffic_delay_s": duration_s - static_s,
        "congestion_ratio": duration_s / static_s,
        "avg_speed_kmh": (distance_m / 1000.0) / hours,
        "static_avg_speed_kmh": (distance_m / 1000.0) / static_hours,
        "fallback_used": fallback_used,
        "fallback_info": fallback if fallback_used else None,
        "route_labels": route.get("routeLabels", []),
    }


# --------------------------------------------------------------------------
# Live call
# --------------------------------------------------------------------------
def get_api_key() -> str:
    key = os.environ.get(ENV_KEY, "").strip()
    if not key:
        raise ProbeError("missing_api_key", f"{ENV_KEY} is not set; export it or use --dry-run")
    return key


def call_routes_api(body: dict, api_key: str, timeout_s: float = DEFAULT_TIMEOUT_S, session=None) -> dict:
    try:
        import requests  # local import so the parser has no network dependency
    except ImportError as exc:  # pragma: no cover
        raise ProbeError("missing_dependency", "pip install requests") from exc
    http = session or requests
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": FIELD_MASK,
    }
    try:
        resp = http.post(ROUTES_URL, headers=headers, json=body, timeout=timeout_s)
    except requests.exceptions.Timeout as exc:
        raise ProbeError("timeout", f"Routes API did not answer within {timeout_s:.0f}s") from exc
    except requests.exceptions.RequestException as exc:
        raise ProbeError("network_error", f"{type(exc).__name__}: {exc}") from exc

    if resp.status_code == 403:
        raise ProbeError("forbidden", "HTTP 403: key invalid, Routes API not enabled, or key restrictions block this host")
    if resp.status_code == 429:
        raise ProbeError("rate_limited", "HTTP 429: quota or QPS limit exceeded; retry later")
    if resp.status_code >= 400:
        snippet = resp.text[:300] if hasattr(resp, "text") else ""
        raise ProbeError("http_error", f"HTTP {resp.status_code}: {snippet}")
    try:
        return resp.json()
    except ValueError as exc:
        raise ProbeError("bad_response", "response body is not JSON") from exc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origin", required=True, help='"lat,lng"')
    ap.add_argument("--destination", required=True, help='"lat,lng"')
    ap.add_argument("--departure-time", default="now",
                    help="'now' (default), 'now+30m', 'now+2h', or an RFC3339 timestamp (future only)")
    ap.add_argument("--traffic-model", default="BEST_GUESS", choices=["BEST_GUESS", "PESSIMISTIC", "OPTIMISTIC"])
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--dry-run", action="store_true", help="print the redacted request and exit")
    ap.add_argument("--raw", action="store_true", help="also print the raw API payload")
    args = ap.parse_args(argv)

    try:
        body = build_request(args.origin, args.destination, args.departure_time, args.traffic_model)
        if args.dry_run:
            print(json.dumps(redacted_request(body), indent=2))
            return 0
        api_key = get_api_key()
        requested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = call_routes_api(body, api_key, args.timeout)
        record = parse_routes_response(payload, requested_at)
    except ProbeError as exc:
        print(json.dumps({"error": exc.code, "message": exc.message}, indent=2), file=sys.stderr)
        return 2

    if args.raw:
        print(json.dumps({"raw": payload}, indent=2), file=sys.stderr)
    print(json.dumps(record, indent=2))
    if record["fallback_used"]:
        print("warning: Routes API used fallback routing; duration may not be traffic-aware", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
