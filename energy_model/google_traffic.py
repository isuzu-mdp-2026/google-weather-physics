"""Google Routes traffic snapshots for driver-aware energy prediction.

The module deliberately separates live API access from pure response parsing.
Tests and offline predictions can therefore use saved snapshots without making
paid network calls.  Google traffic categories are constraints (NORMAL, SLOW,
TRAFFIC_JAM), not measured per-second vehicle speeds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
import math
import os
from typing import Mapping, Sequence

import requests

from .model_f import MILE_TO_M


ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
ELEVATION_URL = "https://maps.googleapis.com/maps/api/elevation/json"
ENV_KEY = "GOOGLE_MAPS_API_KEY"
TRAFFIC_SPEEDS = ("NORMAL", "SLOW", "TRAFFIC_JAM")
ROUTES_FIELD_MASK = ",".join(
    [
        "routes.distanceMeters",
        "routes.duration",
        "routes.staticDuration",
        "routes.polyline.encodedPolyline",
        "routes.travelAdvisory.speedReadingIntervals",
        "routes.legs.distanceMeters",
        "routes.legs.duration",
        "routes.legs.staticDuration",
        "routes.legs.steps.distanceMeters",
        "routes.legs.steps.staticDuration",
        "routes.legs.steps.polyline.encodedPolyline",
        "fallbackInfo",
    ]
)


class GoogleTrafficError(RuntimeError):
    """Google traffic failure with a stable, machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class TrafficInterval:
    start_polyline_point_index: int
    end_polyline_point_index: int
    speed: str


@dataclass(frozen=True)
class GoogleRouteSnapshot:
    """Saved route/traffic response used for reproducible prediction."""

    source: str
    requested_at: str
    departure_time: str | None
    traffic_model: str
    distance_miles: float
    duration_seconds: float
    static_duration_seconds: float
    encoded_polyline: str
    polyline_points: tuple[tuple[float, float], ...]
    traffic_intervals: tuple[TrafficInterval, ...]
    elevation_samples_ft: tuple[float, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def congestion_ratio(self) -> float:
        return self.duration_seconds / self.static_duration_seconds

    @property
    def traffic_delay_seconds(self) -> float:
        return self.duration_seconds - self.static_duration_seconds

    def traffic_distance_fractions(self) -> dict[str, float]:
        return traffic_distance_fractions(self.polyline_points, self.traffic_intervals)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["traffic_intervals"] = [asdict(value) for value in self.traffic_intervals]
        result["polyline_points"] = [list(value) for value in self.polyline_points]
        result["elevation_samples_ft"] = list(self.elevation_samples_ft)
        result["warnings"] = list(self.warnings)
        return result

    @classmethod
    def from_dict(cls, value: Mapping) -> "GoogleRouteSnapshot":
        intervals = tuple(
            item if isinstance(item, TrafficInterval) else TrafficInterval(**item)
            for item in value.get("traffic_intervals", ())
        )
        points = tuple((float(p[0]), float(p[1])) for p in value.get("polyline_points", ()))
        return cls(
            source=str(value.get("source", "saved_google_routes")),
            requested_at=str(value.get("requested_at", "")),
            departure_time=value.get("departure_time"),
            traffic_model=str(value.get("traffic_model", "BEST_GUESS")),
            distance_miles=float(value["distance_miles"]),
            duration_seconds=float(value["duration_seconds"]),
            static_duration_seconds=float(value["static_duration_seconds"]),
            encoded_polyline=str(value.get("encoded_polyline", "")),
            polyline_points=points,
            traffic_intervals=intervals,
            elevation_samples_ft=tuple(float(x) for x in value.get("elevation_samples_ft", ())),
            warnings=tuple(str(x) for x in value.get("warnings", ())),
        )


def _parse_duration(value, field: str) -> float:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    if isinstance(value, str) and value.endswith("s"):
        try:
            return float(value[:-1])
        except ValueError:
            pass
    raise GoogleTrafficError("bad_field", f"cannot parse {field}={value!r}")


def decode_polyline(encoded: str) -> tuple[tuple[float, float], ...]:
    """Decode a standard Google encoded polyline into ``(lat, lng)`` pairs."""
    if not encoded:
        return ()
    points: list[tuple[float, float]] = []
    index = lat = lng = 0
    while index < len(encoded):
        values = []
        for _ in range(2):
            result = shift = 0
            while True:
                if index >= len(encoded):
                    raise GoogleTrafficError("bad_polyline", "truncated encoded polyline")
                byte = ord(encoded[index]) - 63
                index += 1
                result |= (byte & 0x1F) << shift
                shift += 5
                if byte < 0x20:
                    break
            values.append(~(result >> 1) if result & 1 else result >> 1)
        lat += values[0]
        lng += values[1]
        points.append((lat / 1e5, lng / 1e5))
    return tuple(points)


def _haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lng1, lat2, lng2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    dlat, dlng = lat2 - lat1, lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 6_371_008.8 * 2 * math.asin(min(1.0, math.sqrt(h)))


def polyline_segment_distances_m(
    points: Sequence[tuple[float, float]],
) -> tuple[float, ...]:
    return tuple(_haversine_m(points[i], points[i + 1]) for i in range(len(points) - 1))


def interval_speeds_by_segment(
    point_count: int, intervals: Sequence[TrafficInterval]
) -> tuple[str, ...]:
    segment_count = max(0, point_count - 1)
    speeds = ["NORMAL"] * segment_count
    for interval in intervals:
        start = max(0, interval.start_polyline_point_index)
        end = min(point_count - 1, interval.end_polyline_point_index)
        for index in range(start, max(start, end)):
            if index < segment_count:
                speeds[index] = interval.speed
    return tuple(speeds)


def traffic_distance_fractions(
    points: Sequence[tuple[float, float]], intervals: Sequence[TrafficInterval]
) -> dict[str, float]:
    distances = polyline_segment_distances_m(points)
    speeds = interval_speeds_by_segment(len(points), intervals)
    totals = {name: 0.0 for name in TRAFFIC_SPEEDS}
    for distance, speed in zip(distances, speeds):
        totals[speed if speed in totals else "NORMAL"] += distance
    total = sum(totals.values())
    if total <= 0:
        return {"normal": 1.0, "slow": 0.0, "traffic_jam": 0.0}
    return {
        "normal": totals["NORMAL"] / total,
        "slow": totals["SLOW"] / total,
        "traffic_jam": totals["TRAFFIC_JAM"] / total,
    }


def _waypoint(value) -> dict:
    if isinstance(value, Mapping):
        if "location" in value or "address" in value or "placeId" in value:
            return dict(value)
        if "lat" in value and "lng" in value:
            return {"location": {"latLng": {"latitude": float(value["lat"]), "longitude": float(value["lng"])}}}
        if "latitude" in value and "longitude" in value:
            return {"location": {"latLng": {"latitude": float(value["latitude"]), "longitude": float(value["longitude"])}}}
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        if len(parts) == 2:
            try:
                lat, lng = map(float, parts)
            except ValueError:
                pass
            else:
                if -90 <= lat <= 90 and -180 <= lng <= 180:
                    return {"location": {"latLng": {"latitude": lat, "longitude": lng}}}
        if value.strip():
            return {"address": value.strip()}
    raise GoogleTrafficError("bad_waypoint", f"invalid route waypoint {value!r}")


def _departure_time(value: str | None, now: datetime | None = None) -> str | None:
    if value is None or str(value).lower() == "now":
        return None
    now = datetime.now(timezone.utc) if now is None else now
    text = str(value).strip()
    if text.startswith("now+"):
        amount, unit = text[4:-1], text[-1]
        try:
            number = float(amount)
            delta = {"m": timedelta(minutes=number), "h": timedelta(hours=number), "d": timedelta(days=number)}[unit]
        except (ValueError, KeyError) as exc:
            raise GoogleTrafficError("bad_departure_time", f"cannot parse {value!r}") from exc
        parsed = now + delta
    else:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise GoogleTrafficError("bad_departure_time", f"not RFC3339: {value!r}") from exc
        if parsed.tzinfo is None:
            raise GoogleTrafficError("bad_departure_time", "departure_time requires a timezone")
    if parsed < now - timedelta(minutes=1):
        raise GoogleTrafficError("past_departure_time", "Google Routes cannot replay historical traffic")
    return parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_compute_routes_request(
    origin,
    destination,
    *,
    departure_time: str | None = "now",
    traffic_model: str = "BEST_GUESS",
    intermediates: Sequence | None = None,
    traffic_aware: bool = True,
    now: datetime | None = None,
) -> dict:
    if traffic_model not in {"BEST_GUESS", "OPTIMISTIC", "PESSIMISTIC"}:
        raise GoogleTrafficError("bad_traffic_model", f"unknown traffic model {traffic_model!r}")
    body = {
        "origin": _waypoint(origin),
        "destination": _waypoint(destination),
        "travelMode": "DRIVE",
        "computeAlternativeRoutes": False,
        "polylineQuality": "HIGH_QUALITY",
        "polylineEncoding": "ENCODED_POLYLINE",
        "units": "IMPERIAL",
    }
    if intermediates:
        body["intermediates"] = [_waypoint(value) for value in intermediates]
    if traffic_aware:
        body.update(
            routingPreference="TRAFFIC_AWARE_OPTIMAL",
            trafficModel=traffic_model,
            extraComputations=["TRAFFIC_ON_POLYLINE"],
        )
        departure = _departure_time(departure_time, now)
        if departure:
            body["departureTime"] = departure
    else:
        body["routingPreference"] = "TRAFFIC_UNAWARE"
    return body


def call_compute_routes(
    body: Mapping,
    api_key: str,
    *,
    session=None,
    timeout_seconds: float = 20.0,
) -> dict:
    if not str(api_key).strip():
        raise GoogleTrafficError("missing_api_key", f"{ENV_KEY} is not configured")
    http = requests if session is None else session
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": str(api_key),
        "X-Goog-FieldMask": ROUTES_FIELD_MASK,
    }
    try:
        response = http.post(ROUTES_URL, headers=headers, json=dict(body), timeout=timeout_seconds)
    except requests.exceptions.Timeout as exc:
        raise GoogleTrafficError("timeout", "Google Routes request timed out") from exc
    except requests.exceptions.RequestException as exc:
        raise GoogleTrafficError("network_error", str(exc)) from exc
    if response.status_code == 403:
        raise GoogleTrafficError("forbidden", "Google Routes API rejected the key or API configuration")
    if response.status_code == 429:
        raise GoogleTrafficError("rate_limited", "Google Routes quota exceeded")
    if response.status_code >= 400:
        raise GoogleTrafficError("http_error", f"Google Routes HTTP {response.status_code}: {response.text[:300]}")
    try:
        return response.json()
    except ValueError as exc:
        raise GoogleTrafficError("bad_response", "Google Routes response is not JSON") from exc


def parse_compute_routes_response(
    payload: Mapping,
    *,
    departure_time: str | None = None,
    traffic_model: str = "BEST_GUESS",
    requested_at: str | None = None,
) -> GoogleRouteSnapshot:
    if payload.get("error"):
        error = payload["error"]
        raise GoogleTrafficError("api_error", str(error.get("message", error)))
    routes = payload.get("routes")
    if not routes:
        raise GoogleTrafficError("no_route", "Google Routes returned no route")
    route = routes[0]
    try:
        distance_m = float(route["distanceMeters"])
        duration = _parse_duration(route["duration"], "routes.duration")
        static_duration = _parse_duration(route["staticDuration"], "routes.staticDuration")
    except KeyError as exc:
        raise GoogleTrafficError("missing_field", f"Google route is missing {exc.args[0]}") from exc
    if distance_m <= 0 or duration <= 0 or static_duration <= 0:
        raise GoogleTrafficError("bad_field", "route distance and durations must be positive")
    encoded = str((route.get("polyline") or {}).get("encodedPolyline", ""))
    points = decode_polyline(encoded)
    if len(points) < 2:
        raise GoogleTrafficError("missing_polyline", "route requires an encoded polyline with at least two points")
    raw_intervals = (route.get("travelAdvisory") or {}).get("speedReadingIntervals") or []
    intervals = []
    for value in raw_intervals:
        speed = str(value.get("speed", "NORMAL"))
        if speed not in TRAFFIC_SPEEDS:
            speed = "NORMAL"
        intervals.append(
            TrafficInterval(
                int(value.get("startPolylinePointIndex", 0)),
                int(value.get("endPolylinePointIndex", len(points) - 1)),
                speed,
            )
        )
    warnings = []
    if not intervals:
        intervals = [TrafficInterval(0, len(points) - 1, "NORMAL")]
        warnings.append("traffic_intervals_unavailable")
    if payload.get("fallbackInfo"):
        warnings.append("traffic_unavailable")
    return GoogleRouteSnapshot(
        source="google_routes_v2",
        requested_at=requested_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        departure_time=departure_time,
        traffic_model=traffic_model,
        distance_miles=distance_m / MILE_TO_M,
        duration_seconds=duration,
        static_duration_seconds=static_duration,
        encoded_polyline=encoded,
        polyline_points=points,
        traffic_intervals=tuple(intervals),
        warnings=tuple(warnings),
    )


def fetch_elevation_samples_ft(
    encoded_polyline: str,
    distance_miles: float,
    api_key: str,
    *,
    session=None,
    timeout_seconds: float = 20.0,
) -> tuple[float, ...]:
    sample_count = max(2, min(512, int(math.ceil(distance_miles / 0.15)) + 1))
    http = requests if session is None else session
    try:
        response = http.get(
            ELEVATION_URL,
            params={"path": f"enc:{encoded_polyline}", "samples": sample_count, "key": api_key},
            timeout=timeout_seconds,
        )
    except requests.exceptions.RequestException as exc:
        raise GoogleTrafficError("elevation_network_error", str(exc)) from exc
    if response.status_code >= 400:
        raise GoogleTrafficError("elevation_http_error", f"Elevation API HTTP {response.status_code}")
    payload = response.json()
    if payload.get("status") != "OK" or not payload.get("results"):
        raise GoogleTrafficError("elevation_api_error", str(payload.get("status", "missing results")))
    return tuple(float(item["elevation"]) * 3.280839895 for item in payload["results"])


def fetch_google_route_snapshot(
    origin,
    destination,
    *,
    departure_time: str | None = "now",
    traffic_model: str = "BEST_GUESS",
    intermediates: Sequence | None = None,
    api_key: str | None = None,
    session=None,
    fallback_snapshot: GoogleRouteSnapshot | Mapping | None = None,
    include_elevation: bool = True,
) -> GoogleRouteSnapshot:
    """Fetch traffic and elevation, retrying as traffic-unaware if needed."""
    key = (api_key or os.environ.get(ENV_KEY, "")).strip()
    requested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        body = build_compute_routes_request(
            origin,
            destination,
            departure_time=departure_time,
            traffic_model=traffic_model,
            intermediates=intermediates,
            traffic_aware=True,
        )
        payload = call_compute_routes(body, key, session=session)
        snapshot = parse_compute_routes_response(
            payload,
            departure_time=body.get("departureTime"),
            traffic_model=traffic_model,
            requested_at=requested_at,
        )
    except GoogleTrafficError as traffic_error:
        if fallback_snapshot is not None:
            cached = fallback_snapshot if isinstance(fallback_snapshot, GoogleRouteSnapshot) else GoogleRouteSnapshot.from_dict(fallback_snapshot)
            return replace(cached, warnings=tuple(sorted(set(cached.warnings + ("traffic_unavailable", "cached_route_snapshot")))))
        try:
            body = build_compute_routes_request(
                origin, destination, intermediates=intermediates, traffic_aware=False
            )
            payload = call_compute_routes(body, key, session=session)
            snapshot = parse_compute_routes_response(
                payload,
                departure_time=None,
                traffic_model="TRAFFIC_UNAWARE",
                requested_at=requested_at,
            )
            snapshot = replace(
                snapshot,
                warnings=tuple(sorted(set(snapshot.warnings + ("traffic_unavailable", traffic_error.code)))),
            )
        except GoogleTrafficError:
            raise traffic_error
    if include_elevation:
        try:
            elevations = fetch_elevation_samples_ft(
                snapshot.encoded_polyline, snapshot.distance_miles, key, session=session
            )
            snapshot = replace(snapshot, elevation_samples_ft=elevations)
        except GoogleTrafficError as exc:
            snapshot = replace(
                snapshot,
                elevation_samples_ft=(0.0, 0.0),
                warnings=tuple(sorted(set(snapshot.warnings + ("elevation_unavailable", exc.code)))),
            )
    return snapshot


__all__ = [
    "ENV_KEY",
    "GoogleRouteSnapshot",
    "GoogleTrafficError",
    "ROUTES_FIELD_MASK",
    "TRAFFIC_SPEEDS",
    "TrafficInterval",
    "build_compute_routes_request",
    "call_compute_routes",
    "decode_polyline",
    "fetch_google_route_snapshot",
    "interval_speeds_by_segment",
    "parse_compute_routes_response",
    "polyline_segment_distances_m",
    "traffic_distance_fractions",
]
