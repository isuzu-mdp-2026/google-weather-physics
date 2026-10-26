"""Numeric per-segment traffic speeds from HERE and TomTom.

Google Routes only labels a stretch NORMAL / SLOW / TRAFFIC_JAM.  HERE and
TomTom return a speed for each piece of road, so the trace generator can use
measured speeds instead of three fixed multipliers.

Providers
---------
HERE Routing API v8 (``GET https://router.hereapi.com/v8/routes``)
    One call returns the route polyline (with elevation), and for every span a
    ``dynamicSpeedInfo`` with ``trafficSpeed`` and ``baseSpeed`` in m/s.
TomTom Routing API v1 (``GET https://api.tomtom.com/routing/1/calculateRoute``)
    One call with ``extendedRouteRepresentation=distance,travelTime`` returns
    ``progress`` points (distance and travel time from the start), from which a
    live speed per piece follows.  It has no per-piece free-flow speed and no
    elevation.

Both parsers produce the same :class:`RouteSpeedProfile`.  Save it with
``to_dict`` when it is fetched: neither API replays past traffic through
these endpoints, so a saved profile is the only way to reuse a trip's traffic.

API keys are read from ``HERE_API_KEY`` / ``TOMTOM_API_KEY`` and are never put
in an error message.  Nothing here has been run against the live services yet;
the parsers follow the published schemas and are tested on hand-built payloads.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
import os
from typing import Mapping, Sequence

import numpy as np

from .model_f import (
    DRIVER_PROFILES,
    DriverBehaviorParams,
    MILE_TO_M,
    MPH_TO_MPS,
    _rescale_to_distance,
    apply_speed_wobble,
)


HERE_ROUTES_URL = "https://router.hereapi.com/v8/routes"
TOMTOM_ROUTE_URL = "https://api.tomtom.com/routing/1/calculateRoute/{locations}/json"
HERE_KEY_ENV = "HERE_API_KEY"
TOMTOM_KEY_ENV = "TOMTOM_API_KEY"
M_TO_FT = 1.0 / 0.3048
KMH_TO_MPH = 0.621371

# How strongly the driver type changes speed, by congestion (live speed / free-flow speed).
# Same assumption as the Google generator: full effect in free flow, little effect in a jam.
_SENSITIVITY_RATIO = (0.25, 0.6, 1.0)
_SENSITIVITY_VALUE = (0.15, 0.5, 1.0)


class TrafficProviderError(RuntimeError):
    """HERE/TomTom failure with a stable, machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SegmentSpeed:
    start_miles: float
    end_miles: float
    current_mph: float
    free_flow_mph: float | None = None


@dataclass(frozen=True)
class RouteSpeedProfile:
    """One route's traffic at one moment, as speeds along the road."""

    source: str
    requested_at: str
    departure_time: str | None
    distance_miles: float
    duration_seconds: float
    free_flow_duration_seconds: float | None
    segments: tuple[SegmentSpeed, ...]
    elevation_positions_miles: tuple[float, ...] = ()
    elevation_ft: tuple[float, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping) -> "RouteSpeedProfile":
        free_flow = value.get("free_flow_duration_seconds")
        return cls(
            source=str(value["source"]),
            requested_at=str(value.get("requested_at", "")),
            departure_time=value.get("departure_time"),
            distance_miles=float(value["distance_miles"]),
            duration_seconds=float(value["duration_seconds"]),
            free_flow_duration_seconds=None if free_flow is None else float(free_flow),
            segments=tuple(
                item if isinstance(item, SegmentSpeed) else SegmentSpeed(**item)
                for item in value["segments"]
            ),
            elevation_positions_miles=tuple(float(x) for x in value.get("elevation_positions_miles", ())),
            elevation_ft=tuple(float(x) for x in value.get("elevation_ft", ())),
            warnings=tuple(str(x) for x in value.get("warnings", ())),
        )


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

_FLEX_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_FLEX_DECODE = {char: index for index, char in enumerate(_FLEX_ALPHABET)}


def _flex_values(encoded: str):
    result = shift = 0
    for char in encoded:
        if char not in _FLEX_DECODE:
            raise ValueError("invalid character in flexible polyline")
        value = _FLEX_DECODE[char]
        result |= (value & 0x1F) << shift
        if value & 0x20:
            shift += 5
        else:
            yield result
            result = shift = 0
    if shift:
        raise ValueError("truncated flexible polyline")


def _signed(value: int) -> int:
    return (value >> 1) ^ -(value & 1)


def decode_flexible_polyline(encoded: str) -> list[tuple[float, float, float | None]]:
    """Decode a HERE Flexible Polyline into ``(lat, lng, third)`` tuples.

    ``third`` is the altitude/elevation in metres when the polyline carries
    one, otherwise ``None``.  Format: https://github.com/heremaps/flexible-polyline
    """
    values = _flex_values(encoded)
    try:
        version = next(values)
        header = next(values)
    except StopIteration as exc:
        raise ValueError("empty flexible polyline") from exc
    if version != 1:
        raise ValueError(f"unsupported flexible polyline version {version}")
    factor = 10 ** (header & 15)
    third_type = (header >> 4) & 7
    third_factor = 10 ** ((header >> 7) & 15)
    lat = lng = third = 0
    points: list[tuple[float, float, float | None]] = []
    while True:
        try:
            lat += _signed(next(values))
        except StopIteration:
            break
        try:
            lng += _signed(next(values))
            if third_type:
                third += _signed(next(values))
        except StopIteration as exc:
            raise ValueError("flexible polyline ends inside a coordinate") from exc
        points.append((lat / factor, lng / factor, third / third_factor if third_type else None))
    return points


def _haversine_m(a: Sequence[float], b: Sequence[float]) -> float:
    lat1, lng1, lat2, lng2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6_371_000.0 * math.asin(math.sqrt(h))


def _cumulative_m(points: Sequence[Sequence[float]]) -> np.ndarray:
    steps = [_haversine_m(points[i], points[i + 1]) for i in range(len(points) - 1)]
    return np.concatenate([[0.0], np.cumsum(steps)])


def _latlng(value) -> str:
    if isinstance(value, str):
        return value.replace(" ", "")
    lat, lng = value
    return f"{float(lat):.6f},{float(lng):.6f}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# HERE Routing v8
# ---------------------------------------------------------------------------

def build_here_routes_request(
    origin,
    destination,
    api_key: str,
    *,
    departure_time: str | None = None,
    transport_mode: str = "truck",
    gross_weight_kg: float | None = None,
) -> tuple[str, dict]:
    """Return ``(url, params)`` for one traffic-aware route with per-span speeds."""
    if not api_key:
        raise TrafficProviderError("missing_api_key", f"{HERE_KEY_ENV} is not set")
    params = {
        "origin": _latlng(origin),
        "destination": _latlng(destination),
        "transportMode": transport_mode,
        "return": "polyline,summary,elevation,typicalDuration",
        "spans": "dynamicSpeedInfo,length,duration,baseDuration",
        "apiKey": api_key,
    }
    if departure_time:
        params["departureTime"] = departure_time
    if gross_weight_kg is not None:
        params["vehicle[grossWeight]"] = str(int(round(gross_weight_kg)))
    return HERE_ROUTES_URL, params


def parse_here_routes_response(
    payload: Mapping,
    *,
    requested_at: str | None = None,
    departure_time: str | None = None,
) -> RouteSpeedProfile:
    routes = payload.get("routes") if isinstance(payload, Mapping) else None
    if not routes:
        raise TrafficProviderError("no_route", "HERE returned no route")
    sections = routes[0].get("sections") or []
    if not sections:
        raise TrafficProviderError("bad_response", "HERE route has no sections")

    segments: list[SegmentSpeed] = []
    elevation_miles: list[float] = []
    elevation_ft: list[float] = []
    warnings: list[str] = []
    offset_m = 0.0
    duration = 0.0
    base_duration = 0.0
    has_base = True
    for section in sections:
        try:
            points = decode_flexible_polyline(section["polyline"])
            spans = section["spans"]
            summary = section.get("summary", {})
        except (KeyError, ValueError) as exc:
            raise TrafficProviderError("bad_response", f"HERE section is missing data: {exc}") from exc
        if len(points) < 2 or not spans:
            raise TrafficProviderError("bad_response", "HERE section has no geometry or spans")
        along = _cumulative_m(points)
        # Prefer the service's own length so segment distances add up to its total.
        length_m = float(summary.get("length", along[-1]))
        if along[-1] > 0:
            along = along * (length_m / along[-1])
        for index, span in enumerate(spans):
            start = int(span["offset"])
            end = int(spans[index + 1]["offset"]) if index + 1 < len(spans) else len(points) - 1
            if end <= start:
                continue
            info = span.get("dynamicSpeedInfo")
            if not info:
                raise TrafficProviderError("bad_response", "HERE span has no dynamicSpeedInfo")
            traffic = float(info["trafficSpeed"]) / MPH_TO_MPS
            base = float(info["baseSpeed"]) / MPH_TO_MPS
            segments.append(SegmentSpeed(
                start_miles=(offset_m + along[start]) / MILE_TO_M,
                end_miles=(offset_m + along[end]) / MILE_TO_M,
                current_mph=traffic,
                free_flow_mph=base if base > 0 else None,
            ))
        if all(point[2] is not None for point in points):
            elevation_miles.extend(((offset_m + along) / MILE_TO_M).tolist())
            elevation_ft.extend(point[2] * M_TO_FT for point in points)
        elif "no_elevation_in_polyline" not in warnings:
            warnings.append("no_elevation_in_polyline")
        duration += float(summary.get("duration", sum(float(s.get("duration", 0.0)) for s in spans)))
        if "baseDuration" in summary:
            base_duration += float(summary["baseDuration"])
        else:
            has_base = False
        offset_m += length_m

    if not segments or duration <= 0 or offset_m <= 0:
        raise TrafficProviderError("bad_response", "HERE route has no usable spans")
    if warnings:
        elevation_miles, elevation_ft = [], []
    return RouteSpeedProfile(
        source="here_routing_v8",
        requested_at=requested_at or _now(),
        departure_time=departure_time,
        distance_miles=offset_m / MILE_TO_M,
        duration_seconds=duration,
        free_flow_duration_seconds=base_duration if has_base else None,
        segments=tuple(segments),
        elevation_positions_miles=tuple(elevation_miles),
        elevation_ft=tuple(elevation_ft),
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# TomTom Routing v1
# ---------------------------------------------------------------------------

def build_tomtom_route_request(
    origin,
    destination,
    api_key: str,
    *,
    departure_time: str | None = None,
    travel_mode: str = "truck",
    gross_weight_kg: float | None = None,
) -> tuple[str, dict]:
    """Return ``(url, params)`` for one traffic-aware route with progress points."""
    if not api_key:
        raise TrafficProviderError("missing_api_key", f"{TOMTOM_KEY_ENV} is not set")
    url = TOMTOM_ROUTE_URL.format(locations=f"{_latlng(origin)}:{_latlng(destination)}")
    params = {
        "key": api_key,
        "traffic": "true",
        "travelMode": travel_mode,
        "computeTravelTimeFor": "all",
        "routeRepresentation": "polyline",
        "extendedRouteRepresentation": ["distance", "travelTime"],
    }
    if departure_time:
        params["departAt"] = departure_time
    if gross_weight_kg is not None:
        params["vehicleWeight"] = str(int(round(gross_weight_kg)))
        params["vehicleCommercial"] = "true"
    return url, params


def parse_tomtom_route_response(
    payload: Mapping,
    *,
    requested_at: str | None = None,
    departure_time: str | None = None,
) -> RouteSpeedProfile:
    routes = payload.get("routes") if isinstance(payload, Mapping) else None
    if not routes:
        raise TrafficProviderError("no_route", "TomTom returned no route")
    route = routes[0]
    summary = route.get("summary", {})
    progress = route.get("progress") or []
    if len(progress) < 2:
        raise TrafficProviderError(
            "bad_response", "TomTom route has no progress points (request extendedRouteRepresentation)"
        )
    try:
        marks = sorted(
            (float(item["distanceInMeters"]), float(item["travelTimeInSeconds"])) for item in progress
        )
        length_m = float(summary["lengthInMeters"])
        duration = float(summary["travelTimeInSeconds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TrafficProviderError("bad_response", f"TomTom route is missing data: {exc}") from exc

    segments: list[SegmentSpeed] = []
    start_m, start_s = marks[0]
    for end_m, end_s in marks[1:]:
        # Merge pieces with no measurable time so a speed is always defined.
        if end_m - start_m <= 0 or end_s - start_s <= 0:
            continue
        mph = (end_m - start_m) / (end_s - start_s) / MPH_TO_MPS
        segments.append(SegmentSpeed(start_m / MILE_TO_M, end_m / MILE_TO_M, mph, None))
        start_m, start_s = end_m, end_s
    if not segments or length_m <= 0 or duration <= 0:
        raise TrafficProviderError("bad_response", "TomTom route has no usable progress")
    # Stretch the last piece to the route end if progress stopped short of it.
    last = segments[-1]
    segments[-1] = SegmentSpeed(last.start_miles, length_m / MILE_TO_M, last.current_mph, None)
    no_traffic = summary.get("noTrafficTravelTimeInSeconds")
    return RouteSpeedProfile(
        source="tomtom_routing_v1",
        requested_at=requested_at or _now(),
        departure_time=departure_time or summary.get("departureTime"),
        distance_miles=length_m / MILE_TO_M,
        duration_seconds=duration,
        free_flow_duration_seconds=None if no_traffic is None else float(no_traffic),
        segments=tuple(segments),
        warnings=("no_segment_free_flow_speed", "no_elevation"),
    )


def parse_tomtom_flow_segment(payload: Mapping, *, unit: str = "kmph") -> dict[str, float | bool]:
    """Read one Flow Segment Data answer (the road piece nearest one point)."""
    data = payload.get("flowSegmentData") if isinstance(payload, Mapping) else None
    if not data:
        raise TrafficProviderError("bad_response", "TomTom flow answer has no flowSegmentData")
    to_mph = 1.0 if unit.lower() == "mph" else KMH_TO_MPH
    try:
        return {
            "current_mph": float(data["currentSpeed"]) * to_mph,
            "free_flow_mph": float(data["freeFlowSpeed"]) * to_mph,
            "confidence": float(data.get("confidence", float("nan"))),
            "road_closure": bool(data.get("roadClosure", False)),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise TrafficProviderError("bad_response", f"TomTom flow answer is missing data: {exc}") from exc


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _get_json(url: str, params: Mapping, provider: str, timeout: float) -> Mapping:
    import requests  # imported here so parsing works without the HTTP dependency

    try:
        response = requests.get(url, params=params, timeout=timeout)
    except requests.Timeout as exc:
        raise TrafficProviderError("timeout", f"{provider} request timed out") from exc
    except requests.RequestException as exc:
        # The exception text can contain the request URL, which holds the key.
        raise TrafficProviderError("network_error", f"{provider} request failed") from None
    status = response.status_code
    if status in (401, 403):
        raise TrafficProviderError("auth_failed", f"{provider} rejected the API key (HTTP {status})")
    if status == 429:
        raise TrafficProviderError("rate_limited", f"{provider} rate limit reached (HTTP 429)")
    if status >= 400:
        raise TrafficProviderError("http_error", f"{provider} returned HTTP {status}")
    try:
        return response.json()
    except ValueError as exc:
        raise TrafficProviderError("bad_response", f"{provider} did not return JSON") from exc


def fetch_here_route_profile(
    origin,
    destination,
    *,
    api_key: str | None = None,
    departure_time: str | None = None,
    gross_weight_kg: float | None = None,
    timeout: float = 20.0,
) -> RouteSpeedProfile:
    key = api_key if api_key is not None else os.environ.get(HERE_KEY_ENV, "")
    url, params = build_here_routes_request(
        origin, destination, key, departure_time=departure_time, gross_weight_kg=gross_weight_kg
    )
    requested_at = _now()
    payload = _get_json(url, params, "HERE", timeout)
    return parse_here_routes_response(payload, requested_at=requested_at, departure_time=departure_time)


def fetch_tomtom_route_profile(
    origin,
    destination,
    *,
    api_key: str | None = None,
    departure_time: str | None = None,
    gross_weight_kg: float | None = None,
    timeout: float = 20.0,
) -> RouteSpeedProfile:
    key = api_key if api_key is not None else os.environ.get(TOMTOM_KEY_ENV, "")
    url, params = build_tomtom_route_request(
        origin, destination, key, departure_time=departure_time, gross_weight_kg=gross_weight_kg
    )
    requested_at = _now()
    payload = _get_json(url, params, "TomTom", timeout)
    return parse_tomtom_route_response(payload, requested_at=requested_at, departure_time=departure_time)


# ---------------------------------------------------------------------------
# Speed profile -> second-by-second trace
# ---------------------------------------------------------------------------

def _spatial_trace(
    profile: RouteSpeedProfile,
    behavior: DriverBehaviorParams,
    speed_scale: float,
    *,
    seed: int,
    stop_positions_miles: np.ndarray,
    stop_durations_seconds: np.ndarray,
    spacing_miles: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distance = profile.distance_miles
    starts = np.asarray([segment.start_miles for segment in profile.segments])
    ends = np.asarray([segment.end_miles for segment in profile.segments])
    current = np.asarray([segment.current_mph for segment in profile.segments])
    free_flow = np.asarray([
        segment.free_flow_mph if segment.free_flow_mph else segment.current_mph
        for segment in profile.segments
    ])
    points = np.unique(np.concatenate([
        np.arange(0.0, distance, spacing_miles), [distance], starts, ends, stop_positions_miles
    ]))
    points = points[(points >= 0.0) & (points <= distance)]
    index = np.clip(np.searchsorted(ends, points, side="right"), 0, len(ends) - 1)

    congestion = np.clip(current[index] / np.maximum(free_flow[index], 1e-6), 0.0, 1.0)
    sensitivity = np.interp(congestion, _SENSITIVITY_RATIO, _SENSITIVITY_VALUE)
    driver_ratio = behavior.speed_ratio / DRIVER_PROFILES["normal"].speed_ratio_mean
    driver_factor = np.maximum(0.75, 1.0 + (driver_ratio - 1.0) * sensitivity)

    # No wobble here: it is added afterward in time, the same way as the training trips.
    targets = np.maximum(0.5, current[index] * speed_scale * driver_factor) * MPH_TO_MPS
    targets[0] = targets[-1] = 0.0
    stop_indexes = []
    for position in stop_positions_miles:
        nearest = int(np.argmin(np.abs(points - position)))
        targets[nearest] = 0.0
        stop_indexes.append(nearest)

    # Limit how fast speed can rise (forward pass) and fall (backward pass).
    dx = np.diff(points) * MILE_TO_M
    speeds = targets.copy()
    acceleration = max(behavior.acceleration_mphps * MPH_TO_MPS, 1e-6)
    for i in range(1, len(speeds)):
        speeds[i] = min(speeds[i], math.sqrt(max(0.0, speeds[i - 1] ** 2 + 2 * acceleration * dx[i - 1])))
    moving = targets[targets > 0]
    nominal = max(float(np.percentile(moving, 75)) if len(moving) else 1.0, 1.0)
    braking = max(behavior.deceleration_mphps * MPH_TO_MPS, 1e-6)
    deceleration = max(nominal / (behavior.coast_lead_seconds + nominal / braking), 0.05)
    for i in range(len(speeds) - 2, -1, -1):
        speeds[i] = min(speeds[i], math.sqrt(max(0.0, speeds[i + 1] ** 2 + 2 * deceleration * dx[i])))

    pair = speeds[:-1] + speeds[1:]
    step_seconds = np.divide(2 * dx, pair, out=np.zeros_like(dx), where=pair > 1e-9)
    if np.any(step_seconds <= 0):
        raise ValueError("speed profile produced a zero-speed stretch")

    times, values = [0.0], [float(speeds[0])]
    dwell = {i: float(d) for i, d in zip(stop_indexes, stop_durations_seconds)}
    elapsed = 0.0
    for i, step in enumerate(step_seconds, start=1):
        elapsed += float(step)
        times.append(elapsed)
        values.append(float(speeds[i]))
        if dwell.get(i, 0.0) > 0:
            elapsed += dwell[i]
            times.append(elapsed)
            values.append(0.0)
    times_array = np.asarray(times)
    timestamps = np.unique(np.concatenate([np.arange(0.0, times_array[-1], 1.0), times_array]))
    speeds_mph = np.interp(timestamps, times_array, np.asarray(values)) / MPH_TO_MPS
    speeds_mph = apply_speed_wobble(
        timestamps, speeds_mph, behavior.speed_noise_mph, np.random.default_rng(seed)
    )
    speeds_mph, miles = _rescale_to_distance(timestamps, speeds_mph, distance)
    return timestamps, speeds_mph, miles


def _calibrate_speed_scale(
    profile: RouteSpeedProfile, stops: np.ndarray, dwells: np.ndarray
) -> tuple[float, tuple[str, ...]]:
    """Scale speeds so a Normal driver's trip takes the provider's travel time."""
    normal = DRIVER_PROFILES["normal"]
    behavior = DriverBehaviorParams(
        normal.speed_ratio_mean, normal.acceleration_mphps_mean,
        normal.deceleration_mphps_mean, normal.coast_lead_seconds_mean, 0.0,
    )
    scale = 1.0
    duration = profile.duration_seconds
    for _ in range(8):
        timestamps, _, _ = _spatial_trace(
            profile, behavior, scale, seed=0, stop_positions_miles=stops, stop_durations_seconds=dwells
        )
        duration = float(timestamps[-1])
        ratio = duration / profile.duration_seconds
        if abs(ratio - 1.0) < 0.002:
            break
        scale = float(np.clip(scale * ratio, 0.1, 5.0))
    if abs(duration / profile.duration_seconds - 1.0) > 0.05:
        return scale, ("provider_duration_not_reached_by_trace",)
    return scale, ()


def generate_segment_speed_trace(
    profile: RouteSpeedProfile | Mapping,
    behavior: DriverBehaviorParams,
    *,
    seed: int = 42,
    stop_positions_miles: Sequence[float] = (),
    stop_durations_seconds: Sequence[float] = (),
    speed_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return ``(timestamps_s, speeds_mph, distance_miles, elevations_ft, info)``.

    The providers do not say where a truck stops.  Stops are only simulated at
    the positions passed in; with none, the trace has a start and an end only.
    """
    if not isinstance(profile, RouteSpeedProfile):
        profile = RouteSpeedProfile.from_dict(profile)
    if profile.distance_miles <= 0 or profile.duration_seconds <= 0 or not profile.segments:
        raise ValueError("speed profile needs a positive distance, duration and at least one segment")
    stops = np.asarray(stop_positions_miles, dtype=float)
    dwells = np.asarray(stop_durations_seconds, dtype=float)
    if len(stops) != len(dwells):
        raise ValueError("stop positions and durations must have equal length")
    warnings = list(profile.warnings)
    if speed_scale is None:
        speed_scale, calibration_warnings = _calibrate_speed_scale(profile, stops, dwells)
        warnings.extend(calibration_warnings)
    timestamps, speeds, miles = _spatial_trace(
        profile, behavior, float(speed_scale), seed=seed,
        stop_positions_miles=stops, stop_durations_seconds=dwells,
    )
    if len(profile.elevation_ft) >= 2:
        elevations = np.interp(miles, profile.elevation_positions_miles, profile.elevation_ft)
    else:
        elevations = np.zeros_like(miles)
        warnings.append("flat_road_assumed")
    if not len(stops):
        warnings.append("no_stop_events_simulated")
    return timestamps, speeds, miles, elevations, {
        "speed_scale": float(speed_scale),
        "warnings": sorted(set(warnings)),
    }
