"""Classify historical driving traces as Eco, Normal, or Aggressive.

Driver IDs are never energy-model features.  History is reduced to observable
behavior metrics and then assigned to one of the three shared Model F profile
distributions.  This keeps the model usable with a small number of real trips
and avoids fitting driver-specific energy coefficients.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .google_traffic import GoogleRouteSnapshot
from .model_f import DRIVER_PROFILES, MILE_TO_M, MPH_TO_MPS, DriverBehaviorParams


DRIVER_CLASSIFIER_VERSION = "driver_behavior_3class_v1"
PROFILE_NAMES = ("eco", "normal", "aggressive")
_CLASSIFICATION_FEATURES = (
    "speed_ratio",
    "acceleration_mphps",
    "deceleration_mphps",
    "coast_lead_seconds",
    "speed_noise_mph",
)
# Coast lead is only a proxy when pedal state is unavailable, so it receives
# less classification weight than directly observed speed/acceleration terms.
_FEATURE_SCALES = np.asarray([0.04, 0.45, 0.50, 6.00, 0.35], dtype=float)


@dataclass(frozen=True)
class HistoricalTrip:
    trip_id: str
    driver_id: str
    route_id: str
    departure_time: str
    timestamps_seconds: tuple[float, ...]
    speeds_mph: tuple[float, ...]
    actual_battery_kwh: float | None
    gross_weight_lb: float
    temperature_f: float
    elevations_ft: tuple[float, ...] = ()
    latitudes: tuple[float, ...] = ()
    longitudes: tuple[float, ...] = ()
    hvac_mode: str | float = "off"
    base_aux_kw: float = 5.0
    epto_kw: float = 5.0
    free_flow_speed_mph: float | None = None
    route_class: str = "unknown"
    traffic_snapshot: GoogleRouteSnapshot | None = None

    @classmethod
    def from_dict(cls, value: Mapping) -> "HistoricalTrip":
        snapshot = value.get("traffic_snapshot")
        if snapshot is not None and not isinstance(snapshot, GoogleRouteSnapshot):
            snapshot = GoogleRouteSnapshot.from_dict(snapshot)
        return cls(
            trip_id=str(value["trip_id"]),
            driver_id=str(value["driver_id"]),
            route_id=str(value["route_id"]),
            departure_time=str(value["departure_time"]),
            timestamps_seconds=tuple(float(x) for x in value["timestamps_seconds"]),
            speeds_mph=tuple(float(x) for x in value["speeds_mph"]),
            actual_battery_kwh=(
                None if value.get("actual_battery_kwh") is None else float(value["actual_battery_kwh"])
            ),
            gross_weight_lb=float(value["gross_weight_lb"]),
            temperature_f=float(value["temperature_f"]),
            elevations_ft=tuple(float(x) for x in value.get("elevations_ft", ())),
            latitudes=tuple(float(x) for x in value.get("latitudes", ())),
            longitudes=tuple(float(x) for x in value.get("longitudes", ())),
            hvac_mode=value.get("hvac_mode", "off"),
            base_aux_kw=float(value.get("base_aux_kw", 5.0)),
            epto_kw=float(value.get("epto_kw", 5.0)),
            free_flow_speed_mph=(
                None if value.get("free_flow_speed_mph") is None else float(value["free_flow_speed_mph"])
            ),
            route_class=str(value.get("route_class", "unknown")),
            traffic_snapshot=snapshot,
        )


@dataclass(frozen=True)
class TripBehaviorMetrics:
    trip_id: str
    driver_id: str
    speed_ratio: float
    acceleration_mphps: float
    deceleration_mphps: float
    coast_lead_seconds: float
    speed_noise_mph: float
    pke_mps2: float
    idle_fraction: float
    distance_miles: float
    duration_seconds: float
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriverClassification:
    driver_id: str
    driver_profile: str
    n_trips: int
    confidence: float
    probabilities: dict[str, float]
    behavior_means: dict[str, float]
    raw_behavior_means: dict[str, float]
    warnings: tuple[str, ...]
    classifier_version: str = DRIVER_CLASSIFIER_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping) -> "DriverClassification":
        return cls(
            driver_id=str(value["driver_id"]),
            driver_profile=str(value["driver_profile"]),
            n_trips=int(value.get("n_trips", 0)),
            confidence=float(value.get("confidence", 0.0)),
            probabilities={str(k): float(v) for k, v in value.get("probabilities", {}).items()},
            behavior_means={str(k): float(v) for k, v in value.get("behavior_means", {}).items()},
            raw_behavior_means={str(k): float(v) for k, v in value.get("raw_behavior_means", {}).items()},
            warnings=tuple(str(x) for x in value.get("warnings", ())),
            classifier_version=str(value.get("classifier_version", DRIVER_CLASSIFIER_VERSION)),
        )


def _profile_centroid(profile: str) -> np.ndarray:
    value = DRIVER_PROFILES[profile]
    return np.asarray(
        [
            value.speed_ratio_mean,
            value.acceleration_mphps_mean,
            value.deceleration_mphps_mean,
            value.coast_lead_seconds_mean,
            value.speed_noise_mph,
        ],
        dtype=float,
    )


def _validate_trace(trip: HistoricalTrip) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    timestamps = np.asarray(trip.timestamps_seconds, dtype=float)
    speeds = np.asarray(trip.speeds_mph, dtype=float)
    if timestamps.ndim != 1 or len(timestamps) < 2 or len(timestamps) != len(speeds):
        raise ValueError(f"trip {trip.trip_id}: timestamps and speeds require equal length >= 2")
    if not np.all(np.isfinite(timestamps)) or not np.all(np.isfinite(speeds)) or np.any(speeds < 0):
        raise ValueError(f"trip {trip.trip_id}: trace contains invalid values")
    dt = np.diff(timestamps)
    if np.any(dt <= 0):
        raise ValueError(f"trip {trip.trip_id}: timestamps must be strictly increasing")
    warnings = []
    maximum = float(np.max(dt))
    if maximum > 30:
        raise ValueError(f"trip {trip.trip_id}: trace interval exceeds 30 seconds")
    if maximum > 5:
        warnings.append("very_low_resolution_trace")
    elif maximum > 2:
        warnings.append("low_resolution_trace")
    return timestamps, speeds, dt, warnings


def _coast_lead_seconds(timestamps: np.ndarray, speeds: np.ndarray) -> float:
    stopped = speeds <= 0.5
    starts = np.flatnonzero(stopped[1:] & ~stopped[:-1]) + 1
    leads = []
    for stop in starts:
        lower = int(np.searchsorted(timestamps, timestamps[stop] - 20.0, side="left"))
        if stop - lower < 2:
            continue
        segment = speeds[lower : stop + 1]
        peak_local = int(np.argmax(segment))
        peak = lower + peak_local
        if speeds[peak] >= 3.0:
            leads.append(float(timestamps[stop] - timestamps[peak]))
    return float(np.median(leads)) if leads else 5.0


def extract_trip_behavior(trip: HistoricalTrip | Mapping) -> TripBehaviorMetrics:
    trip = trip if isinstance(trip, HistoricalTrip) else HistoricalTrip.from_dict(trip)
    timestamps, speeds, dt, warnings = _validate_trace(trip)
    interval_speed_mph = 0.5 * (speeds[:-1] + speeds[1:])
    distance_miles = float(np.sum(interval_speed_mph * dt) / 3600.0)
    duration = float(timestamps[-1] - timestamps[0])
    if distance_miles <= 0:
        raise ValueError(f"trip {trip.trip_id}: integrated distance must be positive")

    if trip.traffic_snapshot is not None:
        reference_speed = trip.traffic_snapshot.distance_miles / (
            trip.traffic_snapshot.static_duration_seconds / 3600.0
        )
    elif trip.free_flow_speed_mph is not None and trip.free_flow_speed_mph > 0:
        reference_speed = trip.free_flow_speed_mph
        warnings.append("traffic_inferred")
    else:
        moving = speeds[speeds >= 2.0]
        if not len(moving):
            raise ValueError(f"trip {trip.trip_id}: no moving samples")
        reference_speed = float(np.percentile(moving, 90)) / DRIVER_PROFILES["normal"].speed_ratio_mean
        warnings.extend(["traffic_inferred", "free_flow_speed_inferred"])
    moving = speeds[speeds >= 2.0]
    representative_speed = float(np.percentile(moving, 75)) if len(moving) else 0.0
    speed_ratio = float(np.clip(representative_speed / max(reference_speed, 0.1), 0.75, 1.0))

    acceleration = np.diff(speeds) / dt
    positive = acceleration[(acceleration > 0.05) & (acceleration <= 6.0)]
    negative = -acceleration[(acceleration < -0.05) & (acceleration >= -7.0)]
    accel_value = float(np.mean(positive)) if len(positive) else DRIVER_PROFILES["normal"].acceleration_mphps_mean
    decel_value = float(np.mean(negative)) if len(negative) else DRIVER_PROFILES["normal"].deceleration_mphps_mean
    accel_value = float(np.clip(accel_value, 0.35, 4.5))
    decel_value = float(np.clip(decel_value, 0.35, 5.5))

    window = min(9, len(speeds) if len(speeds) % 2 else len(speeds) - 1)
    if window >= 3:
        smooth = np.convolve(speeds, np.ones(window) / window, mode="same")
        half = window // 2
        residual = speeds[half:-half] - smooth[half:-half]
        speed_noise = float(np.std(residual)) if len(residual) else 0.0
    else:
        speed_noise = 0.0
    speed_noise = float(np.clip(speed_noise, 0.0, 10.0))

    speeds_mps = speeds * MPH_TO_MPS
    positive_dv2 = np.maximum(np.diff(speeds_mps**2), 0.0)
    pke = float(np.sum(positive_dv2) / (distance_miles * MILE_TO_M))
    idle = float(np.sum(dt[interval_speed_mph < 0.5]) / duration)
    return TripBehaviorMetrics(
        trip_id=trip.trip_id,
        driver_id=trip.driver_id,
        speed_ratio=speed_ratio,
        acceleration_mphps=accel_value,
        deceleration_mphps=decel_value,
        coast_lead_seconds=float(np.clip(_coast_lead_seconds(timestamps, speeds), 0.0, 15.0)),
        speed_noise_mph=speed_noise,
        pke_mps2=pke,
        idle_fraction=idle,
        distance_miles=distance_miles,
        duration_seconds=duration,
        warnings=tuple(sorted(set(warnings))),
    )


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("departure_time must include a timezone")
    return parsed


def classify_driver_history(
    trips: Sequence[HistoricalTrip | Mapping],
    driver_id: str,
    *,
    as_of: str | None = None,
    shrinkage_trips: float = 5.0,
) -> DriverClassification:
    cutoff = _parse_time(as_of) if as_of else None
    selected = []
    warnings: list[str] = []
    for raw in trips:
        trip = raw if isinstance(raw, HistoricalTrip) else HistoricalTrip.from_dict(raw)
        if trip.driver_id != driver_id:
            continue
        if cutoff is not None and _parse_time(trip.departure_time) >= cutoff:
            continue
        metrics = extract_trip_behavior(trip)
        selected.append(metrics)
        warnings.extend(metrics.warnings)
    if not selected:
        normal = _profile_centroid("normal")
        means = {name: float(value) for name, value in zip(_CLASSIFICATION_FEATURES, normal)}
        return DriverClassification(
            driver_id=driver_id,
            driver_profile="normal",
            n_trips=0,
            confidence=0.0,
            probabilities={"eco": 0.0, "normal": 1.0, "aggressive": 0.0},
            behavior_means=means,
            raw_behavior_means=means,
            warnings=("driver_history_unavailable",),
        )

    matrix = np.asarray(
        [[getattr(metric, name) for name in _CLASSIFICATION_FEATURES] for metric in selected],
        dtype=float,
    )
    raw = np.median(matrix, axis=0)
    weight = len(selected) / (len(selected) + float(shrinkage_trips))
    shrunk = weight * raw + (1.0 - weight) * _profile_centroid("normal")
    # With three or more independent trips, classify from the observed robust
    # center and use shrinkage to temper confidence/reporting.  For one or two
    # trips the classification itself remains pulled toward fleet Normal.
    classification_vector = raw if len(selected) >= 3 else shrunk
    distances = {}
    for profile in PROFILE_NAMES:
        z = (classification_vector - _profile_centroid(profile)) / _FEATURE_SCALES
        distances[profile] = float(np.mean(z**2))
    scores = {name: math.exp(-0.5 * min(value, 100.0)) for name, value in distances.items()}
    score_total = sum(scores.values()) or 1.0
    probabilities = {name: score / score_total for name, score in scores.items()}
    profile = max(probabilities, key=probabilities.get)
    if len(selected) < 3:
        warnings.append("limited_driver_history")
    ordered = sorted(probabilities.values(), reverse=True)
    confidence = (ordered[0] - ordered[1]) * weight
    return DriverClassification(
        driver_id=driver_id,
        driver_profile=profile,
        n_trips=len(selected),
        confidence=float(confidence),
        probabilities={name: float(probabilities[name]) for name in PROFILE_NAMES},
        behavior_means={name: float(value) for name, value in zip(_CLASSIFICATION_FEATURES, shrunk)},
        raw_behavior_means={name: float(value) for name, value in zip(_CLASSIFICATION_FEATURES, raw)},
        warnings=tuple(sorted(set(warnings))),
    )


def build_driver_classifications(
    trips: Sequence[HistoricalTrip | Mapping], *, as_of: str | None = None
) -> dict[str, DriverClassification]:
    normalized = [trip if isinstance(trip, HistoricalTrip) else HistoricalTrip.from_dict(trip) for trip in trips]
    return {
        driver_id: classify_driver_history(normalized, driver_id, as_of=as_of)
        for driver_id in sorted({trip.driver_id for trip in normalized})
    }


def behavior_override_for_classification(
    classification: DriverClassification,
) -> DriverBehaviorParams:
    """Return the shared preset center; classification does not create custom coefficients."""
    profile = DRIVER_PROFILES[classification.driver_profile]
    return DriverBehaviorParams(
        profile.speed_ratio_mean,
        profile.acceleration_mphps_mean,
        profile.deceleration_mphps_mean,
        profile.coast_lead_seconds_mean,
        profile.speed_noise_mph,
    )


def save_driver_classifications(
    path: str | Path, classifications: Mapping[str, DriverClassification]
) -> None:
    payload = {
        "classifier_version": DRIVER_CLASSIFIER_VERSION,
        "profiles": {driver_id: value.to_dict() for driver_id, value in classifications.items()},
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_driver_classifications(path: str | Path) -> dict[str, DriverClassification]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("classifier_version") != DRIVER_CLASSIFIER_VERSION:
        raise ValueError("driver classification artifact version mismatch")
    return {
        driver_id: DriverClassification.from_dict(value)
        for driver_id, value in payload.get("profiles", {}).items()
    }


__all__ = [
    "DRIVER_CLASSIFIER_VERSION",
    "DriverClassification",
    "HistoricalTrip",
    "PROFILE_NAMES",
    "TripBehaviorMetrics",
    "behavior_override_for_classification",
    "build_driver_classifications",
    "classify_driver_history",
    "extract_trip_behavior",
    "load_driver_classifications",
    "save_driver_classifications",
]
