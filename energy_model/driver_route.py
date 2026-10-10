"""Predict route energy from Google traffic and three driver behavior classes."""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Mapping, Sequence

import numpy as np

from .driver_correction import (
    CORRECTION_FEATURES,
    identity_correction_artifact,
    predict_corrected_propulsion,
)
from .driver_history import DriverClassification, PROFILE_NAMES
from .google_traffic import (
    GoogleRouteSnapshot,
    fetch_google_route_snapshot,
    interval_speeds_by_segment,
    polyline_segment_distances_m,
)
from .model_e_profile import (
    load_model_e_profile,
    predict_propulsion_from_features as predict_profile_linear_propulsion,
)
from .model_f import (
    DRIVER_PROFILES,
    HVAC_MODES,
    MILE_TO_M,
    MPH_TO_MPS,
    DriverBehaviorParams,
    VehicleConfig,
    load_model_f,
    predict_propulsion_from_features,
    resolve_hvac_kw,
    sample_driver_behavior,
    simulate_trace_physics,
)


DRIVER_ROUTE_VERSION = "driver_google_route_energy_v2"
ENERGY_MODELS = ("model_f", "profile_linear")
TRAFFIC_SPEED_MULTIPLIERS = {"NORMAL": 1.0, "SLOW": 0.6, "TRAFFIC_JAM": 0.25}
TRAFFIC_DRIVER_SENSITIVITY = {"NORMAL": 1.0, "SLOW": 0.5, "TRAFFIC_JAM": 0.15}


def _summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "p10": float(np.percentile(array, 10)),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
    }


def _vehicle_from_artifact(model: Mapping) -> VehicleConfig:
    raw = model.get("vehicle_config", {})
    defaults = asdict(VehicleConfig())
    return VehicleConfig(**{key: raw.get(key, value) for key, value in defaults.items()})


def _route_segments(snapshot: GoogleRouteSnapshot) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    raw = np.asarray(polyline_segment_distances_m(snapshot.polyline_points), dtype=float)
    if len(raw) == 0 or float(np.sum(raw)) <= 0:
        return np.asarray([0.0]), np.asarray([snapshot.distance_miles]), ("NORMAL",)
    miles = raw / np.sum(raw) * snapshot.distance_miles
    starts = np.concatenate([[0.0], np.cumsum(miles)[:-1]])
    ends = np.cumsum(miles)
    speeds = interval_speeds_by_segment(len(snapshot.polyline_points), snapshot.traffic_intervals)
    return starts, ends, speeds


def _traffic_events(
    snapshot: GoogleRouteSnapshot, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    starts, ends, categories = _route_segments(snapshot)
    jam_indexes = [i for i, value in enumerate(categories) if value == "TRAFFIC_JAM"]
    if not jam_indexes and snapshot.traffic_delay_seconds > 60:
        jam_indexes = [i for i, value in enumerate(categories) if value == "SLOW"]
    if not jam_indexes or snapshot.traffic_delay_seconds <= 0:
        return np.empty(0), np.empty(0)
    candidate_lengths = np.asarray([ends[i] - starts[i] for i in jam_indexes], dtype=float)
    candidate_miles = float(np.sum(candidate_lengths))
    rng = np.random.default_rng(seed)
    count = max(1, int(rng.poisson(max(0.5, candidate_miles * 1.2))))
    count = min(count, 50)
    probabilities = candidate_lengths / np.sum(candidate_lengths)
    chosen = rng.choice(jam_indexes, size=count, replace=True, p=probabilities)
    positions = []
    for index in chosen:
        margin = min(0.01, (ends[index] - starts[index]) * 0.1)
        low, high = starts[index] + margin, ends[index] - margin
        positions.append(float(rng.uniform(low, high)) if high > low else float((starts[index] + ends[index]) / 2))
    positions = np.asarray(sorted(positions), dtype=float)
    # Merge stops that would be physically indistinguishable.
    keep = [positions[0]]
    for position in positions[1:]:
        if position - keep[-1] >= 0.03:
            keep.append(position)
    positions = np.asarray(keep)
    total_dwell = min(snapshot.traffic_delay_seconds * 0.35, 90.0 * len(positions))
    weights = rng.dirichlet(np.ones(len(positions)))
    dwells = np.maximum(3.0, total_dwell * weights)
    return positions, dwells


def _grid_categories(
    positions_miles: np.ndarray,
    segment_ends: np.ndarray,
    categories: Sequence[str],
) -> np.ndarray:
    indexes = np.searchsorted(segment_ends, positions_miles, side="right")
    indexes = np.clip(indexes, 0, len(categories) - 1)
    return np.asarray([categories[index] for index in indexes], dtype=object)


def _spatial_trace(
    snapshot: GoogleRouteSnapshot,
    behavior: DriverBehaviorParams,
    speed_scale: float,
    *,
    seed: int,
    stop_positions_miles: np.ndarray,
    stop_durations_seconds: np.ndarray,
    spacing_miles: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distance = snapshot.distance_miles
    starts, ends, categories = _route_segments(snapshot)
    regular = np.arange(0.0, distance, spacing_miles)
    points = np.unique(np.concatenate([regular, [distance], starts, ends, stop_positions_miles]))
    points = points[(points >= 0.0) & (points <= distance)]
    point_categories = _grid_categories(points, ends, categories)
    free_flow_mph = distance / (snapshot.static_duration_seconds / 3600.0)
    normal_ratio = DRIVER_PROFILES["normal"].speed_ratio_mean
    driver_ratio = behavior.speed_ratio / normal_ratio
    targets = np.empty(len(points), dtype=float)
    rng = np.random.default_rng(seed)
    noise = 0.0
    for index, category in enumerate(point_categories):
        sensitivity = TRAFFIC_DRIVER_SENSITIVITY.get(str(category), 1.0)
        driver_factor = max(0.75, 1.0 + (driver_ratio - 1.0) * sensitivity)
        noise = 0.94 * noise + rng.normal(0.0, behavior.speed_noise_mph * math.sqrt(1 - 0.94**2))
        targets[index] = max(
            0.5,
            free_flow_mph
            * TRAFFIC_SPEED_MULTIPLIERS.get(str(category), 1.0)
            * speed_scale
            * driver_factor
            + noise,
        ) * MPH_TO_MPS
    targets[0] = targets[-1] = 0.0
    stop_indexes = []
    for position in stop_positions_miles:
        index = int(np.argmin(np.abs(points - position)))
        targets[index] = 0.0
        stop_indexes.append(index)

    dx = np.diff(points) * MILE_TO_M
    speeds = targets.copy()
    acceleration = max(behavior.acceleration_mphps * MPH_TO_MPS, 1e-6)
    for index in range(1, len(speeds)):
        speeds[index] = min(speeds[index], math.sqrt(max(0.0, speeds[index - 1] ** 2 + 2 * acceleration * dx[index - 1])))
    nominal_target = max(float(np.percentile(targets[targets > 0], 75)) if np.any(targets > 0) else 1.0, 1.0)
    braking = max(behavior.deceleration_mphps * MPH_TO_MPS, 1e-6)
    effective_deceleration = nominal_target / (
        behavior.coast_lead_seconds + nominal_target / braking
    )
    effective_deceleration = max(effective_deceleration, 0.05)
    for index in range(len(speeds) - 2, -1, -1):
        speeds[index] = min(
            speeds[index],
            math.sqrt(max(0.0, speeds[index + 1] ** 2 + 2 * effective_deceleration * dx[index])),
        )

    denominator = speeds[:-1] + speeds[1:]
    segment_times = np.divide(
        2 * dx,
        denominator,
        out=np.full_like(dx, 0.0),
        where=denominator > 1e-9,
    )
    if np.any(segment_times <= 0):
        raise ValueError("traffic trace contains a zero-speed spatial segment")

    phase_times = [0.0]
    phase_speeds = [float(speeds[0])]
    phase_distances = [0.0]
    elapsed = 0.0
    dwell_by_index = {index: float(dwell) for index, dwell in zip(stop_indexes, stop_durations_seconds)}
    for index, segment_time in enumerate(segment_times, start=1):
        elapsed += float(segment_time)
        phase_times.append(elapsed)
        phase_speeds.append(float(speeds[index]))
        phase_distances.append(float(points[index]))
        dwell = dwell_by_index.get(index, 0.0)
        if dwell > 0:
            elapsed += dwell
            phase_times.append(elapsed)
            phase_speeds.append(0.0)
            phase_distances.append(float(points[index]))

    phase_times_array = np.asarray(phase_times)
    regular_times = np.arange(0.0, phase_times_array[-1], 1.0)
    timestamps = np.unique(np.concatenate([regular_times, phase_times_array]))
    speeds_mps = np.interp(timestamps, phase_times_array, np.asarray(phase_speeds))
    # Exact trapezoidal integration is preserved because every phase boundary
    # is retained and speed is linear between boundaries.
    cumulative_m = np.concatenate(
        [[0.0], np.cumsum(0.5 * (speeds_mps[:-1] + speeds_mps[1:]) * np.diff(timestamps))]
    )
    cumulative_miles = cumulative_m / MILE_TO_M
    if cumulative_miles[-1] > 0:
        integration_scale = distance / cumulative_miles[-1]
        cumulative_miles *= integration_scale
        speeds_mps *= integration_scale
    cumulative_miles[-1] = distance
    return timestamps, speeds_mps / MPH_TO_MPS, cumulative_miles


def _calibrate_speed_scale(
    snapshot: GoogleRouteSnapshot,
    stop_positions: np.ndarray,
    stop_durations: np.ndarray,
) -> tuple[float, tuple[str, ...]]:
    profile = DRIVER_PROFILES["normal"]
    behavior = DriverBehaviorParams(
        profile.speed_ratio_mean,
        profile.acceleration_mphps_mean,
        profile.deceleration_mphps_mean,
        profile.coast_lead_seconds_mean,
        0.0,
    )
    scale = 1.0
    warnings = []
    for _ in range(8):
        timestamps, _, _ = _spatial_trace(
            snapshot,
            behavior,
            scale,
            seed=0,
            stop_positions_miles=stop_positions,
            stop_durations_seconds=stop_durations,
        )
        duration = float(timestamps[-1])
        ratio = duration / snapshot.duration_seconds
        if abs(ratio - 1.0) < 0.002:
            break
        scale = float(np.clip(scale * ratio, 0.1, 5.0))
    if abs(float(timestamps[-1]) / snapshot.duration_seconds - 1.0) > 0.05:
        warnings.append("google_duration_not_reached_by_trace")
    return scale, tuple(warnings)


def generate_traffic_aware_trace(
    snapshot: GoogleRouteSnapshot | Mapping,
    behavior: DriverBehaviorParams,
    *,
    seed: int = 42,
    stop_positions_miles: Sequence[float] | None = None,
    stop_durations_seconds: Sequence[float] | None = None,
    speed_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    snapshot = snapshot if isinstance(snapshot, GoogleRouteSnapshot) else GoogleRouteSnapshot.from_dict(snapshot)
    if stop_positions_miles is None or stop_durations_seconds is None:
        stops, dwells = _traffic_events(snapshot, seed + 1009)
    else:
        stops = np.asarray(stop_positions_miles, dtype=float)
        dwells = np.asarray(stop_durations_seconds, dtype=float)
    if len(stops) != len(dwells):
        raise ValueError("traffic stop positions and durations must have equal length")
    warnings = []
    if speed_scale is None:
        speed_scale, calibration_warnings = _calibrate_speed_scale(snapshot, stops, dwells)
        warnings.extend(calibration_warnings)
    timestamps, speeds, distances = _spatial_trace(
        snapshot,
        behavior,
        float(speed_scale),
        seed=seed,
        stop_positions_miles=stops,
        stop_durations_seconds=dwells,
    )
    samples = snapshot.elevation_samples_ft or (0.0, 0.0)
    elevations = np.interp(
        distances,
        np.linspace(0.0, snapshot.distance_miles, len(samples)),
        np.asarray(samples, dtype=float),
    )
    return timestamps, speeds, distances, elevations, {
        "speed_scale": float(speed_scale),
        "stop_positions_miles": stops.tolist(),
        "stop_durations_seconds": dwells.tolist(),
        "warnings": warnings,
    }


def _correction_features(
    model_f_propulsion_kwh: float,
    simulation,
    snapshot: GoogleRouteSnapshot,
    temperature_f: float,
    gross_weight_lb: float,
) -> dict[str, float]:
    fractions = snapshot.traffic_distance_fractions()
    feature = simulation.features
    return {
        "model_f_propulsion_kwh_per_mile": model_f_propulsion_kwh / max(feature.distance_miles, 1e-9),
        "pke_mps2": feature.pke_mps2,
        "idle_fraction": feature.idle_fraction,
        "average_speed_mph": feature.average_speed_mph,
        "congestion_ratio": snapshot.congestion_ratio,
        "traffic_jam_fraction": fractions["traffic_jam"],
        "temperature_delta_f": temperature_f - 68.0,
        "gross_weight_klb": gross_weight_lb / 1000.0,
    }


def _run_draws(
    snapshot: GoogleRouteSnapshot,
    driver_profile: str,
    temperature_f: float,
    gross_weight_lb: float,
    hvac_mode: str | float,
    epto_kw: float,
    n_draws: int,
    seed: int,
    model_f: Mapping,
    correction: Mapping,
    energy_model: str,
    profile_linear_model: Mapping | None,
    stop_positions: np.ndarray,
    stop_durations: np.ndarray,
    speed_scale: float,
) -> dict:
    selected_artifact = (
        profile_linear_model if energy_model == "profile_linear" else model_f
    )
    if selected_artifact is None:
        raise ValueError("profile_linear model artifact is required")
    vehicle = _vehicle_from_artifact(selected_artifact)
    hvac_kw = resolve_hvac_kw(
        hvac_mode, selected_artifact.get("hvac_modes", HVAC_MODES)
    )
    rng = np.random.default_rng(seed)
    totals: list[float] = []
    per_mile: list[float] = []
    durations: list[float] = []
    pke_values: list[float] = []
    multipliers: list[float] = []
    components = {key: [] for key in ("propulsion", "base_aux", "epto", "hvac")}
    warnings: list[str] = list(snapshot.warnings)
    for _ in range(n_draws):
        draw_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        draw_rng = np.random.default_rng(draw_seed)
        behavior = sample_driver_behavior(driver_profile, draw_rng)
        timestamps, speeds, _, elevations, metadata = generate_traffic_aware_trace(
            snapshot,
            behavior,
            seed=draw_seed,
            stop_positions_miles=stop_positions,
            stop_durations_seconds=stop_durations,
            speed_scale=speed_scale,
        )
        simulation = simulate_trace_physics(
            timestamps,
            speeds,
            elevations,
            temperature_f,
            gross_weight_lb,
            hvac_mode=hvac_kw,
            base_aux_kw=vehicle.base_aux_kw,
            epto_kw=epto_kw,
            vehicle=vehicle,
        )
        if energy_model == "profile_linear":
            propulsion, _ = predict_profile_linear_propulsion(
                simulation.features,
                temperature_f,
                gross_weight_lb,
                float(elevations[0]),
                driver_profile,
                selected_artifact,
            )
            multiplier = 1.0
        else:
            physics_propulsion, _ = predict_propulsion_from_features(
                simulation.features, model_f
            )
            feature_values = _correction_features(
                physics_propulsion, simulation, snapshot, temperature_f, gross_weight_lb
            )
            corrected = predict_corrected_propulsion(
                physics_propulsion, feature_values, correction
            )
            propulsion = corrected["propulsion_kwh"]
            multiplier = corrected["total_multiplier"]
        total = propulsion + simulation.base_aux_kwh + simulation.epto_kwh + simulation.hvac_kwh
        totals.append(total)
        per_mile.append(total / snapshot.distance_miles)
        durations.append(simulation.features.duration_seconds)
        pke_values.append(simulation.features.pke_mps2)
        multipliers.append(multiplier)
        components["propulsion"].append(propulsion)
        components["base_aux"].append(simulation.base_aux_kwh)
        components["epto"].append(simulation.epto_kwh)
        components["hvac"].append(simulation.hvac_kwh)
        warnings.extend(simulation.warnings)
        warnings.extend(metadata["warnings"])
    return {
        "energy_kwh": _summary(totals),
        "kwh_per_mile": _summary(per_mile),
        "duration_seconds": _summary(durations),
        "pke_mps2": _summary(pke_values),
        "correction_multiplier": _summary(multipliers),
        "components_kwh": {key: _summary(value) for key, value in components.items()},
        "warnings": sorted(set(warnings)),
    }


def _resolve_profile(
    driver_id: str,
    driver_profile: str | None,
    classifications: Mapping[str, DriverClassification | Mapping] | None,
) -> tuple[str, DriverClassification | None, list[str]]:
    warnings = []
    if driver_profile is not None:
        profile = driver_profile.lower()
        if profile not in PROFILE_NAMES:
            raise ValueError(f"driver_profile must be one of {PROFILE_NAMES}")
        return profile, None, warnings
    value = None if classifications is None else classifications.get(driver_id)
    if value is not None:
        classification = value if isinstance(value, DriverClassification) else DriverClassification.from_dict(value)
        return classification.driver_profile, classification, list(classification.warnings)
    warnings.append("driver_history_unavailable")
    return "normal", None, warnings


def predict_driver_route_from_snapshot(
    snapshot: GoogleRouteSnapshot | Mapping,
    *,
    driver_id: str,
    temperature_f: float,
    gross_weight_lb: float,
    driver_profile: str | None = None,
    classifications: Mapping[str, DriverClassification | Mapping] | None = None,
    hvac_mode: str | float = "off",
    epto_kw: float = 5.0,
    n_draws: int = 200,
    seed: int = 42,
    energy_model: str = "model_f",
    model_f: Mapping | None = None,
    profile_linear_model: Mapping | None = None,
    correction: Mapping | None = None,
    include_fleet_normal_comparison: bool = True,
) -> dict:
    snapshot = snapshot if isinstance(snapshot, GoogleRouteSnapshot) else GoogleRouteSnapshot.from_dict(snapshot)
    if not isinstance(n_draws, int) or not 1 <= n_draws <= 10_000:
        raise ValueError("n_draws must be an integer in [1, 10000]")
    if snapshot.distance_miles <= 0 or snapshot.duration_seconds <= 0 or snapshot.static_duration_seconds <= 0:
        raise ValueError("route snapshot distance and durations must be positive")
    energy_model = str(energy_model).lower()
    if energy_model not in ENERGY_MODELS:
        raise ValueError(f"energy_model must be one of {ENERGY_MODELS}")
    model = load_model_f() if model_f is None else dict(model_f)
    profile_model = None
    if energy_model == "profile_linear":
        profile_model = (
            load_model_e_profile()
            if profile_linear_model is None
            else dict(profile_linear_model)
        )
    correction_artifact = identity_correction_artifact() if correction is None else dict(correction)
    profile, classification, warnings = _resolve_profile(driver_id, driver_profile, classifications)
    stops, dwells = _traffic_events(snapshot, seed + 1009)
    speed_scale, scale_warnings = _calibrate_speed_scale(snapshot, stops, dwells)
    result = _run_draws(
        snapshot,
        profile,
        float(temperature_f),
        float(gross_weight_lb),
        hvac_mode,
        float(epto_kw),
        n_draws,
        seed,
        model,
        correction_artifact,
        energy_model,
        profile_model,
        stops,
        dwells,
        speed_scale,
    )
    warnings.extend(scale_warnings)
    warnings.extend(result.pop("warnings"))
    if energy_model == "model_f":
        warnings.extend(correction_artifact.get("warnings", ()))
    else:
        warnings.append("synthetic_behavior_coefficients_not_vehicle_calibration")
    normal_delta = 0.0
    if include_fleet_normal_comparison and profile != "normal":
        normal = _run_draws(
            snapshot,
            "normal",
            float(temperature_f),
            float(gross_weight_lb),
            hvac_mode,
            float(epto_kw),
            n_draws,
            seed,
            model,
            correction_artifact,
            energy_model,
            profile_model,
            stops,
            dwells,
            speed_scale,
        )
        normal_delta = result["energy_kwh"]["mean"] - normal["energy_kwh"]["mean"]
    fractions = snapshot.traffic_distance_fractions()
    return {
        "prediction_version": DRIVER_ROUTE_VERSION,
        "energy_model": energy_model,
        "energy_model_version": (
            model["model_version"]
            if energy_model == "model_f"
            else profile_model["model_version"]
        ),
        "model_f_version": model["model_version"],
        "profile_linear_version": (
            None if profile_model is None else profile_model["model_version"]
        ),
        "correction_version": (
            correction_artifact["correction_version"]
            if energy_model == "model_f"
            else None
        ),
        "correction_status": (
            correction_artifact.get("status", "experimental")
            if energy_model == "model_f"
            else "not_applied"
        ),
        "driver_id": driver_id,
        "driver_profile": profile,
        "driver_classification": None if classification is None else classification.to_dict(),
        "route": {
            "source": snapshot.source,
            "requested_at": snapshot.requested_at,
            "departure_time": snapshot.departure_time,
            "traffic_model": snapshot.traffic_model,
            "distance_miles": snapshot.distance_miles,
            "duration_seconds": snapshot.duration_seconds,
            "static_duration_seconds": snapshot.static_duration_seconds,
            "congestion_ratio": snapshot.congestion_ratio,
            "traffic_distance_fractions": fractions,
            "speed_scale": speed_scale,
        },
        "n_draws": n_draws,
        "seed": seed,
        **result,
        "relative_to_fleet_normal_driver_kwh": normal_delta,
        "warnings": sorted(set(warnings)),
        "assumptions": {
            "traffic_speed_multipliers": dict(TRAFFIC_SPEED_MULTIPLIERS),
            "traffic_speed_multipliers_calibrated": False,
            "driver_classes": list(PROFILE_NAMES),
            "regen": 0.0,
            "profile_linear_real_data_correction_applied": False,
        },
    }


def predict_driver_route(
    *,
    driver_id: str,
    origin,
    destination,
    departure_time: str | None,
    gross_weight_lb: float,
    temperature_f: float,
    driver_profile: str | None = None,
    classifications: Mapping[str, DriverClassification | Mapping] | None = None,
    intermediates: Sequence | None = None,
    hvac_mode: str | float = "off",
    epto_kw: float = 5.0,
    n_draws: int = 200,
    seed: int = 42,
    energy_model: str = "model_f",
    model_f: Mapping | None = None,
    profile_linear_model: Mapping | None = None,
    correction: Mapping | None = None,
    api_key: str | None = None,
    session=None,
    fallback_snapshot: GoogleRouteSnapshot | Mapping | None = None,
    include_traffic_sensitivity: bool = False,
) -> dict:
    snapshot = fetch_google_route_snapshot(
        origin,
        destination,
        departure_time=departure_time,
        traffic_model="BEST_GUESS",
        intermediates=intermediates,
        api_key=api_key,
        session=session,
        fallback_snapshot=fallback_snapshot,
    )
    result = predict_driver_route_from_snapshot(
        snapshot,
        driver_id=driver_id,
        temperature_f=temperature_f,
        gross_weight_lb=gross_weight_lb,
        driver_profile=driver_profile,
        classifications=classifications,
        hvac_mode=hvac_mode,
        epto_kw=epto_kw,
        n_draws=n_draws,
        seed=seed,
        energy_model=energy_model,
        model_f=model_f,
        profile_linear_model=profile_linear_model,
        correction=correction,
    )
    if include_traffic_sensitivity:
        sensitivity = {}
        for index, traffic_model in enumerate(("OPTIMISTIC", "PESSIMISTIC"), start=1):
            alternative = fetch_google_route_snapshot(
                origin,
                destination,
                departure_time=departure_time,
                traffic_model=traffic_model,
                intermediates=intermediates,
                api_key=api_key,
                session=session,
                fallback_snapshot=snapshot,
            )
            predicted = predict_driver_route_from_snapshot(
                alternative,
                driver_id=driver_id,
                temperature_f=temperature_f,
                gross_weight_lb=gross_weight_lb,
                driver_profile=driver_profile,
                classifications=classifications,
                hvac_mode=hvac_mode,
                epto_kw=epto_kw,
                n_draws=n_draws,
                seed=seed + index,
                energy_model=energy_model,
                model_f=model_f,
                profile_linear_model=profile_linear_model,
                correction=correction,
                include_fleet_normal_comparison=False,
            )
            sensitivity[traffic_model.lower()] = {
                "duration_seconds": predicted["route"]["duration_seconds"],
                "energy_kwh": predicted["energy_kwh"],
                "kwh_per_mile": predicted["kwh_per_mile"],
            }
        result["traffic_sensitivity"] = sensitivity
    return result


__all__ = [
    "DRIVER_ROUTE_VERSION",
    "ENERGY_MODELS",
    "TRAFFIC_SPEED_MULTIPLIERS",
    "generate_traffic_aware_trace",
    "predict_driver_route",
    "predict_driver_route_from_snapshot",
]
