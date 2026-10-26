#!/usr/bin/env python3
"""Generate driver-aware synthetic data and fit Model F.

The default run creates 800 route groups, 4,800 unique propulsion traces and
19,200 HVAC evaluation rows.  All train/validation/test splitting is grouped
by route id to prevent paired driver realizations from leaking across splits.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import warnings

import numpy as np
from scipy.stats import qmc
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from energy_model.model_f import (
    DRIVER_PROFILES,
    FEATURE_NAMES,
    HVAC_MODES,
    MODEL_VERSION,
    PLAUSIBILITY_BAND_KWH_PER_MILE,
    DriverBehaviorParams,
    VehicleConfig,
    driver_profile_manifest,
    generate_route_events,
    sample_driver_behavior,
    simulate_trace_physics,
    synthesize_speed_trace,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = ROOT / "model_f_results.json"
DEFAULT_DATASET = ROOT / "analysis" / "results" / "model_f_synthetic_data.csv"
TRAINING_SEED = 20260928
SPLIT_SEED = 314159
ALPHAS = np.logspace(-6, 3, 19)


@dataclass(frozen=True)
class RouteTemplate:
    route_id: str
    route_class: str
    traffic_state: str
    distance_miles: float
    free_flow_speed_mph: float
    nominal_stops_per_mile: float
    gross_weight_lb: float
    temperature_f: float
    baseline_altitude_ft: float
    stop_positions_miles: np.ndarray
    stop_durations_seconds: np.ndarray
    elevation_positions_miles: np.ndarray
    elevation_values_ft: np.ndarray


ROUTE_RANGES = {
    "urban": {"distance": (1.0, 20.0), "speed": (15.0, 35.0), "stops": (0.4, 1.6)},
    "suburban": {"distance": (5.0, 60.0), "speed": (30.0, 50.0), "stops": (0.08, 0.55)},
    "highway": {"distance": (15.0, 180.0), "speed": (45.0, 62.0), "stops": (0.0, 0.08)},
    # Faster city roads with many lights (LA test trips: about 5 mi, 1.1 stops/mi).
    # Only added on request (``create_arterial_routes``), so the 800 default routes are unchanged.
    "arterial": {"distance": (2.0, 12.0), "speed": (30.0, 50.0), "stops": (0.8, 2.5)},
}
ARTERIAL_SEED = 20261022


def _scale(unit_value: float, limits: tuple[float, float]) -> float:
    return limits[0] + unit_value * (limits[1] - limits[0])


def _route_class_sequence(n_routes: int) -> list[str]:
    urban = int(round(n_routes * 0.40))
    suburban = int(round(n_routes * 0.35))
    highway = n_routes - urban - suburban
    return ["urban"] * urban + ["suburban"] * suburban + ["highway"] * highway


def _elevation_profile(
    distance_miles: float, baseline_altitude_ft: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    n_segments = max(2, int(math.ceil(distance_miles / 0.15)))
    positions = np.linspace(0.0, distance_miles, n_segments + 1)
    segment_ft = np.diff(positions) * 5280.0
    mean_grade = float(rng.uniform(-0.008, 0.008))
    grades = np.empty(n_segments, dtype=float)
    state = 0.0
    for i in range(n_segments):
        state = 0.82 * state + float(rng.normal(0.0, 0.0045))
        grades[i] = mean_grade + state
    max_abs = float(np.max(np.abs(grades)))
    if max_abs > 0.04:
        grades *= 0.04 / max_abs
    changes = grades * segment_ft
    elevations = baseline_altitude_ft + np.concatenate([[0.0], np.cumsum(changes)])
    return positions, elevations


def create_route_templates(n_routes: int = 800, seed: int = TRAINING_SEED) -> list[RouteTemplate]:
    if n_routes < 10:
        raise ValueError("n_routes must be at least 10")
    rng = np.random.default_rng(seed)
    classes = _route_class_sequence(n_routes)
    rng.shuffle(classes)
    return _build_routes(classes, rng, qmc.LatinHypercube(d=6, seed=seed).random(n_routes), 0)


def create_arterial_routes(
    n_routes: int, seed: int = ARTERIAL_SEED, first_index: int = 800
) -> list[RouteTemplate]:
    """Extra city-arterial routes, numbered after the default routes."""
    if n_routes <= 0:
        return []
    rng = np.random.default_rng(seed)
    lhs = qmc.LatinHypercube(d=6, seed=seed).random(n_routes)
    return _build_routes(["arterial"] * n_routes, rng, lhs, first_index)


def _build_routes(
    classes: Sequence[str], rng: np.random.Generator, lhs: np.ndarray, first_index: int
) -> list[RouteTemplate]:
    traffic_states = ("free_flow", "moderate", "congested")
    routes: list[RouteTemplate] = []
    for i, route_class in enumerate(classes):
        ranges = ROUTE_RANGES[route_class]
        distance = _scale(lhs[i, 0], ranges["distance"])
        speed = _scale(lhs[i, 1], ranges["speed"])
        stop_density = _scale(lhs[i, 2], ranges["stops"])
        weight = _scale(lhs[i, 3], (7616.0, 19500.0))
        temperature = _scale(lhs[i, 4], (5.0, 108.0))
        altitude = _scale(lhs[i, 5], (0.0, 1640.0))
        traffic = traffic_states[i % len(traffic_states)]
        route_rng = np.random.default_rng(int(rng.integers(0, np.iinfo(np.int32).max)))
        stops, dwells = generate_route_events(distance, stop_density, traffic, route_rng)
        elevation_positions, elevation_values = _elevation_profile(distance, altitude, route_rng)
        routes.append(RouteTemplate(
            route_id=f"route_{first_index + i:04d}",
            route_class=route_class,
            traffic_state=traffic,
            distance_miles=float(distance),
            free_flow_speed_mph=float(speed),
            nominal_stops_per_mile=float(stop_density),
            gross_weight_lb=float(weight),
            temperature_f=float(temperature),
            baseline_altitude_ft=float(altitude),
            stop_positions_miles=stops,
            stop_durations_seconds=dwells,
            elevation_positions_miles=elevation_positions,
            elevation_values_ft=elevation_values,
        ))
    return routes


def _mean_behavior(profile: str) -> DriverBehaviorParams:
    p = DRIVER_PROFILES[profile]
    return DriverBehaviorParams(
        speed_ratio=p.speed_ratio_mean,
        acceleration_mphps=p.acceleration_mphps_mean,
        deceleration_mphps=p.deceleration_mphps_mean,
        coast_lead_seconds=p.coast_lead_seconds_mean,
        speed_noise_mph=p.speed_noise_mph,
    )


def _simulate_route(
    route: RouteTemplate,
    behavior: DriverBehaviorParams,
    rng_seed: int,
    dt_seconds: float,
    vehicle: VehicleConfig,
    wobble: str = "leg",
):
    trace_rng = np.random.default_rng(rng_seed)
    timestamps, speeds, cumulative_distance = synthesize_speed_trace(
        route.distance_miles,
        route.free_flow_speed_mph,
        behavior,
        traffic_state=route.traffic_state,
        stop_positions_miles=route.stop_positions_miles,
        stop_durations_seconds=route.stop_durations_seconds,
        dt_seconds=dt_seconds,
        rng=trace_rng,
        wobble=wobble,
    )
    elevations = np.interp(
        cumulative_distance, route.elevation_positions_miles, route.elevation_values_ft
    )
    return simulate_trace_physics(
        timestamps,
        speeds,
        elevations,
        route.temperature_f,
        route.gross_weight_lb,
        hvac_mode="off",
        base_aux_kw=vehicle.base_aux_kw,
        epto_kw=vehicle.epto_kw,
        vehicle=vehicle,
    )


def generate_propulsion_records(
    routes: Sequence[RouteTemplate],
    realizations: int = 2,
    seed: int = TRAINING_SEED,
    dt_seconds: float = 1.0,
    vehicle: VehicleConfig | None = None,
    wobble: str = "leg",
) -> list[dict]:
    cfg = VehicleConfig() if vehicle is None else vehicle
    rng = np.random.default_rng(seed + 17)
    records: list[dict] = []
    for route in routes:
        for profile in DRIVER_PROFILES:
            for realization in range(realizations):
                behavior_seed = int(rng.integers(0, np.iinfo(np.int32).max))
                behavior_rng = np.random.default_rng(behavior_seed)
                behavior = sample_driver_behavior(profile, behavior_rng)
                trace_seed = int(rng.integers(0, np.iinfo(np.int32).max))
                sim = _simulate_route(route, behavior, trace_seed, dt_seconds, cfg, wobble)
                feature_values = asdict(sim.features)
                record = {
                    "route_id": route.route_id,
                    "realization_id": f"{profile}_{realization}",
                    "driver_profile": profile,
                    "behavior_seed": behavior_seed,
                    "trace_seed": trace_seed,
                    "route_class": route.route_class,
                    "traffic_state": route.traffic_state,
                    "planned_distance_miles": route.distance_miles,
                    "free_flow_speed_mph": route.free_flow_speed_mph,
                    "nominal_stops_per_mile": route.nominal_stops_per_mile,
                    "gross_weight_lb": route.gross_weight_lb,
                    "temperature_f": route.temperature_f,
                    "baseline_altitude_ft": route.baseline_altitude_ft,
                    **{f"behavior_{name}": value for name, value in asdict(behavior).items()},
                    **feature_values,
                    "physics_propulsion_kwh": sim.propulsion_kwh,
                    "base_aux_kwh": sim.base_aux_kwh,
                    "epto_kwh": sim.epto_kwh,
                    "hvac_kwh": 0.0,
                    "physics_total_kwh": sim.total_kwh,
                }
                records.append(record)
    return records


def split_route_ids(
    routes: Sequence[RouteTemplate] | Sequence[str], seed: int = SPLIT_SEED
) -> dict[str, list[str]]:
    ids = [route.route_id if isinstance(route, RouteTemplate) else str(route) for route in routes]
    unique = np.asarray(sorted(set(ids)), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_train = int(round(n * 0.70))
    n_validation = int(round(n * 0.15))
    return {
        "train": sorted(unique[:n_train].tolist()),
        "validation": sorted(unique[n_train:n_train + n_validation].tolist()),
        "test": sorted(unique[n_train + n_validation:].tolist()),
    }


def _select_records(records: Sequence[dict], route_ids: Iterable[str]) -> list[dict]:
    selected = set(route_ids)
    return [record for record in records if record["route_id"] in selected]


def _feature_matrix(records: Sequence[dict]) -> np.ndarray:
    return np.asarray([[float(record[name]) for name in FEATURE_NAMES] for record in records])


def _propulsion_target(records: Sequence[dict]) -> np.ndarray:
    return np.asarray([float(record["physics_propulsion_kwh"]) for record in records])


def _total_target(records: Sequence[dict], hvac_kw: float = 0.0) -> np.ndarray:
    return np.asarray([
        float(record["physics_propulsion_kwh"])
        + (10.0 + hvac_kw) * float(record["duration_seconds"]) / 3600.0
        for record in records
    ])


def _total_from_propulsion(records: Sequence[dict], propulsion: np.ndarray, hvac_kw: float = 0.0) -> np.ndarray:
    duration = np.asarray([float(record["duration_seconds"]) for record in records])
    return np.maximum(propulsion, 0.0) + (10.0 + hvac_kw) * duration / 3600.0


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    residual = y_true - y_pred
    absolute = np.abs(residual)
    mask = np.abs(y_true) > 0.5
    percentages = absolute[mask] / np.abs(y_true[mask]) * 100.0
    return {
        "n": int(len(y_true)),
        "mean_true": float(np.mean(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(np.mean(percentages)) if len(percentages) else float("nan"),
        "median_percentage_error": float(np.median(percentages)) if len(percentages) else float("nan"),
        "p90_absolute_error": float(np.percentile(absolute, 90)),
        "mean_signed_error": float(np.mean(y_pred - y_true)),
        "r2": float(r2_score(y_true, y_pred)),
        "negative_predictions": int(np.sum(y_pred < 0)),
    }


def _ridge(alpha: float) -> Ridge:
    return Ridge(
        alpha=float(alpha), fit_intercept=False, positive=True, solver="lbfgs", max_iter=10000, tol=1e-8
    )


def _fit_ridge_checked(model: Ridge, x: np.ndarray, y: np.ndarray) -> Ridge:
    """Fit positive Ridge while rejecting, rather than printing, numeric failures.

    SciPy's L-BFGS line search may briefly evaluate an overflowing trial point
    for very small candidate alphas.  Those internal trials are harmless when
    the converged coefficients and predictions are finite, which is checked
    explicitly here.
    """
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        model.fit(x, y)
    if not np.all(np.isfinite(model.coef_)):
        raise RuntimeError(f"non-finite Ridge coefficients at alpha={model.alpha}")
    return model


def choose_ridge_alpha(records: Sequence[dict]) -> tuple[float, list[dict]]:
    x = _feature_matrix(records)
    y = _propulsion_target(records)
    groups = np.asarray([record["route_id"] for record in records])
    scaler = StandardScaler(with_mean=False)
    x_scaled = scaler.fit_transform(x)
    folds = GroupKFold(n_splits=5)
    results = []
    for alpha in ALPHAS:
        fold_mse = []
        fold_mae = []
        for train_index, test_index in folds.split(x_scaled, y, groups):
            model = _fit_ridge_checked(
                _ridge(float(alpha)), x_scaled[train_index], y[train_index]
            )
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                pred = np.maximum(np.einsum("ij,j->i", x_scaled[test_index], model.coef_), 0.0)
            if not np.all(np.isfinite(pred)):
                raise RuntimeError(f"non-finite Ridge predictions at alpha={alpha}")
            fold_mse.append(mean_squared_error(y[test_index], pred))
            fold_mae.append(mean_absolute_error(y[test_index], pred))
        results.append({
            "alpha": float(alpha),
            "mse_mean": float(np.mean(fold_mse)),
            "mse_std": float(np.std(fold_mse, ddof=1)),
            "mae_mean": float(np.mean(fold_mae)),
            "mae_std": float(np.std(fold_mae, ddof=1)),
        })
    best = min(results, key=lambda row: row["mse_mean"])
    threshold = best["mse_mean"] + best["mse_std"] / math.sqrt(5)
    eligible = [row for row in results if row["mse_mean"] <= threshold]
    selected = max(eligible, key=lambda row: row["alpha"])
    return float(selected["alpha"]), results


def fit_model_f(records: Sequence[dict], alpha: float) -> tuple[StandardScaler, Ridge, dict[str, float]]:
    x = _feature_matrix(records)
    y = _propulsion_target(records)
    scaler = StandardScaler(with_mean=False)
    x_scaled = scaler.fit_transform(x)
    model = _fit_ridge_checked(_ridge(alpha), x_scaled, y)
    original_coefficients = model.coef_ / scaler.scale_
    return scaler, model, {
        name: float(value) for name, value in zip(FEATURE_NAMES, original_coefficients)
    }


def predict_model_f_propulsion(records: Sequence[dict], coefficients: Mapping[str, float]) -> np.ndarray:
    x = _feature_matrix(records)
    beta = np.asarray([float(coefficients[name]) for name in FEATURE_NAMES])
    return np.maximum(np.einsum("ij,j->i", x, beta), 0.0)


def _average_speed_matrix(records: Sequence[dict]) -> np.ndarray:
    rows = []
    for record in records:
        d = float(record["distance_miles"])
        v = float(record["average_speed_mph"])
        temp = float(record["temperature_f"])
        weight = float(record["gross_weight_lb"])
        dh = float(record["net_elevation_ft"])
        altitude = float(record["baseline_altitude_ft"])
        grade = dh / d
        rows.append([
            d,
            v * d,
            temp * d,
            weight * d,
            dh * d,
            v**2 * d,
            weight * grade * d,
            v * grade * d,
            v**2 * temp * d,
            v**2 * altitude * d,
        ])
    return np.asarray(rows, dtype=float)


def fit_average_speed_baseline(records: Sequence[dict]):
    x = _average_speed_matrix(records)
    y = _total_target(records)
    scaler = StandardScaler(with_mean=False)
    x_scaled = scaler.fit_transform(x)
    model = LinearRegression(fit_intercept=False)
    model.fit(x_scaled, y)
    return scaler, model


def _predict_average_speed(records: Sequence[dict], scaler, model) -> np.ndarray:
    x_scaled = scaler.transform(_average_speed_matrix(records))
    return np.einsum("ij,j->i", x_scaled, model.coef_) + float(model.intercept_)


def fit_positive_ols(records: Sequence[dict]) -> dict[str, float]:
    model = LinearRegression(fit_intercept=False, positive=True)
    model.fit(_feature_matrix(records), _propulsion_target(records))
    return {name: float(value) for name, value in zip(FEATURE_NAMES, model.coef_)}


def _sliced_metrics(records: Sequence[dict], predictions: np.ndarray) -> dict:
    result: dict[str, dict] = {}
    y = _total_target(records)
    result["overall"] = _metrics(y, predictions)
    for field in ("route_class", "driver_profile"):
        result[field] = {}
        for value in sorted({record[field] for record in records}):
            mask = np.asarray([record[field] == value for record in records])
            result[field][value] = _metrics(y[mask], predictions[mask])
    result["hvac_mode"] = {}
    propulsion = predictions - 10.0 * np.asarray([record["duration_seconds"] for record in records]) / 3600.0
    for mode, hvac_kw in HVAC_MODES.items():
        truth = _total_target(records, hvac_kw)
        pred = _total_from_propulsion(records, propulsion, hvac_kw)
        result["hvac_mode"][mode] = _metrics(truth, pred)
    return result


def bootstrap_coefficients(
    records: Sequence[dict], alpha: float, n_bootstrap: int = 200, seed: int = TRAINING_SEED
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed + 91)
    route_ids = np.asarray(sorted({record["route_id"] for record in records}), dtype=object)
    by_route = {route_id: [r for r in records if r["route_id"] == route_id] for route_id in route_ids}
    samples = []
    for _ in range(n_bootstrap):
        selected = rng.choice(route_ids, size=len(route_ids), replace=True)
        bootstrap_records = []
        for occurrence, route_id in enumerate(selected):
            for record in by_route[str(route_id)]:
                copied = dict(record)
                copied["route_id"] = f"{route_id}_boot_{occurrence}"
                bootstrap_records.append(copied)
        _, _, coefficients = fit_model_f(bootstrap_records, alpha)
        samples.append([coefficients[name] for name in FEATURE_NAMES])
    array = np.asarray(samples)
    return {
        name: {
            "median": float(np.percentile(array[:, i], 50)),
            "p2_5": float(np.percentile(array[:, i], 2.5)),
            "p97_5": float(np.percentile(array[:, i], 97.5)),
        }
        for i, name in enumerate(FEATURE_NAMES)
    }


def convergence_check(
    routes: Sequence[RouteTemplate], vehicle: VehicleConfig, fraction: float = 0.10
) -> dict:
    count = max(1, int(round(len(routes) * fraction)))
    selected = routes[:count]
    energy_rel = []
    pke_rel = []
    for index, route in enumerate(selected):
        behavior = _mean_behavior("normal")
        seed = 800_000 + index
        results = {
            dt: _simulate_route(route, behavior, seed, dt, vehicle) for dt in (0.5, 1.0, 2.0)
        }
        reference = results[0.5]
        one = results[1.0]
        energy_rel.append(abs(one.total_kwh - reference.total_kwh) / max(reference.total_kwh, 1e-9))
        pke_rel.append(
            abs(one.features.pke_mps2 - reference.features.pke_mps2)
            / max(reference.features.pke_mps2, 1e-9)
        )
    max_energy = float(np.max(energy_rel))
    max_pke = float(np.max(pke_rel))
    return {
        "n_routes": count,
        "reference_dt_seconds": 0.5,
        "selected_dt_seconds": 1.0,
        "comparison_dt_seconds": 2.0,
        "energy_relative_error_mean": float(np.mean(energy_rel)),
        "energy_relative_error_max": max_energy,
        "pke_relative_error_mean": float(np.mean(pke_rel)),
        "pke_relative_error_max": max_pke,
        "energy_threshold": 0.005,
        "pke_threshold": 0.02,
        "pass": bool(max_energy < 0.005 and max_pke < 0.02),
    }


def plausibility_checks(
    coefficients: Mapping[str, float], vehicle: VehicleConfig
) -> dict:
    values = []
    behavior = _mean_behavior("normal")
    for speed in (22.0, 31.0, 37.0, 47.0, 55.0):
        for weight in (7616.0, 11000.0, 14300.0, 16500.0, 19500.0):
            for temperature in (14.0, 32.0, 50.0, 68.0, 95.0):
                route = RouteTemplate(
                    route_id="plausibility",
                    route_class="suburban",
                    traffic_state="free_flow",
                    distance_miles=50.0,
                    free_flow_speed_mph=speed,
                    nominal_stops_per_mile=0.0,
                    gross_weight_lb=weight,
                    temperature_f=temperature,
                    baseline_altitude_ft=300.0,
                    stop_positions_miles=np.empty(0),
                    stop_durations_seconds=np.empty(0),
                    elevation_positions_miles=np.asarray([0.0, 50.0]),
                    elevation_values_ft=np.asarray([300.0, 300.0]),
                )
                sim = _simulate_route(route, behavior, 12345, 1.0, vehicle)
                record = {**asdict(sim.features)}
                prop = float(predict_model_f_propulsion([record], coefficients)[0])
                total = prop + sim.base_aux_kwh + sim.epto_kwh
                values.append(total / 50.0)
    low, high = PLAUSIBILITY_BAND_KWH_PER_MILE
    median = float(np.median(values))
    return {
        "role": "sanity check only; not used in the training loss",
        "reference_band_kwh_per_mile": [low, high],
        "normal_flat_hvac_off_sweep": {
            "n": len(values),
            "mean": float(np.mean(values)),
            "median": median,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "median_in_band": bool(low <= median <= high),
        },
        "anaheim_anchor": {
            "distance_miles": 37.0,
            "observed_energy_kwh": 33.8,
            "observed_kwh_per_mile": 33.8 / 37.0,
            "role": "plausibility anchor, not a validation row; route covariates are unavailable",
        },
    }


def _all_scenario_distribution(records: Sequence[dict]) -> dict:
    values = []
    for record in records:
        duration_h = float(record["duration_seconds"]) / 3600.0
        for hvac_kw in HVAC_MODES.values():
            total = float(record["physics_propulsion_kwh"]) + (10.0 + hvac_kw) * duration_h
            values.append(total / float(record["distance_miles"]))
    return {
        "n": len(values),
        "mean_kwh_per_mile": float(np.mean(values)),
        "p10_kwh_per_mile": float(np.percentile(values, 10)),
        "p50_kwh_per_mile": float(np.percentile(values, 50)),
        "p90_kwh_per_mile": float(np.percentile(values, 90)),
        "min_kwh_per_mile": float(np.min(values)),
        "max_kwh_per_mile": float(np.max(values)),
    }


def _training_domain(records: Sequence[dict]) -> dict[str, list[float]]:
    names = (
        "distance_miles",
        "free_flow_speed_mph",
        "average_speed_mph",
        "temperature_f",
        "gross_weight_lb",
        "baseline_altitude_ft",
    )
    return {
        name: [float(min(record[name] for record in records)), float(max(record[name] for record in records))]
        for name in names
    }


def write_dataset(records: Sequence[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in records:
        duration_h = float(record["duration_seconds"]) / 3600.0
        for mode, hvac_kw in HVAC_MODES.items():
            row = dict(record)
            row["hvac_mode"] = mode
            row["hvac_kw"] = hvac_kw
            row["hvac_kwh"] = hvac_kw * duration_h
            row["physics_total_kwh"] = (
                float(record["physics_propulsion_kwh"])
                + float(record["base_aux_kwh"])
                + float(record["epto_kwh"])
                + row["hvac_kwh"]
            )
            rows.append(row)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def train(
    n_routes: int = 800,
    realizations: int = 2,
    n_bootstrap: int = 200,
    seed: int = TRAINING_SEED,
    artifact_path: Path = DEFAULT_ARTIFACT,
    dataset_path: Path = DEFAULT_DATASET,
) -> dict:
    vehicle = VehicleConfig()
    routes = create_route_templates(n_routes, seed)
    convergence = convergence_check(routes, vehicle)
    records = generate_propulsion_records(routes, realizations, seed, 1.0, vehicle)
    splits = split_route_ids(routes)
    train_records = _select_records(records, splits["train"])
    validation_records = _select_records(records, splits["validation"])
    test_records = _select_records(records, splits["test"])

    alpha, cv_results = choose_ridge_alpha(train_records)
    _, _, train_coefficients = fit_model_f(train_records, alpha)
    validation_prop = predict_model_f_propulsion(validation_records, train_coefficients)
    validation_pred = _total_from_propulsion(validation_records, validation_prop)
    validation_metrics = _sliced_metrics(validation_records, validation_pred)

    fit_records = train_records + validation_records
    scaler, model, coefficients = fit_model_f(fit_records, alpha)
    train_prop = predict_model_f_propulsion(fit_records, coefficients)
    test_prop = predict_model_f_propulsion(test_records, coefficients)
    train_pred = _total_from_propulsion(fit_records, train_prop)
    test_pred = _total_from_propulsion(test_records, test_prop)
    train_metrics = _sliced_metrics(fit_records, train_pred)
    test_metrics = _sliced_metrics(test_records, test_pred)

    baseline_scaler, baseline_model = fit_average_speed_baseline(fit_records)
    baseline_test_pred = _predict_average_speed(test_records, baseline_scaler, baseline_model)
    baseline_test_metrics = _sliced_metrics(test_records, baseline_test_pred)
    ols_coefficients = fit_positive_ols(fit_records)
    ols_prop = predict_model_f_propulsion(test_records, ols_coefficients)
    ols_test_pred = _total_from_propulsion(test_records, ols_prop)
    ols_metrics = _sliced_metrics(test_records, ols_test_pred)

    bootstrap = bootstrap_coefficients(fit_records, alpha, n_bootstrap, seed)
    plausibility = plausibility_checks(coefficients, vehicle)
    plausibility["all_generated_scenarios"] = _all_scenario_distribution(records)

    route_to_split = {
        route_id: split_name for split_name, route_ids in splits.items() for route_id in route_ids
    }
    for record in records:
        record["split"] = route_to_split[record["route_id"]]

    overall = test_metrics["overall"]
    baseline_overall = baseline_test_metrics["overall"]
    urban = test_metrics["route_class"]["urban"]
    baseline_urban = baseline_test_metrics["route_class"]["urban"]
    mape_gap = abs(float(train_metrics["overall"]["mape"]) - float(overall["mape"]))
    slice_bias_ok = True
    for section in (test_metrics["route_class"], test_metrics["driver_profile"], test_metrics["hvac_mode"]):
        for metric in section.values():
            if abs(float(metric["mean_signed_error"])) > 0.05 * max(1e-9, float(metric["mean_true"])):
                slice_bias_ok = False
    acceptance = {
        "overall_mae_better_than_average_speed_baseline": bool(overall["mae"] < baseline_overall["mae"]),
        "urban_mae_better_than_average_speed_baseline": bool(urban["mae"] < baseline_urban["mae"]),
        "train_test_mape_gap_percentage_points": mape_gap,
        "train_test_mape_gap_at_most_2pp": bool(mape_gap <= 2.0),
        "slice_signed_bias_within_5pct": bool(slice_bias_ok),
        "negative_total_predictions": int(overall["negative_predictions"]),
        "convergence_pass": bool(convergence["pass"]),
    }
    acceptance["recommended"] = bool(
        all(value for key, value in acceptance.items()
            if key not in {"train_test_mape_gap_percentage_points", "negative_total_predictions"})
        and acceptance["negative_total_predictions"] == 0
    )

    dataset_rows = write_dataset(records, dataset_path)
    try:
        dataset_label = str(dataset_path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        dataset_label = str(dataset_path)
    artifact = {
        "model_version": MODEL_VERSION,
        "status": "recommended" if acceptance["recommended"] else "experimental",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "public_units": {
            "distance": "miles", "speed": "mph", "temperature": "degF",
            "weight": "lb", "elevation": "ft", "energy": "kWh",
            "energy_rate": "kWh/mile",
        },
        "internal_physics_units": "SI",
        "feature_names": list(FEATURE_NAMES),
        "coefficients": coefficients,
        "scaled_coefficients": {
            name: float(value) for name, value in zip(FEATURE_NAMES, model.coef_)
        },
        "feature_scales": {
            name: float(value) for name, value in zip(FEATURE_NAMES, scaler.scale_)
        },
        "ridge_alpha": alpha,
        "vehicle_config": asdict(vehicle),
        "regen_efficiency": 0.0,
        "hvac_modes": HVAC_MODES,
        "driver_profiles": driver_profile_manifest(),
        "plausibility_band_kwh_per_mile": list(PLAUSIBILITY_BAND_KWH_PER_MILE),
        "training_domain": _training_domain(records),
        "data_generation": {
            "seed": seed,
            "dt_seconds": 1.0,
            "n_routes": n_routes,
            "realizations_per_profile": realizations,
            "unique_propulsion_rows": len(records),
            "hvac_evaluation_rows": dataset_rows,
            "route_class_counts": {
                name: sum(route.route_class == name for route in routes) for name in ROUTE_RANGES
            },
            "split_route_counts": {name: len(ids) for name, ids in splits.items()},
            "dataset": dataset_label,
            "hvac_rows_excluded_from_propulsion_fit": True,
        },
        "convergence": convergence,
        "cross_validation": {
            "method": "5-fold GroupKFold(route_id) with one-standard-error selection",
            "alpha_results": cv_results,
        },
        "validation_metrics": validation_metrics,
        "train_plus_validation_metrics": train_metrics,
        "test_metrics": test_metrics,
        "baselines": {
            "average_speed_regression_regen0": baseline_test_metrics,
            "positive_ols_physical_features": {
                "coefficients": ols_coefficients,
                "test_metrics": ols_metrics,
            },
        },
        "coefficient_bootstrap_95pct": bootstrap,
        "plausibility_checks": plausibility,
        "acceptance": acceptance,
        "assumptions": [
            "No real Isuzu driver-level energy data are used.",
            "Driver and HVAC presets are simulation scenarios, not measured driver statistics.",
            "Positive tractive work and the synthetic label use the same interval-level no-regeneration physics; near-zero synthetic error is an implementation consistency check, not external validation.",
            "The shared propulsion coefficient calibrates positive wheel work to battery energy and is expected to equal inverse drivetrain efficiency under the synthetic assumptions.",
            "The 0.85-1.30 kWh/mile band is a sanity check and is not in the loss function.",
            "Monte Carlo intervals represent behavior/trace variation, not total real-world uncertainty.",
        ],
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with open(artifact_path, "w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=int, default=800)
    parser.add_argument("--realizations", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=TRAINING_SEED)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--quick", action="store_true", help="40 routes, 1 realization, 10 bootstraps")
    args = parser.parse_args()
    if args.quick:
        args.routes = 40
        args.realizations = 1
        args.bootstrap = 10
    artifact = train(
        n_routes=args.routes,
        realizations=args.realizations,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
        artifact_path=args.artifact,
        dataset_path=args.dataset,
    )
    print(json.dumps({
        "artifact": str(args.artifact),
        "status": artifact["status"],
        "ridge_alpha": artifact["ridge_alpha"],
        "test_metrics": artifact["test_metrics"]["overall"],
        "acceptance": artifact["acceptance"],
    }, indent=2))


if __name__ == "__main__":
    main()
