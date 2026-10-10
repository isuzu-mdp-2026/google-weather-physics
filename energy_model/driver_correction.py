"""Small-data calibration layer for Model F propulsion predictions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .driver_history import HistoricalTrip
from .model_f import (
    load_model_f,
    predict_from_trace,
    resolve_hvac_kw,
)


CORRECTION_VERSION = "model_f_real_data_correction_v1"
CORRECTION_FEATURES = (
    "model_f_propulsion_kwh_per_mile",
    "pke_mps2",
    "idle_fraction",
    "average_speed_mph",
    "congestion_ratio",
    "traffic_jam_fraction",
    "temperature_delta_f",
    "gross_weight_klb",
)


@dataclass(frozen=True)
class CorrectionRecord:
    trip_id: str
    driver_id: str
    route_id: str
    route_class: str
    traffic_level: str
    driver_profile: str
    actual_total_kwh: float
    actual_propulsion_kwh: float
    model_f_propulsion_kwh: float
    auxiliary_kwh: float
    model_f_propulsion_kwh_per_mile: float
    pke_mps2: float
    idle_fraction: float
    average_speed_mph: float
    congestion_ratio: float
    traffic_jam_fraction: float
    temperature_delta_f: float
    gross_weight_klb: float
    warnings: tuple[str, ...] = ()

    def feature_vector(self) -> np.ndarray:
        return np.asarray([getattr(self, name) for name in CORRECTION_FEATURES], dtype=float)


def identity_correction_artifact() -> dict:
    return {
        "correction_version": CORRECTION_VERSION,
        "status": "experimental",
        "selected_model": "global_scale",
        "global_scale": 1.0,
        "feature_names": list(CORRECTION_FEATURES),
        "training_trip_count": 0,
        "training_route_count": 0,
        "ridge": None,
        "tiny_nn": None,
        "correction_log_bounds": [-0.7, 0.7],
        "warnings": ["correction_untrained"],
    }


def _elevations_for_trip(trip: HistoricalTrip) -> tuple[np.ndarray, list[str]]:
    warnings = []
    if trip.elevations_ft:
        elevations = np.asarray(trip.elevations_ft, dtype=float)
        if len(elevations) != len(trip.timestamps_seconds):
            raise ValueError(f"trip {trip.trip_id}: elevations must match trace length")
        return elevations, warnings
    samples = () if trip.traffic_snapshot is None else trip.traffic_snapshot.elevation_samples_ft
    if len(samples) >= 2:
        timestamps = np.asarray(trip.timestamps_seconds, dtype=float)
        speeds = np.asarray(trip.speeds_mph, dtype=float)
        distance = np.concatenate(
            [[0.0], np.cumsum(0.5 * (speeds[:-1] + speeds[1:]) * np.diff(timestamps) / 3600.0)]
        )
        fraction = distance / max(float(distance[-1]), 1e-9)
        elevations = np.interp(fraction, np.linspace(0.0, 1.0, len(samples)), samples)
        warnings.append("elevation_from_route_snapshot")
        return elevations, warnings
    warnings.append("elevation_unavailable")
    return np.zeros(len(trip.timestamps_seconds), dtype=float), warnings


def _traffic_level(congestion_ratio: float) -> str:
    if congestion_ratio < 1.10:
        return "free_flow"
    if congestion_ratio < 1.35:
        return "moderate"
    return "congested"


def make_correction_record(
    trip: HistoricalTrip | Mapping,
    *,
    driver_profile: str = "normal",
    model_f: Mapping | None = None,
) -> CorrectionRecord:
    trip = trip if isinstance(trip, HistoricalTrip) else HistoricalTrip.from_dict(trip)
    if trip.actual_battery_kwh is None or not math.isfinite(trip.actual_battery_kwh):
        raise ValueError(f"trip {trip.trip_id}: actual_battery_kwh is required")
    elevations, warnings = _elevations_for_trip(trip)
    model = load_model_f() if model_f is None else dict(model_f)
    prediction = predict_from_trace(
        trip.timestamps_seconds,
        trip.speeds_mph,
        elevations,
        trip.temperature_f,
        trip.gross_weight_lb,
        hvac_mode=trip.hvac_mode,
        base_aux_kw=trip.base_aux_kw,
        epto_kw=trip.epto_kw,
        model=model,
    )
    duration_hours = (
        float(trip.timestamps_seconds[-1]) - float(trip.timestamps_seconds[0])
    ) / 3600.0
    hvac_kw = resolve_hvac_kw(trip.hvac_mode, model.get("hvac_modes"))
    auxiliary = (trip.base_aux_kw + trip.epto_kw + hvac_kw) * duration_hours
    actual_propulsion = float(trip.actual_battery_kwh) - auxiliary
    if actual_propulsion <= 0:
        raise ValueError(
            f"trip {trip.trip_id}: actual propulsion is non-positive after subtracting auxiliaries"
        )
    physics_propulsion = float(prediction["components_kwh"]["propulsion"])
    distance = float(prediction["behavior_metrics"]["distance_miles"])
    if physics_propulsion <= 0 or distance <= 0:
        raise ValueError(f"trip {trip.trip_id}: Model F propulsion and distance must be positive")
    if trip.traffic_snapshot is None:
        congestion_ratio = 1.0
        jam_fraction = 0.0
        warnings.append("traffic_inferred")
    else:
        congestion_ratio = trip.traffic_snapshot.congestion_ratio
        jam_fraction = trip.traffic_snapshot.traffic_distance_fractions()["traffic_jam"]
        warnings.extend(trip.traffic_snapshot.warnings)
    metrics = prediction["behavior_metrics"]
    warnings.extend(prediction["warnings"])
    return CorrectionRecord(
        trip_id=trip.trip_id,
        driver_id=trip.driver_id,
        route_id=trip.route_id,
        route_class=trip.route_class,
        traffic_level=_traffic_level(congestion_ratio),
        driver_profile=driver_profile,
        actual_total_kwh=float(trip.actual_battery_kwh),
        actual_propulsion_kwh=actual_propulsion,
        model_f_propulsion_kwh=physics_propulsion,
        auxiliary_kwh=auxiliary,
        model_f_propulsion_kwh_per_mile=physics_propulsion / distance,
        pke_mps2=float(metrics["pke_mps2"]),
        idle_fraction=float(metrics["idle_fraction"]),
        average_speed_mph=float(metrics["average_speed_mph"]),
        congestion_ratio=float(congestion_ratio),
        traffic_jam_fraction=float(jam_fraction),
        temperature_delta_f=float(trip.temperature_f - 68.0),
        gross_weight_klb=float(trip.gross_weight_lb / 1000.0),
        warnings=tuple(sorted(set(warnings))),
    )


def _global_scale(records: Sequence[CorrectionRecord]) -> float:
    physics = np.asarray([record.model_f_propulsion_kwh for record in records], dtype=float)
    actual = np.asarray([record.actual_propulsion_kwh for record in records], dtype=float)
    denominator = float(physics @ physics)
    return max(1e-6, float(physics @ actual) / denominator) if denominator > 0 else 1.0


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    return {
        "mae_kwh": float(np.mean(np.abs(error))),
        "mape_percent": float(np.mean(np.abs(error) / np.maximum(actual, 1e-9)) * 100.0),
        "signed_bias_kwh": float(np.mean(error)),
    }


def _serialize_scaler(scaler) -> dict:
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}


def _fit_ridge(x: np.ndarray, target: np.ndarray, alpha: float = 10.0):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=alpha, solver="svd").fit(scaler.transform(x), target)
    return scaler, model


def _fit_tiny_nn(x: np.ndarray, target: np.ndarray, seed: int):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    model = MLPRegressor(
        hidden_layer_sizes=(4,),
        activation="tanh",
        solver="adam",
        alpha=1e-2,
        batch_size=min(16, len(x)),
        learning_rate_init=0.005,
        max_iter=1000,
        early_stopping=len(x) >= 25,
        validation_fraction=0.2,
        n_iter_no_change=20,
        random_state=seed,
    )
    model.fit(scaler.transform(x), target)
    return scaler, model


def _slice_bias_ok(records: Sequence[CorrectionRecord], actual: np.ndarray, predicted: np.ndarray) -> bool:
    for field in ("driver_profile", "route_class", "traffic_level"):
        values = sorted({getattr(record, field) for record in records})
        for value in values:
            indexes = np.asarray([i for i, record in enumerate(records) if getattr(record, field) == value])
            if len(indexes) < 3:
                continue
            mean_actual = float(np.mean(actual[indexes]))
            bias = float(np.mean(predicted[indexes] - actual[indexes]))
            if mean_actual > 0 and abs(bias) > 0.05 * mean_actual:
                return False
    return True


def fit_correction_model(
    records: Sequence[CorrectionRecord], *, seed: int = 42
) -> dict:
    records = list(records)
    if not records:
        return identity_correction_artifact()
    for record in records:
        if record.actual_propulsion_kwh <= 0 or record.model_f_propulsion_kwh <= 0:
            raise ValueError("correction records require positive actual and Model F propulsion")
    x = np.vstack([record.feature_vector() for record in records])
    actual = np.asarray([record.actual_propulsion_kwh for record in records], dtype=float)
    groups = np.asarray([record.route_id for record in records], dtype=object)
    unique_groups = np.unique(groups)
    scale = _global_scale(records)
    target = np.log(actual / (scale * np.asarray([r.model_f_propulsion_kwh for r in records])))

    warnings = []
    evaluation = {}
    selected = "global_scale"
    ridge_oof = np.full(len(records), np.nan)
    nn_oof = np.full(len(records), np.nan)
    can_compare = len(records) >= 15 and len(unique_groups) >= 3
    if can_compare:
        from sklearn.model_selection import GroupKFold

        folds = GroupKFold(n_splits=min(5, len(unique_groups)))
        for fold_index, (train, test) in enumerate(folds.split(x, groups=groups)):
            train_records = [records[index] for index in train]
            fold_scale = _global_scale(train_records)
            fold_physics_train = np.asarray(
                [records[index].model_f_propulsion_kwh for index in train]
            )
            fold_target = np.log(actual[train] / (fold_scale * fold_physics_train))
            ridge_scaler, ridge_model = _fit_ridge(x[train], fold_target)
            ridge_log = ridge_model.predict(ridge_scaler.transform(x[test]))
            fold_physics_test = np.asarray(
                [records[index].model_f_propulsion_kwh for index in test]
            )
            ridge_oof[test] = fold_scale * fold_physics_test * np.exp(np.clip(ridge_log, -0.7, 0.7))
            if len(train) >= 12:
                nn_scaler, nn_model = _fit_tiny_nn(x[train], fold_target, seed + fold_index)
                nn_log = nn_model.predict(nn_scaler.transform(x[test]))
                nn_oof[test] = fold_scale * fold_physics_test * np.exp(np.clip(nn_log, -0.7, 0.7))
        evaluation["ridge"] = _metrics(actual, ridge_oof)
        if np.all(np.isfinite(nn_oof)):
            evaluation["tiny_nn"] = _metrics(actual, nn_oof)
            improves = evaluation["tiny_nn"]["mae_kwh"] <= 0.95 * evaluation["ridge"]["mae_kwh"]
            if improves and _slice_bias_ok(records, actual, nn_oof):
                selected = "tiny_nn"
            else:
                selected = "ridge"
        else:
            selected = "ridge"
            warnings.append("tiny_nn_insufficient_fold_data")
    else:
        warnings.append("insufficient_grouped_data_for_residual_models")

    ridge_scaler, ridge_model = _fit_ridge(x, target)
    ridge_artifact = {
        "alpha": 10.0,
        "scaler": _serialize_scaler(ridge_scaler),
        "coefficients": ridge_model.coef_.tolist(),
        "intercept": float(ridge_model.intercept_),
    }
    tiny_nn_artifact = None
    if len(records) >= 12:
        nn_scaler, nn_model = _fit_tiny_nn(x, target, seed)
        tiny_nn_artifact = {
            "architecture": [len(CORRECTION_FEATURES), 4, 1],
            "activation": "tanh",
            "alpha": 1e-2,
            "scaler": _serialize_scaler(nn_scaler),
            "weights": [value.tolist() for value in nn_model.coefs_],
            "biases": [value.tolist() for value in nn_model.intercepts_],
            "iterations": int(nn_model.n_iter_),
        }
    status = "experimental" if len(records) < 200 else "candidate"
    return {
        "correction_version": CORRECTION_VERSION,
        "status": status,
        "selected_model": selected,
        "global_scale": float(scale),
        "feature_names": list(CORRECTION_FEATURES),
        "training_trip_count": len(records),
        "training_route_count": len(unique_groups),
        "ridge": ridge_artifact,
        "tiny_nn": tiny_nn_artifact,
        "correction_log_bounds": [-0.7, 0.7],
        "grouped_evaluation": evaluation,
        "route_groups_disjoint_in_cv": bool(can_compare),
        "warnings": warnings,
    }


def _scaled_features(features: Sequence[float], scaler: Mapping) -> np.ndarray:
    values = np.asarray(features, dtype=float)
    mean = np.asarray(scaler["mean"], dtype=float)
    scale = np.asarray(scaler["scale"], dtype=float)
    return (values - mean) / np.where(scale == 0, 1.0, scale)


def predict_corrected_propulsion(
    model_f_propulsion_kwh: float,
    features: Sequence[float] | Mapping[str, float],
    artifact: Mapping | None = None,
) -> dict:
    artifact = identity_correction_artifact() if artifact is None else dict(artifact)
    if artifact.get("correction_version") != CORRECTION_VERSION:
        raise ValueError("unsupported correction artifact version")
    if tuple(artifact.get("feature_names", ())) != CORRECTION_FEATURES:
        raise ValueError("correction feature schema mismatch")
    if isinstance(features, Mapping):
        vector = np.asarray([features[name] for name in CORRECTION_FEATURES], dtype=float)
    else:
        vector = np.asarray(features, dtype=float)
    if vector.shape != (len(CORRECTION_FEATURES),) or not np.all(np.isfinite(vector)):
        raise ValueError("correction features must be a finite 8-value vector")
    physics = float(model_f_propulsion_kwh)
    if not math.isfinite(physics) or physics < 0:
        raise ValueError("model_f_propulsion_kwh must be finite and nonnegative")
    selected = str(artifact.get("selected_model", "global_scale"))
    log_correction = 0.0
    if selected == "ridge" and artifact.get("ridge"):
        model = artifact["ridge"]
        scaled = _scaled_features(vector, model["scaler"])
        log_correction = float(np.dot(scaled, model["coefficients"]) + model["intercept"])
    elif selected == "tiny_nn" and artifact.get("tiny_nn"):
        model = artifact["tiny_nn"]
        hidden = np.tanh(
            _scaled_features(vector, model["scaler"]) @ np.asarray(model["weights"][0])
            + np.asarray(model["biases"][0])
        )
        log_correction = float(
            hidden @ np.asarray(model["weights"][1]) + np.asarray(model["biases"][1])
        )
    elif selected != "global_scale":
        raise ValueError(f"correction artifact is missing selected model {selected!r}")
    low, high = map(float, artifact.get("correction_log_bounds", [-0.7, 0.7]))
    bounded = float(np.clip(log_correction, low, high))
    multiplier = float(artifact.get("global_scale", 1.0)) * math.exp(bounded)
    return {
        "propulsion_kwh": max(0.0, physics * multiplier),
        "global_scale": float(artifact.get("global_scale", 1.0)),
        "raw_log_correction": log_correction,
        "bounded_log_correction": bounded,
        "total_multiplier": multiplier,
        "selected_model": selected,
        "status": artifact.get("status", "experimental"),
    }


def save_correction_artifact(path: str | Path, artifact: Mapping) -> None:
    Path(path).write_text(json.dumps(dict(artifact), indent=2, sort_keys=True), encoding="utf-8")


def load_correction_artifact(path: str | Path) -> dict:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if artifact.get("correction_version") != CORRECTION_VERSION:
        raise ValueError("unsupported correction artifact version")
    if tuple(artifact.get("feature_names", ())) != CORRECTION_FEATURES:
        raise ValueError("correction feature schema mismatch")
    return artifact


__all__ = [
    "CORRECTION_FEATURES",
    "CORRECTION_VERSION",
    "CorrectionRecord",
    "fit_correction_model",
    "identity_correction_artifact",
    "load_correction_artifact",
    "make_correction_record",
    "predict_corrected_propulsion",
    "save_correction_artifact",
]
