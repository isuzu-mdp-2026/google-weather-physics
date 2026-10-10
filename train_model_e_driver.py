#!/usr/bin/env python3
"""Fit Model E-Driver and compare it with Model F on identical route groups.

The script regenerates the deterministic Model F synthetic traces so that the
new exact v_aero^2 route summary is available.  HVAC variants are never used
as extra propulsion observations.  Both models are evaluated against the same
no-regeneration physics labels on the same held-out route ids.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Mapping, Sequence
import warnings

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from energy_model.model_e_driver import (
    FEATURE_NAMES,
    MODEL_VERSION,
    REFERENCE_TEMPERATURE_F,
    feature_values,
)
from energy_model.model_f import (
    HVAC_MODES,
    PLAUSIBILITY_BAND_KWH_PER_MILE,
    VehicleConfig,
    load_model_f,
)
from train_driver_model import (
    ALPHAS,
    SPLIT_SEED,
    TRAINING_SEED,
    _predict_average_speed,
    _select_records,
    create_route_templates,
    fit_average_speed_baseline,
    generate_propulsion_records,
    predict_model_f_propulsion,
    split_route_ids,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = ROOT / "model_e_driver_results.json"
DEFAULT_COMPARISON_CSV = ROOT / "analysis" / "results" / "model_e_driver_vs_f_test.csv"


def _record_feature_values(record: Mapping) -> dict[str, float]:
    # model_e_driver.feature_values intentionally uses only this subset of the
    # TraceFeatures schema.  A namespace keeps training and inference formulas
    # in one implementation without reconstructing unrelated diagnostics.
    trace = SimpleNamespace(**record)
    return feature_values(
        trace,
        float(record["temperature_f"]),
        float(record["gross_weight_lb"]),
        float(record["baseline_altitude_ft"]),
    )


def feature_matrix(records: Sequence[Mapping]) -> np.ndarray:
    rows = []
    for record in records:
        values = _record_feature_values(record)
        rows.append([values[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=float)


def propulsion_target(records: Sequence[Mapping]) -> np.ndarray:
    return np.asarray([float(record["physics_propulsion_kwh"]) for record in records])


def total_target(records: Sequence[Mapping], hvac_kw: float = 0.0) -> np.ndarray:
    return np.asarray([
        float(record["physics_propulsion_kwh"])
        + (10.0 + hvac_kw) * float(record["duration_seconds"]) / 3600.0
        for record in records
    ])


def total_from_propulsion(
    records: Sequence[Mapping], propulsion: np.ndarray, hvac_kw: float = 0.0
) -> np.ndarray:
    duration_h = np.asarray([float(record["duration_seconds"]) for record in records]) / 3600.0
    return np.maximum(propulsion, 0.0) + (10.0 + hvac_kw) * duration_h


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    residual = y_pred - y_true
    absolute = np.abs(residual)
    percentage_mask = np.abs(y_true) > 0.5
    percentage = absolute[percentage_mask] / np.abs(y_true[percentage_mask]) * 100.0
    return {
        "n": int(len(y_true)),
        "mean_true": float(np.mean(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(np.mean(percentage)) if len(percentage) else float("nan"),
        "median_percentage_error": float(np.median(percentage)) if len(percentage) else float("nan"),
        "p90_absolute_error": float(np.percentile(absolute, 90)),
        "mean_signed_error": float(np.mean(residual)),
        "r2": float(r2_score(y_true, y_pred)),
        "negative_predictions": int(np.sum(y_pred < 0)),
    }


def sliced_metrics(records: Sequence[Mapping], propulsion: np.ndarray) -> dict:
    prediction = total_from_propulsion(records, propulsion)
    truth = total_target(records)
    result: dict[str, dict] = {"overall": metrics(truth, prediction)}
    for field in ("route_class", "driver_profile"):
        result[field] = {}
        for value in sorted({str(record[field]) for record in records}):
            mask = np.asarray([record[field] == value for record in records])
            result[field][value] = metrics(truth[mask], prediction[mask])
    result["hvac_mode"] = {}
    for mode, hvac_kw in HVAC_MODES.items():
        result["hvac_mode"][mode] = metrics(
            total_target(records, hvac_kw),
            total_from_propulsion(records, propulsion, hvac_kw),
        )
    return result


def _fit(records: Sequence[Mapping], alpha: float) -> tuple[StandardScaler, Ridge, dict[str, float]]:
    x = feature_matrix(records)
    y = propulsion_target(records)
    scaler = StandardScaler(with_mean=False)
    x_scaled = scaler.fit_transform(x)
    # SVD is deterministic and stable for the deliberately correlated Model E
    # polynomial terms (for example v_aero^2 and v_aero^2 * temperature).
    model = Ridge(alpha=float(alpha), fit_intercept=False, solver="svd")
    _fit_ridge_checked(model, x_scaled, y)
    coefficients = model.coef_ / scaler.scale_
    return scaler, model, {
        name: float(value) for name, value in zip(FEATURE_NAMES, coefficients)
    }


def _fit_ridge_checked(model: Ridge, x: np.ndarray, y: np.ndarray) -> Ridge:
    """Fit Ridge while validating results after known BLAS warning noise.

    The NumPy/BLAS build used by this project emits spurious matmul overflow
    warnings for sufficiently long, finite vectors.  We suppress those local
    warnings only, then reject any genuinely non-finite fitted coefficient.
    """
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        model.fit(x, y)
    if not np.all(np.isfinite(model.coef_)):
        raise RuntimeError(f"non-finite Ridge coefficients at alpha={model.alpha}")
    return model


def predict_raw(records: Sequence[Mapping], coefficients: Mapping[str, float]) -> np.ndarray:
    beta = np.asarray([float(coefficients[name]) for name in FEATURE_NAMES])
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        prediction = feature_matrix(records) @ beta
    if not np.all(np.isfinite(prediction)):
        raise RuntimeError("non-finite Model E-Driver predictions")
    return prediction


def choose_alpha(records: Sequence[Mapping]) -> tuple[float, list[dict]]:
    x = feature_matrix(records)
    y = propulsion_target(records)
    groups = np.asarray([record["route_id"] for record in records])
    folds = GroupKFold(n_splits=5)
    results = []
    for alpha in ALPHAS:
        fold_mse = []
        fold_mae = []
        for train_index, test_index in folds.split(x, y, groups):
            scaler = StandardScaler(with_mean=False)
            x_train = scaler.fit_transform(x[train_index])
            x_test = scaler.transform(x[test_index])
            model = Ridge(alpha=float(alpha), fit_intercept=False, solver="svd")
            _fit_ridge_checked(model, x_train, y[train_index])
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                raw = model.predict(x_test)
            if not np.all(np.isfinite(raw)):
                raise RuntimeError(f"non-finite Ridge predictions at alpha={alpha}")
            prediction = np.maximum(raw, 0.0)
            fold_mse.append(mean_squared_error(y[test_index], prediction))
            fold_mae.append(mean_absolute_error(y[test_index], prediction))
        results.append({
            "alpha": float(alpha),
            "mse_mean": float(np.mean(fold_mse)),
            "mse_std": float(np.std(fold_mse, ddof=1)),
            "mae_mean": float(np.mean(fold_mae)),
            "mae_std": float(np.std(fold_mae, ddof=1)),
        })
    best = min(results, key=lambda row: row["mse_mean"])
    one_se_threshold = best["mse_mean"] + best["mse_std"] / math.sqrt(5)
    selected = max(
        (row for row in results if row["mse_mean"] <= one_se_threshold),
        key=lambda row: row["alpha"],
    )
    return float(selected["alpha"]), results


def bootstrap_coefficients(
    records: Sequence[Mapping],
    alpha: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed + 404)
    route_ids = np.asarray(sorted({record["route_id"] for record in records}), dtype=object)
    by_route = {
        route_id: [record for record in records if record["route_id"] == route_id]
        for route_id in route_ids
    }
    samples = []
    for _ in range(n_bootstrap):
        selected = rng.choice(route_ids, size=len(route_ids), replace=True)
        sample = []
        for occurrence, route_id in enumerate(selected):
            for record in by_route[str(route_id)]:
                copied = dict(record)
                copied["route_id"] = f"{route_id}_bootstrap_{occurrence}"
                sample.append(copied)
        _, _, coefficients = _fit(sample, alpha)
        samples.append([coefficients[name] for name in FEATURE_NAMES])
    array = np.asarray(samples)
    return {
        name: {
            "median": float(np.percentile(array[:, index], 50)),
            "p2_5": float(np.percentile(array[:, index], 2.5)),
            "p97_5": float(np.percentile(array[:, index], 97.5)),
        }
        for index, name in enumerate(FEATURE_NAMES)
    }


def _comparison(
    records: Sequence[Mapping],
    e_propulsion: np.ndarray,
    f_propulsion: np.ndarray,
    baseline_total: np.ndarray,
) -> dict:
    truth = total_target(records)
    e_total = total_from_propulsion(records, e_propulsion)
    f_total = total_from_propulsion(records, f_propulsion)
    e_metrics = metrics(truth, e_total)
    f_metrics = metrics(truth, f_total)
    baseline_metrics = metrics(truth, baseline_total)
    abs_e = np.abs(e_total - truth)
    abs_f = np.abs(f_total - truth)
    slices = {}
    for field in ("route_class", "driver_profile"):
        slices[field] = {}
        for value in sorted({str(record[field]) for record in records}):
            mask = np.asarray([record[field] == value for record in records])
            e_slice = metrics(truth[mask], e_total[mask])
            f_slice = metrics(truth[mask], f_total[mask])
            baseline_slice = metrics(truth[mask], baseline_total[mask])
            slices[field][value] = {
                "model_e_driver": e_slice,
                "model_f": f_slice,
                "average_speed_model_e_style_baseline": baseline_slice,
                "model_e_driver_minus_model_f_mae_kwh": float(
                    e_slice["mae"] - f_slice["mae"]
                ),
            }
    return {
        "same_test_route_groups": True,
        "same_physics_labels": True,
        "model_e_driver": e_metrics,
        "model_f": f_metrics,
        "average_speed_model_e_style_baseline": baseline_metrics,
        "model_e_driver_minus_model_f": {
            "mae_kwh": float(e_metrics["mae"] - f_metrics["mae"]),
            "rmse_kwh": float(e_metrics["rmse"] - f_metrics["rmse"]),
            "mape_percentage_points": float(e_metrics["mape"] - f_metrics["mape"]),
            "mae_relative_percent": (
                None
                if float(f_metrics["mae"]) < 1e-6
                else float((e_metrics["mae"] / f_metrics["mae"] - 1.0) * 100.0)
            ),
            "relative_comparison_note": (
                "not meaningful when Model F error is numerical roundoff"
            ),
        },
        "paired_test_rows": {
            "model_e_driver_lower_absolute_error_fraction": float(np.mean(abs_e < abs_f)),
            "tie_fraction": float(np.mean(np.isclose(abs_e, abs_f))),
        },
        "slices": slices,
    }


def write_comparison_csv(
    records: Sequence[Mapping],
    e_raw: np.ndarray,
    f_propulsion: np.ndarray,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    truth = total_target(records)
    e_total = total_from_propulsion(records, np.maximum(e_raw, 0.0))
    f_total = total_from_propulsion(records, f_propulsion)
    fieldnames = [
        "route_id", "route_class", "traffic_state", "driver_profile", "realization_id",
        "distance_miles", "duration_seconds", "average_speed_mph",
        "aerodynamic_speed_squared_mph2", "pke_mps2", "physics_total_kwh",
        "model_e_driver_raw_propulsion_kwh", "model_e_driver_total_kwh",
        "model_f_total_kwh", "model_e_driver_absolute_error_kwh", "model_f_absolute_error_kwh",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, record in enumerate(records):
            writer.writerow({
                "route_id": record["route_id"],
                "route_class": record["route_class"],
                "traffic_state": record["traffic_state"],
                "driver_profile": record["driver_profile"],
                "realization_id": record["realization_id"],
                "distance_miles": record["distance_miles"],
                "duration_seconds": record["duration_seconds"],
                "average_speed_mph": record["average_speed_mph"],
                "aerodynamic_speed_squared_mph2": record["aerodynamic_speed_squared_mph2"],
                "pke_mps2": record["pke_mps2"],
                "physics_total_kwh": truth[index],
                "model_e_driver_raw_propulsion_kwh": e_raw[index],
                "model_e_driver_total_kwh": e_total[index],
                "model_f_total_kwh": f_total[index],
                "model_e_driver_absolute_error_kwh": abs(e_total[index] - truth[index]),
                "model_f_absolute_error_kwh": abs(f_total[index] - truth[index]),
            })


def training_domain(records: Sequence[Mapping]) -> dict[str, list[float]]:
    names = (
        "distance_miles",
        "average_speed_mph",
        "aerodynamic_speed_squared_mph2",
        "temperature_f",
        "gross_weight_lb",
        "baseline_altitude_ft",
    )
    return {
        name: [
            float(min(float(record[name]) for record in records)),
            float(max(float(record[name]) for record in records)),
        ]
        for name in names
    }


def train(
    *,
    n_routes: int = 800,
    realizations: int = 2,
    n_bootstrap: int = 200,
    seed: int = TRAINING_SEED,
    artifact_path: Path = DEFAULT_ARTIFACT,
    comparison_csv_path: Path = DEFAULT_COMPARISON_CSV,
    model_f_path: Path | None = None,
) -> dict:
    vehicle = VehicleConfig()
    routes = create_route_templates(n_routes, seed)
    records = generate_propulsion_records(routes, realizations, seed, 1.0, vehicle)
    splits = split_route_ids(routes, SPLIT_SEED)
    train_records = _select_records(records, splits["train"])
    validation_records = _select_records(records, splits["validation"])
    test_records = _select_records(records, splits["test"])

    alpha, alpha_results = choose_alpha(train_records)
    _, _, train_only_coefficients = _fit(train_records, alpha)
    validation_raw = predict_raw(validation_records, train_only_coefficients)
    validation_metrics = sliced_metrics(validation_records, np.maximum(validation_raw, 0.0))

    fit_records = train_records + validation_records
    scaler, model, coefficients = _fit(fit_records, alpha)
    fit_raw = predict_raw(fit_records, coefficients)
    test_raw = predict_raw(test_records, coefficients)
    fit_propulsion = np.maximum(fit_raw, 0.0)
    test_propulsion = np.maximum(test_raw, 0.0)
    fit_metrics = sliced_metrics(fit_records, fit_propulsion)
    test_metrics = sliced_metrics(test_records, test_propulsion)

    model_f = load_model_f(model_f_path)
    model_f_test_propulsion = predict_model_f_propulsion(test_records, model_f["coefficients"])
    baseline_scaler, baseline_model = fit_average_speed_baseline(fit_records)
    baseline_test_total = _predict_average_speed(test_records, baseline_scaler, baseline_model)
    comparison = _comparison(
        test_records, test_propulsion, model_f_test_propulsion, baseline_test_total
    )
    write_comparison_csv(test_records, test_raw, model_f_test_propulsion, comparison_csv_path)

    bootstrap = bootstrap_coefficients(fit_records, alpha, n_bootstrap, seed)
    mape_gap = abs(
        float(fit_metrics["overall"]["mape"]) - float(test_metrics["overall"]["mape"])
    )
    raw_negative_test = int(np.sum(test_raw < 0.0))
    slice_bias_ok = all(
        abs(float(row["mean_signed_error"])) <= 0.05 * max(float(row["mean_true"]), 1e-9)
        for section in (
            test_metrics["route_class"],
            test_metrics["driver_profile"],
            test_metrics["hvac_mode"],
        )
        for row in section.values()
    )
    acceptance = {
        "train_test_mape_gap_percentage_points": mape_gap,
        "train_test_mape_gap_at_most_2pp": bool(mape_gap <= 2.0),
        "slice_signed_bias_within_5pct": bool(slice_bias_ok),
        "raw_negative_propulsion_predictions_before_floor": raw_negative_test,
        "negative_total_predictions_after_floor": int(
            test_metrics["overall"]["negative_predictions"]
        ),
        "beats_average_speed_baseline_mae": bool(
            comparison["model_e_driver"]["mae"]
            < comparison["average_speed_model_e_style_baseline"]["mae"]
        ),
        "beats_model_f_mae": bool(
            comparison["model_e_driver"]["mae"] < comparison["model_f"]["mae"]
        ),
    }

    try:
        csv_label = str(comparison_csv_path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        csv_label = str(comparison_csv_path)

    artifact = {
        "model_version": MODEL_VERSION,
        "status": "comparison_candidate",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "public_units": {
            "distance": "miles",
            "speed": "mph",
            "temperature": "degF",
            "weight": "lb",
            "elevation": "ft",
            "energy": "kWh",
            "energy_rate": "kWh/mile",
        },
        "formula": {
            "target": "physics_propulsion_kwh",
            "raw_propulsion": "sum(coefficient[name] * feature[name])",
            "propulsion": "max(0, raw_propulsion)",
            "total": "propulsion + (base_aux_kw + epto_kw + hvac_kw) * duration_hours",
            "aerodynamic_speed_squared": "sum(v_mph^3 * dt) / sum(v_mph * dt)",
            "temperature_reference_f": REFERENCE_TEMPERATURE_F,
        },
        "feature_names": list(FEATURE_NAMES),
        "coefficients": coefficients,
        "scaled_coefficients": {
            name: float(value) for name, value in zip(FEATURE_NAMES, model.coef_)
        },
        "feature_scales": {
            name: float(value) for name, value in zip(FEATURE_NAMES, scaler.scale_)
        },
        "coefficient_units": {
            "distance_miles": "kWh/mile",
            "average_speed_mph_distance_miles": "kWh/(mph*mile)",
            "temperature_delta_f_distance_miles": "kWh/(degF*mile)",
            "weight_klb_distance_miles": "kWh/(1000 lb*mile)",
            "aero_speed_squared_mph2_distance_miles": "kWh/(mph^2*mile)",
            "aero_speed_squared_temperature_delta_distance": "kWh/(mph^2*degF*mile)",
            "aero_speed_squared_altitude_kft_distance": "kWh/(mph^2*1000 ft*mile)",
            "weight_klb_elevation_gain_kft": "kWh/(1000 lb*1000 ft)",
            "weight_klb_elevation_loss_kft": "kWh/(1000 lb*1000 ft)",
            "positive_acceleration_work_kwh": "kWh_battery/kWh_mechanical",
        },
        "ridge_alpha": alpha,
        "ridge": {
            "fit_intercept": False,
            "positive_constraints": False,
            "feature_scaler": "StandardScaler(with_mean=False)",
            "reason_unconstrained": (
                "temperature, altitude, and downhill terms can legitimately have negative signs"
            ),
        },
        "vehicle_config": asdict(vehicle),
        "regen_efficiency": 0.0,
        "hvac_modes": HVAC_MODES,
        "plausibility_band_kwh_per_mile": list(PLAUSIBILITY_BAND_KWH_PER_MILE),
        "training_domain": training_domain(records),
        "data_generation": {
            "seed": seed,
            "dt_seconds": 1.0,
            "n_routes": n_routes,
            "realizations_per_profile": realizations,
            "unique_propulsion_rows": len(records),
            "hvac_rows_used_for_propulsion_fit": 0,
            "split_seed": SPLIT_SEED,
            "split_route_counts": {name: len(ids) for name, ids in splits.items()},
            "comparison_csv": csv_label,
        },
        "cross_validation": {
            "method": "5-fold GroupKFold(route_id), fold-local scaling, one-standard-error rule",
            "alpha_results": alpha_results,
        },
        "validation_metrics": validation_metrics,
        "train_plus_validation_metrics": fit_metrics,
        "test_metrics": test_metrics,
        "comparison_on_identical_test_rows": comparison,
        "coefficient_bootstrap_95pct": bootstrap,
        "acceptance": acceptance,
        "assumptions": [
            "No real Isuzu driver-level energy data are used.",
            "Driver profiles affect continuous trace summaries; no profile one-hot or profile coefficients are fitted.",
            "HVAC, base electronics, and ePTO are added directly and are not regression rows.",
            "The nonnegative floor fixes impossible outputs but raw negative counts are still reported.",
            "Comparison accuracy is relative to the shared synthetic physics simulator, not real-vehicle validation.",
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
    parser.add_argument("--comparison-csv", type=Path, default=DEFAULT_COMPARISON_CSV)
    parser.add_argument("--model-f-artifact", type=Path)
    parser.add_argument("--quick", action="store_true")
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
        comparison_csv_path=args.comparison_csv,
        model_f_path=args.model_f_artifact,
    )
    print(json.dumps({
        "artifact": str(args.artifact),
        "ridge_alpha": artifact["ridge_alpha"],
        "model_e_driver_test": artifact["test_metrics"]["overall"],
        "comparison": artifact["comparison_on_identical_test_rows"],
        "acceptance": artifact["acceptance"],
    }, indent=2))


if __name__ == "__main__":
    main()
