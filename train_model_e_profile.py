#!/usr/bin/env python3
"""Train three partial-pooled driver coefficient tables and an NN benchmark."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Mapping, Sequence
import warnings

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from energy_model.model_e_driver import FEATURE_NAMES
from energy_model.model_e_profile import MODEL_VERSION, NN_PROFILE_ORDER, PROFILE_NAMES
from energy_model.model_f import (
    HVAC_MODES,
    PLAUSIBILITY_BAND_KWH_PER_MILE,
    WOBBLE_MODES,
    VehicleConfig,
    load_model_f,
)
from train_driver_model import (
    SPLIT_SEED,
    TRAINING_SEED,
    create_route_templates,
    generate_propulsion_records,
    predict_model_f_propulsion,
    create_arterial_routes,
    split_route_ids,
    write_dataset,
)
from train_model_e_driver import (
    _fit,
    feature_matrix,
    predict_raw,
    propulsion_target,
    sliced_metrics,
    training_domain,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "analysis" / "results" / "model_f_synthetic_data.csv"
DEFAULT_ARTIFACT = ROOT / "model_e_profile_results.json"
SHARED_ALPHAS = np.logspace(-6, 3, 19)
DELTA_ALPHAS = np.logspace(-4, 5, 19)


def load_unique_propulsion_records(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("hvac_mode") == "off"]
    keys = [
        (row["route_id"], row["driver_profile"], row["realization_id"])
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("HVAC-expanded rows duplicate propulsion observations")
    if {row["driver_profile"] for row in rows} != set(PROFILE_NAMES):
        raise ValueError("synthetic dataset must contain Eco, Normal, and Aggressive")
    return rows


def generate_records(
    n_routes: int, realizations: int, seed: int, wobble: str = "leg", arterial_routes: int = 0
) -> list[dict]:
    routes = create_route_templates(n_routes, seed)
    extra = create_arterial_routes(arterial_routes, first_index=n_routes)
    records = generate_propulsion_records(routes + extra, realizations, seed, 1.0, VehicleConfig(), wobble)
    # Split each group on its own, so the default routes keep their usual split.
    split_for_route = {
        route_id: split
        for group in (routes, extra) if group
        for split, route_ids in split_route_ids(group, SPLIT_SEED).items()
        for route_id in route_ids
    }
    for record in records:
        record["split"] = split_for_route[record["route_id"]]
        record["hvac_mode"] = "off"
    return records


def _record_split(records: Sequence[Mapping], split: str) -> list[Mapping]:
    return [record for record in records if record["split"] == split]


def _fit_ridge_vector(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    scaler = StandardScaler(with_mean=False)
    transformed = scaler.fit_transform(x)
    model = Ridge(alpha=float(alpha), fit_intercept=False, solver="svd")
    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        model.fit(transformed, y)
    coefficients = model.coef_ / scaler.scale_
    if not np.all(np.isfinite(coefficients)):
        raise RuntimeError("non-finite Ridge coefficients")
    return coefficients


def _coefficient_dict(vector: np.ndarray) -> dict[str, float]:
    return {name: float(value) for name, value in zip(FEATURE_NAMES, vector)}


def _shared_vector(records: Sequence[Mapping], alpha: float) -> np.ndarray:
    return _fit_ridge_vector(feature_matrix(records), propulsion_target(records), alpha)


def _fit_profile_deltas(
    records: Sequence[Mapping], shared: np.ndarray, delta_alpha: float
) -> dict[str, np.ndarray]:
    x = feature_matrix(records)
    y = propulsion_target(records)
    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        shared_prediction = x @ shared
    if not np.all(np.isfinite(shared_prediction)):
        raise RuntimeError("non-finite shared Ridge predictions")
    residual = y - shared_prediction
    deltas = {}
    for profile in PROFILE_NAMES:
        mask = np.asarray([record["driver_profile"] == profile for record in records])
        if not np.any(mask):
            raise ValueError(f"no training rows for {profile}")
        deltas[profile] = _fit_ridge_vector(x[mask], residual[mask], delta_alpha)
    return deltas


def _tables(shared: np.ndarray, deltas: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {profile: shared + deltas[profile] for profile in PROFILE_NAMES}


def predict_profile_tables(
    records: Sequence[Mapping], tables: Mapping[str, np.ndarray | Mapping[str, float]]
) -> tuple[np.ndarray, np.ndarray]:
    x = feature_matrix(records)
    raw = np.empty(len(records), dtype=float)
    for index, record in enumerate(records):
        table = tables[record["driver_profile"]]
        vector = (
            np.asarray([table[name] for name in FEATURE_NAMES], dtype=float)
            if isinstance(table, Mapping)
            else np.asarray(table, dtype=float)
        )
        with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            raw[index] = x[index] @ vector
    if not np.all(np.isfinite(raw)):
        raise RuntimeError("non-finite profile-linear predictions")
    return np.maximum(raw, 0.0), raw


def choose_shared_alpha(records: Sequence[Mapping]) -> tuple[float, list[dict]]:
    x = feature_matrix(records)
    y = propulsion_target(records)
    groups = np.asarray([record["route_id"] for record in records])
    folds = GroupKFold(n_splits=5)
    results = []
    for alpha in SHARED_ALPHAS:
        fold_mse = []
        for train, test in folds.split(x, y, groups):
            coefficients = _fit_ridge_vector(x[train], y[train], float(alpha))
            with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                raw_prediction = x[test] @ coefficients
            if not np.all(np.isfinite(raw_prediction)):
                raise RuntimeError("non-finite shared cross-validation predictions")
            prediction = np.maximum(raw_prediction, 0.0)
            fold_mse.append(mean_squared_error(y[test], prediction))
        results.append(
            {
                "alpha": float(alpha),
                "mse_mean": float(np.mean(fold_mse)),
                "mse_std": float(np.std(fold_mse, ddof=1)),
            }
        )
    best = min(results, key=lambda row: row["mse_mean"])
    threshold = best["mse_mean"] + best["mse_std"] / math.sqrt(5)
    selected = max((row for row in results if row["mse_mean"] <= threshold), key=lambda row: row["alpha"])
    return float(selected["alpha"]), results


def choose_delta_alpha(
    records: Sequence[Mapping], shared_alpha: float
) -> tuple[float, list[dict]]:
    x = feature_matrix(records)
    y = propulsion_target(records)
    groups = np.asarray([record["route_id"] for record in records])
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    results = []
    for alpha in DELTA_ALPHAS:
        fold_mse = []
        fold_mae = []
        for train, test in folds:
            train_records = [records[index] for index in train]
            test_records = [records[index] for index in test]
            shared = _shared_vector(train_records, shared_alpha)
            deltas = _fit_profile_deltas(train_records, shared, float(alpha))
            prediction, _ = predict_profile_tables(test_records, _tables(shared, deltas))
            fold_mse.append(mean_squared_error(y[test], prediction))
            fold_mae.append(mean_absolute_error(y[test], prediction))
        results.append(
            {
                "alpha": float(alpha),
                "mse_mean": float(np.mean(fold_mse)),
                "mse_std": float(np.std(fold_mse, ddof=1)),
                "mae_mean": float(np.mean(fold_mae)),
            }
        )
    best = min(results, key=lambda row: row["mse_mean"])
    threshold = best["mse_mean"] + best["mse_std"] / math.sqrt(5)
    selected = max((row for row in results if row["mse_mean"] <= threshold), key=lambda row: row["alpha"])
    return float(selected["alpha"]), results


def fit_independent_tables(records: Sequence[Mapping]) -> tuple[dict, dict]:
    tables = {}
    alphas = {}
    for profile in PROFILE_NAMES:
        profile_records = [record for record in records if record["driver_profile"] == profile]
        alpha, _ = choose_shared_alpha(profile_records)
        tables[profile] = _shared_vector(profile_records, alpha)
        alphas[profile] = alpha
    return tables, alphas


def nn_feature_matrix(records: Sequence[Mapping]) -> np.ndarray:
    base = feature_matrix(records)
    one_hot = np.asarray(
        [[float(record["driver_profile"] == profile) for profile in NN_PROFILE_ORDER] for record in records],
        dtype=float,
    )
    return np.column_stack([base, one_hot])


def fit_nn_benchmark(records: Sequence[Mapping], seed: int):
    x = nn_feature_matrix(records)
    y = propulsion_target(records)
    scaler = StandardScaler().fit(x)
    model = MLPRegressor(
        hidden_layer_sizes=(8,),
        activation="tanh",
        solver="adam",
        alpha=1e-2,
        batch_size=32,
        learning_rate_init=0.003,
        max_iter=1500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
    )
    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        model.fit(scaler.transform(x), y)
    if not all(np.all(np.isfinite(value)) for value in (*model.coefs_, *model.intercepts_)):
        raise RuntimeError("non-finite NN benchmark weights")
    return scaler, model


def predict_nn(records: Sequence[Mapping], scaler, model) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = np.asarray(
            model.predict(scaler.transform(nn_feature_matrix(records))), dtype=float
        )
    if not np.all(np.isfinite(raw)):
        raise RuntimeError("non-finite NN benchmark predictions")
    return np.maximum(raw, 0.0), raw


def _benchmark_metrics(records: Sequence[Mapping], predictions: Mapping[str, np.ndarray]) -> dict:
    return {name: sliced_metrics(records, prediction) for name, prediction in predictions.items()}


def _coefficient_units() -> dict[str, str]:
    return {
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
    }


def train(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    artifact_path: Path = DEFAULT_ARTIFACT,
    regenerate: bool = False,
    n_routes: int = 800,
    realizations: int = 2,
    seed: int = TRAINING_SEED,
    model_f_path: Path | None = None,
    wobble: str = "leg",
    save_dataset: bool = False,
    arterial_routes: int = 0,
) -> dict:
    regenerate = regenerate or not dataset_path.exists()
    records = (
        generate_records(n_routes, realizations, seed, wobble, arterial_routes)
        if regenerate
        else load_unique_propulsion_records(dataset_path)
    )
    if regenerate and save_dataset:
        write_dataset(records, dataset_path)
    train_records = _record_split(records, "train")
    validation_records = _record_split(records, "validation")
    test_records = _record_split(records, "test")
    fit_records = train_records + validation_records
    if not train_records or not validation_records or not test_records:
        raise ValueError("dataset requires train, validation, and test route splits")

    shared_alpha, shared_cv = choose_shared_alpha(train_records)
    delta_alpha, delta_cv = choose_delta_alpha(train_records, shared_alpha)

    train_shared = _shared_vector(train_records, shared_alpha)
    train_deltas = _fit_profile_deltas(train_records, train_shared, delta_alpha)
    validation_partial, _ = predict_profile_tables(
        validation_records, _tables(train_shared, train_deltas)
    )

    shared = _shared_vector(fit_records, shared_alpha)
    deltas = _fit_profile_deltas(fit_records, shared, delta_alpha)
    tables = _tables(shared, deltas)
    partial_fit, partial_fit_raw = predict_profile_tables(fit_records, tables)
    partial_test, partial_test_raw = predict_profile_tables(test_records, tables)

    _, _, shared_dict = _fit(fit_records, shared_alpha)
    shared_fit = np.maximum(predict_raw(fit_records, shared_dict), 0.0)
    shared_test = np.maximum(predict_raw(test_records, shared_dict), 0.0)
    independent_tables, independent_alphas = fit_independent_tables(fit_records)
    independent_test, _ = predict_profile_tables(test_records, independent_tables)

    nn_scaler, nn_model = fit_nn_benchmark(fit_records, seed)
    nn_fit, _ = predict_nn(fit_records, nn_scaler, nn_model)
    nn_test, nn_test_raw = predict_nn(test_records, nn_scaler, nn_model)

    model_f = load_model_f(model_f_path)
    model_f_test = predict_model_f_propulsion(test_records, model_f["coefficients"])
    test_benchmarks = _benchmark_metrics(
        test_records,
        {
            "shared_model_e_driver": shared_test,
            "independent_profile_linear": independent_test,
            "partial_pooled_profile_linear": partial_test,
            "small_nn": nn_test,
            "model_f": model_f_test,
        },
    )
    fit_metrics = sliced_metrics(fit_records, partial_fit)
    test_metrics = test_benchmarks["partial_pooled_profile_linear"]
    shared_metrics = test_benchmarks["shared_model_e_driver"]
    overall_ok = test_metrics["overall"]["mae"] <= 1.02 * shared_metrics["overall"]["mae"]
    profile_ok = all(
        test_metrics["driver_profile"][profile]["mae"]
        <= 1.05 * shared_metrics["driver_profile"][profile]["mae"]
        for profile in PROFILE_NAMES
    )
    mape_gap = abs(fit_metrics["overall"]["mape"] - test_metrics["overall"]["mape"])
    nonzero_delta = any(
        abs(float(value)) > 1e-12 for delta in deltas.values() for value in delta
    )
    acceptance = {
        "overall_mae_within_2pct_of_shared": bool(overall_ok),
        "each_profile_mae_within_5pct_of_shared": bool(profile_ok),
        "train_test_mape_gap_percentage_points": float(mape_gap),
        "train_test_mape_gap_at_most_2pp": bool(mape_gap <= 2.0),
        "profile_deltas_nonzero": bool(nonzero_delta),
        "negative_total_predictions_after_floor": int(test_metrics["overall"]["negative_predictions"]),
        "route_groups_disjoint": not bool(
            set(record["route_id"] for record in train_records)
            & set(record["route_id"] for record in test_records)
        ),
        "hvac_rows_used_for_propulsion_fit": 0,
    }
    passed = all(
        [
            acceptance["overall_mae_within_2pct_of_shared"],
            acceptance["each_profile_mae_within_5pct_of_shared"],
            acceptance["train_test_mape_gap_at_most_2pp"],
            acceptance["profile_deltas_nonzero"],
            acceptance["negative_total_predictions_after_floor"] == 0,
            acceptance["route_groups_disjoint"],
        ]
    )
    route_counts = {
        split: len({record["route_id"] for record in records if record["split"] == split})
        for split in ("train", "validation", "test")
    }
    artifact = {
        "model_version": MODEL_VERSION,
        "status": "accepted_synthetic" if passed else "experimental",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_label": "synthetic_behavior_coefficients_not_vehicle_calibration",
        "feature_names": list(FEATURE_NAMES),
        "profile_names": list(PROFILE_NAMES),
        "shared_coefficients": _coefficient_dict(shared),
        "profile_deltas": {
            profile: _coefficient_dict(deltas[profile]) for profile in PROFILE_NAMES
        },
        "coefficient_tables": {
            profile: _coefficient_dict(tables[profile]) for profile in PROFILE_NAMES
        },
        "coefficient_units": _coefficient_units(),
        "shared_alpha": shared_alpha,
        "profile_delta_alpha": delta_alpha,
        "ridge": {
            "fit_intercept": False,
            "scaler": "StandardScaler(with_mean=False)",
            "partial_pooling": "beta_profile = beta_shared + delta_profile",
        },
        "vehicle_config": asdict(VehicleConfig()),
        "hvac_modes": HVAC_MODES,
        "plausibility_band_kwh_per_mile": list(PLAUSIBILITY_BAND_KWH_PER_MILE),
        "training_domain": training_domain(records),
        "data_generation": {
            "source": "regenerated" if regenerate else str(dataset_path),
            "seed": seed,
            "wobble": wobble,
            "arterial_routes": arterial_routes,
            "dt_seconds": 1.0,
            "unique_propulsion_rows": len(records),
            "rows_per_profile": {
                profile: sum(record["driver_profile"] == profile for record in records)
                for profile in PROFILE_NAMES
            },
            "hvac_rows_used_for_propulsion_fit": 0,
            "split_seed": SPLIT_SEED,
            "split_route_counts": route_counts,
        },
        "cross_validation": {
            "method": "5-fold GroupKFold(route_id), fold-local scaling, one-standard-error rule",
            "shared_alpha_results": shared_cv,
            "profile_delta_alpha_results": delta_cv,
        },
        "validation_metrics": sliced_metrics(validation_records, validation_partial),
        "train_plus_validation_metrics": fit_metrics,
        "test_metrics": test_metrics,
        "test_benchmarks": test_benchmarks,
        "independent_profile_alphas": independent_alphas,
        "nn_benchmark": {
            "role": "synthetic_nonlinear_benchmark_not_production_selector",
            "architecture": [13, 8, 1],
            "input_names": list(FEATURE_NAMES)
            + [f"profile_{profile}" for profile in NN_PROFILE_ORDER],
            "activation": "tanh",
            "profile_one_hot_order": list(NN_PROFILE_ORDER),
            "alpha": 1e-2,
            "early_stopping": True,
            "iterations": int(nn_model.n_iter_),
            "scaler": {
                "mean": nn_scaler.mean_.tolist(),
                "scale": nn_scaler.scale_.tolist(),
            },
            "weights": [value.tolist() for value in nn_model.coefs_],
            "biases": [value.tolist() for value in nn_model.intercepts_],
            "raw_negative_test_predictions": int(np.sum(nn_test_raw < 0.0)),
            "train_plus_validation_metrics": sliced_metrics(fit_records, nn_fit),
            "test_metrics": test_benchmarks["small_nn"],
        },
        "raw_negative_profile_predictions": {
            "train_plus_validation": int(np.sum(partial_fit_raw < 0.0)),
            "test": int(np.sum(partial_test_raw < 0.0)),
        },
        "acceptance": acceptance,
        "assumptions": [
            "No real Isuzu driver-level energy observations are used.",
            "Profile coefficient differences summarize synthetic behavior and do not change Cd, Cr, or drivetrain efficiency.",
            "The NN learns the same synthetic simulator and is a benchmark, not real-world calibration.",
            "Base electronics, ePTO, and HVAC are added as kW times hours after propulsion.",
            "Model F remains the default route predictor unless profile_linear is explicitly requested.",
        ],
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with open(artifact_path, "w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--routes", type=int, default=800)
    parser.add_argument("--realizations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=TRAINING_SEED)
    parser.add_argument("--model-f-artifact", type=Path)
    parser.add_argument("--wobble", choices=WOBBLE_MODES, default="leg",
                        help="leg: one speed shift per stop-to-stop stretch; per_second: drift in time")
    parser.add_argument("--arterial-routes", type=int, default=0,
                        help="extra fast city routes with many stops, added after the default routes")
    parser.add_argument("--save-dataset", action="store_true",
                        help="with --regenerate, write the new trips to --dataset")
    args = parser.parse_args()
    artifact = train(
        dataset_path=args.dataset,
        artifact_path=args.artifact,
        regenerate=args.regenerate,
        n_routes=args.routes,
        realizations=args.realizations,
        seed=args.seed,
        model_f_path=args.model_f_artifact,
        wobble=args.wobble,
        save_dataset=args.save_dataset,
        arterial_routes=args.arterial_routes,
    )
    print(
        json.dumps(
            {
                "artifact": str(args.artifact),
                "status": artifact["status"],
                "shared_alpha": artifact["shared_alpha"],
                "profile_delta_alpha": artifact["profile_delta_alpha"],
                "test_metrics": artifact["test_metrics"]["overall"],
                "acceptance": artifact["acceptance"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
