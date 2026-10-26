#!/usr/bin/env python3
"""Train the propulsion-energy neural network and write ``energy_nn_results.json``.

Reads the synthetic dataset (``analysis/results/model_f_synthetic_data_city.csv``)
and its route-disjoint train / validation / test split, so the numbers are
directly comparable with the Model E-Profile regression.

Steps recorded in the artifact:
  1. linear check   - a network with no hidden layer must match least squares
  2. size ladder    - validation error for several hidden-layer shapes
  3. final network  - N random starts fit on train+validation, averaged,
                      scored on the untouched test routes
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from energy_model.energy_nn import INPUT_NAMES, MODEL_VERSION, predict_raw_from_inputs
from energy_model.model_e_driver import FEATURE_NAMES
from train_model_e_driver import metrics, propulsion_target, sliced_metrics
from train_model_e_profile import (
    load_unique_propulsion_records,
    nn_feature_matrix,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "energy_nn_results.json"
# Current training set: per-second wobble plus 200 city-arterial routes, made with
#   python train_model_e_profile.py --regenerate --save-dataset --wobble per_second \
#       --arterial-routes 200 --dataset analysis/results/model_f_synthetic_data_city.csv \
#       --artifact model_e_profile_results_city.json
DEFAULT_DATASET = ROOT / "analysis" / "results" / "model_f_synthetic_data_city.csv"
CITY_REGRESSION = ROOT / "model_e_profile_results_city.json"
SIZE_LADDER = ((), (8,), (16,), (32,), (16, 16), (32, 32))


def fit_member(
    x: np.ndarray,
    y: np.ndarray,
    hidden: tuple[int, ...],
    *,
    alpha: float,
    seed: int,
    max_iter: int = 1500,
) -> dict:
    """Fit one network.  Inputs and target are standardized before training."""
    x_scaler = StandardScaler().fit(x)
    y_mean, y_scale = float(np.mean(y)), float(np.std(y))
    model = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="lbfgs",
        alpha=alpha,
        max_iter=max_iter,
        tol=1e-7,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x_scaler.transform(x), (y - y_mean) / y_scale)
    member = {
        "seed": seed,
        "iterations": int(model.n_iter_),
        "x_mean": x_scaler.mean_.tolist(),
        "x_scale": x_scaler.scale_.tolist(),
        "y_mean": y_mean,
        "y_scale": y_scale,
        "weights": [value.tolist() for value in model.coefs_],
        "biases": [value.tolist() for value in model.intercepts_],
    }
    if not all(np.all(np.isfinite(np.asarray(v))) for v in (*member["weights"], *member["biases"])):
        raise RuntimeError("non-finite network weights")
    return member


def _predict(members: list[dict], x: np.ndarray) -> np.ndarray:
    return np.maximum(predict_raw_from_inputs(x, {"members": members}), 0.0)


def _split(records: list[dict], name: str) -> list[dict]:
    return [record for record in records if record["split"] == name]


def _propulsion_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    keep = ("mae", "rmse", "mape", "mean_signed_error", "p90_absolute_error", "r2")
    summary = metrics(y_true, y_pred)
    result = {key: summary[key] for key in keep}
    result["max_absolute_error"] = float(np.max(np.abs(y_true - y_pred)))
    return result


def train(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    output_path: Path = DEFAULT_OUTPUT,
    hidden: tuple[int, ...] = (32,),
    alpha: float = 0.1,
    n_seeds: int = 5,
    run_ladder: bool = True,
    regression_path: Path = CITY_REGRESSION,
) -> dict:
    records = load_unique_propulsion_records(dataset_path)
    train_rec, val_rec, test_rec = (_split(records, name) for name in ("train", "validation", "test"))
    if not (train_rec and val_rec and test_rec):
        raise ValueError("dataset requires train, validation, and test route splits")
    fit_rec = train_rec + val_rec
    sets = (("train", train_rec), ("validation", val_rec), ("test", test_rec), ("fit", fit_rec))
    x_all = {name: network_inputs(rows) for name, rows in sets}
    y_all = {name: propulsion_target(rows) for name, rows in sets}

    # 1. A network with no hidden layer is a linear model: it must agree with least squares.
    linear = fit_member(x_all["fit"], y_all["fit"], (), alpha=0.0, seed=0, max_iter=20000)
    # The network has a bias term, so least squares gets an intercept too.
    least_squares = LinearRegression().fit(x_all["fit"], y_all["fit"])
    linear_gap = float(np.max(np.abs(
        predict_raw_from_inputs(x_all["test"], {"members": [linear]})
        - least_squares.predict(x_all["test"])
    )))

    # 2. Size ladder, scored on validation trips with train-only fits (3 starts each).
    ladder = []
    if run_ladder:
        for shape in SIZE_LADDER:
            scores = []
            for seed in range(3):
                member = fit_member(x_all["train"], y_all["train"], shape, alpha=alpha, seed=seed)
                scores.append(_propulsion_summary(y_all["validation"], _predict([member], x_all["validation"])))
            ladder.append({
                "hidden": list(shape),
                "n_weights": _count_weights(len(INPUT_NAMES), shape),
                "validation_mae": float(np.mean([s["mae"] for s in scores])),
                "validation_rmse": float(np.mean([s["rmse"] for s in scores])),
                "validation_rmse_sd": float(np.std([s["rmse"] for s in scores])),
            })

    # 3. Final network: independent random starts on train+validation, averaged.
    members = [fit_member(x_all["fit"], y_all["fit"], hidden, alpha=alpha, seed=seed)
               for seed in range(n_seeds)]
    per_seed = [_propulsion_summary(y_all["test"], _predict([m], x_all["test"])) for m in members]
    test_pred = _predict(members, x_all["test"])
    fit_pred = _predict(members, x_all["fit"])

    baseline = None
    if regression_path.exists():
        with open(regression_path, "r", encoding="utf-8") as handle:
            profile = json.load(handle)
        baseline = {
            "regression_test_total_energy": profile["test_metrics"]["overall"],
            "old_small_nn_test_total_energy": profile["nn_benchmark"]["test_metrics"]["overall"],
        }

    artifact = {
        "model_version": MODEL_VERSION,
        "status": "experimental",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_label": "synthetic_simulator_labels_not_vehicle_calibration",
        "target": "physics_propulsion_kwh",
        "output": "propulsion kWh; add (base + ePTO + HVAC) kW * hours for total energy",
        "input_names": list(INPUT_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "architecture": {
            "layers": [len(INPUT_NAMES), *hidden, 1],
            "activation": "relu",
            "output_activation": "linear",
            "n_weights": _count_weights(len(INPUT_NAMES), hidden),
            "n_members": n_seeds,
            "combine": "mean of members, floored at zero",
        },
        "training": {
            "loss": "squared error plus L2 penalty (alpha)",
            "optimizer": "L-BFGS (full batch)",
            "alpha": alpha,
            "max_iter": 1500,
            "tol": 1e-7,
            "driver_flags": "profile_eco and profile_normal; Aggressive is both at zero",
            "input_scaling": "StandardScaler per input",
            "target_scaling": "z-score of propulsion kWh",
            "early_stopping": False,
            "seeds": list(range(n_seeds)),
            "dataset": str(dataset_path),
            "rows": {"train": len(train_rec), "validation": len(val_rec), "test": len(test_rec)},
            "fit_rows": "train + validation",
            "split": "by route_id; no route appears in two splits",
        },
        "linear_check": {
            "description": "no-hidden-layer network vs least squares on the same network inputs",
            "max_abs_gap_kwh_on_test": linear_gap,
        },
        "size_ladder_validation": ladder,
        "test_metrics_propulsion": _propulsion_summary(y_all["test"], test_pred),
        "test_metrics_total_energy": sliced_metrics(test_rec, test_pred),
        "train_plus_validation_metrics_total_energy": sliced_metrics(fit_rec, fit_pred),
        "per_seed_test_metrics_propulsion": per_seed,
        "baselines_same_split": baseline,
        "members": members,
        "assumptions": [
            "Labels come from the Model F physics simulator, not real Isuzu trips.",
            "Inputs are computed from a simulated speed trace; they are not known before a trip.",
            "Base electronics, ePTO, and HVAC are added as kW times hours after propulsion.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return artifact


def network_inputs(records: list[dict]) -> np.ndarray:
    """The ten route features plus the Eco and Normal flags (Aggressive = both zero)."""
    return nn_feature_matrix(records)[:, : len(INPUT_NAMES)]


def _count_weights(n_inputs: int, hidden: tuple[int, ...]) -> int:
    sizes = (n_inputs, *hidden, 1)
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


def _parse_hidden(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hidden", type=_parse_hidden, default=(32,),
                        help="comma-separated hidden layer sizes; empty string for none")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--skip-ladder", action="store_true")
    parser.add_argument("--regression", type=Path, default=CITY_REGRESSION,
                        help="regression results trained on the same dataset, for the comparison")
    args = parser.parse_args()
    artifact = train(dataset_path=args.dataset, output_path=args.output, hidden=args.hidden,
                     alpha=args.alpha, n_seeds=args.seeds, run_ladder=not args.skip_ladder,
                     regression_path=args.regression)
    arch = artifact["architecture"]
    prop = artifact["test_metrics_propulsion"]
    total = artifact["test_metrics_total_energy"]["overall"]
    print(f"layers {arch['layers']}  members {arch['n_members']}  weights {arch['n_weights']}")
    print(f"linear check, max gap vs least squares: {artifact['linear_check']['max_abs_gap_kwh_on_test']:.4f} kWh")
    for row in artifact["size_ladder_validation"]:
        print(f"  hidden {str(row['hidden']):<10} weights {row['n_weights']:<5} "
              f"validation RMSE {row['validation_rmse']:.3f} +/- {row['validation_rmse_sd']:.3f}")
    print(f"test propulsion  MAE {prop['mae']:.3f}  RMSE {prop['rmse']:.3f}  MAPE {prop['mape']:.2f}%")
    print(f"test total       MAE {total['mae']:.3f}  RMSE {total['rmse']:.3f}  MAPE {total['mape']:.2f}%")
    base = artifact["baselines_same_split"]
    if base:
        reg = base["regression_test_total_energy"]
        print(f"regression total MAE {reg['mae']:.3f}  RMSE {reg['rmse']:.3f}  MAPE {reg['mape']:.2f}%")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
