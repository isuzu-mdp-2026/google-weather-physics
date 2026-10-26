"""Propulsion neural network: forward pass, linear check, and artifact schema."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from energy_model.energy_nn import (
    INPUT_NAMES,
    MODEL_VERSION,
    load_energy_nn,
    predict_raw_from_inputs,
)
from train_energy_nn import fit_member


ROOT = Path(__file__).resolve().parents[1]
N_INPUTS = len(INPUT_NAMES)


def _toy_data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, size=(n, N_INPUTS))
    y = 2.0 * x[:, 0] + 0.5 * x[:, 1] * x[:, 2] + rng.normal(0.0, 0.05, n)
    return x, y


def test_forward_pass_matches_sklearn():
    x, y = _toy_data()
    member = fit_member(x, y, (8,), alpha=0.01, seed=3, max_iter=300)
    # Rebuild the same fitted network with sklearn to confirm the NumPy forward pass.
    scaler = StandardScaler().fit(x)
    model = MLPRegressor(hidden_layer_sizes=(8,), activation="relu", solver="lbfgs",
                         alpha=0.01, max_iter=300, tol=1e-7, random_state=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(scaler.transform(x), (y - y.mean()) / y.std())
    expected = model.predict(scaler.transform(x)) * y.std() + y.mean()
    actual = predict_raw_from_inputs(x, {"members": [member]})
    assert np.allclose(actual, expected, atol=1e-6)


def test_no_hidden_layer_matches_least_squares():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, N_INPUTS))
    coefficients = rng.normal(size=N_INPUTS)
    y = x @ coefficients + 5.0
    member = fit_member(x, y, (), alpha=0.0, seed=0, max_iter=20000)
    prediction = predict_raw_from_inputs(x, {"members": [member]})
    assert np.max(np.abs(prediction - y)) < 1e-3


def test_members_are_averaged():
    x, y = _toy_data()
    a = fit_member(x, y, (4,), alpha=0.01, seed=0, max_iter=200)
    b = fit_member(x, y, (4,), alpha=0.01, seed=1, max_iter=200)
    both = predict_raw_from_inputs(x, {"members": [a, b]})
    mean = 0.5 * (predict_raw_from_inputs(x, {"members": [a]}) + predict_raw_from_inputs(x, {"members": [b]}))
    assert np.allclose(both, mean)


def test_wrong_input_width_is_rejected():
    x, y = _toy_data()
    member = fit_member(x, y, (4,), alpha=0.01, seed=0, max_iter=100)
    try:
        predict_raw_from_inputs(x[:, :5], {"members": [member]})
    except ValueError:
        return
    raise AssertionError("expected ValueError for a 5-column input")


def test_shipped_artifact_schema():
    path = ROOT / "energy_nn_results.json"
    if not path.exists():
        return
    artifact = load_energy_nn(path)
    assert artifact["model_version"] == MODEL_VERSION
    assert tuple(artifact["input_names"]) == INPUT_NAMES
    assert artifact["architecture"]["layers"][0] == N_INPUTS
    assert artifact["architecture"]["layers"][-1] == 1
    assert len(artifact["members"]) == artifact["architecture"]["n_members"]
    assert artifact["linear_check"]["max_abs_gap_kwh_on_test"] < 0.1
    with open(path, "r", encoding="utf-8") as handle:
        json.load(handle)
