"""Neural-network propulsion predictor (pure NumPy inference).

The network takes the ten Model E-Profile route features plus two driver
flags (Eco and Normal; Aggressive is both flags at zero) and predicts
propulsion energy in kWh.  It replaces the
coefficient tables, not the exact auxiliary-load add-on: Base, ePTO, and HVAC
energy stay ``kW * hours`` and are added after propulsion.

The artifact stores one or more independently trained members.  Their
predictions are averaged, which removes most of the run-to-run variation seen
when a single network is trained from one random start.  Each member holds a
feature scaler, a target scaler, and a stack of dense layers (ReLU between
layers, linear output).  An empty hidden stack is a plain linear model.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from .model_e_driver import FEATURE_NAMES, feature_vector
from .model_f import TraceFeatures


MODEL_VERSION = "energy_nn_v1"
PROFILE_NAMES = ("eco", "normal", "aggressive")
# Two flags are enough for three profiles: the third is implied when both are zero.
FLAG_PROFILES = PROFILE_NAMES[:2]
INPUT_NAMES = tuple(FEATURE_NAMES) + tuple(f"profile_{name}" for name in FLAG_PROFILES)
_DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / "energy_nn_results.json"


def load_energy_nn(path: str | Path | None = None) -> dict:
    artifact_path = _DEFAULT_RESULTS if path is None else Path(path)
    with open(artifact_path, "r", encoding="utf-8") as handle:
        artifact = json.load(handle)
    if artifact.get("model_version") != MODEL_VERSION:
        raise ValueError(f"unsupported energy NN artifact version in {artifact_path}")
    if tuple(artifact.get("input_names", ())) != INPUT_NAMES:
        raise ValueError(f"energy NN input schema mismatch in {artifact_path}")
    if not artifact.get("members"):
        raise ValueError(f"energy NN artifact has no trained members in {artifact_path}")
    return artifact


def input_vector(
    trace: TraceFeatures,
    temperature_f: float,
    gross_weight_lb: float,
    baseline_altitude_ft: float,
    driver_profile: str,
) -> np.ndarray:
    profile = driver_profile.lower()
    if profile not in PROFILE_NAMES:
        raise ValueError(f"driver_profile must be one of {PROFILE_NAMES}")
    flags = np.asarray([float(profile == name) for name in FLAG_PROFILES])
    return np.concatenate(
        [feature_vector(trace, temperature_f, gross_weight_lb, baseline_altitude_ft), flags]
    )


def _member_forward(inputs: np.ndarray, member: Mapping) -> np.ndarray:
    mean = np.asarray(member["x_mean"], dtype=float)
    scale = np.asarray(member["x_scale"], dtype=float)
    activations = (inputs - mean) / np.where(scale == 0.0, 1.0, scale)
    weights, biases = member["weights"], member["biases"]
    last = len(weights) - 1
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        activations = activations @ np.asarray(weight, dtype=float) + np.asarray(bias, dtype=float)
        if index < last:
            activations = np.maximum(activations, 0.0)
    return activations.reshape(len(inputs)) * float(member["y_scale"]) + float(member["y_mean"])


def predict_raw_from_inputs(inputs: np.ndarray, artifact: Mapping) -> np.ndarray:
    """Average member output for an ``(n, 12)`` input matrix, before the zero floor."""
    matrix = np.atleast_2d(np.asarray(inputs, dtype=float))
    if matrix.shape[1] != len(INPUT_NAMES):
        raise ValueError(f"expected {len(INPUT_NAMES)} inputs, got {matrix.shape[1]}")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        outputs = np.mean([_member_forward(matrix, member) for member in artifact["members"]], axis=0)
    if not np.all(np.isfinite(outputs)):
        raise RuntimeError("energy NN produced a non-finite prediction")
    return outputs


def predict_propulsion_from_features(
    trace: TraceFeatures,
    temperature_f: float,
    gross_weight_lb: float,
    baseline_altitude_ft: float,
    driver_profile: str,
    artifact: Mapping,
) -> tuple[float, float]:
    """Return ``(propulsion_kwh, raw_kwh)``; propulsion is floored at zero."""
    vector = input_vector(trace, temperature_f, gross_weight_lb, baseline_altitude_ft, driver_profile)
    raw = float(predict_raw_from_inputs(vector, artifact)[0])
    return max(0.0, raw), raw
