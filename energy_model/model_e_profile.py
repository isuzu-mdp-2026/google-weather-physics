"""Three-table route-summary model for Eco/Normal/Aggressive behavior.

Model E-Profile is a synthetic surrogate, not a claim that the vehicle's
physical coefficients change with the driver.  Each profile table is a
partial-pooled route-summary approximation fitted to traces generated with
that behavior distribution.  Time-based auxiliary loads remain exact.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Mapping, Sequence
import warnings

import numpy as np

from .model_e_driver import FEATURE_NAMES, feature_vector
from .model_f import (
    HVAC_MODES,
    TraceFeatures,
    VehicleConfig,
    resolve_hvac_kw,
    simulate_trace_physics,
)


MODEL_VERSION = "model_e_profile_v1"
PROFILE_NAMES = ("eco", "normal", "aggressive")
NN_PROFILE_ORDER = PROFILE_NAMES
_DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / "model_e_profile_results.json"


def load_model_e_profile(path: str | Path | None = None) -> dict:
    artifact_path = _DEFAULT_RESULTS if path is None else Path(path)
    with open(artifact_path, "r", encoding="utf-8") as handle:
        artifact = json.load(handle)
    if artifact.get("model_version") != MODEL_VERSION:
        raise ValueError(f"unsupported Model E-Profile artifact version in {artifact_path}")
    if tuple(artifact.get("feature_names", ())) != FEATURE_NAMES:
        raise ValueError(f"Model E-Profile feature schema mismatch in {artifact_path}")
    tables = artifact.get("coefficient_tables")
    if not isinstance(tables, Mapping) or set(tables) != set(PROFILE_NAMES):
        raise ValueError(f"Model E-Profile coefficient tables are missing in {artifact_path}")
    for profile in PROFILE_NAMES:
        if set(tables[profile]) != set(FEATURE_NAMES):
            raise ValueError(f"Model E-Profile {profile} coefficient schema mismatch")
        values = np.asarray([tables[profile][name] for name in FEATURE_NAMES], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Model E-Profile {profile} coefficients must be finite")
    artifact["source"] = str(artifact_path)
    return artifact


def predict_propulsion_from_features(
    trace: TraceFeatures,
    temperature_f: float,
    gross_weight_lb: float,
    baseline_altitude_ft: float,
    driver_profile: str,
    artifact: Mapping,
) -> tuple[float, float]:
    profile = driver_profile.lower()
    if profile not in PROFILE_NAMES:
        raise ValueError(f"driver_profile must be one of {PROFILE_NAMES}")
    vector = feature_vector(trace, temperature_f, gross_weight_lb, baseline_altitude_ft)
    table = artifact["coefficient_tables"][profile]
    coefficients = np.asarray([float(table[name]) for name in FEATURE_NAMES], dtype=float)
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = float(vector @ coefficients)
    if not np.isfinite(raw):
        raise RuntimeError("Model E-Profile produced a non-finite propulsion prediction")
    return max(0.0, raw), raw


def _nn_input(
    trace: TraceFeatures,
    temperature_f: float,
    gross_weight_lb: float,
    baseline_altitude_ft: float,
    driver_profile: str,
) -> np.ndarray:
    profile = driver_profile.lower()
    if profile not in PROFILE_NAMES:
        raise ValueError(f"driver_profile must be one of {PROFILE_NAMES}")
    one_hot = np.asarray([float(profile == name) for name in NN_PROFILE_ORDER])
    return np.concatenate(
        [feature_vector(trace, temperature_f, gross_weight_lb, baseline_altitude_ft), one_hot]
    )


def predict_nn_benchmark_from_features(
    trace: TraceFeatures,
    temperature_f: float,
    gross_weight_lb: float,
    baseline_altitude_ft: float,
    driver_profile: str,
    artifact: Mapping,
) -> tuple[float, float]:
    """Run the stored 13->8->1 benchmark; it is not a production selector."""
    benchmark = artifact.get("nn_benchmark")
    if not benchmark or not benchmark.get("weights"):
        raise ValueError("Model E-Profile artifact does not contain an NN benchmark")
    vector = _nn_input(
        trace, temperature_f, gross_weight_lb, baseline_altitude_ft, driver_profile
    )
    mean = np.asarray(benchmark["scaler"]["mean"], dtype=float)
    scale = np.asarray(benchmark["scaler"]["scale"], dtype=float)
    scaled = (vector - mean) / np.where(scale == 0.0, 1.0, scale)
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        hidden = np.tanh(
            scaled @ np.asarray(benchmark["weights"][0], dtype=float)
            + np.asarray(benchmark["biases"][0], dtype=float)
        )
        output = (
            hidden @ np.asarray(benchmark["weights"][1], dtype=float)
            + np.asarray(benchmark["biases"][1], dtype=float)
        )
        raw = float(np.asarray(output).item())
    if not np.isfinite(raw):
        raise RuntimeError("Model E-Profile NN benchmark produced a non-finite prediction")
    return max(0.0, raw), raw


def _vehicle_from_artifact(artifact: Mapping) -> VehicleConfig:
    raw = artifact.get("vehicle_config", {})
    defaults = asdict(VehicleConfig())
    return VehicleConfig(**{name: raw.get(name, value) for name, value in defaults.items()})


def _nonnegative_power(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return result


def predict_from_trace(
    timestamps_seconds: Sequence[float],
    speeds_mph: Sequence[float],
    elevations_ft: Sequence[float],
    temperature_f: float,
    gross_weight_lb: float,
    driver_profile: str,
    *,
    hvac_mode: str | float = "off",
    base_aux_kw: float | None = None,
    epto_kw: float | None = None,
    model: Mapping | None = None,
    model_path: str | Path | None = None,
) -> dict:
    artifact = load_model_e_profile(model_path) if model is None else dict(model)
    vehicle = _vehicle_from_artifact(artifact)
    base_kw = _nonnegative_power(
        "base_aux_kw", vehicle.base_aux_kw if base_aux_kw is None else base_aux_kw
    )
    epto = _nonnegative_power(
        "epto_kw", vehicle.epto_kw if epto_kw is None else epto_kw
    )
    hvac_kw = resolve_hvac_kw(hvac_mode, artifact.get("hvac_modes", HVAC_MODES))
    simulation = simulate_trace_physics(
        timestamps_seconds,
        speeds_mph,
        elevations_ft,
        temperature_f,
        gross_weight_lb,
        hvac_mode=hvac_kw,
        base_aux_kw=base_kw,
        epto_kw=epto,
        vehicle=vehicle,
    )
    propulsion, raw = predict_propulsion_from_features(
        simulation.features,
        temperature_f,
        gross_weight_lb,
        float(elevations_ft[0]),
        driver_profile,
        artifact,
    )
    total = propulsion + simulation.base_aux_kwh + simulation.epto_kwh + simulation.hvac_kwh
    return {
        "model_version": artifact["model_version"],
        "driver_profile": driver_profile.lower(),
        "energy_kwh": total,
        "kwh_per_mile": total / simulation.features.distance_miles,
        "components_kwh": {
            "propulsion": propulsion,
            "base_aux": simulation.base_aux_kwh,
            "epto": simulation.epto_kwh,
            "hvac": simulation.hvac_kwh,
        },
        "raw_propulsion_kwh": raw,
        "behavior_metrics": asdict(simulation.features),
        "warnings": sorted(set(
            [*simulation.warnings, "synthetic_behavior_coefficients_not_vehicle_calibration"]
        )),
    }


__all__ = [
    "FEATURE_NAMES",
    "MODEL_VERSION",
    "NN_PROFILE_ORDER",
    "PROFILE_NAMES",
    "load_model_e_profile",
    "predict_from_trace",
    "predict_nn_benchmark_from_features",
    "predict_propulsion_from_features",
]
