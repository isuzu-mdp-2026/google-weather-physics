"""Model E predictor — pure-function interface.

Formula (identical to ``reg_model_e`` in ``train_regression_enhanced.py``)::

    grade = altitude_diff_m / distance_km           # m per km
    e_per_km = b0
             + b1 * v + b2 * T + b3 * W + b4 * altitude_diff_m + b5 * v**2
             + b6 * (W * grade) + b7 * (v * grade)
             + b8 * (v**2 * T) + b9 * (v**2 * altitude_m)
    energy_kwh = e_per_km * distance_km

Units: v in km/h, T in °C, W in tonnes (gross vehicle weight), altitudes in
metres, distance in km, output in kWh for the whole segment.

This module validates its inputs (finite numbers, distance > 0) but never
clips inputs or alters the prediction.  Out-of-domain use is the caller's
responsibility; use :func:`domain_violations` to detect it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

MI2KM = 1.60934

#: Coefficient names exactly as stored in ``enhanced_training_results.json``.
COEFFICIENT_KEYS = (
    "b0",
    "b1(v)",
    "b2(T)",
    "b3(W)",
    "b4(Δh)",
    "b5(v²)",
    "b6(W×grade)",
    "b7(v×grade)",
    "b8(v²×T)",
    "b9(v²×alt_m)",
)

#: Ranges of the synthetic training data (see ``generate_correlated_data``).
#: Net elevation change is additionally bounded by 4 % average grade.
TRAINING_DOMAIN = {
    "distance_km": (1.0 * MI2KM, 180.0 * MI2KM),
    "avg_speed_kmh": (15.0, 100.0),
    "temperature_c": (-15.0, 42.0),
    "weight_tonnes": (3.45, 8.85),
    "altitude_diff_m": (-200.0, 200.0),
    "altitude_m": (0.0, 500.0),
    "max_abs_grade": 0.04,
}

_DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / "enhanced_training_results.json"


def _as_finite(name: str, value) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}") from exc
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return x


def coefficients_to_list(coefficients) -> list[float]:
    """Accept a 10-vector, a dict keyed by ``COEFFICIENT_KEYS`` or by plain
    ``b0``..``b9``, and return ``[b0, ..., b9]`` as floats."""
    if isinstance(coefficients, Mapping):
        out = []
        for i, key in enumerate(COEFFICIENT_KEYS):
            plain = f"b{i}"
            if key in coefficients:
                out.append(coefficients[key])
            elif plain in coefficients:
                out.append(coefficients[plain])
            else:
                raise ValueError(f"missing coefficient {key!r} (or {plain!r})")
    elif isinstance(coefficients, Sequence) and not isinstance(coefficients, (str, bytes)):
        out = list(coefficients)
    else:
        raise ValueError("coefficients must be a sequence of 10 numbers or a mapping")
    if len(out) != len(COEFFICIENT_KEYS):
        raise ValueError(f"expected {len(COEFFICIENT_KEYS)} coefficients, got {len(out)}")
    return [_as_finite(f"b{i}", v) for i, v in enumerate(out)]


def predict_model_e(
    distance_km,
    avg_speed_kmh,
    temperature_c,
    weight_tonnes,
    altitude_diff_m,
    altitude_m,
    coefficients,
) -> float:
    """Return the Model E segment energy in kWh.

    Raises ``ValueError`` for non-finite inputs or ``distance_km <= 0``.
    No clipping is applied; the caller decides how to handle out-of-domain
    inputs (see :func:`domain_violations`).
    """
    d = _as_finite("distance_km", distance_km)
    if d <= 0:
        raise ValueError(f"distance_km must be > 0, got {distance_km!r}")
    v = _as_finite("avg_speed_kmh", avg_speed_kmh)
    t = _as_finite("temperature_c", temperature_c)
    w = _as_finite("weight_tonnes", weight_tonnes)
    dh = _as_finite("altitude_diff_m", altitude_diff_m)
    alt = _as_finite("altitude_m", altitude_m)
    b0, b1, b2, b3, b4, b5, b6, b7, b8, b9 = coefficients_to_list(coefficients)

    grade = dh / d
    e_per_km = (
        b0
        + b1 * v
        + b2 * t
        + b3 * w
        + b4 * dh
        + b5 * v ** 2
        + b6 * (w * grade)
        + b7 * (v * grade)
        + b8 * (v ** 2 * t)
        + b9 * (v ** 2 * alt)
    )
    return float(e_per_km * d)


def domain_violations(
    distance_km, avg_speed_kmh, temperature_c, weight_tonnes, altitude_diff_m, altitude_m
) -> list[str]:
    """List human-readable reasons an input lies outside the training domain.
    An empty list means the point is inside the domain."""
    checks = {
        "distance_km": distance_km,
        "avg_speed_kmh": avg_speed_kmh,
        "temperature_c": temperature_c,
        "weight_tonnes": weight_tonnes,
        "altitude_diff_m": altitude_diff_m,
        "altitude_m": altitude_m,
    }
    out = []
    for name, value in checks.items():
        lo, hi = TRAINING_DOMAIN[name]
        if not (lo <= value <= hi):
            out.append(f"{name}={value:g} outside [{lo:g}, {hi:g}]")
    if distance_km > 0:
        grade = altitude_diff_m / (distance_km * 1000.0)
        if abs(grade) > TRAINING_DOMAIN["max_abs_grade"]:
            out.append(
                f"average grade {grade * 100:+.2f}% exceeds "
                f"±{TRAINING_DOMAIN['max_abs_grade'] * 100:.0f}%"
            )
    return out


def load_model_e(path: str | Path | None = None) -> dict:
    """Load Model E from the training results JSON.

    Returns ``{"coefficients": [b0..b9], "coefficients_named": {...},
    "test_metrics": {...}, "description": str, "source": str}``.
    """
    p = Path(path) if path is not None else _DEFAULT_RESULTS
    with open(p, "r", encoding="utf-8") as f:
        results = json.load(f)
    block = results.get("model_e_aero_density")
    if block is None:
        raise ValueError(f"{p} has no 'model_e_aero_density' block")
    coefs = coefficients_to_list(block["coefficients"])
    return {
        "coefficients": coefs,
        "coefficients_named": dict(zip(COEFFICIENT_KEYS, coefs)),
        "test_metrics": block.get("test_metrics", {}),
        "description": block.get("description", ""),
        "source": str(p),
    }
