"""Model E predictor: equivalence with the training-script formula, input
validation, and coefficient-loading behaviour."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from energy_model import (
    COEFFICIENT_KEYS,
    MI2KM,
    domain_violations,
    load_model_e,
    predict_model_e,
)
from energy_model.model_e import coefficients_to_list
from train_regression_enhanced import reg_model_e

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "enhanced_training_results.json"


@pytest.fixture(scope="module")
def model():
    return load_model_e(RESULTS)


def _in_domain_points(n=25, seed=7):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        d = float(rng.uniform(1.0 * MI2KM, 180.0 * MI2KM))
        max_dh = min(d * 1000 * 0.04, 200.0)
        pts.append(
            (
                d,
                float(rng.uniform(15, 100)),
                float(rng.uniform(-15, 42)),
                float(rng.uniform(3.45, 8.85)),
                float(rng.uniform(-max_dh, max_dh)),
                float(rng.uniform(0, 500)),
            )
        )
    return pts


def test_matches_training_formula_on_in_domain_points(model):
    coefs = model["coefficients"]
    for d, v, t, w, dh, alt in _in_domain_points():
        X = tuple(np.array([x]) for x in (d, v, t, w, dh, alt))
        expected = float(reg_model_e(X, *coefs)[0])
        got = predict_model_e(d, v, t, w, dh, alt, coefs)
        assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12)


def test_named_and_positional_coefficients_agree(model):
    args = (48.3, 60.0, 20.0, 6.5, 0.0, 100.0)
    a = predict_model_e(*args, model["coefficients"])
    b = predict_model_e(*args, model["coefficients_named"])
    c = predict_model_e(*args, {f"b{i}": v for i, v in enumerate(model["coefficients"])})
    assert a == b == c


def test_loader_reads_exactly_the_json_values(model):
    raw = json.loads(RESULTS.read_text(encoding="utf-8"))["model_e_aero_density"]
    for key, value in zip(COEFFICIENT_KEYS, model["coefficients"]):
        assert raw["coefficients"][key] == value
    assert model["test_metrics"]["mae"] == raw["test_metrics"]["mae"]


@pytest.mark.parametrize("bad_distance", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_rejects_bad_distance(model, bad_distance):
    with pytest.raises(ValueError):
        predict_model_e(bad_distance, 60.0, 20.0, 6.5, 0.0, 100.0, model["coefficients"])


@pytest.mark.parametrize("index", range(1, 6))
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "60"])
def test_rejects_non_finite_or_non_numeric_inputs(model, index, bad):
    args = [48.3, 60.0, 20.0, 6.5, 0.0, 100.0]
    args[index] = bad
    with pytest.raises(ValueError):
        predict_model_e(*args, model["coefficients"])


def test_rejects_wrong_coefficient_count():
    with pytest.raises(ValueError):
        coefficients_to_list([0.1] * 9)
    with pytest.raises(ValueError):
        coefficients_to_list({"b0": 1.0})


def test_no_silent_clipping_outside_domain(model):
    """Out-of-domain inputs must be evaluated as-is, not clipped."""
    coefs = model["coefficients"]
    inside = predict_model_e(48.3, 100.0, 20.0, 6.5, 0.0, 100.0, coefs)
    outside = predict_model_e(48.3, 130.0, 20.0, 6.5, 0.0, 100.0, coefs)
    assert outside != inside
    assert domain_violations(48.3, 130.0, 20.0, 6.5, 0.0, 100.0)
    assert not domain_violations(48.3, 60.0, 20.0, 6.5, 0.0, 100.0)


def test_domain_flags_steep_grade():
    v = domain_violations(2.0, 40.0, 20.0, 6.5, 150.0, 100.0)  # 7.5 % grade
    assert any("grade" in msg for msg in v)


def test_baseline_scenario_is_plausible(model):
    """Half-load suburban leg should land in the Isuzu 0.85–1.30 kWh/mile band."""
    kwh = predict_model_e(48.3, 60.0, 20.0, 6.5, 0.0, 100.0, model["coefficients"])
    per_mile = kwh / (48.3 / MI2KM)
    assert 0.85 <= per_mile <= 1.30
