"""Frozen Model E predictions to catch unintended coefficient or formula drift.

Known physical defects are explicitly labeled in the fixture. Updating these
values requires reviewing the model change, not silently regenerating them.
"""
import json
import math
from pathlib import Path

import pytest

from energy_model import domain_violations, load_model_e, predict_model_e

CASES = json.loads((Path(__file__).parent / "fixtures" / "model_e_regression_cases.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_frozen_prediction(case):
    coefficients = load_model_e()["coefficients"]
    actual = predict_model_e(*case["inputs"], coefficients)
    assert math.isclose(actual, case["expected_kwh"], rel_tol=0, abs_tol=1e-9)
    assert (not domain_violations(*case["inputs"])) is case["in_domain"]
