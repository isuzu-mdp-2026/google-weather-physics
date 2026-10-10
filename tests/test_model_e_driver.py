"""Model E-Driver feature and inference behavior."""
from __future__ import annotations

from dataclasses import asdict
import json

import pytest

from energy_model.model_e_driver import (
    FEATURE_NAMES,
    MODEL_VERSION,
    load_model_e_driver,
    predict_from_trace,
)
from energy_model.model_f import HVAC_MODES, VehicleConfig, simulate_trace_physics


def _artifact(distance_coefficient: float = 1.0) -> dict:
    coefficients = {name: 0.0 for name in FEATURE_NAMES}
    coefficients["distance_miles"] = distance_coefficient
    return {
        "model_version": MODEL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "coefficients": coefficients,
        "vehicle_config": asdict(VehicleConfig()),
        "hvac_modes": HVAC_MODES,
        "plausibility_band_kwh_per_mile": [0.85, 1.30],
    }


def test_aero_speed_squared_is_exact_distance_weighted_summary():
    result = simulate_trace_physics(
        [0.0, 1.0, 2.0],
        [20.0, 20.0, 40.0],
        [0.0, 0.0, 0.0],
        68.0,
        10000.0,
        enforce_trace_resolution=False,
    )
    # Interval midpoint speeds are 20 and 30 mph:
    # (20^3 + 30^3) / (20 + 30) = 700 mph^2.
    assert result.features.aerodynamic_speed_squared_mph2 == pytest.approx(700.0)
    assert result.features.aerodynamic_speed_squared_mph2 != pytest.approx(
        result.features.average_speed_mph**2
    )


def test_constant_speed_aero_summary_equals_speed_squared():
    result = simulate_trace_physics(
        [0.0, 10.0], [30.0, 30.0], [0.0, 0.0], 68.0, 10000.0,
        enforce_trace_resolution=False,
    )
    assert result.features.aerodynamic_speed_squared_mph2 == pytest.approx(30.0**2)


def test_hvac_and_other_auxiliary_energy_are_added_directly():
    result = predict_from_trace(
        [0.0, 30.0], [30.0, 30.0], [0.0, 0.0], 68.0, 10000.0,
        hvac_mode="max", model=_artifact(),
    )
    expected_distance = 30.0 * 30.0 / 3600.0
    assert result["components_kwh"]["propulsion"] == pytest.approx(expected_distance)
    assert result["components_kwh"]["base_aux"] == pytest.approx(5.0 * 30.0 / 3600.0)
    assert result["components_kwh"]["epto"] == pytest.approx(5.0 * 30.0 / 3600.0)
    assert result["components_kwh"]["hvac"] == pytest.approx(6.0 * 30.0 / 3600.0)


def test_negative_raw_propulsion_is_floored_before_auxiliaries():
    result = predict_from_trace(
        [0.0, 10.0], [20.0, 20.0], [0.0, 0.0], 68.0, 10000.0,
        model=_artifact(distance_coefficient=-10.0),
    )
    assert result["raw_propulsion_kwh"] < 0.0
    assert result["components_kwh"]["propulsion"] == 0.0
    assert result["energy_kwh"] == pytest.approx(10.0 * 10.0 / 3600.0)


def test_feature_schema_has_no_driver_profile_or_duplicate_average_speed_squared():
    assert not any("profile" in name for name in FEATURE_NAMES)
    assert "aero_speed_squared_mph2_distance_miles" in FEATURE_NAMES
    assert "average_speed_squared_mph2_distance_miles" not in FEATURE_NAMES


def test_artifact_round_trip(tmp_path):
    path = tmp_path / "model_e_driver.json"
    path.write_text(json.dumps(_artifact()), encoding="utf-8")
    loaded = load_model_e_driver(path)
    assert loaded["coefficients"]["distance_miles"] == 1.0
    assert loaded["source"] == str(path)
