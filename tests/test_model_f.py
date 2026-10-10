"""Physics, fitting-boundary and public-interface tests for Model F."""
from __future__ import annotations

from dataclasses import asdict
import inspect
import json
import math

import numpy as np
import pytest

from energy_model.model_f import (
    FEATURE_NAMES,
    HVAC_MODES,
    MODEL_VERSION,
    DriverBehaviorParams,
    VehicleConfig,
    air_density_kg_m3,
    load_model_f,
    predict_driver_profile,
    predict_from_trace,
    sample_driver_behavior,
    simulate_trace_physics,
    synthesize_speed_trace,
)
from train_driver_model import (
    convergence_check,
    create_route_templates,
    generate_propulsion_records,
    split_route_ids,
)


@pytest.fixture()
def model_artifact():
    return {
        "model_version": MODEL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "coefficients": {name: 1.0 / 0.92 for name in FEATURE_NAMES},
        "vehicle_config": asdict(VehicleConfig()),
        "hvac_modes": HVAC_MODES,
        "plausibility_band_kwh_per_mile": [0.85, 1.30],
        "training_domain": {
            "distance_miles": [1.0, 180.0],
            "free_flow_speed_mph": [15.0, 62.0],
            "average_speed_mph": [1.0, 62.0],
            "temperature_f": [5.0, 108.0],
            "gross_weight_lb": [7616.0, 19500.0],
            "baseline_altitude_ft": [0.0, 1640.0],
        },
    }


def test_public_model_f_api_uses_us_unit_names():
    for function in (predict_driver_profile, predict_from_trace):
        parameters = set(inspect.signature(function).parameters)
        assert not any("km" in name or "celsius" in name or "tonnes" in name for name in parameters)
    assert "distance_miles" in inspect.signature(predict_driver_profile).parameters
    assert "free_flow_speed_mph" in inspect.signature(predict_driver_profile).parameters


def test_constant_speed_flat_trace_matches_analytic_physics():
    vehicle = VehicleConfig(base_aux_kw=0.0, epto_kw=0.0)
    result = simulate_trace_physics(
        [0.0, 10.0], [10.0, 10.0], [100.0, 100.0], 68.0, 10000.0,
        base_aux_kw=0.0, epto_kw=0.0, vehicle=vehicle, enforce_trace_resolution=False,
    )
    mass = 10000.0 * 0.45359237
    speed = 10.0 * 0.44704
    rho = float(air_density_kg_m3(68.0, [100.0])[0])
    rolling = mass * 9.81 * vehicle.rolling_resistance
    aero = 0.5 * vehicle.drag_coefficient * vehicle.frontal_area_m2 * rho * speed**2
    expected = (rolling + aero) * speed * 10.0 / 3_600_000.0 / vehicle.drivetrain_efficiency
    assert result.propulsion_kwh == pytest.approx(expected, rel=1e-12)


def test_no_regen_downhill_and_auxiliary_floor():
    result = simulate_trace_physics(
        [0.0, 10.0], [10.0, 10.0], [1000.0, 0.0], 68.0, 10000.0,
        base_aux_kw=2.0, epto_kw=0.0, enforce_trace_resolution=False,
    )
    assert result.propulsion_kwh == 0.0
    assert result.total_kwh == pytest.approx(2.0 * 10.0 / 3600.0)
    assert result.total_kwh >= 0.0


def test_net_downhill_trace_keeps_local_positive_tractive_work(model_artifact):
    # The first interval accelerates on level ground; the second is a steep
    # descent.  Per-interval flooring must retain the first interval's work
    # instead of allowing the route-level descent to cancel it.
    physics = simulate_trace_physics(
        [0.0, 10.0, 20.0], [0.0, 20.0, 20.0], [1000.0, 1000.0, 0.0],
        68.0, 12000.0, base_aux_kw=0.0, epto_kw=0.0,
        enforce_trace_resolution=False,
    )
    assert physics.features.net_elevation_ft < 0.0
    assert physics.features.positive_tractive_work_kwh > 0.0
    assert physics.propulsion_kwh == pytest.approx(
        physics.features.positive_tractive_work_kwh / 0.92
    )
    predicted = predict_from_trace(
        [0.0, 10.0, 20.0], [0.0, 20.0, 20.0], [1000.0, 1000.0, 0.0],
        68.0, 12000.0, base_aux_kw=0.0, epto_kw=0.0, model=model_artifact,
    )
    assert predicted["components_kwh"]["propulsion"] == pytest.approx(
        physics.propulsion_kwh
    )


def test_hvac_addition_is_exact():
    off = simulate_trace_physics(
        [0.0, 120.0], [20.0, 20.0], [0.0, 0.0], 68.0, 10000.0,
        hvac_mode="off", enforce_trace_resolution=False,
    )
    maximum = simulate_trace_physics(
        [0.0, 120.0], [20.0, 20.0], [0.0, 0.0], 68.0, 10000.0,
        hvac_mode="max", enforce_trace_resolution=False,
    )
    assert maximum.total_kwh - off.total_kwh == pytest.approx(6.0 * 120.0 / 3600.0)


def test_trace_resolution_policy():
    with pytest.raises(ValueError, match="30 seconds"):
        simulate_trace_physics([0, 31], [10, 10], [0, 0], 68, 10000)
    result = simulate_trace_physics([0, 4], [10, 10], [0, 0], 68, 10000)
    assert "low_resolution_trace" in result.warnings


def test_synthetic_trace_integrates_to_requested_distance():
    behavior = DriverBehaviorParams(0.97, 2.0, 2.1, 5.0, 0.0)
    timestamps, speeds, distance = synthesize_speed_trace(
        3.0,
        35.0,
        behavior,
        traffic_state="free_flow",
        stop_positions_miles=[1.0, 2.0],
        stop_durations_seconds=[10.0, 12.0],
        rng=np.random.default_rng(1),
    )
    assert distance[-1] == pytest.approx(3.0)
    integrated = np.sum(
        0.5 * (speeds[:-1] + speeds[1:]) * 0.44704 * np.diff(timestamps)
    ) / 1609.344
    assert integrated == pytest.approx(3.0, rel=1e-10)
    assert np.max(np.diff(timestamps)) <= 12.0  # dwell intervals retain their exact endpoint


def test_aggressive_trace_has_more_pke_than_eco_on_same_route():
    eco = DriverBehaviorParams(0.90, 1.23, 1.34, 8.0, 0.0)
    aggressive = DriverBehaviorParams(1.0, 2.91, 3.24, 2.0, 0.0)
    values = {}
    for name, behavior in (("eco", eco), ("aggressive", aggressive)):
        timestamps, speeds, distance = synthesize_speed_trace(
            4.0, 35.0, behavior, traffic_state="free_flow",
            stop_positions_miles=[1.0, 2.0, 3.0], stop_durations_seconds=[8.0] * 3,
            rng=np.random.default_rng(2),
        )
        result = simulate_trace_physics(
            timestamps, speeds, np.zeros_like(distance), 68.0, 12000.0
        )
        values[name] = result.features.pke_mps2
    assert values["aggressive"] > values["eco"]


def test_continuous_driver_override_is_validated():
    with pytest.raises(ValueError, match="acceleration_mphps"):
        sample_driver_behavior(
            "normal",
            np.random.default_rng(1),
            DriverBehaviorParams(0.97, -1.0, 2.0, 5.0, 0.5),
        )


def test_profile_prediction_is_reproducible_and_nonnegative(model_artifact):
    kwargs = dict(
        distance_miles=2.0,
        free_flow_speed_mph=30.0,
        temperature_f=68.0,
        gross_weight_lb=12000.0,
        net_elevation_ft=-200.0,
        baseline_altitude_ft=500.0,
        route_class="urban",
        driver_profile="normal",
        n_draws=5,
        seed=7,
        model=model_artifact,
    )
    first = predict_driver_profile(**kwargs)
    second = predict_driver_profile(**kwargs)
    assert first == second
    assert first["energy_kwh"]["p10"] >= 0.0
    assert first["warnings"] == ["net_elevation_only"]


def test_profile_duration_override_controls_time_based_loads(model_artifact):
    result = predict_driver_profile(
        distance_miles=2.0,
        free_flow_speed_mph=20.0,
        temperature_f=68.0,
        gross_weight_lb=12000.0,
        net_elevation_ft=0.0,
        baseline_altitude_ft=100.0,
        route_class="urban",
        driver_profile="normal",
        duration_seconds=600.0,
        n_draws=3,
        seed=9,
        model=model_artifact,
    )
    assert result["behavior"]["duration_seconds"]["mean"] == pytest.approx(600.0)
    assert result["components_kwh"]["base_aux"]["mean"] == pytest.approx(5.0 / 6.0)
    assert "duration_override_applied" in result["warnings"]
    with pytest.raises(ValueError, match="shorter"):
        predict_driver_profile(
            2.0, 20.0, 68.0, 12000.0, 0.0, 100.0, "urban", "normal",
            duration_seconds=100.0, n_draws=1, model=model_artifact,
        )


def test_trace_predictor_clamps_raw_propulsion_not_total(model_artifact):
    model_artifact = dict(model_artifact)
    model_artifact["coefficients"] = {name: -1.0 for name in FEATURE_NAMES}
    result = predict_from_trace(
        [0.0, 10.0], [20.0, 20.0], [0.0, 0.0], 68.0, 12000.0,
        model=model_artifact,
    )
    assert result["raw_propulsion_kwh"] < 0.0
    assert result["components_kwh"]["propulsion"] == 0.0
    assert result["energy_kwh"] > 0.0


def test_artifact_round_trip(tmp_path, model_artifact):
    path = tmp_path / "model_f.json"
    path.write_text(json.dumps(model_artifact), encoding="utf-8")
    loaded = load_model_f(path)
    assert loaded["coefficients"] == model_artifact["coefficients"]
    assert loaded["source"] == str(path)


def test_route_group_split_has_no_leakage():
    routes = create_route_templates(20, seed=3)
    split = split_route_ids(routes, seed=4)
    train, validation, test = map(set, (split["train"], split["validation"], split["test"]))
    assert not train & validation
    assert not train & test
    assert not validation & test
    assert train | validation | test == {route.route_id for route in routes}


def test_hvac_rows_are_not_duplicated_in_propulsion_generation():
    route = create_route_templates(10, seed=5)[0]
    records = generate_propulsion_records([route], realizations=1, seed=6)
    assert len(records) == 3  # one row per profile, not four HVAC copies
    assert {record["driver_profile"] for record in records} == {"eco", "normal", "aggressive"}


def test_one_second_convergence_on_deterministic_sample():
    routes = create_route_templates(10, seed=8)
    result = convergence_check(routes, VehicleConfig(), fraction=0.1)
    assert result["pass"]
    assert result["energy_relative_error_max"] < 0.005
    assert result["pke_relative_error_max"] < 0.02
