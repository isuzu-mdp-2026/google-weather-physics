"""Three-table Model E-Profile artifact and inference tests."""
from __future__ import annotations

from dataclasses import asdict
import csv
import json
import math
from pathlib import Path

import pytest

from energy_model.model_e_driver import FEATURE_NAMES
from energy_model.model_e_profile import (
    MODEL_VERSION,
    PROFILE_NAMES,
    load_model_e_profile,
    predict_from_trace,
    predict_nn_benchmark_from_features,
)
from energy_model.model_f import HVAC_MODES, VehicleConfig, simulate_trace_physics


ROOT = Path(__file__).resolve().parents[1]


def _simple_artifact() -> dict:
    tables = {}
    for profile, coefficient in zip(PROFILE_NAMES, (1.0, 2.0, 3.0)):
        table = {name: 0.0 for name in FEATURE_NAMES}
        table["distance_miles"] = coefficient
        tables[profile] = table
    return {
        "model_version": MODEL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "coefficient_tables": tables,
        "vehicle_config": asdict(VehicleConfig()),
        "hvac_modes": HVAC_MODES,
    }


def test_fitted_artifact_has_three_distinct_partial_pooled_tables():
    artifact = load_model_e_profile()
    assert artifact["status"] == "accepted_synthetic"
    assert tuple(artifact["profile_names"]) == PROFILE_NAMES
    assert set(artifact["coefficient_tables"]) == set(PROFILE_NAMES)
    assert all(
        set(artifact["coefficient_tables"][profile]) == set(FEATURE_NAMES)
        for profile in PROFILE_NAMES
    )
    assert any(
        abs(value) > 1e-12
        for delta in artifact["profile_deltas"].values()
        for value in delta.values()
    )
    serialized = {
        tuple(artifact["coefficient_tables"][profile][name] for name in FEATURE_NAMES)
        for profile in PROFILE_NAMES
    }
    assert len(serialized) == 3
    assert artifact["training_label"] == (
        "synthetic_behavior_coefficients_not_vehicle_calibration"
    )


def test_fitted_artifact_round_trip_preserves_predictions(tmp_path):
    source = json.loads((ROOT / "model_e_profile_results.json").read_text())
    copied = tmp_path / "profile.json"
    copied.write_text(json.dumps(source), encoding="utf-8")
    original = load_model_e_profile()
    loaded = load_model_e_profile(copied)
    kwargs = dict(
        timestamps_seconds=[0.0, 1.0, 2.0],
        speeds_mph=[20.0, 25.0, 25.0],
        elevations_ft=[100.0, 101.0, 101.0],
        temperature_f=68.0,
        gross_weight_lb=12000.0,
        driver_profile="normal",
    )
    assert predict_from_trace(model=loaded, **kwargs)["energy_kwh"] == pytest.approx(
        predict_from_trace(model=original, **kwargs)["energy_kwh"]
    )


def test_profile_selection_uses_the_requested_table_and_hvac_is_exact():
    artifact = _simple_artifact()
    kwargs = dict(
        timestamps_seconds=[0.0, 1.0, 2.0],
        speeds_mph=[30.0, 30.0, 30.0],
        elevations_ft=[0.0, 0.0, 0.0],
        temperature_f=68.0,
        gross_weight_lb=10000.0,
        model=artifact,
    )
    eco = predict_from_trace(driver_profile="eco", hvac_mode="off", **kwargs)
    aggressive = predict_from_trace(
        driver_profile="aggressive", hvac_mode="off", **kwargs
    )
    maximum = predict_from_trace(driver_profile="eco", hvac_mode="max", **kwargs)
    assert aggressive["components_kwh"]["propulsion"] == pytest.approx(
        3.0 * eco["components_kwh"]["propulsion"]
    )
    assert maximum["energy_kwh"] - eco["energy_kwh"] == pytest.approx(
        6.0 * 2.0 / 3600.0
    )
    assert min(eco["energy_kwh"], aggressive["energy_kwh"]) >= 0.0


def test_synthetic_nn_benchmark_is_13_to_8_to_1_and_finite():
    artifact = load_model_e_profile()
    assert artifact["nn_benchmark"]["architecture"] == [13, 8, 1]
    simulation = simulate_trace_physics(
        [0.0, 1.0, 2.0],
        [20.0, 25.0, 25.0],
        [100.0, 101.0, 101.0],
        68.0,
        12000.0,
    )
    prediction, raw = predict_nn_benchmark_from_features(
        simulation.features, 68.0, 12000.0, 100.0, "normal", artifact
    )
    assert prediction >= 0.0
    assert math.isfinite(raw)


def test_training_rows_are_unique_and_route_splits_do_not_leak():
    dataset = ROOT / "analysis" / "results" / "model_f_synthetic_data.csv"
    with dataset.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["hvac_mode"] == "off"]
    assert len(rows) == 4800
    keys = {
        (row["route_id"], row["driver_profile"], row["realization_id"])
        for row in rows
    }
    assert len(keys) == 4800
    route_splits = {}
    for row in rows:
        route_splits.setdefault(row["route_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in route_splits.values())
    artifact = load_model_e_profile()
    assert artifact["data_generation"]["split_route_counts"] == {
        "train": 560,
        "validation": 120,
        "test": 120,
    }
    assert artifact["data_generation"]["hvac_rows_used_for_propulsion_fit"] == 0
    assert artifact["acceptance"]["overall_mae_within_2pct_of_shared"]
    assert artifact["acceptance"]["each_profile_mae_within_5pct_of_shared"]
    assert artifact["acceptance"]["train_test_mape_gap_at_most_2pp"]
