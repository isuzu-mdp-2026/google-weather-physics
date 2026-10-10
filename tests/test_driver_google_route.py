"""Three-class driver history, Google traffic, and route-energy tests."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
import requests

from energy_model.driver_correction import (
    CORRECTION_FEATURES,
    CorrectionRecord,
    fit_correction_model,
    identity_correction_artifact,
    load_correction_artifact,
    make_correction_record,
    predict_corrected_propulsion,
    save_correction_artifact,
)
from energy_model.driver_history import (
    HistoricalTrip,
    build_driver_classifications,
    classify_driver_history,
    extract_trip_behavior,
)
from energy_model.driver_route import (
    generate_traffic_aware_trace,
    predict_driver_route_from_snapshot,
)
from energy_model.google_traffic import (
    GoogleRouteSnapshot,
    TrafficInterval,
    build_compute_routes_request,
    decode_polyline,
    fetch_google_route_snapshot,
    parse_compute_routes_response,
)
from energy_model.model_f import (
    DRIVER_PROFILES,
    FEATURE_NAMES,
    HVAC_MODES,
    MODEL_VERSION,
    DriverBehaviorParams,
    VehicleConfig,
    synthesize_speed_trace,
)


ENCODED = "_p~iF~ps|U_ulLnnqC_mqNvxq`@"


@pytest.fixture()
def model_f_artifact():
    return {
        "model_version": MODEL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "coefficients": {"positive_tractive_work_kwh": 1.0 / 0.92},
        "vehicle_config": asdict(VehicleConfig()),
        "hvac_modes": HVAC_MODES,
        "training_domain": {},
    }


@pytest.fixture()
def route_snapshot():
    points = decode_polyline(ENCODED)
    return GoogleRouteSnapshot(
        source="test_snapshot",
        requested_at="2026-09-29T12:00:00Z",
        departure_time="2026-09-29T13:00:00Z",
        traffic_model="BEST_GUESS",
        distance_miles=2.0,
        duration_seconds=360.0,
        static_duration_seconds=240.0,
        encoded_polyline=ENCODED,
        polyline_points=points,
        traffic_intervals=(
            TrafficInterval(0, 1, "NORMAL"),
            TrafficInterval(1, 2, "TRAFFIC_JAM"),
        ),
        elevation_samples_ft=(100.0, 130.0, 110.0),
    )


def test_google_request_and_polyline_response_are_traffic_aware():
    request = build_compute_routes_request(
        "42.2808,-83.7430",
        "42.3314,-83.0458",
        departure_time="now+1h",
        now=__import__("datetime").datetime(2026, 9, 29, 12, tzinfo=__import__("datetime").timezone.utc),
    )
    assert request["routingPreference"] == "TRAFFIC_AWARE_OPTIMAL"
    assert request["extraComputations"] == ["TRAFFIC_ON_POLYLINE"]
    assert request["departureTime"] == "2026-09-29T13:00:00Z"
    payload = {
        "routes": [{
            "distanceMeters": 3218.688,
            "duration": "360s",
            "staticDuration": "240s",
            "polyline": {"encodedPolyline": ENCODED},
            "travelAdvisory": {"speedReadingIntervals": [
                {"endPolylinePointIndex": 1, "speed": "NORMAL"},
                {"startPolylinePointIndex": 1, "endPolylinePointIndex": 2, "speed": "TRAFFIC_JAM"},
            ]},
        }]
    }
    snapshot = parse_compute_routes_response(payload)
    fractions = snapshot.traffic_distance_fractions()
    assert snapshot.distance_miles == pytest.approx(2.0)
    assert snapshot.congestion_ratio == pytest.approx(1.5)
    assert sum(fractions.values()) == pytest.approx(1.0)
    assert fractions["traffic_jam"] > 0


class _FailingSession:
    def post(self, *args, **kwargs):
        raise requests.exceptions.ConnectionError("offline")


def test_google_failure_uses_saved_snapshot(route_snapshot):
    result = fetch_google_route_snapshot(
        "A",
        "B",
        api_key="not-used",
        session=_FailingSession(),
        fallback_snapshot=route_snapshot,
    )
    assert result.distance_miles == route_snapshot.distance_miles
    assert "cached_route_snapshot" in result.warnings
    assert "traffic_unavailable" in result.warnings


def _historical_trip(driver: str, trip_index: int, profile: str) -> HistoricalTrip:
    p = DRIVER_PROFILES[profile]
    behavior = DriverBehaviorParams(
        p.speed_ratio_mean,
        p.acceleration_mphps_mean,
        p.deceleration_mphps_mean,
        p.coast_lead_seconds_mean,
        p.speed_noise_mph,
    )
    timestamps, speeds, distances = synthesize_speed_trace(
        2.0,
        35.0,
        behavior,
        traffic_state="free_flow",
        stop_positions_miles=[0.7, 1.4],
        stop_durations_seconds=[8.0, 8.0],
        rng=np.random.default_rng(100 + trip_index),
    )
    return HistoricalTrip(
        trip_id=f"{driver}_{trip_index}",
        driver_id=driver,
        route_id=f"route_{trip_index}",
        departure_time=f"2026-09-{trip_index + 1:02d}T12:00:00+00:00",
        timestamps_seconds=tuple(timestamps),
        speeds_mph=tuple(speeds),
        actual_battery_kwh=3.0,
        gross_weight_lb=12000.0,
        temperature_f=68.0,
        elevations_ft=tuple(np.zeros_like(distances)),
        free_flow_speed_mph=35.0,
    )


def test_history_reduces_each_driver_to_one_of_three_shared_classes():
    trips = [
        *[_historical_trip("eco_driver", i, "eco") for i in range(8)],
        *[_historical_trip("aggressive_driver", i, "aggressive") for i in range(8)],
    ]
    profiles = build_driver_classifications(trips)
    assert profiles["eco_driver"].driver_profile == "eco"
    assert profiles["aggressive_driver"].driver_profile == "aggressive"
    assert profiles["aggressive_driver"].behavior_means["acceleration_mphps"] > profiles["eco_driver"].behavior_means["acceleration_mphps"]
    assert set(profiles["eco_driver"].probabilities) == {"eco", "normal", "aggressive"}


def test_history_is_temporal_and_limited_history_warns():
    trips = [_historical_trip("d", 0, "aggressive"), _historical_trip("d", 1, "aggressive")]
    result = classify_driver_history(trips, "d", as_of="2026-09-02T00:00:00+00:00")
    assert result.n_trips == 1
    assert "limited_driver_history" in result.warnings
    missing = classify_driver_history(trips, "unknown")
    assert missing.driver_profile == "normal"
    assert "driver_history_unavailable" in missing.warnings


def test_trip_behavior_reports_inferred_traffic():
    metrics = extract_trip_behavior(_historical_trip("d", 0, "normal"))
    assert metrics.distance_miles == pytest.approx(2.0, rel=1e-10)
    assert "traffic_inferred" in metrics.warnings
    assert metrics.pke_mps2 >= 0


def _correction_records(count: int = 30):
    records = []
    for index in range(count):
        physics = 4.0 + index * 0.1
        congestion = 1.0 + (index % 5) * 0.1
        actual = physics * 1.12 * np.exp(0.08 * (congestion - 1.2))
        values = {
            "model_f_propulsion_kwh_per_mile": physics / 5.0,
            "pke_mps2": 0.01 + 0.002 * (index % 3),
            "idle_fraction": 0.02 * (index % 4),
            "average_speed_mph": 35.0 / congestion,
            "congestion_ratio": congestion,
            "traffic_jam_fraction": max(0.0, congestion - 1.0),
            "temperature_delta_f": float((index % 7) - 3),
            "gross_weight_klb": 12.0 + (index % 4),
        }
        records.append(CorrectionRecord(
            trip_id=f"t{index}", driver_id=f"d{index % 3}", route_id=f"r{index % 6}",
            route_class=("urban" if index % 2 else "suburban"),
            traffic_level=("moderate" if congestion < 1.35 else "congested"),
            driver_profile=("eco", "normal", "aggressive")[index % 3],
            actual_total_kwh=float(actual + 1), actual_propulsion_kwh=float(actual),
            model_f_propulsion_kwh=physics, auxiliary_kwh=1.0,
            warnings=(), **values,
        ))
    return records


def test_correction_uses_route_group_cv_and_round_trips(tmp_path):
    artifact = fit_correction_model(_correction_records(), seed=4)
    assert artifact["route_groups_disjoint_in_cv"]
    assert artifact["status"] == "experimental"
    assert artifact["selected_model"] in {"ridge", "tiny_nn"}
    path = tmp_path / "correction.json"
    save_correction_artifact(path, artifact)
    loaded = load_correction_artifact(path)
    features = _correction_records(1)[0].feature_vector()
    prediction = predict_corrected_propulsion(4.0, features, loaded)
    assert prediction["propulsion_kwh"] > 0
    assert prediction["selected_model"] == artifact["selected_model"]


def test_real_trip_label_subtracts_aux_and_rejects_nonpositive(model_f_artifact):
    trip = _historical_trip("d", 0, "normal")
    record = make_correction_record(trip, driver_profile="normal", model_f=model_f_artifact)
    duration_h = (trip.timestamps_seconds[-1] - trip.timestamps_seconds[0]) / 3600.0
    assert record.actual_propulsion_kwh == pytest.approx(
        trip.actual_battery_kwh - (trip.base_aux_kw + trip.epto_kw) * duration_h
    )
    bad = HistoricalTrip(**{**asdict(trip), "actual_battery_kwh": 0.01})
    with pytest.raises(ValueError, match="non-positive"):
        make_correction_record(bad, driver_profile="normal", model_f=model_f_artifact)


def test_traffic_trace_is_one_second_and_integrates_distance(route_snapshot):
    p = DRIVER_PROFILES["normal"]
    behavior = DriverBehaviorParams(
        p.speed_ratio_mean, p.acceleration_mphps_mean, p.deceleration_mphps_mean,
        p.coast_lead_seconds_mean, 0.0,
    )
    timestamps, speeds, distances, elevations, _ = generate_traffic_aware_trace(
        route_snapshot, behavior, seed=8
    )
    integrated = np.sum(
        0.5 * (speeds[:-1] + speeds[1:]) * 0.44704 * np.diff(timestamps)
    ) / 1609.344
    assert np.max(np.diff(timestamps)) <= 1.0 + 1e-9
    assert distances[-1] == pytest.approx(route_snapshot.distance_miles)
    assert integrated == pytest.approx(route_snapshot.distance_miles, rel=1e-9)
    assert len(timestamps) == len(speeds) == len(elevations)


def test_route_prediction_reproducible_nonnegative_and_hvac_exact(
    route_snapshot, model_f_artifact
):
    kwargs = dict(
        snapshot=route_snapshot,
        driver_id="d1",
        driver_profile="aggressive",
        temperature_f=68.0,
        gross_weight_lb=12000.0,
        epto_kw=5.0,
        n_draws=3,
        seed=9,
        model_f=model_f_artifact,
        correction=identity_correction_artifact(),
    )
    off = predict_driver_route_from_snapshot(hvac_mode="off", **kwargs)
    repeat = predict_driver_route_from_snapshot(hvac_mode="off", **kwargs)
    maximum = predict_driver_route_from_snapshot(hvac_mode="max", **kwargs)
    assert off == repeat
    assert off["energy_kwh"]["p10"] >= 0
    assert maximum["components_kwh"]["hvac"]["mean"] == pytest.approx(
        6.0 * maximum["duration_seconds"]["mean"] / 3600.0
    )
    assert maximum["energy_kwh"]["mean"] - off["energy_kwh"]["mean"] == pytest.approx(
        maximum["components_kwh"]["hvac"]["mean"]
    )


def test_route_prediction_defaults_missing_driver_to_normal(route_snapshot, model_f_artifact):
    result = predict_driver_route_from_snapshot(
        route_snapshot,
        driver_id="unknown",
        temperature_f=68.0,
        gross_weight_lb=12000.0,
        n_draws=1,
        model_f=model_f_artifact,
    )
    assert result["driver_profile"] == "normal"
    assert result["energy_model"] == "model_f"
    assert "driver_history_unavailable" in result["warnings"]
    assert "correction_untrained" in result["warnings"]
    assert result["assumptions"]["driver_classes"] == ["eco", "normal", "aggressive"]


def test_correction_schema_has_exact_eight_inputs():
    assert len(CORRECTION_FEATURES) == 8
    identity = identity_correction_artifact()
    assert identity["selected_model"] == "global_scale"


def test_backend_offline_snapshot_endpoint(route_snapshot, monkeypatch):
    import route_optimizer_backend as backend

    monkeypatch.setattr(backend, "DRIVER_PROFILES_PATH", "")
    monkeypatch.setattr(backend, "DRIVER_CORRECTION_PATH", "")
    client = backend.app.test_client()
    response = client.post(
        "/api/energy/predict-driver-route",
        json={
            "driver_id": "driver_A",
            "driver_profile": "eco",
            "route_snapshot": route_snapshot.to_dict(),
            "gross_weight_lb": 12000,
            "temperature_f": 68,
            "hvac_mode": "off",
            "n_draws": 1,
            "seed": 3,
        },
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["prediction"]["driver_profile"] == "eco"
    assert payload["prediction"]["energy_kwh"]["mean"] >= 0
    assert "driver_correction_unconfigured" in payload["prediction"]["warnings"]


def test_route_profile_linear_is_reproducible_and_skips_correction(route_snapshot):
    kwargs = dict(
        snapshot=route_snapshot,
        driver_id="driver_A",
        driver_profile="aggressive",
        temperature_f=68.0,
        gross_weight_lb=12000.0,
        hvac_mode="eco",
        n_draws=2,
        seed=7,
        energy_model="profile_linear",
    )
    first = predict_driver_route_from_snapshot(**kwargs)
    assert first == predict_driver_route_from_snapshot(**kwargs)
    exaggerated = identity_correction_artifact()
    exaggerated["global_scale"] = 10.0
    assert first == predict_driver_route_from_snapshot(
        correction=exaggerated, **kwargs
    )
    assert first["energy_model"] == "profile_linear"
    assert first["correction_status"] == "not_applied"
    assert "correction_untrained" not in first["warnings"]
    assert first["energy_kwh"]["p10"] >= 0.0


def test_backend_profile_linear_requires_configured_artifact(route_snapshot, monkeypatch):
    import route_optimizer_backend as backend

    monkeypatch.setattr(backend, "DRIVER_PROFILES_PATH", "")
    monkeypatch.setattr(backend, "DRIVER_PROFILE_LINEAR_PATH", "")
    response = backend.app.test_client().post(
        "/api/energy/predict-driver-route",
        json={
            "energy_model": "profile_linear",
            "driver_id": "driver_A",
            "driver_profile": "eco",
            "route_snapshot": route_snapshot.to_dict(),
            "gross_weight_lb": 12000,
            "temperature_f": 68,
            "n_draws": 1,
        },
    )
    assert response.status_code == 400
    assert "DRIVER_PROFILE_LINEAR_PATH" in response.get_json()["message"]


def test_backend_selects_profile_linear_when_configured(route_snapshot, monkeypatch):
    import route_optimizer_backend as backend

    artifact = str(Path(__file__).resolve().parents[1] / "model_e_profile_results.json")
    monkeypatch.setattr(backend, "DRIVER_PROFILES_PATH", "")
    monkeypatch.setattr(backend, "DRIVER_PROFILE_LINEAR_PATH", artifact)
    response = backend.app.test_client().post(
        "/api/energy/predict-driver-route",
        json={
            "energy_model": "profile_linear",
            "driver_id": "driver_A",
            "driver_profile": "eco",
            "route_snapshot": route_snapshot.to_dict(),
            "gross_weight_lb": 12000,
            "temperature_f": 68,
            "n_draws": 1,
            "seed": 3,
        },
    )
    assert response.status_code == 200
    prediction = response.get_json()["prediction"]
    assert prediction["energy_model"] == "profile_linear"
    assert prediction["driver_profile"] == "eco"
    assert prediction["correction_status"] == "not_applied"
    assert "driver_correction_unconfigured" not in prediction["warnings"]
