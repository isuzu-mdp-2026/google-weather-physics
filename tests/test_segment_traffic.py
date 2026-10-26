"""HERE / TomTom segment-speed parsing and trace generation (no network)."""
from __future__ import annotations

import json
import sys
import types

import numpy as np

from energy_model.model_f import (
    MILE_TO_M,
    MPH_TO_MPS,
    DRIVER_PROFILES,
    DriverBehaviorParams,
    apply_speed_wobble,
    synthesize_speed_trace,
)
from energy_model.segment_traffic import (
    RouteSpeedProfile,
    TrafficProviderError,
    build_here_routes_request,
    build_tomtom_route_request,
    decode_flexible_polyline,
    fetch_here_route_profile,
    generate_segment_speed_trace,
    parse_here_routes_response,
    parse_tomtom_flow_segment,
    parse_tomtom_route_response,
)


_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"


def _encode_value(value: int) -> str:
    out = ""
    while value > 0x1F:
        out += _ALPHABET[(value & 0x1F) | 0x20]
        value >>= 5
    return out + _ALPHABET[value]


def _encode_flexible(points, precision: int = 5, with_elevation: bool = True) -> str:
    """Minimal Flexible Polyline encoder, used only to build test payloads."""
    header = precision | ((3 if with_elevation else 0) << 4)  # third dimension 3 = elevation, precision 0
    out = _encode_value(1) + _encode_value(header)
    last = [0, 0, 0]
    for point in points:
        scaled = [round(point[0] * 10**precision), round(point[1] * 10**precision), round(point[2])]
        for k in range(3 if with_elevation else 2):
            delta = scaled[k] - last[k]
            out += _encode_value((delta << 1) ^ (delta >> 63))
            last[k] = scaled[k]
    return out


def _behavior(profile: str, noise: float = 0.0) -> DriverBehaviorParams:
    p = DRIVER_PROFILES[profile]
    return DriverBehaviorParams(p.speed_ratio_mean, p.acceleration_mphps_mean,
                                p.deceleration_mphps_mean, p.coast_lead_seconds_mean, noise)


def _here_payload() -> dict:
    # 41 points heading north, about 0.5 km apart (20 km), climbing 2 m per point.
    points = [(42.0 + 0.0045 * i, -83.0, 200 + 2 * i) for i in range(41)]
    half_m = 10_000
    return {"routes": [{"sections": [{
        "polyline": _encode_flexible(points),
        "summary": {"length": 2 * half_m, "duration": 400 + 2000, "baseDuration": 370 + 500},
        "spans": [
            {"offset": 0, "length": half_m, "duration": 400,
             "dynamicSpeedInfo": {"trafficSpeed": 25.0, "baseSpeed": 27.0, "turnTime": 0}},
            {"offset": 20, "length": half_m, "duration": 2000,
             "dynamicSpeedInfo": {"trafficSpeed": 5.0, "baseSpeed": 20.0, "turnTime": 0}},
        ],
    }]}]}


def test_decode_matches_here_documentation_example():
    # Example and decoded coordinates from the HERE Routing v8 span guide.
    points = decode_flexible_polyline("BGozinkDq77vZApLwCnfA7aQjL")
    expected = [(52.544820, 13.367221), (52.544820, 13.367040), (52.544860, 13.366540),
                (52.544860, 13.366110), (52.544868, 13.365932)]
    assert len(points) == len(expected)
    for got, want in zip(points, expected):
        assert abs(got[0] - want[0]) < 1e-6 and abs(got[1] - want[1]) < 1e-6
        assert got[2] is None


def test_decode_three_dimensional_round_trip():
    original = [(42.28, -83.74, 256), (42.29, -83.73, 261), (42.30, -83.70, 249)]
    decoded = decode_flexible_polyline(_encode_flexible(original))
    for got, want in zip(decoded, original):
        assert abs(got[0] - want[0]) < 1e-5 and abs(got[1] - want[1]) < 1e-5 and got[2] == want[2]


def test_parse_here_response():
    profile = parse_here_routes_response(_here_payload(), requested_at="2026-10-11T12:00:00+00:00")
    assert profile.source == "here_routing_v8"
    assert abs(profile.distance_miles - 20_000 / MILE_TO_M) < 1e-6
    assert profile.duration_seconds == 2400 and profile.free_flow_duration_seconds == 870
    fast, slow = profile.segments
    assert abs(fast.current_mph - 25.0 / MPH_TO_MPS) < 1e-9
    assert abs(slow.current_mph - 5.0 / MPH_TO_MPS) < 1e-9
    assert abs(slow.free_flow_mph - 20.0 / MPH_TO_MPS) < 1e-9
    assert abs(fast.end_miles - slow.start_miles) < 1e-9
    assert abs(slow.end_miles - profile.distance_miles) < 1e-6
    assert len(profile.elevation_ft) == 41
    assert abs(profile.elevation_ft[0] - 200 / 0.3048) < 1e-6
    assert abs(profile.elevation_ft[-1] - 280 / 0.3048) < 1e-6
    assert profile.warnings == ()


def test_parse_tomtom_response():
    payload = {"routes": [{
        "summary": {"lengthInMeters": 3000, "travelTimeInSeconds": 300, "noTrafficTravelTimeInSeconds": 200},
        "legs": [{"points": [{"latitude": 42.0, "longitude": -83.0}]}],
        "progress": [
            {"pointIndex": 0, "distanceInMeters": 0, "travelTimeInSeconds": 0},
            {"pointIndex": 5, "distanceInMeters": 2000, "travelTimeInSeconds": 100},
            {"pointIndex": 9, "distanceInMeters": 3000, "travelTimeInSeconds": 300},
        ],
    }]}
    profile = parse_tomtom_route_response(payload)
    assert profile.source == "tomtom_routing_v1"
    assert profile.free_flow_duration_seconds == 200
    first, second = profile.segments
    assert abs(first.current_mph - 20.0 / MPH_TO_MPS) < 1e-9
    assert abs(second.current_mph - 5.0 / MPH_TO_MPS) < 1e-9
    assert first.free_flow_mph is None
    assert "no_elevation" in profile.warnings


def test_parse_tomtom_flow_segment_units():
    payload = {"flowSegmentData": {"currentSpeed": 50, "freeFlowSpeed": 80, "confidence": 0.9, "roadClosure": False}}
    kmh = parse_tomtom_flow_segment(payload)
    mph = parse_tomtom_flow_segment(payload, unit="mph")
    assert abs(kmh["current_mph"] - 31.06855) < 1e-3 and mph["current_mph"] == 50.0
    assert kmh["confidence"] == 0.9 and kmh["road_closure"] is False


def test_bad_payloads_raise_stable_codes():
    for parser, payload in ((parse_here_routes_response, {"routes": []}),
                            (parse_tomtom_route_response, {}),
                            (parse_tomtom_route_response, {"routes": [{"summary": {}, "progress": []}]})):
        try:
            parser(payload)
        except TrafficProviderError as error:
            assert error.code in {"no_route", "bad_response"}
        else:
            raise AssertionError("expected TrafficProviderError")


def test_profile_round_trips_through_json():
    profile = parse_here_routes_response(_here_payload(), requested_at="2026-10-11T12:00:00+00:00")
    restored = RouteSpeedProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
    assert restored == profile


def test_trace_follows_segment_speeds_and_provider_duration():
    profile = parse_here_routes_response(_here_payload())
    seconds, mph, miles, elevation_ft, info = generate_segment_speed_trace(profile, _behavior("normal"))
    assert abs(miles[-1] - profile.distance_miles) < 1e-9
    assert mph[0] == 0.0 and mph[-1] == 0.0 and np.all(np.diff(seconds) > 0)
    assert abs(seconds[-1] / profile.duration_seconds - 1.0) < 0.05
    assert "provider_duration_not_reached_by_trace" not in info["warnings"]
    half = profile.segments[0].end_miles
    fast = mph[(miles > 0.2 * half) & (miles < 0.8 * half)]
    slow = mph[(miles > 1.2 * half) & (miles < 1.8 * half)]
    assert fast.mean() > 3.0 * slow.mean()
    assert abs(elevation_ft[0] - 200 / 0.3048) < 1e-6 and elevation_ft[-1] > elevation_ft[0]
    assert "no_stop_events_simulated" in info["warnings"]


def test_driver_changes_speed_more_in_free_flow_than_in_a_jam():
    profile = parse_here_routes_response(_here_payload())
    scale = generate_segment_speed_trace(profile, _behavior("normal"))[4]["speed_scale"]
    half = profile.segments[0].end_miles

    def cruise(driver: str) -> tuple[float, float]:
        _, mph, miles, _, _ = generate_segment_speed_trace(profile, _behavior(driver), speed_scale=scale)
        return (float(mph[(miles > 0.2 * half) & (miles < 0.8 * half)].mean()),
                float(mph[(miles > 1.2 * half) & (miles < 1.8 * half)].mean()))

    eco_fast, eco_slow = cruise("eco")
    agg_fast, agg_slow = cruise("aggressive")
    assert agg_fast > eco_fast and agg_slow >= eco_slow
    assert (agg_fast / eco_fast) > (agg_slow / eco_slow)


def test_stops_add_their_wait_time():
    profile = parse_here_routes_response(_here_payload())
    base = generate_segment_speed_trace(profile, _behavior("normal"), speed_scale=1.0)[0][-1]
    stopped = generate_segment_speed_trace(
        profile, _behavior("normal"), speed_scale=1.0,
        stop_positions_miles=[3.0], stop_durations_seconds=[45.0],
    )[0][-1]
    assert stopped > base + 45.0


def test_request_builders_and_missing_key():
    url, params = build_here_routes_request((42.28, -83.74), (42.33, -83.05), "K", gross_weight_kg=5443.1)
    assert url == "https://router.hereapi.com/v8/routes"
    assert params["origin"] == "42.280000,-83.740000" and params["transportMode"] == "truck"
    assert "dynamicSpeedInfo" in params["spans"] and "polyline" in params["return"]
    assert params["vehicle[grossWeight]"] == "5443"
    url, params = build_tomtom_route_request("42.28,-83.74", "42.33,-83.05", "K")
    assert url.endswith("/calculateRoute/42.28,-83.74:42.33,-83.05/json")
    assert params["extendedRouteRepresentation"] == ["distance", "travelTime"]
    for builder in (build_here_routes_request, build_tomtom_route_request):
        try:
            builder((0, 0), (1, 1), "")
        except TrafficProviderError as error:
            assert error.code == "missing_api_key"
        else:
            raise AssertionError("expected missing_api_key")


def test_fetch_maps_http_errors_without_leaking_the_key():
    secret = "SECRET-KEY-123"

    class _Response:
        def __init__(self, status, body=None):
            self.status_code, self._body = status, body

        def json(self):
            if self._body is None:
                raise ValueError("not json")
            return self._body

    fake = types.ModuleType("requests")
    fake.Timeout = type("Timeout", (Exception,), {})
    fake.RequestException = type("RequestException", (Exception,), {})
    outcome = {}

    def get(url, params=None, timeout=None):
        outcome["params"] = params
        result = outcome["next"]
        if isinstance(result, Exception):
            raise result
        return result

    fake.get = get
    saved = sys.modules.get("requests")
    sys.modules["requests"] = fake
    try:
        cases = ((_Response(401), "auth_failed"), (_Response(429), "rate_limited"),
                 (_Response(500), "http_error"), (_Response(200), "bad_response"),
                 (fake.Timeout(f"url?apiKey={secret}"), "timeout"),
                 (fake.RequestException(f"url?apiKey={secret}"), "network_error"))
        for result, code in cases:
            outcome["next"] = result
            try:
                fetch_here_route_profile((42.0, -83.0), (42.2, -83.0), api_key=secret)
            except TrafficProviderError as error:
                assert error.code == code and secret not in str(error)
            else:
                raise AssertionError(f"expected {code}")
        outcome["next"] = _Response(200, _here_payload())
        profile = fetch_here_route_profile((42.0, -83.0), (42.2, -83.0), api_key=secret)
        assert outcome["params"]["apiKey"] == secret and len(profile.segments) == 2
    finally:
        if saved is None:
            sys.modules.pop("requests", None)
        else:
            sys.modules["requests"] = saved


def test_wobble_is_shared_and_keeps_stops():
    t = np.arange(0.0, 20001.0)
    v = np.full_like(t, 50.0)
    v[:5] = v[-5:] = 0.0
    wobbled = apply_speed_wobble(t, v, 1.2, np.random.default_rng(3))
    assert np.all(wobbled[:5] == 0.0) and np.all(wobbled[-5:] == 0.0)
    assert abs(np.std(wobbled[5:-5] - 50.0) - 1.2) < 0.25  # long-run spread is the setting
    assert np.array_equal(apply_speed_wobble(t, v, 0.0, np.random.default_rng(3)), v)

    behavior = DriverBehaviorParams(0.97, 2.0, 2.1, 5.0, 1.2)
    times, speeds, miles = synthesize_speed_trace(
        5.0, 50.0, behavior, rng=np.random.default_rng(1), wobble="per_second"
    )
    assert miles[-1] == 5.0 and speeds[0] == 0.0 and speeds[-1] == 0.0
    cruise = speeds[(speeds > 0.9 * speeds.max())]
    assert np.std(cruise) > 0.3  # it drifts during the cruise, not just once per stretch
