"""Traffic probe: request construction and response parsing with mock
payloads. No network access, no API key required."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from analysis import traffic_data_probe as probe

NOW = datetime(2026, 9, 14, 12, 0, tzinfo=timezone.utc)
ORIGIN = "33.8583,-118.0939"
DEST = "33.8366,-117.9143"

GOOD_PAYLOAD = {
    "routes": [{
        "distanceMeters": 21456,
        "duration": "2214s",
        "staticDuration": "1680s",
        "routeLabels": ["DEFAULT_ROUTE"],
    }]
}


def test_build_request_shape():
    body = probe.build_request(ORIGIN, DEST, "now", now=NOW)
    assert body["travelMode"] == "DRIVE"
    assert body["routingPreference"] == "TRAFFIC_AWARE_OPTIMAL"
    assert body["trafficModel"] == "BEST_GUESS"
    assert "departureTime" not in body  # 'now' → API default
    assert body["origin"]["location"]["latLng"] == {"latitude": 33.8583, "longitude": -118.0939}


def test_future_departure_is_rfc3339():
    body = probe.build_request(ORIGIN, DEST, "now+30m", now=NOW)
    assert body["departureTime"] == "2026-09-14T12:30:00Z"


def test_past_departure_rejected():
    past = (NOW - timedelta(days=1)).isoformat()
    with pytest.raises(probe.ProbeError) as e:
        probe.build_request(ORIGIN, DEST, past, now=NOW)
    assert e.value.code == "bad_departure_time"


@pytest.mark.parametrize("bad", ["33.8", "abc,def", "95,0", "33.8,-200"])
def test_bad_coordinates_rejected(bad):
    with pytest.raises(probe.ProbeError) as e:
        probe.build_request(bad, DEST, now=NOW)
    assert e.value.code == "bad_coordinates"


def test_redacted_request_never_contains_key(monkeypatch):
    monkeypatch.setenv(probe.ENV_KEY, "SECRET-KEY-123")
    text = json.dumps(probe.redacted_request(probe.build_request(ORIGIN, DEST, now=NOW)))
    assert "SECRET-KEY-123" not in text
    assert "X-Goog-FieldMask" in text


def test_parse_good_response():
    r = probe.parse_routes_response(GOOD_PAYLOAD, requested_at="2026-09-14T12:00:00+00:00")
    assert r["source"] == "google_routes"
    assert r["distance_m"] == 21456
    assert r["duration_s"] == 2214
    assert r["static_duration_s"] == 1680
    assert r["traffic_delay_s"] == 534
    assert r["congestion_ratio"] == pytest.approx(2214 / 1680)
    assert r["avg_speed_kmh"] == pytest.approx(21.456 / (2214 / 3600))
    assert r["static_avg_speed_kmh"] == pytest.approx(21.456 / (1680 / 3600))
    assert r["fallback_used"] is False
    assert set(r) >= {"source", "requested_at", "distance_m", "duration_s", "static_duration_s",
                      "traffic_delay_s", "congestion_ratio", "avg_speed_kmh",
                      "static_avg_speed_kmh", "fallback_used"}


def test_parse_fractional_duration():
    payload = json.loads(json.dumps(GOOD_PAYLOAD))
    payload["routes"][0]["duration"] = "2214.5s"
    assert probe.parse_routes_response(payload)["duration_s"] == 2214.5


def test_fallback_flagged():
    payload = dict(GOOD_PAYLOAD, fallbackInfo={"routingMode": "FALLBACK_TRAFFIC_UNAWARE",
                                               "reason": "SERVER_ERROR"})
    r = probe.parse_routes_response(payload)
    assert r["fallback_used"] is True
    assert r["fallback_info"]["routingMode"] == "FALLBACK_TRAFFIC_UNAWARE"


@pytest.mark.parametrize("missing", ["distanceMeters", "duration", "staticDuration"])
def test_missing_fields_rejected(missing):
    payload = json.loads(json.dumps(GOOD_PAYLOAD))
    del payload["routes"][0][missing]
    with pytest.raises(probe.ProbeError) as e:
        probe.parse_routes_response(payload)
    assert e.value.code == "missing_field"


def test_no_routes_rejected():
    with pytest.raises(probe.ProbeError) as e:
        probe.parse_routes_response({"routes": []})
    assert e.value.code == "no_route"


def test_api_error_payload():
    payload = {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad field mask"}}
    with pytest.raises(probe.ProbeError) as e:
        probe.parse_routes_response(payload)
    assert e.value.code == "api_error"


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class _Session:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.calls = resp, exc, []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if self.exc:
            raise self.exc
        return self.resp


def test_live_call_success_uses_headers():
    s = _Session(_Resp(200, GOOD_PAYLOAD))
    body = probe.build_request(ORIGIN, DEST, now=NOW)
    payload = probe.call_routes_api(body, "k", session=s)
    assert payload == GOOD_PAYLOAD
    h = s.calls[0]["headers"]
    assert h["X-Goog-Api-Key"] == "k"
    assert h["X-Goog-FieldMask"] == probe.FIELD_MASK
    assert s.calls[0]["url"] == probe.ROUTES_URL


@pytest.mark.parametrize("status,code", [(403, "forbidden"), (429, "rate_limited"), (500, "http_error")])
def test_http_failures_are_distinct(status, code):
    s = _Session(_Resp(status, None, "boom"))
    with pytest.raises(probe.ProbeError) as e:
        probe.call_routes_api({}, "k", session=s)
    assert e.value.code == code


def test_timeout_is_reported():
    import requests
    s = _Session(exc=requests.exceptions.Timeout())
    with pytest.raises(probe.ProbeError) as e:
        probe.call_routes_api({}, "k", session=s)
    assert e.value.code == "timeout"


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv(probe.ENV_KEY, raising=False)
    with pytest.raises(probe.ProbeError) as e:
        probe.get_api_key()
    assert e.value.code == "missing_api_key"


def test_cli_dry_run_prints_redacted_request(capsys, monkeypatch):
    monkeypatch.setenv(probe.ENV_KEY, "SECRET-KEY-123")
    rc = probe.main(["--origin", ORIGIN, "--destination", DEST, "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SECRET-KEY-123" not in out
    assert "TRAFFIC_AWARE_OPTIMAL" in out


def test_cli_without_key_fails_cleanly(capsys, monkeypatch):
    monkeypatch.delenv(probe.ENV_KEY, raising=False)
    rc = probe.main(["--origin", ORIGIN, "--destination", DEST])
    err = capsys.readouterr().err
    assert rc == 2
    assert "missing_api_key" in err
