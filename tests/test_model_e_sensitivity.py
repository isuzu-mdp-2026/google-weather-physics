"""Sensitivity analysis: determinism, finiteness, metadata, and key scenarios."""
import json
import math
from pathlib import Path

import pytest

from analysis import model_e_sensitivity as sens
from energy_model import MI2KM

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "enhanced_training_results.json"


@pytest.fixture(scope="module")
def result():
    return sens.run(RESULTS)


def _all_rows(res):
    rows = [res["baseline"]]
    for sweep in res["one_at_a_time"].values():
        rows += sweep
    for grid in res["interactions"].values():
        rows += grid
    rows += res["traffic_proxies"]
    return rows


def _strip_volatile(res):
    r = json.loads(json.dumps(res))
    r["metadata"].pop("generated_at")
    return r


def test_deterministic_across_runs(result):
    again = sens.run(RESULTS)
    assert _strip_volatile(result) == _strip_volatile(again)


def test_all_predictions_finite(result):
    for row in _all_rows(result):
        assert math.isfinite(row["model_e_kwh"]), row
        assert math.isfinite(row["physics_kwh"]), row
        assert row["finite"] is True
    assert result["summary"]["n_non_finite"] == 0


def test_metadata_complete(result):
    m = result["metadata"]
    for key in ("generated_at", "git_commit", "coefficients_file", "coefficients_sha256",
                "coefficients", "model_e_test_metrics", "baseline", "sweeps",
                "traffic_proxies", "physics_reference_params"):
        assert key in m, key
    assert len(m["coefficients"]) == 10
    raw = json.loads(RESULTS.read_text(encoding="utf-8"))["model_e_aero_density"]
    assert m["coefficients"] == raw["coefficients"]
    assert m["model_e_test_metrics"]["mae"] == raw["test_metrics"]["mae"]


def test_baseline_scenario(result):
    b = result["baseline"]
    assert b["in_domain"]
    assert b["distance_km"] == 48.3 and b["avg_speed_kmh"] == 60.0
    assert 0.85 <= b["model_e_kwh_per_mile"] <= 1.30
    # surrogate should sit close to the physics model in the middle of the domain
    assert abs(b["surrogate_minus_physics_kwh"]) < 1.0


def test_sweep_design_matches_spec(result):
    oat = result["one_at_a_time"]
    assert [r["sweep_value"] for r in oat["avg_speed_kmh"]] == [15, 25, 35, 50, 60, 75, 88, 100]
    assert [r["sweep_value"] for r in oat["temperature_c"]] == [-15, 0, 10, 20, 35, 42]
    assert [r["sweep_value"] for r in oat["weight_tonnes"]] == [3.45, 5.0, 6.5, 7.5, 8.85]
    assert [r["sweep_value"] for r in oat["grade_pct"]] == [-4, -2, 0, 2, 4]
    assert [r["sweep_value"] for r in oat["altitude_m"]] == [0, 100, 250, 500]
    assert [r["sweep_value"] for r in oat["distance_mi"]] == [1, 10, 30, 80, 180]
    assert set(result["interactions"]) == {
        "avg_speed_kmh__x__temperature_c", "avg_speed_kmh__x__weight_tonnes",
        "weight_tonnes__x__grade_pct", "avg_speed_kmh__x__altitude_m",
    }


def test_boundary_points_are_in_domain(result):
    oat = result["one_at_a_time"]
    for var in ("avg_speed_kmh", "temperature_c", "weight_tonnes", "altitude_m", "distance_mi"):
        for r in oat[var]:
            assert r["in_domain"], (var, r["sweep_value"], r["domain_violations"])


def test_grade_at_long_leg_is_flagged_out_of_domain(result):
    rows = result["one_at_a_time"]["grade_pct"]
    for r in rows:
        if r["sweep_value"] == 0:
            assert r["in_domain"]
        else:
            assert not r["in_domain"]
            assert any("altitude_diff_m" in v or "grade" in v for v in r["domain_violations"])


def test_short_leg_grade_sweep_in_domain_linear_and_flags_negative(result):
    """Documents actual Model E behaviour: the grade response is linear and
    symmetric, and a −4 % in-domain leg yields a negative (flagged) energy."""
    rows = {r["sweep_value"]: r for r in result["one_at_a_time"]["grade_pct_short_leg"]}
    for r in rows.values():
        assert r["in_domain"], r["domain_violations"]
    assert rows[4]["model_e_kwh"] > rows[0]["model_e_kwh"] > rows[-4]["model_e_kwh"]
    up = rows[4]["model_e_kwh"] - rows[0]["model_e_kwh"]
    down = rows[0]["model_e_kwh"] - rows[-4]["model_e_kwh"]
    assert up == pytest.approx(down, rel=1e-9)
    assert rows[-4]["model_e_kwh"] < 0 and rows[-4]["negative"] is True
    assert rows[-4]["physics_kwh"] >= 0
    assert result["summary"]["n_negative"] >= 1
    assert any(p["in_domain"] for p in result["summary"]["negative_points"])


def test_traffic_proxies(result):
    tp = {r["scenario"]: r for r in result["traffic_proxies"]}
    assert set(tp) == {"free_flow", "moderate_congestion", "severe_congestion"}
    for r in tp.values():
        assert r["distance_km"] == 48.3
        assert "average-speed proxy" in r["caveat"]
    assert tp["free_flow"]["avg_speed_kmh"] == 60.0
    assert tp["moderate_congestion"]["avg_speed_kmh"] == pytest.approx(60 / 1.3)
    assert tp["severe_congestion"]["avg_speed_kmh"] == pytest.approx(60 / 1.8)
    assert tp["severe_congestion"]["delay_min"] > 0


def test_elasticity_ranking_distance_first(result):
    el = result["local_elasticities"]
    assert el[0]["variable"] == "distance_km"
    assert el[0]["normalized_sensitivity"] == pytest.approx(1.0, abs=1e-9)
    assert [r["rank"] for r in el] == list(range(1, len(el) + 1))


def test_outputs_written(tmp_path):
    rc = sens.main(["--coefficients", str(RESULTS), "--output-dir", str(tmp_path / "res"),
                    "--docs-out", str(tmp_path / "doc.md")])
    assert rc == 0
    j = json.loads((tmp_path / "res" / "model_e_sensitivity.json").read_text(encoding="utf-8"))
    assert j["summary"]["n_non_finite"] == 0
    csv_text = (tmp_path / "res" / "model_e_sensitivity.csv").read_text(encoding="utf-8")
    assert csv_text.splitlines()[0].startswith("section,")
    assert len(csv_text.splitlines()) == j["summary"]["n_points"] + len(j["traffic_proxies"]) + 1
    doc = (tmp_path / "doc.md").read_text(encoding="utf-8")
    assert "0.0643" not in doc
    assert f"{j['metadata']['model_e_test_metrics']['mae']:.4f}" in doc
