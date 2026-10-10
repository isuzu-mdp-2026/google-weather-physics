"""Every number in the energy docs must trace to the current results JSON."""
import json
import re
from pathlib import Path

from analysis import render_model_e_tables as render

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "enhanced_training_results.json"
DOCS = ROOT / "docs" / "energy"


def test_assumptions_doc_tables_match_json():
    blocks = render.render(RESULTS)
    text = (DOCS / "model_e_assumptions.md").read_text(encoding="utf-8")
    for name, body in blocks.items():
        m = re.search(rf"<!-- BEGIN GENERATED: {name} -->\n(.*?)<!-- END GENERATED: {name} -->", text, re.S)
        assert m, f"block {name} missing from doc"
        assert render._volatile_free(m.group(1).rstrip("\n")) == render._volatile_free(body), name


def test_docs_do_not_quote_stale_mae():
    for p in DOCS.glob("*.md"):
        assert "0.0643" not in p.read_text(encoding="utf-8"), p.name


def test_assumptions_doc_quotes_current_model_e_mae():
    mae = json.loads(RESULTS.read_text(encoding="utf-8"))["model_e_aero_density"]["test_metrics"]["mae"]
    text = (DOCS / "model_e_assumptions.md").read_text(encoding="utf-8")
    assert f"{mae:.4f}" in text


def test_sensitivity_doc_matches_results_json():
    sens_json = ROOT / "analysis" / "results" / "model_e_sensitivity.json"
    doc = (DOCS / "model_e_sensitivity.md").read_text(encoding="utf-8")
    data = json.loads(sens_json.read_text(encoding="utf-8"))
    raw = json.loads(RESULTS.read_text(encoding="utf-8"))["model_e_aero_density"]
    assert data["metadata"]["coefficients"] == raw["coefficients"], "sensitivity results are stale; re-run analysis"
    b = data["baseline"]
    assert f"**{b['model_e_kwh']:.3f} kWh**" in doc
    assert data["metadata"]["coefficients_sha256"][:16] in doc
