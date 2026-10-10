#!/usr/bin/env python3
"""Render the Model E coefficient / metric / provenance tables from
``enhanced_training_results.json`` and splice them into
``docs/energy/model_e_assumptions.md`` between marker comments.

    python analysis/render_model_e_tables.py --update   # rewrite the doc blocks
    python analysis/render_model_e_tables.py --check    # exit 1 if the doc is stale

The doc never carries a second, hand-maintained copy of these numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "enhanced_training_results.json"
DOC = ROOT / "docs" / "energy" / "model_e_assumptions.md"

TERM_MEANING = {
    "b0": ("1", "intercept: base energy per km"),
    "b1(v)": ("v", "linear speed term (with b5 gives the U-shaped speed curve)"),
    "b2(T)": ("T", "direct temperature term"),
    "b3(W)": ("W", "gross weight: rolling resistance ∝ M·g·Cr"),
    "b4(Δh)": ("Δh", "net elevation change (residual, distance-scaled)"),
    "b5(v²)": ("v²", "aerodynamic drag ∝ v²"),
    "b6(W×grade)": ("W·Δh/d", "grade energy ∝ M·g·Δh (distance-independent after ×d)"),
    "b7(v×grade)": ("v·Δh/d", "speed–grade coupling"),
    "b8(v²×T)": ("v²·T", "air density falls with temperature → less drag"),
    "b9(v²×alt_m)": ("v²·alt", "air density falls with altitude → less drag"),
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def render(results_path: Path = RESULTS) -> dict[str, str]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    e = data["model_e_aero_density"]
    gen = data["data_generation"]

    rows = ["| Coefficient | Regressor | Value | Physical meaning |", "|---|---|---|---|"]
    for key, val in e["coefficients"].items():
        reg, meaning = TERM_MEANING[key]
        rows.append(f"| `{key}` | {reg} | {val:.10e} | {meaning} |")
    coefficients = "\n".join(rows)

    m = e["test_metrics"]
    metrics = "\n".join([
        "| Metric (held-out test set, segment kWh) | Value |", "|---|---|",
        f"| MAE | {m['mae']:.4f} kWh |",
        f"| RMSE | {m['rmse']:.4f} kWh |",
        f"| MSE | {m['mse']:.4f} kWh² |",
        f"| MAPE | {m['mape']:.2f} % |",
        f"| Median absolute % error | {m['median_pe']:.2f} % |",
        f"| P90 absolute error | {m['p90_abs_error']:.4f} kWh |",
        f"| P95 absolute error | {m['p95_abs_error']:.4f} kWh |",
        f"| Max absolute error | {m['max_abs_error']:.4f} kWh |",
        f"| Mean signed error | {m['mean_signed_error']:+.4f} kWh |",
        f"| R² (reported for reference only) | {m['r2']:.6f} |",
    ])

    v_star = -e["coefficients"]["b1(v)"] / (2 * e["coefficients"]["b5(v²)"])
    derived = "\n".join([
        "| Derived quantity | Value |", "|---|---|",
        f"| Flat-road speed of minimum energy, −b1/(2·b5) at T = 0 °C, alt = 0 m | {v_star:.1f} km/h |",
        f"| Training samples (raw → after cleaning) | {gen['n_train_raw']} → {gen['n_train_clean']} |",
        f"| Test samples after cleaning | {gen['n_test_clean']} |",
        f"| corr(distance, speed) in training data | {gen['feature_correlations']['distance_speed']:+.3f} |",
        f"| corr(weight, speed) in training data | {gen['feature_correlations']['weight_speed']:+.3f} |",
    ])

    provenance = "\n".join([
        "| Item | Value |", "|---|---|",
        "| Training script | `train_regression_enhanced.py` (`reg_model_e`, PART 6b) |",
        "| Random seeds | train `seed=42` (600 raw), test `seed=99` (300 raw) |",
        "| Loss | MSE via `scipy.optimize.curve_fit` (non-linear least squares; the model is linear in its coefficients) |",
        f"| Results file | `enhanced_training_results.json` (sha256 `{_sha(results_path)}`) |",
        f"| Git commit of results file when this table was rendered | `{_commit()}` |",
        f"| Table rendered (UTC) | {datetime.now(timezone.utc).isoformat(timespec='seconds')} |",
        "| Renderer | `analysis/render_model_e_tables.py --update` |",
    ])
    return {"coefficients": coefficients, "metrics": metrics, "derived": derived, "provenance": provenance}


BLOCK_RE = re.compile(r"(<!-- BEGIN GENERATED: (\w+) -->\n)(.*?)(<!-- END GENERATED: \2 -->)", re.S)


def splice(doc_text: str, blocks: dict[str, str]) -> str:
    def _sub(m):
        name = m.group(2)
        if name not in blocks:
            raise SystemExit(f"unknown generated block {name!r}")
        return m.group(1) + blocks[name] + "\n" + m.group(4)
    out, n = BLOCK_RE.subn(_sub, doc_text)
    missing = set(blocks) - {m.group(2) for m in BLOCK_RE.finditer(doc_text)}
    if missing:
        raise SystemExit(f"doc is missing generated blocks: {sorted(missing)}")
    return out


def _volatile_free(text: str) -> str:
    """Drop lines whose content legitimately changes between renders."""
    return "\n".join(l for l in text.splitlines()
                     if "Table rendered (UTC)" not in l and "Git commit of results file" not in l)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--doc", default=str(DOC))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--update", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--print", action="store_true")
    args = ap.parse_args(argv)

    blocks = render(Path(args.results))
    if args.print:
        for k, v in blocks.items():
            print(f"### {k}\n{v}\n")
        return 0
    doc = Path(args.doc)
    text = doc.read_text(encoding="utf-8")
    new = splice(text, blocks)
    if args.update:
        doc.write_text(new, encoding="utf-8")
        print(f"updated {doc}")
        return 0
    if _volatile_free(new) != _volatile_free(text):
        print(f"STALE: {doc} does not match {args.results}; run --update", file=sys.stderr)
        return 1
    print("doc tables match results JSON")
    return 0


if __name__ == "__main__":
    sys.exit(main())
