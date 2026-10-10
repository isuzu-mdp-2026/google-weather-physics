# Energy — Phase 0 deliverables (branch `google_maps`)

| Deliverable | File | Regenerate with |
|---|---|---|
| Model E assumptions documentation | `model_e_assumptions.md` | `python analysis/render_model_e_tables.py --update` |
| Traffic-pattern effects on energy (research memo) | `traffic_effects_on_energy.md` | — (hand-written, sources in §5) |
| Model E sensitivity analysis | `model_e_sensitivity.md` + `analysis/results/model_e_sensitivity.{json,csv}` | `python analysis/model_e_sensitivity.py` |
| Traffic-data availability assessment | `traffic_data_availability.md` + `analysis/traffic_data_probe.py` | — |
| Concise English review report (Word) | `Energy_Phase0_Review_Report_EN.docx` | `python analysis/generate_phase0_energy_report_docx.py` |
| External-data check and concise Chinese report | `model_e_external_data_report_zh.md` + `analysis/results/fleet_dna_input_check.json` | `python analysis/fleet_dna_input_check.py --trucks-csv TRUCKS.csv --vans-csv VANS.csv --output analysis/results/fleet_dna_input_check.json` |
| Short English external-data report | `model_e_external_data_report_en.md` | — |
| Model E-Driver versus Model F experiment | `model_e_driver_comparison.md` + `model_e_driver_results.json` | `python train_model_e_driver.py` |
| Model E / Model F briefing (English Word + Chinese script) | `Model_E_Model_F_Driver_Aware_Briefing_EN.docx` + `model_e_model_f_briefing_script_zh.md` | `.venv/bin/python analysis/generate_model_e_model_f_briefing_docx.py` |
| Three-class driver history + Google traffic prediction | `driver_google_route_prediction.md` | `python train_driver_route_correction.py --input historical_trips.json` |
| Three partial-pooled driver coefficient tables + synthetic NN benchmark | `model_e_profile.md` + `model_e_profile_results.json` | `python train_model_e_profile.py` |
| Driver coefficients + Google Traffic + proposed K⁺ NN reports | `Driver_Profile_Traffic_NN_Report_EN.docx` + `driver_profile_traffic_nn_script_en.md` + `Driver_Profile_Traffic_NN_Report_ZH.docx` | `.venv/bin/python analysis/generate_driver_profile_traffic_nn_reports.py` |

Single numerical source of truth: `enhanced_training_results.json`, produced
by `python train_regression_enhanced.py` (fixed seeds 42 / 99). The DOCX
reports in the repository root are historical.

Reusable predictor: `from energy_model import predict_model_e, load_model_e`.

The Fleet DNA analysis uses the public delivery-trucks and delivery-vans CSVs
linked from the [Fleet DNA page](https://www.nlr.gov/transportation/fleettest-fleet-dna).
Raw downloads are not stored in this repository. `tests/test_model_e_regression.py`
contains frozen predictions; known negative downhill output is labeled as a
model defect, not accepted as physically valid energy.

Checks:

```bash
pytest -q
python analysis/render_model_e_tables.py --check
python -m py_compile analysis/*.py train_regression_enhanced.py
```
