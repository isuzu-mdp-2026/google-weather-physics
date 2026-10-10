# Model E — Assumptions, Parameters and Applicability

Energy Phase 0 deliverable (Model E assumptions documentation, 12 h).
Branch `google_maps`. Companion documents: `model_e_sensitivity.md`,
`traffic_effects_on_energy.md`, `traffic_data_availability.md`.

Every coefficient and metric below is rendered from
`enhanced_training_results.json` by `analysis/render_model_e_tables.py`;
`tests/test_docs_traceability.py` fails if the tables drift from the JSON.
The DOCX reports in the repository root are historical and are **not** a
source for current numbers.

---

## 1. What Model E is — and is not

Model E is a **regression surrogate** of the physics model `PhysicsModel`
(Demir et al. 2012 formulation) in `train_regression_enhanced.py`. It was
fitted to **synthetic** energy values produced by that physics model on
randomly generated but correlated route segments. It is therefore:

- a fast, closed-form approximation of *our* physics model, with the
  physics model's parameter choices baked in;
- **not** a physics model itself, and **not** a model calibrated on measured
  Isuzu N-Series EV energy data. No real fleet data has been used anywhere in
  the training chain.

Any statement of Model E accuracy (MAE, MAPE, R²) is accuracy *relative to
the physics model on synthetic data*, not relative to a real truck.

## 2. Formula, inputs, output and units

```
grade    = altitude_diff_m / distance_km                      # m per km
e_per_km = b0
         + b1·v + b2·T + b3·W + b4·Δh + b5·v²
         + b6·(W·grade) + b7·(v·grade)
         + b8·(v²·T) + b9·(v²·alt)
E        = e_per_km · distance_km                              # kWh per segment
```

| Symbol | Input | Unit | Notes |
|---|---|---|---|
| d | `distance_km` | km | segment length, must be > 0 |
| v | `avg_speed_kmh` | km/h | **average** speed over the segment |
| T | `temperature_c` | °C | ambient air temperature |
| W | `weight_tonnes` | t | **gross** vehicle weight (curb + cargo) |
| Δh | `altitude_diff_m` | m | net elevation change end − start |
| alt | `altitude_m` | m | baseline (start) altitude above sea level |
| E | output | kWh | total electrical energy for the segment |

`b0…b9` are unit-bearing regression coefficients such that `e_per_km` is in
kWh/km. The reusable implementation is `energy_model.predict_model_e`
(`energy_model/model_e.py`); it validates finite inputs and `d > 0` but
never clips inputs or modifies the prediction.

### 2.1 Trained coefficients

<!-- BEGIN GENERATED: coefficients -->
| Coefficient | Regressor | Value | Physical meaning |
|---|---|---|---|
| `b0` | 1 | 5.7142143395e-01 | intercept: base energy per km |
| `b1(v)` | v | -1.0081493911e-02 | linear speed term (with b5 gives the U-shaped speed curve) |
| `b2(T)` | T | 1.4087826323e-04 | direct temperature term |
| `b3(W)` | W | 1.8176063547e-02 | gross weight: rolling resistance ∝ M·g·Cr |
| `b4(Δh)` | Δh | 1.7585338976e-05 | net elevation change (residual, distance-scaled) |
| `b5(v²)` | v² | 1.2923132214e-04 | aerodynamic drag ∝ v² |
| `b6(W×grade)` | W·Δh/d | 2.8886982306e-03 | grade energy ∝ M·g·Δh (distance-independent after ×d) |
| `b7(v×grade)` | v·Δh/d | -9.9891853935e-06 | speed–grade coupling |
| `b8(v²×T)` | v²·T | -2.6120404869e-07 | air density falls with temperature → less drag |
| `b9(v²×alt_m)` | v²·alt | -8.6411343189e-09 | air density falls with altitude → less drag |
<!-- END GENERATED: coefficients -->

### 2.2 Test-set accuracy (relative to the physics model, synthetic data)

<!-- BEGIN GENERATED: metrics -->
| Metric (held-out test set, segment kWh) | Value |
|---|---|
| MAE | 0.2696 kWh |
| RMSE | 0.3831 kWh |
| MSE | 0.1468 kWh² |
| MAPE | 3.46 % |
| Median absolute % error | 1.21 % |
| P90 absolute error | 0.5394 kWh |
| P95 absolute error | 0.8812 kWh |
| Max absolute error | 1.5623 kWh |
| Mean signed error | +0.0221 kWh |
| R² (reported for reference only) | 0.999770 |
<!-- END GENERATED: metrics -->

**How to read MAE.** MAE is the mean absolute error of the *total segment
energy* on the held-out synthetic test set, whose segments range from 1.6 to
290 km. It is **not** a kWh/mile error and must not be quoted as one: a
0.27 kWh error on a 5 km leg is ~6 %, on a 150 km leg ~0.2 %. MAPE and the
median absolute % error are the scale-free figures.

### 2.3 Derived quantities and data counts

<!-- BEGIN GENERATED: derived -->
| Derived quantity | Value |
|---|---|
| Flat-road speed of minimum energy, −b1/(2·b5) at T = 0 °C, alt = 0 m | 39.0 km/h |
| Training samples (raw → after cleaning) | 600 → 597 |
| Test samples after cleaning | 297 |
| corr(distance, speed) in training data | +0.677 |
| corr(weight, speed) in training data | -0.064 |
<!-- END GENERATED: derived -->

The flat-road speed of minimum energy depends on T and alt through b8 and b9:
v* = −b1 / (2·(b5 + b8·T + b9·alt)). At 20 °C and 100 m it is ≈ 39 km/h; see
`model_e_sensitivity.md` §3.1 for the full speed curve.

## 3. Parameter provenance

The physics model that generated the training data uses the parameters
below. They are inherited by Model E and cannot be changed without
regenerating data and refitting.

| Parameter | Value | Class | Source / justification |
|---|---|---|---|
| Curb weight | 3 454 kg | **Isuzu specification** | 5-battery (100 kWh) N-Series EV, 150 in wheelbase, 7 616 lb per spec sheet |
| GVWR | 8 845 kg | **Isuzu specification** | 19 500 lb Class 5 rating |
| Rolling resistance C_r | 0.006 | **Isuzu specification (tyre)** | low-rolling-resistance 225/70R-19.5 tyres; value is a tyre-class figure, not a measured vehicle coefficient |
| Drag coefficient C_d | 0.7 | **Estimated** | typical medium-duty box truck range 0.5–0.8; not confirmed by sponsor |
| Frontal area A | 7.0 m² | **Estimated** | typical 6–8 m² for a Class 5 box body; body dimensions not confirmed |
| Drivetrain efficiency μ_tf | 0.92 | **Estimated** | ZF CeTrax Lite e-axle class figure; battery and inverter losses folded in |
| Accessory power P_acc | 10.0 kW | **Estimated** | ~5 kW base accessories + ~5 kW partial ePTO/refrigeration; fixed regardless of temperature |
| Regen efficiency | 0.5 | **Estimated** | fraction of negative tractive power returned to the battery. **Flagged:** the training script's own key-findings note says the Isuzu has no regenerative braking; the value must be confirmed with the sponsor |
| g, R_air, P_sea | 9.81, 287.05, 101 325 | physical constants | — |
| Cargo weight | W·1000 − 3 454 kg (≥ 0) | **Derived** | from gross weight input |
| Grade angle θ | atan2(Δh, d·1000) | **Derived** | physics model uses the angle; Model E uses Δh/d (m per km) as its regressor |
| Air density ρ | P(alt)/(R_air·T_K), ISA barometric P(alt) | **Derived** | ideal gas + international standard atmosphere |
| b0 … b9 | see §2.1 | **Trained** | MSE fit to synthetic physics output |

## 4. Training-data assumptions

Data are generated by `generate_correlated_data()` with fixed seeds
(train 42, test 99) and cleaned by `clean_data()`.

| Aspect | Assumption |
|---|---|
| Distance | log-normal (μ = 3.2, σ = 0.9 in km) clipped to 1–180 mi |
| Speed | tiered by distance: < 10 mi N(35, 8); 10–30 mi N(55, 10); 30–80 mi N(75, 10); > 80 mi N(88, 6) km/h; then minus a weight penalty of up to 5 km/h at GVWR; clipped to 15–100 km/h |
| Gross weight | uniform 3.45–8.85 t |
| Temperature | uniform −15–42 °C, independent of everything else |
| Net elevation change | uniform ± min(4 % · d, 200 m) — i.e. long legs are nearly flat |
| Baseline altitude | uniform 0–500 m |
| Plausibility filters | reject < 3 mi & > 60 km/h; > 50 mi & < 40 km/h; > 7.5 t & > 90 km/h; > 75 mi & < 60 km/h; energy ≤ 0.01 kWh |
| Cleaning | drop records with energy-per-km z-score > 3.5 or outside [0, 5] kWh/km |
| Split | independent draws for train (600 raw) and test (300 raw); no temporal or route structure |
| Loss | MSE (`curve_fit`); MAE-trained variant reported for comparison only |

Consequences: the sampled distribution is **not** a delivery duty cycle. It
over-represents long regional/highway legs relative to an Isuzu urban route,
and the speed–distance coupling means very low speeds on long legs (and high
speeds on short legs) are rare or excluded. Sparse regions are exactly where
the surrogate is least reliable (see §5 and the sensitivity report).

## 5. Physical simplifications and ignored factors

**Built into the physics model (and therefore into Model E):**

- One average speed per segment; no acceleration or deceleration events.
- Constant accessory load P_acc independent of temperature, duration
  spent stopped, or cargo refrigeration state.
- Constant regen fraction, applied only when net tractive power is negative
  over the whole segment; electrical power is clamped at ≥ 0.
- Constant rolling resistance and drivetrain efficiency (no speed, torque,
  temperature or state-of-charge dependence).
- Grade enters as a single net Δh; intermediate climbs and descents cancel.

**Additionally lost in the regression surrogate:**

- The ≥ 0 clamp: Model E is linear in Δh and predicts **negative energy** on
  steep downhill legs (−4 % over 5 km, inside the training domain) — see
  `model_e_sensitivity.md` §7.
- The hyperbolic P_acc·d/v accessory term: the quadratic in v underpredicts
  energy by ~29 % at 15 km/h relative to the physics model.

**Not represented anywhere in the chain:**

stop-and-go and traffic signals · driver behaviour · road surface and tyre
pressure · wind speed and direction · HVAC transients and cabin heating ·
battery temperature, state of charge and charge/discharge losses · payload
changes between stops · auxiliary loads that scale with idle time.

## 6. Applicability boundaries

| Input | Training domain | Outside it |
|---|---|---|
| distance | 1–180 mi (1.6–290 km) | extrapolation |
| average speed | 15–100 km/h | extrapolation; < 25 km/h is in-domain but poorly fitted |
| temperature | −15–42 °C | extrapolation |
| gross weight | 3.45–8.85 t | extrapolation; > GVWR is physically invalid |
| net elevation change | ±200 m **and** |Δh/d| ≤ 4 % | extrapolation; note that at 48 km the cap is ±200 m, i.e. ≤ 0.41 % average grade |
| baseline altitude | 0–500 m | extrapolation |

Rules for use in Phase 0/1:

1. Interpret Model E **only inside the domain** above; use
   `energy_model.domain_violations()` and flag any out-of-domain prediction in
   outputs and reports.
2. Do not describe Model E as validated against the Isuzu fleet. The only
   real-world anchor is the Anaheim example (37 mi, 33.8 kWh, 0.91 kWh/mi),
   which the *physics* model's sweep mean (0.94 kWh/mi) brackets; this is a
   plausibility check, not validation.
3. Treat downhill legs steeper than ≈ −2 % and average speeds below
   ≈ 25 km/h as unreliable until the surrogate is revised.
4. Congestion cannot be represented by lowering the average speed alone;
   see `traffic_effects_on_energy.md`.

### External-reference evidence

The [external-data check](model_e_external_data_report_zh.md) distinguishes
public input summaries from measured energy labels. Öko-Institut publishes
eActros figures and aggregate statistics, but this review found no public
trip-level file; its 11–40 t vehicles are outside Model E's Isuzu weight
domain. Digitising a two-axis scatter plot cannot recover the other Model E
inputs or turn eActros points into Isuzu measurements. Fleet DNA provides
Class 5 delivery driving summaries, but the downloaded samples are diesel
vehicle-days without battery kWh. Neither source provides an Isuzu prediction
error estimate.

## 7. Reproducibility and traceability

<!-- BEGIN GENERATED: provenance -->
| Item | Value |
|---|---|
| Training script | `train_regression_enhanced.py` (`reg_model_e`, PART 6b) |
| Random seeds | train `seed=42` (600 raw), test `seed=99` (300 raw) |
| Loss | MSE via `scipy.optimize.curve_fit` (non-linear least squares; the model is linear in its coefficients) |
| Results file | `enhanced_training_results.json` (sha256 `83e20986b49bf2f4c9e60f13563a3f717224257aa4c899be01edec577e122c80`) |
| Git commit of results file when this table was rendered | `7c3b9e466dd13fb7caff1073acb8161c4f11a7f6` |
| Table rendered (UTC) | 2026-09-15T04:00:44+00:00 |
| Renderer | `analysis/render_model_e_tables.py --update` |
<!-- END GENERATED: provenance -->

Re-run on 2026-09-14 (macOS, Python 3.14.5, numpy 2.5.3, scipy 1.18.1,
scikit-learn 1.9.1): two consecutive runs of `train_regression_enhanced.py`
were bit-identical, and the regenerated JSON matched the previously committed
file to a maximum relative difference of 1e-3 on the smallest Model C
coefficient and ≤ 1.5e-5 on every Model E coefficient (floating-point
platform noise from `curve_fit`). The regenerated JSON is the single source
of truth for this document.

Regenerate everything with:

```bash
python train_regression_enhanced.py                 # rewrites enhanced_training_results.json
python analysis/render_model_e_tables.py --update   # refreshes the tables in this file
python analysis/model_e_sensitivity.py              # refreshes model_e_sensitivity.md
pytest -q
```
