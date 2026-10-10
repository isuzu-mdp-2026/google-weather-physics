# Model F — Driver-Aware, No-Regeneration Energy Model

Model F is the driver-aware successor experiment to Model E. It does not
replace the route optimizer's current default model. Its public API uses
miles, mph, °F, lb, ft, kWh, and kWh/mile; all force and energy calculations
use SI internally.

## What changed

- Regenerative braking is fixed at **zero**. Negative tractive power never
  becomes battery energy.
- Synthetic speed traces are integrated at a default 1-second resolution.
- Eco, Normal, and Aggressive are distributions over target speed,
  acceleration, deceleration, coasting, and speed variation. They do not have
  separate energy-regression coefficients.
- HVAC is an independent time-based load with configurable Off/Eco/Normal/Max
  scenario defaults of 0/2/4/6 kW.
- The no-regeneration floor is applied at every trace interval before work is
  aggregated. A shared, positive constrained Ridge coefficient maps total
  positive wheel work to battery propulsion energy. This coefficient is an
  efficiency/calibration term, not a driver-specific coefficient.
- Rolling, aerodynamic, uphill/downhill, and acceleration work remain in the
  trace output as diagnostics. Total energy adds base, ePTO, and HVAC energy
  after propulsion.

The profile and HVAC values are simulation assumptions, not measured Isuzu
driver statistics.

## Interval-level no-regeneration calculation

Version 2 applies the no-regeneration rule before route aggregation:

\[
W_{\mathrm{tractive}+}
=\sum_i \max(F_i v_i,0)\Delta t_i
\]

\[
E_{\mathrm{propulsion}}
=\max(0,\beta_{\mathrm{drive}}W_{\mathrm{tractive}+})
\]

The fitted shared coefficient is `1.0869565`, effectively the inverse of the
assumed 0.92 drivetrain efficiency. A net-downhill route can therefore retain
positive propulsion from starts, level sections, or local climbs. The former
version summed signed route components before applying `max(0, ...)`, which
could incorrectly erase that energy.

## Reproduce the model

```bash
python train_driver_model.py
python -m pytest -q
```

The deterministic default run produces:

- `model_f_results.json`: coefficients, units, assumptions, grouped metrics,
  bootstrap intervals, convergence results, and the plausibility checks;
- `analysis/results/model_f_synthetic_data.csv`: 800 route groups × 3 driver
  profiles × 2 realizations × 4 HVAC modes = 19,200 scenario rows.

Route ids—not individual rows—are split 70/15/15 into train, validation, and
test sets. Five-fold training cross-validation also groups by route id. This
keeps paired driver and HVAC versions of the same route out of other folds.

## Public prediction

```python
from energy_model import predict_driver_profile

result = predict_driver_profile(
    distance_miles=30,
    free_flow_speed_mph=40,
    temperature_f=68,
    gross_weight_lb=14000,
    net_elevation_ft=100,
    baseline_altitude_ft=300,
    route_class="suburban",
    driver_profile="normal",
    hvac_mode="eco",
    n_draws=200,
    seed=42,
)

print(result["energy_kwh"])
print(result["kwh_per_mile"])
```

`predict_from_trace()` accepts timestamp, mph, and elevation-ft arrays. Trace
gaps above 2 seconds are flagged; gaps above 30 seconds are rejected because
PKE and harsh events cannot be reconstructed by interpolation.

## Interpreting accuracy and the 1 kWh/mile check

All fitted accuracy is relative to the synthetic, no-regeneration simulator.
It is not accuracy against a real Isuzu fleet. The 0.85–1.30 kWh/mile band is
reported only as a plausibility check and is not included in the training
loss. The Anaheim 37-mile / 33.8-kWh observation (0.91 kWh/mile) remains an
anchor, not a validation row, because the route, payload, weather, and speed
trace are unavailable.

The Monte Carlo P10/P90 range describes behavior and synthetic trace
variation. It does not include uncertainty in drag coefficient, frontal area,
drivetrain efficiency, auxiliary power, or real-world model error.

Model F v2 has near-zero error against this synthetic simulator because the
feature and label deliberately use the same interval-level force integration;
the regression is calibrating the wheel-work-to-battery multiplier. This is an
implementation consistency result, not evidence of near-zero real-world
error. Real telemetry would be required to recalibrate the coefficient and
measure external error.
