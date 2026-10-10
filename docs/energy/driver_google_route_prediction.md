# Driver History + Google Traffic Energy Prediction

This pipeline predicts the energy for a known driver on a planned route while
keeping only three behavior classes: **Eco**, **Normal**, and **Aggressive**.
History classifies the driver; it does not create driver-specific energy
coefficients.

## Data flow

```text
past speed traces -> Eco/Normal/Aggressive classification
Google Routes v2 -> route, ETA, static ETA, traffic intervals, polyline
Google Elevation -> elevation samples along the polyline
class distribution + route constraints -> 1-second candidate speed traces
Model F (default) OR selected three-table profile linear model -> propulsion
shared real-data correction -> Model F only
known auxiliary kW x duration -> total kWh
```

Google traffic intervals are categorical constraints (`NORMAL`, `SLOW`, and
`TRAFFIC_JAM`), not measured mph. The current fallback multipliers
`1.0/0.6/0.25` are recorded in every prediction as uncalibrated assumptions.
The trace generator scales the Normal profile so its median duration follows
Google's traffic-aware ETA. Eco and Aggressive then differ through their
shared speed, acceleration, deceleration, coast, and speed-noise distributions.

## Historical trip JSON

The trainer accepts a JSON list or `{"trips": [...]}`. One trip has this shape:

```json
{
  "trip_id": "trip_001",
  "driver_id": "driver_A",
  "route_id": "route_17",
  "departure_time": "2026-09-29T08:00:00-04:00",
  "timestamps_seconds": [0, 1, 2, 3],
  "speeds_mph": [0, 1.5, 3.0, 4.4],
  "elevations_ft": [820, 820, 821, 821],
  "actual_battery_kwh": 18.7,
  "gross_weight_lb": 14500,
  "temperature_f": 72,
  "hvac_mode": "eco",
  "base_aux_kw": 5,
  "epto_kw": 5,
  "free_flow_speed_mph": 35,
  "route_class": "urban",
  "traffic_snapshot": null
}
```

For trips collected after deployment, store the normalized Google snapshot in
`traffic_snapshot`. Never query today's live traffic and attach it to an old
trip. If a historical snapshot is unavailable, the classifier uses the
observed trace/static route context and marks `traffic_inferred`.

Train artifacts:

```bash
python train_driver_route_correction.py \
  --input historical_trips.json \
  --profiles-output driver_classifications.json \
  --correction-output driver_correction_results.json
```

Trips whose measured total minus Base/ePTO/HVAC is non-positive are rejected
and listed in the correction artifact; they are not floored to zero.

## Prediction API

Configure the backend:

```bash
export GOOGLE_MAPS_API_KEY="..."
export DRIVER_PROFILES_PATH="/absolute/path/driver_classifications.json"
export DRIVER_CORRECTION_PATH="/absolute/path/driver_correction_results.json"
export DRIVER_PROFILE_LINEAR_PATH="/absolute/path/model_e_profile_results.json"
python route_optimizer_backend.py
```

Request:

```http
POST /api/energy/predict-driver-route
Content-Type: application/json

{
  "energy_model": "model_f",
  "driver_id": "driver_A",
  "origin": "42.2808,-83.7430",
  "destination": "42.3314,-83.0458",
  "departure_time": "2026-09-30T08:00:00-04:00",
  "gross_weight_lb": 14500,
  "temperature_f": 72,
  "hvac_mode": "eco",
  "epto_kw": 5,
  "n_draws": 200,
  "seed": 42,
  "include_traffic_sensitivity": true
}
```

`energy_model` defaults to `model_f`. Set it to `profile_linear` to select the
Eco/Normal/Aggressive partial-pooled coefficient table after the candidate
trace is generated. The profile-linear model does not use the Model F
real-data correction. Requesting it without `DRIVER_PROFILE_LINEAR_PATH`
returns an error rather than falling back silently.

An explicit `driver_profile` (`eco`, `normal`, or `aggressive`) overrides the
stored classification. A missing driver falls back to Normal with
`driver_history_unavailable`. A normalized `route_snapshot` can replace
origin/destination for offline and reproducible predictions.

The response contains total kWh and kWh/mile mean/P10/P50/P90; propulsion,
Base, ePTO, and HVAC breakdowns; duration and PKE distributions; traffic
fractions; difference from the fleet Normal profile; versions; warnings; and
uncalibrated assumptions. `BEST_GUESS` is primary. Optional `OPTIMISTIC` and
`PESSIMISTIC` results stay under `traffic_sensitivity`, separate from the
driver-behavior interval.

## Small-data correction

All drivers share the same correction. The target is
`log(actual propulsion / Model F propulsion)`. The eight inputs are Model F
propulsion/mile, PKE, idle fraction, average speed, traffic/static-duration
ratio, jam fraction, temperature delta, and weight. Ridge is the default. The
tiny network is exactly `8 -> 4 tanh -> 1` and is selected only when
route-grouped held-out MAE is at least 5% lower than Ridge and slice bias stays
within 5%. Artifacts trained with fewer than 200 trips remain `experimental`.
