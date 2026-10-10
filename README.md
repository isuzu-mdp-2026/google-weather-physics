# Route Optimization Baseline Tool

**Isuzu BEV Fleet Routing Project - Baseline Comparison System**

The repository also includes an Eco/Normal/Aggressive route-energy pipeline
that combines historical driver traces, Google Routes traffic intervals,
Model F, and an optional shared small-data correction. See
[`docs/energy/driver_google_route_prediction.md`](docs/energy/driver_google_route_prediction.md)
for the history schema, training command, and
`POST /api/energy/predict-driver-route` request.

This toolkit provides a baseline route optimization system to compare against more advanced routing approaches (energy-aware, constraint-based, ML-enhanced) that you'll develop for the Isuzu project.

## What This Does

1. **Takes delivery stops as input** (addresses)
2. **Geocodes addresses** via Google Maps API
3. **Builds a complete distance/time matrix** between all stops
4. **Solves the Traveling Salesman Problem (TSP)** to find the optimal route ordering
5. **Compares algorithms** - optimal (Held-Karp) vs greedy (nearest neighbor, like Google Maps)
6. **Outputs metrics** for baseline comparison

## Why This Matters

Google Maps' built-in "optimize waypoints" uses a **greedy nearest-neighbor heuristic** - it's fast but not guaranteed optimal. For your BEV fleet project, you need:

- A true optimal baseline to measure improvements against
- Understanding of how much simple optimization can gain over greedy approaches
- A foundation to extend with energy consumption, charging constraints, time windows, etc.

---

## Quick Start

### 1. Set Your API Key

```bash
export GOOGLE_MAPS_API_KEY="your-api-key-here"
```

### 2. Install Dependencies

```bash
pip install requests flask flask-cors
```

### 3. Run the CLI Tool

```bash
# Basic usage
python route_optimizer_cli.py -a \
    "2281 Bonisteel Blvd, Ann Arbor, MI" \
    "500 S State St, Ann Arbor, MI" \
    "530 S State St, Ann Arbor, MI" \
    "1109 Geddes Ave, Ann Arbor, MI"

# From a file (one address per line)
python route_optimizer_cli.py -f my_stops.txt

# Optimize for time instead of distance
python route_optimizer_cli.py -f stops.txt -m time

# Interactive mode
python route_optimizer_cli.py -i

# JSON output for programmatic use
python route_optimizer_cli.py -a "Addr1" "Addr2" "Addr3" -j
```

---

## Components

### 1. CLI Tool (`route_optimizer_cli.py`)

Standalone command-line tool for quick route optimization. No server needed.

**Features:**
- Geocode addresses
- Build distance/time matrix
- Solve TSP optimally (Held-Karp algorithm)
- Compare against greedy approach
- Generate Google Maps link for the route

**Output:**
```
============================================================
OPTIMAL ROUTE:
------------------------------------------------------------
  1. 2281 Bonisteel Blvd, Ann Arbor, MI 48109
     ↓ 1.2 mi · 4 min
  2. 1109 Geddes Ave, Ann Arbor, MI 48109
     ↓ 0.8 mi · 3 min
  3. 530 S State St, Ann Arbor, MI 48109
     ↓ 0.1 mi · 1 min
  4. 500 S State St, Ann Arbor, MI 48109

  Total Distance: 2.1 mi
  Total Time:     8 min

============================================================
COMPARISON:
------------------------------------------------------------
Algorithm                  Distance        Time
---------------------------------------------------------
Optimal (Held-Karp)        2.1 mi          8 min
Greedy (Nearest Neighbor)  2.8 mi          11 min

Optimal saves 0.7 mi (25.0%) vs greedy approach
```

### 2. Backend Server (`route_optimizer_backend.py`)

Flask-based API server for integration with frontends or other services.

**Start the server:**
```bash
python route_optimizer_backend.py
```

**API Endpoints:**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/set_key` | POST | Set Google Maps API key |
| `/api/geocode` | POST | Geocode single address |
| `/api/geocode_batch` | POST | Geocode multiple addresses |
| `/api/optimize` | POST | **Main endpoint** - optimize route |
| `/api/directions` | POST | Get turn-by-turn directions |

**Example - Optimize Route:**
```bash
curl -X POST http://localhost:5000/api/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "locations": [
      {"address": "Ann Arbor, MI", "lat": 42.2808, "lng": -83.7430},
      {"address": "Detroit, MI", "lat": 42.3314, "lng": -83.0458},
      {"address": "Ypsilanti, MI", "lat": 42.2411, "lng": -83.6130}
    ],
    "mode": "distance"
  }'
```

### 3. React Dashboard (`route_optimizer.jsx`)

Web-based UI for interactive route planning.

**Features:**
- Add/remove stops with address input
- Validate addresses (geocoding)
- Choose distance vs time optimization
- View optimized route with leg-by-leg breakdown
- Compare optimal vs greedy algorithms
- Open result in Google Maps

---

## Algorithms Included

### 1. Held-Karp (Optimal)

Dynamic programming algorithm that guarantees the optimal solution.

- **Time complexity:** O(n² × 2ⁿ)
- **Space complexity:** O(n × 2ⁿ)
- **Practical limit:** ~20 stops

For your fleet project, this gives you the **theoretical best** route to compare against.

### 2. Nearest Neighbor (Greedy)

Simple heuristic that always picks the closest unvisited stop.

- **Time complexity:** O(n²)
- **Practical limit:** Any size

This approximates what Google Maps does with `optimize:true`. It's fast but typically 10-25% worse than optimal.

### 3. 2-opt Improvement

Local search that improves an initial solution by reversing segments.

- Starts from nearest neighbor solution
- Iteratively improves by swapping edges
- Usually gets within 2-5% of optimal

---

## Extending for BEV Fleet

This baseline optimizes only for distance/time. Your Isuzu project will extend this with:

### Energy-Aware Routing

```python
# Instead of just distance, your cost function becomes:
def energy_cost(from_loc, to_loc, vehicle_state):
    base_energy = distance * efficiency  # kWh/mi
    elevation_factor = compute_elevation_impact(from_loc, to_loc)
    load_factor = vehicle_state.cargo_weight / max_capacity
    weather_factor = get_weather_impact(conditions)
    
    return base_energy * elevation_factor * load_factor * weather_factor
```

### Charging Constraints

```python
# Add charging stations as optional waypoints
# Vehicle can only travel if: current_charge - trip_energy > min_reserve
def is_feasible(route, vehicle):
    charge = vehicle.current_charge
    for leg in route.legs:
        charge -= leg.energy_consumption
        if charge < vehicle.min_reserve:
            return False
        if leg.end.is_charger:
            charge = min(charge + leg.charge_amount, vehicle.max_charge)
    return True
```

### Time Windows

```python
# Each delivery has [earliest, latest] arrival times
def satisfies_time_windows(route, schedule):
    current_time = schedule.start_time
    for stop in route.stops:
        arrival = current_time + stop.travel_time
        if arrival > stop.latest_arrival:
            return False
        departure = max(arrival, stop.earliest_arrival) + stop.service_time
        current_time = departure
    return True
```

### Multi-Vehicle Fleet

```python
# Assign deliveries to vehicles (Vehicle Routing Problem)
# Consider: vehicle capacity, range, current location, driver hours
def assign_vehicles(deliveries, fleet):
    # This becomes a VRP, not just TSP
    # Use OR-Tools, genetic algorithms, or constraint programming
    pass
```

---

## Baseline Metrics to Track

When comparing your advanced routing against this baseline:

| Metric | Baseline (This Tool) | Your System |
|--------|---------------------|-------------|
| Total Distance | ✓ | ✓ |
| Total Time | ✓ | ✓ |
| Energy Consumption | ✗ | ✓ |
| Charging Stops | ✗ | ✓ |
| Time Window Violations | ✗ | ✓ |
| On-Time Delivery % | ✗ | ✓ |
| Battery End State | ✗ | ✓ |

---

## Files

```
├── route_optimizer_cli.py      # Standalone CLI tool
├── route_optimizer_backend.py  # Flask API server
├── route_optimizer.jsx         # React dashboard component
├── google_maps_api_guide.md    # API reference guide
└── README.md                   # This file
```

---

## Requirements

- Python 3.8+
- Google Maps API key with:
  - Geocoding API
  - Distance Matrix API
  - Directions API
- Python packages: `requests`, `flask`, `flask-cors`

---

## Limitations

- **Stop limit:** Optimal algorithm practical up to ~20 stops
- **No real-time traffic:** Uses average travel times (can add `departure_time` for traffic)
- **Open TSP:** Routes from first stop to last (no return to depot option yet)
- **Single vehicle:** Does not handle fleet assignment (VRP)

These limitations are intentional - this is a **baseline**. Your project extends beyond these constraints.


###energy-model-physics.py
python energy-model-physics.py anaheim 7.0

---

## Energy Model — Phase 0 (branch `google_maps`)

Energy-side deliverables live under [docs/energy/](docs/energy/README.md):
Model E assumptions, traffic-effects research, a reproducible Model E
sensitivity analysis (`analysis/model_e_sensitivity.py`) and a traffic-data
availability assessment with a Google Routes API probe
(`analysis/traffic_data_probe.py`). The reusable predictor is
`energy_model.predict_model_e`; all numbers trace to
`enhanced_training_results.json`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train_regression_enhanced.py      # regenerate results JSON (deterministic)
.venv/bin/python analysis/model_e_sensitivity.py   # regenerate sensitivity report
.venv/bin/python -m pytest -q
```

### Driver-aware Model F (experimental energy pipeline)

Model F adds no-regeneration, 1-second driving-cycle physics, one shared
propulsion-efficiency calibration coefficient, independent HVAC loads, route-grouped
validation, and miles/mph public prediction interfaces. It is additive and
does not replace the route optimizer's current model.

```bash
.venv/bin/python train_driver_model.py              # 800 routes / 19,200 HVAC scenarios
```

The fitted artifact is `model_f_results.json`; the public entry points are
`energy_model.predict_driver_profile` and `energy_model.predict_from_trace`.
See [Model F documentation](docs/energy/model_f_driver_model.md) for inputs,
assumptions, and interpretation.

### Model E-Driver comparison experiment

`train_model_e_driver.py` tests the alternative route-level linear approach:
replace average-speed squared with the exact distance-weighted
`sum(v^3 dt) / sum(v dt)`, split uphill/downhill, add positive acceleration
work, and add auxiliaries directly. It uses the same route groups and physics
labels as Model F.

```bash
.venv/bin/python train_model_e_driver.py
```

The full result is in
[the E-Driver/F comparison](docs/energy/model_e_driver_comparison.md). E-Driver
substantially improves the average-speed baseline but does not replace Model F.

### Three profile-specific linear tables

`train_model_e_profile.py` fits partial-pooled Eco, Normal, and Aggressive
coefficient tables from the same 4,800 unique synthetic propulsion traces. It
also trains a fixed `13 -> 8 tanh -> 1` neural network as a benchmark only.

```bash
.venv/bin/python train_model_e_profile.py
```

The Google route endpoint keeps Model F as its default. To use the new tables,
set `DRIVER_PROFILE_LINEAR_PATH` to `model_e_profile_results.json` and send
`"energy_model": "profile_linear"`. See
[Model E-Profile](docs/energy/model_e_profile.md) for the equation, current
coefficients, held-out results, and interpretation.

`energy-model-physics.py` now reads `GOOGLE_MAPS_API_KEY` from the environment;
it no longer contains a key.
