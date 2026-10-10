# Traffic-Pattern Effects on Energy Consumption — Research Memo

Energy Phase 0 deliverable (traffic-pattern effects on energy research, 12 h).
Scope: what published evidence says about how traffic conditions change the
energy use of a battery-electric delivery truck, what our current Model E can
and cannot capture, and which traffic features Phase 1 should collect.
Nothing here changes Model E or the production backend.

Notation: Model E inputs are segment distance d, **average** speed v,
temperature T, gross weight W, net elevation change Δh, baseline altitude.
See `model_e_assumptions.md`.

---

## 1. The causal chain

```
traffic state ──► travel time & speed profile ──► what the vehicle actually does ──► energy
 (density, signals,   (average speed v̄,           (acceleration events, braking,      (traction,
  incidents, queues)   stops, idle time,           idle with accessories on, regen)    accessories,
                       speed variance)                                                 losses)
```

Three physical mechanisms link traffic to energy [S2, S7]:

1. **Kinetic energy cycling.** Each acceleration from a stop injects
   ½·M·v² into the vehicle; braking removes it. A BEV recovers a fraction
   through regeneration, the rest is lost as heat. Heavier vehicles and
   higher speed-variance cycle more energy per km [S4].
2. **Time-based loads.** Accessories (HVAC, ePTO/refrigeration, electronics)
   draw power for as long as the trip lasts. Congestion lengthens the trip and
   therefore the accessory energy, independently of distance [S2, S9].
3. **Speed-dependent resistance.** Aerodynamic drag grows with v²; at low
   average speeds drag is small, at highway speeds it dominates [S1, S4].

Mechanism 1 depends on the *shape* of the speed trace; mechanisms 2 and 3
depend mostly on duration and average speed. Model E sees only the latter two.

### 1.1 Same average speed, different energy

The evidence is consistent across vehicle classes that energy per km is
**not** a function of average speed alone:

- For gasoline light-duty vehicles on Southern California freeways the
  real-world CO₂ curve "never falls below the steady-state speed curve"; the
  gap is largest at 10–30 mph averages and smoothing stop-and-go flow into
  steady flow reduces CO₂ by up to ~45 % at the same average speed [S1].
- For a BEV (2013 Nissan Leaf) on real Riverside, CA links, link-level energy
  rate vs. average speed is **W-shaped**, not U-shaped; a 4th-order polynomial
  in average speed alone explains R² = 0.62, while a two-term model in positive
  and negative kinetic energy (acceleration and deceleration content of the
  trace) reaches R² = 0.80 [S4].
- Over ~4 years of real-world BEV monitoring, traffic conditions with high stop
  time and low speed raised specific energy consumption by up to 19 % (abstract
  figure: up to 40 % between the most and least favourable conditions) [S5].

Consequently, route-level *duration* from a routing API is a usable proxy for
mechanisms 2 and 3 but cannot substitute for a speed trace when mechanism 1
matters — which is precisely in urban delivery traffic.

## 2. Traffic regimes

For each regime: what it does physically, what Model E captures through
(d, v̄), what it misses, the expected sign of Model E's error, and whether
telemetry calibration is needed. "Sensitivity §6" refers to
`model_e_sensitivity.md`, where a 48.3 km leg is evaluated at congestion
ratios 1.0 / 1.3 / 1.8 by lowering only the average speed.

### 2.1 Free-flow highway (steady 80–100 km/h)

- **Physics.** Near-constant speed; drag dominates; few acceleration events;
  regen negligible [S2].
- **Model E captures.** Almost everything: v̄ ≈ instantaneous v, so the v² and
  v²·T terms are appropriate. Sensitivity §3.1 shows the surrogate within
  ±1 kWh of the physics model from 50 to 100 km/h.
- **Misses.** Wind (not in either model); speed variance from lane changes and
  hills within the segment.
- **Expected bias.** Small; sign indeterminate. Model E is most trustworthy
  here.
- **Calibration need.** Low. A few instrumented highway legs would suffice.

### 2.2 Steady urban traffic (30–50 km/h, flowing, few stops)

- **Physics.** Moderate speed; drag small; rolling resistance and accessories
  dominate; occasional signal stops [S4].
- **Model E captures.** Duration-driven accessory energy and rolling loss via
  v̄ and d. This is also the region of Model E's flat-road energy minimum
  (≈ 39 km/h).
- **Misses.** Signal stops and the associated kinetic-energy cycling; at these
  speeds the Leaf study found energy rate still falling with smoother flow
  [S4].
- **Expected bias.** Underestimate, modest (order 5–15 % judging from the
  smoothing gains reported at 10–60 mph averages [S1, S4]).
- **Calibration need.** Medium.

### 2.3 Recurring congestion (predictable peak-hour slowdowns, 15–35 km/h)

- **Physics.** Lower average speed with large speed variance; more
  accelerations per km; longer duration → more accessory energy [S1, S4].
- **Model E captures.** Only the average-speed shift. Because Model E's speed
  curve is U-shaped with a minimum near 39 km/h, **lowering v̄ from 60 to
  46 km/h *reduces* predicted energy by 7.8 %** (sensitivity §6). The physics
  model behaves the same way (−9.5 %), because neither contains acceleration.
- **Misses.** All of mechanism 1; the increase in accessory energy is
  partially captured (duration grows) but is offset by the drop in drag.
- **Expected bias.** **Underestimate**, potentially large. Real-world BEV
  evidence shows energy rising, not falling, as traffic degrades between
  ~10 and 60 mph [S4, S5].
- **Calibration need.** High. Recurring congestion is predictable from
  historical traffic data, so a calibrated correction as a function of
  congestion ratio and stop density is realistic in Phase 1.

### 2.4 Stop-and-go (shock waves, < 15 km/h average, frequent stops)

- **Physics.** Dominated by kinetic-energy cycling and idle accessory load;
  regen recovers part of the braking energy — the Leaf study found that below
  ~10 mph average the real-world energy rate was *lower* than constant-speed
  driving at the same speed because of regen, while between ~10 and 60 mph
  smoothing would save energy [S4]. For an ICE fleet the same regime shows the
  largest penalty [S1]. The medium-duty BEV field evaluation closest to our
  vehicle (Class 6 Smith Newton, Frito-Lay route delivery) averaged
  **1.40 kWh/mi** at **21.5 mph** average speed with **1.38 stops/mile** [S8];
  Model E predicts 0.79–0.92 kWh/mi at 15–35 km/h on a flat 48 km leg
  (sensitivity §3.1). Different truck, battery chemistry and era, so this is
  indicative only — but the direction of the gap is what the physics predicts.
- **Model E captures.** Nothing specific. Worse, 15–25 km/h is the worst-fitted
  region of the surrogate (−29 % vs. the physics model at 15 km/h,
  sensitivity §8) because the hyperbolic P_acc·d/v accessory term is not
  representable by a quadratic in v.
- **Misses.** Stop count, dwell time, acceleration intensity, regen events,
  speed variance.
- **Expected bias.** **Underestimate**, large and uncertain; the regen effect
  can partially offset it, so the sign is not guaranteed for very low speeds.
- **Calibration need.** Very high; requires second-by-second telemetry
  (GPS speed at ≥ 1 Hz, ideally CAN battery current/voltage) [S2, S3, S7].

### 2.5 Idling / queueing (zero speed, accessories on)

- **Physics.** Traction energy zero; energy = accessory power × time. With
  cabin heating at low ambient temperatures or refrigeration ePTO this is
  substantial: a light-duty BEV at −5 °C with heating used up to 32 % more
  energy on an urban cycle [S2]; the AAA dynamometer programme found a 41 %
  range loss at 20 °F with HVAC on versus 12 % with HVAC off [S9].
- **Model E captures.** Idle time only if it is folded into the segment's
  average speed, which then drags v̄ toward the poorly-fitted low-speed region.
  Idling as a separate, temperature-dependent term does not exist; P_acc is
  fixed at 10 kW irrespective of temperature.
- **Misses.** Temperature-dependent HVAC load, delivery dwell time at stops
  (which is not traffic but has the same energy signature).
- **Expected bias.** Underestimate in cold or hot weather; roughly neutral at
  20 °C if idle time is included in the segment duration.
- **Calibration need.** High for temperature; the fix is a separate
  time-based accessory model, not a traffic feature.

### 2.6 Incident congestion (non-recurring: crashes, closures, weather)

- **Physics.** Same as 2.3/2.4 but unpredictable in time and place; often
  produces full stops on highways where the vehicle was at high speed, i.e.
  the largest kinetic-energy losses.
- **Model E captures.** Nothing at planning time. At execution time a
  live-traffic duration would move v̄ down, with the same wrong-signed
  response as 2.3.
- **Misses.** Everything about the event; also the detour energy if the
  router re-routes.
- **Expected bias.** Underestimate. Not calibratable from historical data;
  should be treated as a risk margin (state-of-charge reserve) rather than a
  modelled quantity.
- **Calibration need.** Not applicable; handle by planning margin and live
  re-planning.

### 2.7 Summary table

| Regime | Model E captures | Misses | Expected Model E bias | Telemetry needed? |
|---|---|---|---|---|
| Free-flow highway | drag, rolling, accessories via v̄, d | wind, in-segment variance | ≈ 0 | low |
| Steady urban | duration & rolling via v̄, d | signal stops | under, 5–15 % | medium |
| Recurring congestion | v̄ shift only (wrong sign) | acceleration cycling, extra idle | **under, large** | high |
| Stop-and-go | nothing specific; worst-fit region | stops, dwell, accel, regen | **under, large, uncertain** | very high |
| Idling / queueing | only through v̄ | temperature-dependent HVAC, dwell | under (cold/hot) | high (temperature) |
| Incident congestion | nothing at plan time | event itself, detour | under | n/a — plan margin |

## 3. Implications for Model E

1. **Do not add a "traffic multiplier" to Model E by lowering the average
   speed.** Both Model E and the physics model respond to lower v̄ with *lower*
   energy over most of the delivery speed range (sensitivity §6), opposite to
   real-world evidence [S1, S4, S5]. A traffic feature must enter through a
   term that grows with stops, delay or acceleration content, not through v̄.
2. **The current training data contain no traffic signal at all.** Speed is
   sampled by distance tier; there is no stop count, no delay and no speed
   variance. Refitting Model E on the same generator cannot fix this; the
   physics model itself must first get an acceleration/idle component
   (e.g. a VT-CPEM-style power model [S2] or the PKE/NKE decomposition [S4])
   *or* the surrogate must be fitted to telemetry.
3. **Temperature is under-modelled independently of traffic.** Model E's
   −15 → 42 °C span moves energy by −8 % (air density only, sensitivity §8),
   while HVAC evidence is a 17–41 % range effect [S9]. Idling in congestion
   compounds this.

## 4. Phase 1 feature recommendations

Ordered by (value ÷ acquisition cost). "Source" refers to
`traffic_data_availability.md`.

| # | Feature | Definition | Mechanism | Source | Model E-compatible now? |
|---|---|---|---|---|---|
| 1 | traffic-adjusted duration | `duration` from Routes API (TRAFFIC_AWARE_OPTIMAL) | 2 | Google Routes | yes, as a duration input |
| 2 | static duration | `staticDuration` (no traffic) | baseline for 3 | Google Routes | yes |
| 3 | delay | duration − staticDuration | 1, 2 | derived | as a new term only |
| 4 | congestion ratio | duration ÷ staticDuration | 1, 2 | derived | as a new term only |
| 5 | segment speed profile | `speedReadingIntervals` categories (NORMAL/SLOW/JAM) along the polyline, or TomTom/HERE segment speeds | 1 | Google (categorical), TomTom, HERE | no — needs a per-segment model |
| 6 | stop count | stops per km from a speed trace (v < 2 km/h for > 3 s) | 1 | telemetry | no |
| 7 | idle time | seconds at v ≈ 0 with vehicle on | 2 | telemetry | no |
| 8 | positive acceleration content | PKE = Σ(v²ᵢ₊₁ − v²ᵢ)⁺ / distance [S4] | 1 | telemetry | no |
| 9 | braking intensity | NKE analogue; regen opportunity [S4] | 1 | telemetry | no |

Features 1–4 can be produced today with the probe in
`analysis/traffic_data_probe.py`; 5 needs a per-segment schema; 6–9 need
vehicle GPS/CAN data at ≥ 1 Hz. Features 6–9 are the ones the literature
identifies as actually explaining BEV energy in traffic [S2, S4, S5].

## 5. Sources

Primary = peer-reviewed paper or official technical report. All were verified
against publisher/DOI pages or deposited full texts on 2026-09-14; numbers are
quoted from the sources as read (Wu 2015, Demir 2014 and Ahn 2002 from
abstracts only).

- **[S1]** Barth, M., & Boriboonsomsin, K. (2008). Real-World Carbon Dioxide
  Impacts of Traffic Congestion. *Transportation Research Record*, 2058,
  163–171. https://doi.org/10.3141/2058-20 — Primary. Light-duty gasoline,
  Southern California freeways; U-shaped speed curve with minimum at
  45–50 mph; stop-and-go penalty largest at 10–30 mph; up to ~45 % CO₂
  reduction from smoothing to steady state.
- **[S2]** Fiori, C., Ahn, K., & Rakha, H. A. (2016). Power-based electric
  vehicle energy consumption model: Model development and validation.
  *Applied Energy*, 168, 257–268. https://doi.org/10.1016/j.apenergy.2016.01.097
  — Primary. VT-CPEM instantaneous power model; regen efficiency as a function
  of deceleration; 5.9 % average error vs. field data; heating at −5 °C up to
  +32 % energy on UDDS; 20 °C cabin–ambient difference ≈ +20 % energy.
- **[S3]** Wu, X., Freese, D., Cabrera, A., & Kitch, W. A. (2015). Electric
  vehicles' energy consumption measurement and estimation. *Transportation
  Research Part D*, 34, 52–67. https://doi.org/10.1016/j.trd.2014.10.007 —
  Primary (abstract). Five months of 1 Hz real-world BEV data; instantaneous
  power model in speed, acceleration and grade; EV more efficient on in-city
  than freeway routes.
- **[S4]** Qi, X., Wu, G., Boriboonsomsin, K., & Barth, M. J. (2018).
  Data-driven decomposition analysis and estimation of link-level electric
  vehicle energy consumption under real-world traffic conditions.
  *Transportation Research Part D*, 64, 36–52.
  https://doi.org/10.1016/j.trd.2017.08.008 — Primary (full text via UC
  eScholarship). W-shaped energy-rate vs. average-speed curve for a BEV;
  PKE/NKE decomposition (R² 0.80) beats average speed alone (R² 0.62); regen
  makes < 10 mph stop-and-go cheaper than constant speed; smoothing saves
  energy between ~10 and 60 mph.
- **[S5]** Al-Wreikat, Y., Serrano, C., & Sodré, J. R. (2021). Driving
  behaviour and trip condition effects on the energy consumption of an
  electric vehicle under real-world driving. *Applied Energy*, 297, 117096.
  https://doi.org/10.1016/j.apenergy.2021.117096 — Primary (abstract and
  highlights). ~4 years real-world BEV monitoring; high-stop, low-speed traffic
  up to +19 % (highlights) / up to +40 % most-to-least favourable (abstract);
  ambient 20 → 0 °C nearly doubles specific energy; +3 % grade ≈ +50 %,
  −3 % grade ≈ −80 %.
- **[S6]** Demir, E., Bektaş, T., & Laporte, G. (2014). A review of recent
  research on green road freight transportation. *European Journal of
  Operational Research*, 237(3), 775–793.
  https://doi.org/10.1016/j.ejor.2013.12.033 — Primary review (abstract).
  Survey of vehicle emission/fuel models and their inclusion in freight route
  optimisation; ICE-oriented; cited for the modelling-chain framing only.
- **[S7]** Ahn, K., Rakha, H., Trani, A., & Van Aerde, M. (2002). Estimating
  Vehicle Fuel Consumption and Emissions based on Instantaneous Speed and
  Acceleration Levels. *Journal of Transportation Engineering*, 128(2),
  182–190. https://doi.org/10.1061/(ASCE)0733-947X(2002)128:2(182) — Primary
  (abstract). Establishes second-by-second speed/acceleration → energy
  modelling (VT-Micro), R² 0.92–0.99 vs. ORNL data.
- **[S8]** Prohaska, R., Simpson, M., Ragatz, A., Kelly, K., Smith, K., &
  Walkowicz, K. (2016). *Field Evaluation of Medium-Duty Plug-in Electric
  Delivery Trucks*. NREL/TP-5400-66382. https://doi.org/10.2172/1337010 —
  Primary (official technical report, full text). Ten Class 6 Smith Newton
  BEVs in route delivery: 1.40 kWh/mi (SD 0.20) incl. accessories, 21.5 mph
  average speed, 1.38 stops/mile, 32.5 mi/day; kinetic intensity alone was
  not a strong predictor of energy in this fleet.
- **[S9]** AAA (2019). *AAA Electric Vehicle Range Testing* (ambient
  temperature and HVAC effects on range and MPGe).
  https://newsroom.aaa.com/wp-content/uploads/2019/06/AAA-Electric-Vehicle-Range-Testing-Report.pdf
  — Secondary (industry test report, SAE J1634 dynamometer, five BEVs).
  20 °F: −12 % range HVAC off, −41 % HVAC on; 95 °F: −4 % off, −17 % A/C on.

### 5.1 Evidence gaps

- No verified source reports kWh/mile vs. average speed or stops/mile for a
  Class 5 Isuzu N-Series EV. The NREL Class 6 data [S8] are the closest.
- The BEV traffic-effect magnitudes [S4, S5] come from light-duty cars; the
  mass ratio (≈ 4–6×) means kinetic-energy cycling per stop is proportionally
  larger for our truck, so those percentages are more likely floors than
  ceilings, but this is inference, not measurement.
- Al-Wreikat's 19 % vs. 40 % figures could not be reconciled without the
  full text; both are quoted with their provenance.
