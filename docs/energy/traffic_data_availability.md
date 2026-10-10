# Traffic Data Availability Assessment

Energy Phase 0 deliverable (traffic-data availability assessment, 8 h).
Question: which traffic data sources can feed the features listed in
`traffic_effects_on_energy.md` §4, at what granularity, cost and licensing,
and are they sufficient for Model E or do we still need vehicle telemetry?

All provider facts were checked against official documentation on
2026-09-14 (URLs in §6). Items that could not be found in official
documentation are marked **not found**; nothing is inferred from third-party
blogs. Prices are US list prices at the date of checking.

---

## 1. Evaluation matrix

| Source | Live | Predicted (future departure) | Historical replay | Granularity | Fields relevant to energy | Auth / limits | Cost | Licensing & caching | Integration cost with current Google Maps stack |
|---|---|---|---|---|---|---|---|---|---|
| **Google Routes API** — `computeRoutes`, `computeRouteMatrix` (v2) | yes (TRAFFIC_AWARE / _OPTIMAL) | yes; live weight decreases with horizon, max horizon **not found** | **no** for DRIVE (past `departureTime` only for TRANSIT) | route / leg; polyline intervals carry speed **categories** only (NORMAL / SLOW / TRAFFIC_JAM), no numeric speed | `distanceMeters`, `duration`, `staticDuration`, `fallbackInfo`, `speedReadingIntervals` (needs `TRAFFIC_ON_POLYLINE`), `legs/steps` | API key in `X-Goog-Api-Key` + mandatory `X-Goog-FieldMask`; matrix ≤ 625 elements, **≤ 100 with TRAFFIC_AWARE_OPTIMAL**; ≤ 50 origins+destinations by address/placeId | Essentials $5 / 1 000 (10 000 free per month); **Pro $10 / 1 000 (5 000 free) when TRAFFIC_AWARE(_OPTIMAL) is used**; Enterprise $15 / 1 000; matrix billed per element | May be used without a Google map but not with a non-Google map; lat/lng cacheable ≤ 30 days; place IDs indefinitely; caching of durations/polylines **not addressed** in the terms | low — same key and project as the existing geocoding / matrix code |
| **Google Distance Matrix API (Legacy)** and Directions (Legacy) | yes (`duration_in_traffic`) | yes | **no** (`departure_time` "cannot be in the past") | route | `duration_in_traffic`, `duration`, `distance` | ≤ 100 elements when `departure_time` + driving | legacy SKUs | Legacy since 1 Mar 2025; not available to new Cloud projects; ≥ 12 months notice before shutdown | zero — already used by `route_optimizer_backend.py`, but a dead end |
| Google Roads API — Speed Limits | posted limits only (not real-time) | n/a | n/a | segment | `speedLimit` | ≤ 100 points/request; **Asset Tracking licence required** | per limit returned | 30-day lat/lng caching | not usable without the licence |
| **TomTom Traffic Flow — Flow Segment Data** | yes | no | no | segment (point-snapped) | `currentSpeed`, `freeFlowSpeed`, `currentTravelTime`, `freeFlowTravelTime`, `confidence` 0–1, `frc`, `roadClosure` | API key; 20 000 requests / month free | per-1 000 price **not found** (interactive widget) | standard developer terms | medium — new provider, per-point queries along a polyline |
| TomTom Routing API | yes (`traffic=true`) | yes (`departAt`) | past `departAt` **not found** | route + traffic sections | `travelTimeInSeconds`, `trafficDelayInSeconds`, `noTraffic` / `historicTraffic` / `liveTrafficIncidents` travel times; truck dimensions/weight | 20 000 / month free; Matrix 2 500 / month | as above | as above | medium |
| TomTom Traffic Stats / O-D Analysis (MOVE) | no | no | **yes** — probe archive back to Jan 2008; segment & route statistics | segment / route | mean & median travel time, speed percentiles, sample size | contact sales; 30-day trial | quote only | commercial | high |
| **HERE Traffic API v7** (flow, incidents) | yes | no | no | segment + sub-segments | `speed`, `speedUncapped`, `freeFlow`, `jamFactor` 0–10, `confidence` 0–1 (> 0.7 real-time, 0.5–0.7 historical, ≤ 0.5 speed limit), `traversability` | Base plan; free-tier numbers **not found** | **not found** | Base-plan restrictions exclude some fleet-optimisation uses — must be checked | medium |
| HERE Routing v8 / Matrix v8 | yes | yes (`departureTime`) | Matrix v8: past departure uses historical patterns only; Routing v8 behaviour **not stated** | route + spans (`dynamicSpeedInfo.trafficSpeed` / `baseSpeed`) | `duration`, `baseDuration`, `typicalDuration`; truck routing | as above | **not found** | as above | medium |
| HERE Traffic Analytics (historical) | no | no | **yes** — from 1 Jan 2021, ≥ 48 h latency, 5/15/60-min epochs | link | MEAN, MIN, MAX, STDDEV, COUNT, CONFIDENCE, PCT-5…95, FREEFLOW, SPDLIMIT | credentials via HERE contact form | **not found** | commercial | high |
| **Caltrans PeMS** | yes (detector feeds) | no | **yes** — "over ten years"; 30-s raw and 5-min station flow / occupancy / speed | detector / station, **freeways only** | flow, occupancy, speed, VMT, VHD | free account, approved in 1–2 business days | free | public-agency data; attribution | low for validation, not usable for routing (no arterials) |
| Caltrans Traffic Census | no | no | yes (annual) | count station | AADT, truck AADT, peak-hour | free XLSX 2013–2024 | free | public | validation only |
| NPMRDS (INRIX via RITIS) | no | no | yes — 5/15/60-min speeds on NHS TMC segments | TMC segment (~0.5–1 mi urban) | speed, travel time | agencies (and consultants/researchers working for an agency) only; INRIX data-sharing agreement | free to eligible agencies | **not public** | needs an agency sponsor (Caltrans / SCAG) |
| Uber Movement | — | — | — | — | — | site redirects to a decommissioning URL that returns "Page Not Found" | — | discontinued (no official statement retrievable) | n/a |

## 2. What each class of data can and cannot do for the energy model

**Route-level duration pairs (Google Routes, TomTom Routing, HERE Routing).**
Give `duration` and `staticDuration` per leg, from which a signed traffic-time
delta, congestion ratio and a traffic-adjusted average speed follow directly.
The delta is not guaranteed to be positive: live conditions can be faster
than the traffic-independent baseline. This is enough to
feed Model E's existing v̄ input and to build features 1–4 of
`traffic_effects_on_energy.md` §4. It is **not** a speed trace: it cannot say
how many stops or how much acceleration produced the delay, so it cannot
close the stop-and-go gap.

**Segment-level live speeds (TomTom Flow, HERE Traffic v7; Google gives
categories only).** Add spatial resolution — which part of the route is slow —
and numeric current vs. free-flow speeds. Useful to build a per-segment
congestion profile and to identify where kinetic-energy cycling is likely.
Still no stop count or acceleration content, and live-only (no replay), so a
snapshot is unrepeatable and cannot be used to train against past trips.

**Historical archives (TomTom Traffic Stats, HERE Traffic Analytics, PeMS,
NPMRDS).** Only these allow reconstructing the traffic state at the time of a
*past* trip, which is what training a traffic-aware energy model on logged
trips requires. The commercial ones are quote-priced; PeMS is free but
freeway-only; NPMRDS needs an agency sponsor. None of the routing APIs
support a past `departureTime` for driving.

**Vehicle telemetry (Isuzu GPS/CAN).** The only source of stops, dwell time,
acceleration content, regen events and measured energy. Every peer-reviewed
BEV traffic study cited in the research memo used it.

## 3. Conclusions (Phase 0 decisions)

1. **Use the Google Routes API for the Phase 0 route-level traffic probe.**
   The Distance Matrix API that the current backend uses is Legacy since
   1 March 2025 (unavailable to new Cloud projects, migration to Routes
   recommended), so the legacy interface is not extended further.
   Reference: https://developers.google.com/maps/legacy
2. **Request shape:** `travelMode: DRIVE`,
   `routingPreference: TRAFFIC_AWARE_OPTIMAL`, `trafficModel: BEST_GUESS`
   (`trafficModel` is only honoured with TRAFFIC_AWARE_OPTIMAL + DRIVE); read
   `distanceMeters`, `duration`, `staticDuration` and `fallbackInfo`. With a
   route matrix, that preference caps a request at 100 elements.
   Reference: https://developers.google.com/maps/documentation/routes/reference/rest/v2/TopLevel/computeRouteMatrix
3. **What Google gives is a congestion ratio and a traffic-adjusted average
   speed per leg — nothing more.** No numeric segment speeds (categories only
   with `TRAFFIC_ON_POLYLINE`), no stop count, no speed trace, and no
   historical replay: `departureTime` in the past is rejected for driving, so
   logged trips cannot be re-queried for the traffic they experienced.
4. **Phase 1 stop-and-go modelling needs Isuzu GPS/CAN/telematics first.**
   Third-party segment data (TomTom, HERE) are a complement for spatial
   context; the historical archives are the only way to label past trips
   without telemetry and are quote-priced or agency-gated.
5. **Cost of the Phase 0 probe is zero.** Traffic-aware Routes calls bill on
   the Pro SKU with 5 000 free calls per month; the probe makes tens of calls.
   A production matrix at 100 elements per call would consume the free tier
   after ~50 traffic-aware matrix calls per month (5 000 elements), then
   $10 per 1 000 elements.
6. **Licensing constraints to carry into the EB risk list:** Routes API
   content may not be shown on a non-Google map; only lat/lng (30 days) and
   place IDs are explicitly cacheable — storing durations for model training
   is not addressed by the terms and needs a legal read before Phase 1 builds
   a dataset from API responses.

## 4. The probe

`analysis/traffic_data_probe.py` is a non-production CLI that implements
decision 2.

```bash
export GOOGLE_MAPS_API_KEY="..."          # read from the environment only, never printed
python analysis/traffic_data_probe.py \
    --origin "33.8583,-118.0939" \
    --destination "33.8366,-117.9143" \
    --departure-time now                  # or now+30m / now+2h / future RFC3339
python analysis/traffic_data_probe.py --origin ... --destination ... --dry-run   # redacted request, no call
```

Standardised output (one JSON object on stdout):

```json
{
  "source": "google_routes",
  "requested_at": "2026-09-15T04:00:00+00:00",
  "distance_m": 21456,
  "duration_s": 2214,
  "static_duration_s": 1680,
  "traffic_delay_s": 534,
  "congestion_ratio": 1.318,
  "avg_speed_kmh": 34.9,
  "static_avg_speed_kmh": 46.0,
  "fallback_used": false
}
```

`traffic_delay_s` is retained as the probe's original field name, but its
value is the **signed** expression `duration_s - static_duration_s`; it may be
negative and must not be treated as a non-negative delay without checking the
sign. `congestion_ratio < 1` likewise means the traffic-aware duration was
shorter than `staticDuration` for that request.

Behaviour: missing key, invalid coordinates, past departure time, HTTP 403,
HTTP 429, timeout, missing fields and an API error body each produce a
distinct error code on stderr and exit status 2; `fallbackInfo` in the
response sets `fallback_used: true` and prints a warning, because a fallback
route may not be traffic-aware. `tests/test_traffic_data_probe.py` exercises
all of these with mock responses; CI never calls the paid API.

**Live smoke test:** executed successfully on 2026-09-15 using the
Cerritos-to-Anaheim coordinates above. The API returned all required fields,
`fallback_used` was false, and the congestion ratio was 0.895. In this
snapshot, traffic-aware duration was shorter than `staticDuration`, confirming
that the signed `traffic_delay_s` can be negative. The raw time-varying
response and API key were not written to the repository.

Feeding the output into Model E: `avg_speed_kmh` (traffic-adjusted) or
`static_avg_speed_kmh` is the v̄ input; `congestion_ratio` and
`traffic_delay_s` are held for Phase 1 features and must **not** be applied
by lowering v̄ (see `traffic_effects_on_energy.md` §3).

## 5. Open items / not found in official documentation

- Google: maximum future `departureTime` horizon for DRIVE; whether
  durations/polylines may be cached at all; SKU tier for large-vehicle
  (truck) routing, which is also limited-availability and needs Google
  provisioning.
- TomTom: per-1 000 prices; whether `departAt` may be in the past; Traffic
  Stats pricing.
- HERE: current free tier and per-1 000 prices; Routing v8 past-departure
  behaviour; Historic Traffic Patterns licensing.
- Uber Movement: official decommissioning statement (site is gone).
- PeMS: clearinghouse file catalogue (behind login).

## 6. Documentation consulted

Google: https://developers.google.com/maps/documentation/routes/reference/rest/v2/TopLevel/computeRoutes ·
https://developers.google.com/maps/documentation/routes/reference/rest/v2/TopLevel/computeRouteMatrix ·
https://developers.google.com/maps/documentation/routes/config_trade_offs ·
https://developers.google.com/maps/documentation/routes/traffic-model ·
https://developers.google.com/maps/documentation/routes/traffic_on_polylines ·
https://developers.google.com/maps/documentation/routes/reference/rest/v2/FallbackInfo ·
https://developers.google.com/maps/documentation/routes/compute_route_matrix ·
https://developers.google.com/maps/documentation/routes/usage-and-billing ·
https://developers.google.com/maps/billing-and-pricing/pricing ·
https://developers.google.com/maps/billing-and-pricing/march-2025 ·
https://cloud.google.com/maps-platform/terms/maps-service-terms ·
https://developers.google.com/maps/documentation/routes/policies ·
https://developers.google.com/maps/documentation/routes/lvr ·
https://developers.google.com/maps/legacy ·
https://developers.google.com/maps/documentation/distance-matrix/distance-matrix ·
https://developers.google.com/maps/documentation/directions/get-directions ·
https://developers.google.com/maps/documentation/roads/speed-limits

TomTom: https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/traffic-flow/flow-segment-data ·
https://docs.tomtom.com/routing-api/documentation/tomtom-maps/calculate-route ·
https://docs.tomtom.com/routing-api/documentation/tomtom-maps/common-routing-parameters ·
https://docs.tomtom.com/traffic-stats/documentation/product-information/introduction ·
https://docs.tomtom.com/traffic-stats/documentation/api/available-maps ·
https://docs.tomtom.com/od-analysis/documentation/v1/product-information/introduction ·
https://docs.tomtom.com/pricing

HERE: https://docs.here.com/traffic-api/docs/flow ·
https://docs.here.com/traffic-api/docs/introduction-to-here-traffic-api-v7 ·
https://docs.here.com/routing/docs/routing-v8-traffic-in-routing ·
https://docs.here.com/routing/docs/routing-v8-time-dependent-routing ·
https://docs.here.com/routing/docs/routing-v8-span ·
https://docs.here.com/routing/docs/routing-v8-duration ·
https://docs.here.com/routing/docs/matrix-v8-traffic ·
https://docs.here.com/traffic-analytics/docs/readme ·
https://docs.here.com/traffic-analytics/docs/using-traffic-analytics ·
https://docs.here.com/gis-data-suite/docs/historic-traffic-patterns ·
https://www.here.com/get-started/pricing/base-plan-restrictions

California / public: https://pems.dot.ca.gov/ ·
https://dot.ca.gov/programs/traffic-operations/mpr/pems-source ·
https://dot.ca.gov/programs/traffic-operations/census ·
https://ops.fhwa.dot.gov/publications/fhwahop20028/index.htm ·
https://ritis.org/access
