#!/usr/bin/env python3
"""
Energy Model Demo — Real Route Comparison
==========================================
Uses Google Maps API + Open-Meteo Weather to compare:
  1. Current regression model (Mercedes eActros)
  2. Physics-based model (Demir et al. 2012)

Run: python demo_energy_comparison.py
"""

import math
import requests
import json
import urllib3
from datetime import datetime, timedelta

# Suppress SSL warning when using verify=False fallback
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# =============================================================================
# CONFIG
# =============================================================================
import os

# API key is read from the environment only. Never hard-code or print it.
#   export GOOGLE_MAPS_API_KEY="..."
API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
if not API_KEY:
    raise SystemExit(
        "GOOGLE_MAPS_API_KEY is not set. Export it before running this script."
    )

# Test routes — pick one
TEST_ROUTES = {
    "ann_arbor": [
        "2281 Bonisteel Blvd, Ann Arbor, MI",
        "500 S State St, Ann Arbor, MI",
        "530 S State St, Ann Arbor, MI",
        "1109 Geddes Ave, Ann Arbor, MI",
    ],
    "detroit_landmarks": [
        "Detroit Institute of Arts, Detroit, MI",
        "Belle Isle Park, Detroit, MI",
        "Eastern Market, Detroit, MI",
        "Campus Martius Park, Detroit, MI",
        "GM Renaissance Center, Detroit, MI",
    ],
    "michigan_cities": [
        "Ann Arbor, MI",
        "Detroit, MI",
        "Ypsilanti, MI",
        "Dearborn, MI",
    ],
    "anaheim": [
        "10903 Auto Square Dr, Cerritos, CA 90703",  
        "2850 N Main St, Santa Ana（MainPlace Mall）",
        "2100 E Orangethorpe Ave, Fullerton",
        "1290 S State College Blvd, Anaheim",
        "88 E Orangethorpe Ave, Anaheim",
        "1640 W Katella Ave, Anaheim",
    ],
}


# =============================================================================
# GOOGLE MAPS API CALLS
# =============================================================================

def geocode(address: str) -> dict:
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    r = requests.get(url, params={"address": address, "key": API_KEY}).json()
    if r["status"] != "OK":
        raise Exception(f"Geocode failed: {r['status']} — {address}")
    loc = r["results"][0]["geometry"]["location"]
    return {
        "address": address,
        "formatted": r["results"][0]["formatted_address"],
        "lat": loc["lat"],
        "lng": loc["lng"],
    }


def get_distance_time(origin: dict, dest: dict) -> dict:
    url = "https://maps.googleapis.com/maps/api/distancematrix/json"
    r = requests.get(url, params={
        "origins": f"{origin['lat']},{origin['lng']}",
        "destinations": f"{dest['lat']},{dest['lng']}",
        "key": API_KEY,
    }).json()
    elem = r["rows"][0]["elements"][0]
    if elem["status"] != "OK":
        return {"distance_m": 0, "duration_s": 0}
    return {
        "distance_m": elem["distance"]["value"],
        "duration_s": elem["duration"]["value"],
    }


def get_elevations(locations: list) -> list:
    coords = "|".join(f"{loc['lat']},{loc['lng']}" for loc in locations)
    url = "https://maps.googleapis.com/maps/api/elevation/json"
    r = requests.get(url, params={"locations": coords, "key": API_KEY}).json()
    if r.get("status") != "OK":
        return [0.0] * len(locations)
    return [res["elevation"] for res in r["results"]]


# =============================================================================
# WEATHER API (Open-Meteo — free, no key)
# =============================================================================

def fetch_weather(lat: float, lng: float) -> dict:
    """
    Fetch weather from Open-Meteo (free, no key).
    Falls back to manual input if network/SSL fails.
    """
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lng}"
        f"&hourly=temperature_2m,windspeed_10m"
        f"&timezone=auto&forecast_days=1"
    )

    try:
        # Try with SSL verification first
        r = requests.get(url, timeout=10).json()
    except Exception:
        try:
            # Some campus networks have SSL issues — try without verify
            r = requests.get(url, timeout=10, verify=False).json()
            print("   SSL verification disabled (campus network issue)")
        except Exception as e:
            # Total failure — fall back to manual input
            print(f"   Weather API failed: {type(e).__name__}")
            print(f"   Falling back to manual temperature input.")
            try:
                temp = float(input("   Enter current temperature (°C) [default 0]: ").strip() or "0")
            except (ValueError, EOFError):
                temp = 0.0
            return {
                "temperature_c": temp,
                "wind_speed_kmh": 0,
                "forecast_time": "manual input",
                "source": "manual"
            }

    if "hourly" not in r:
        return {"temperature_c": 0.0, "wind_speed_kmh": 0, "source": "fallback"}

    hourly = r["hourly"]
    now = datetime.now()
    times = [datetime.fromisoformat(t) for t in hourly["time"]]
    idx = min(range(len(times)), key=lambda i: abs((times[i] - now).total_seconds()))

    return {
        "temperature_c": hourly["temperature_2m"][idx],
        "wind_speed_kmh": hourly.get("windspeed_10m", [0])[idx],
        "forecast_time": times[idx].strftime("%Y-%m-%d %H:%M"),
        "source": "open-meteo"
    }


# =============================================================================
# MODEL 1: Current Regression (Mercedes eActros)
# =============================================================================

def energy_regression(distance_km, avg_speed_kmh, temperature_c, weight_tonnes, altitude_diff_m, climate_control=True):
    m1 = 5.1304; k1 = 0.104
    m2 = -0.0132; m3 = 0.0183; m4 = 0.0015; m5 = 0.7091

    e_per_km = (m1 * math.exp(-k1 * avg_speed_kmh) +
                m2 * temperature_c +
                m3 * weight_tonnes +
                m4 * altitude_diff_m +
                m5)
    if climate_control:
        e_per_km += 0.092

    return {
        "energy_kwh": e_per_km * distance_km,
        "energy_per_km": e_per_km,
        "breakdown": {
            "speed": m1 * math.exp(-k1 * avg_speed_kmh) * distance_km,
            "temperature": m2 * temperature_c * distance_km,
            "weight": m3 * weight_tonnes * distance_km,
            "altitude": m4 * altitude_diff_m * distance_km,
            "climate_ctrl": 0.092 * distance_km if climate_control else 0,
            "base": m5 * distance_km,
        }
    }


# =============================================================================
# MODEL 2: Physics-Based (Demir et al. 2012)
# =============================================================================

class PhysicsModel:
    G = 9.81
    R_AIR = 287.05
    P_SEA = 101325

    # Isuzu N-Series EV — confirmed/derived from spec sheet
    # GVWR: 19,500 lbs = 8,845 kg  |  Max payload: ~5,391 kg
    GVWR_KG      = 8845
    MAX_PAYLOAD_KG = 5391

    def __init__(self, Cd=0.7, A=7.0, Cr=0.006, mu_tf=0.92, P_acc=10.0,
                 curb_kg=3454, regen=0.5):
        # curb_kg=3454: 5-battery (100 kWh), 150" wheelbase — 7,616 lbs (spec sheet)
        # Cr=0.006:     LRR (Low Rolling Resistance) tires 225/70R-19.5 (spec sheet)
        # mu_tf=0.92:   ZF CeTrax Lite integrated e-axle (estimated, pending sponsor)
        # P_acc=10.0:   base accessories ~5 kW + partial ePTO duty ~5 kW (estimated)
        # A=7.0:        Class 5 frontal area m² (estimated, pending sponsor)
        # Cd=0.7:       box-truck drag coefficient (estimated, pending sponsor)
        self.Cd = Cd; self.A = A; self.Cr = Cr
        self.mu_tf = mu_tf; self.P_acc = P_acc
        self.curb_kg = curb_kg; self.regen = regen

    def air_density(self, temp_c, alt_m=0):
        T = temp_c + 273.15
        P = self.P_SEA * (1 - 2.25577e-5 * alt_m) ** 5.25588
        return P / (self.R_AIR * T)

    def compute(self, distance_km, avg_speed_kmh, temperature_c, cargo_kg,
                altitude_diff_m, altitude_m=0):
        v = avg_speed_kmh / 3.6  # m/s
        if v <= 0:
            return {"energy_kwh": 0, "energy_per_km": 0, "breakdown": {}}

        M = self.curb_kg + cargo_kg
        dist_m = distance_km * 1000
        theta = math.atan2(altitude_diff_m, dist_m) if dist_m > 0 else 0
        rho = self.air_density(temperature_c, altitude_m)
        duration_s = dist_m / v

        # Equation (17): Four forces
        F_inertia = 0  # assume constant speed for segment average
        F_grade = M * self.G * math.sin(theta)
        F_aero = 0.5 * self.Cd * rho * self.A * v ** 2
        F_rolling = M * self.G * self.Cr * math.cos(theta)
        F_total = F_inertia + F_grade + F_aero + F_rolling

        # Equation (18): Tractive power
        P_tract = F_total * v / 1000  # kW

        # Equation (19): Electrical power
        if P_tract < 0:
            P_elec = P_tract * self.mu_tf * self.regen + self.P_acc
        else:
            P_elec = P_tract / self.mu_tf + self.P_acc

        energy_kwh = max(P_elec * (duration_s / 3600), 0)

        return {
            "energy_kwh": energy_kwh,
            "energy_per_km": energy_kwh / distance_km if distance_km > 0 else 0,
            "breakdown": {
                "grade_kw": F_grade * v / 1000,
                "aero_kw": F_aero * v / 1000,
                "rolling_kw": F_rolling * v / 1000,
                "accessory_kw": self.P_acc,
                "P_tract_kw": P_tract,
                "P_elec_kw": P_elec,
                "air_density": rho,
            }
        }


# =============================================================================
# MAIN DEMO
# =============================================================================

def run_demo(route_name: str = "ann_arbor", weight_tonnes: float = 7.0):
    addresses = TEST_ROUTES[route_name]

    print("\n" + "=" * 70)
    print(f"  ENERGY MODEL COMPARISON — Real Route Data")
    print(f"  Route: {route_name} ({len(addresses)} stops)")
    print(f"  Vehicle weight: {weight_tonnes} tonnes")
    print("=" * 70)

    # --- Step 1: Geocode ---
    print("\n📍 Geocoding addresses...")
    locations = []
    for addr in addresses:
        loc = geocode(addr)
        locations.append(loc)
        print(f"   ✓ {loc['formatted']}")

    # --- Step 2: Elevations ---
    print("\n Fetching elevations...")
    elevations = get_elevations(locations)
    for i, loc in enumerate(locations):
        print(f"   {loc['formatted'][:40]:40s} → {elevations[i]:.1f} m")

    # --- Step 3: Weather ---
    mid_lat = sum(l["lat"] for l in locations) / len(locations)
    mid_lng = sum(l["lng"] for l in locations) / len(locations)
    print(f"\n  Fetching weather (Open-Meteo, free)...")
    weather = fetch_weather(mid_lat, mid_lng)
    print(f"   Temperature: {weather['temperature_c']:.1f} °C")
    print(f"   Wind speed:  {weather['wind_speed_kmh']:.1f} km/h")
    print(f"   Forecast at: {weather.get('forecast_time', 'N/A')}")

    temp_c = weather["temperature_c"]

    # --- Step 4: Compute leg-by-leg ---
    print(f"\n Computing leg-by-leg energy consumption...")
    print()

    physics = PhysicsModel()  # Isuzu N-Series EV spec parameters

    total_reg = 0
    total_phys = 0
    total_dist_km = 0
    total_time_min = 0

    header = f"{'Leg':<6} {'From → To':<40} {'Dist':>7} {'Speed':>7} {'Alt Δ':>7} │ {'Regress':>9} {'Physics':>9} {'Diff':>7}"
    print(header)
    print("─" * len(header))

    for i in range(len(locations) - 1):
        frm = locations[i]
        to = locations[i + 1]

        dt = get_distance_time(frm, to)
        dist_m = dt["distance_m"]
        dur_s = dt["duration_s"]
        dist_km = dist_m / 1000
        speed_kmh = dist_km / (dur_s / 3600) if dur_s > 0 else 0
        alt_diff = elevations[i + 1] - elevations[i]
        avg_alt = (elevations[i] + elevations[i + 1]) / 2

        total_dist_km += dist_km
        total_time_min += dur_s / 60

        # Model 1: Regression
        reg = energy_regression(dist_km, speed_kmh, temp_c, weight_tonnes, alt_diff)

        # Model 2: Physics
        cargo_kg = max((weight_tonnes * 1000) - physics.curb_kg, 0)  # Isuzu curb 3,454 kg
        phys = physics.compute(dist_km, speed_kmh, temp_c, cargo_kg, alt_diff, avg_alt)

        total_reg += reg["energy_kwh"]
        total_phys += phys["energy_kwh"]

        from_short = frm["formatted"].split(",")[0][:18]
        to_short = to["formatted"].split(",")[0][:18]
        label = f"{from_short} → {to_short}"

        diff_pct = ((phys["energy_kwh"] - reg["energy_kwh"]) / reg["energy_kwh"] * 100) if reg["energy_kwh"] != 0 else 0

        print(f"  {i+1:<4} {label:<40} {dist_km:>5.1f}km {speed_kmh:>5.0f}kh {alt_diff:>+6.1f}m │ "
              f"{reg['energy_kwh']:>7.2f}kW {phys['energy_kwh']:>7.2f}kW {diff_pct:>+5.1f}%")

    # --- Summary ---
    print()
    print("═" * 70)
    print(f"  TOTALS")
    print(f"  {'─' * 66}")
    print(f"  Distance:     {total_dist_km:.2f} km ({total_dist_km * 0.621:.2f} mi)")
    print(f"  Travel time:  {total_time_min:.0f} min")
    print(f"  Temperature:  {temp_c:.1f} °C (live from Open-Meteo)")
    print(f"  {'─' * 66}")
    print(f"  {'Model':<30} {'Total kWh':>12} {'kWh/km':>10} {'kWh/mi':>10}")
    print(f"  {'─' * 66}")
    reg_per_km = total_reg / total_dist_km if total_dist_km > 0 else 0
    phys_per_km = total_phys / total_dist_km if total_dist_km > 0 else 0
    print(f"  {'Regression (Mercedes eActros)':<30} {total_reg:>10.2f}  {reg_per_km:>9.3f}  {reg_per_km/0.621:.3f}")
    print(f"  {'Physics-Based (Demir 2012)':<30} {total_phys:>10.2f}  {phys_per_km:>9.3f}  {phys_per_km/0.621:.3f}")

    diff_total = ((total_phys - total_reg) / total_reg * 100) if total_reg != 0 else 0
    print(f"  {'─' * 66}")
    print(f"  Difference: {diff_total:+.1f}%")
    print(f"  (Physics model using DEFAULT estimates for Cd, A, μ_tf, P_acc)")
    print(f"  (With real Isuzu specs from sponsor, this will be more accurate)")
    print("═" * 70)

    # --- Energy breakdown for last leg (show physics detail) ---
    print(f"\n Physics Model Breakdown (last leg):")
    bd = phys["breakdown"]
    print(f"   Aerodynamic drag:   {bd['aero_kw']:>6.2f} kW  ← needs Cd, A from sponsor")
    print(f"   Rolling resistance: {bd['rolling_kw']:>6.2f} kW  ← using Cr=0.008 (given)")
    print(f"   Grade resistance:   {bd['grade_kw']:>+6.2f} kW  ← from elevation data")
    print(f"   Accessories (AC):   {bd['accessory_kw']:>6.2f} kW  ← needs P_acc from sponsor")
    print(f"   Air density:        {bd['air_density']:>6.3f} kg/m³ (computed from {temp_c:.1f}°C)")
    print(f"   ─────────────────")
    print(f"   Total electrical:   {bd['P_elec_kw']:>6.2f} kW")

    # --- What to ask sponsor ---
    print(f"\n" + "=" * 70)
    print("📋 PARAMETERS TO ASK SPONSOR (for Tuesday)")
    print("=" * 70)
    params = [
        ("🔴 HIGH", "Cd", "Drag coefficient", "0.5-0.8", "0.7 (est.)"),
        ("🔴 HIGH", "A", "Frontal area (m²)", "6-8", "7.0 (est.)"),
        ("🟡 MED", "μ_tf", "Drivetrain efficiency", "0.90-0.95", "0.92 (est. ZF CeTrax)"),
        ("🟡 MED", "P_acc", "Accessory power (kW)", "5-17", "10.0 (est. w/ partial ePTO)"),
        ("🟡 MED", "Regen eff.", "Regen braking efficiency", "0.3-0.7", "0.5 (est.)"),
        ("✅ SPEC", "Cr", "Rolling resistance", "—", "0.006 (LRR 225/70R-19.5)"),
        ("✅ SPEC", "Curb weight", "Empty vehicle (kg)", "—", "3454 (5-batt 100kWh 150in)"),
        ("✅ SPEC", "GVWR", "Max total weight (kg)", "—", "8845 (19,500 lbs)"),
    ]
    print(f"  {'Priority':<10} {'Param':<13} {'Description':<25} {'Range':<12} {'Default'}")
    print(f"  {'─' * 75}")
    for p in params:
        print(f"  {p[0]:<10} {p[1]:<13} {p[2]:<25} {p[3]:<12} {p[4]}")

    if route_name == "anaheim":
        print("ANAHEIM")
        print("=" * 70)
        print()

        ref_dist_mi = 37.0
        ref_energy = 33.8
        ref_kwh_per_mi = 0.91
        ref_kwh_per_km = ref_kwh_per_mi * 0.621371

        our_dist_mi = total_dist_km * 0.621371

        print(f"  {'Metric':<30} {'ISUZU Ref':>12} {'Regression':>12} {'Physics':>12}")
        print(f"  {'─' * 68}")
        print(f"  {'Distance (mi)':<30} {ref_dist_mi:>10.1f}   {our_dist_mi:>10.1f}   {our_dist_mi:>10.1f}")
        print(f"  {'Total Energy (kWh)':<30} {ref_energy:>10.1f}   {total_reg:>10.1f}   {total_phys:>10.1f}")
        print(f"  {'kWh/mile':<30} {ref_kwh_per_mi:>10.2f}   {reg_per_km/0.621:>10.2f}   {phys_per_km/0.621:>10.2f}")
        print(f"  {'kWh/km':<30} {ref_kwh_per_km:>10.3f}   {reg_per_km:>10.3f}   {phys_per_km:>10.3f}")

        reg_error = abs(total_reg - ref_energy) / ref_energy * 100
        phys_error = abs(total_phys - ref_energy) / ref_energy * 100
        print(f"  {'─' * 68}")
        print(f"  {'Error vs ISUZU ref':<30} {'—':>12} {reg_error:>10.1f}%  {phys_error:>10.1f}%")

        if reg_error < phys_error:
            print(f"\n  → Regression is closer to ground truth on this route")
        else:
            print(f"\n  → Physics model is closer to ground truth on this route")

        print(f"\n    distances may differ because addresses are approximate")
        print(f"      Compare kWh/mile rates, not totals, for a fairer comparison.")


if __name__ == "__main__":
    import sys

    route = sys.argv[1] if len(sys.argv) > 1 else "ann_arbor"
    weight = float(sys.argv[2]) if len(sys.argv) > 2 else 7.0

    if route not in TEST_ROUTES:
        print(f"Available routes: {list(TEST_ROUTES.keys())}")
        sys.exit(1)

    run_demo(route, weight)

