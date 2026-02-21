#!/usr/bin/env python3
"""
Train Linear Regression Coefficients from Physics-Based Energy Model
=====================================================================
Goal: Generate synthetic data using the physics model (Demir et al. 2012),
      then fit regression coefficients so the simpler linear model closely
      approximates the physics model's energy predictions.

Usage: python train_regression_from_physics.py
"""

import math
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_absolute_error
import json

# =============================================================================
# Physics-Based Model (copied from energy-model-physics.py)
# =============================================================================
class PhysicsModel:
    G = 9.81
    R_AIR = 287.05
    P_SEA = 101325

    def __init__(self, Cd=0.7, A=8.0, Cr=0.008, mu_tf=0.90, P_acc=2.0,
                 curb_kg=7000, regen=0.5):
        self.Cd = Cd; self.A = A; self.Cr = Cr
        self.mu_tf = mu_tf; self.P_acc = P_acc
        self.curb_kg = curb_kg; self.regen = regen

    def air_density(self, temp_c, alt_m=0):
        T = temp_c + 273.15
        P = self.P_SEA * (1 - 2.25577e-5 * alt_m) ** 5.25588
        return P / (self.R_AIR * T)

    def compute(self, distance_km, avg_speed_kmh, temperature_c, cargo_kg,
                altitude_diff_m, altitude_m=0):
        v = avg_speed_kmh / 3.6
        if v <= 0:
            return {"energy_kwh": 0, "energy_per_km": 0}

        M = self.curb_kg + cargo_kg
        dist_m = distance_km * 1000
        theta = math.atan2(altitude_diff_m, dist_m) if dist_m > 0 else 0
        rho = self.air_density(temperature_c, altitude_m)
        duration_s = dist_m / v

        F_inertia = 0
        F_grade = M * self.G * math.sin(theta)
        F_aero = 0.5 * self.Cd * rho * self.A * v ** 2
        F_rolling = M * self.G * self.Cr * math.cos(theta)
        F_total = F_inertia + F_grade + F_aero + F_rolling

        P_tract = F_total * v / 1000  # kW

        if P_tract < 0:
            P_elec = P_tract * self.mu_tf * self.regen + self.P_acc
        else:
            P_elec = P_tract / self.mu_tf + self.P_acc

        energy_kwh = max(P_elec * (duration_s / 3600), 0)
        energy_per_km = energy_kwh / distance_km if distance_km > 0 else 0

        return {"energy_kwh": energy_kwh, "energy_per_km": energy_per_km}


# =============================================================================
# Step 1: Generate Synthetic Training Data
# =============================================================================
def generate_training_data(n_samples=500, seed=42):
    """
    Generate diverse synthetic route segments by sampling across realistic
    ranges of speed, temperature, weight, altitude difference, and distance.
    """
    np.random.seed(seed)
    physics = PhysicsModel(Cr=0.008)

    # Realistic parameter ranges for BEV truck operations
    distances_km   = np.random.uniform(1.0, 80.0, n_samples)        # 1-80 km legs
    speeds_kmh     = np.random.uniform(15.0, 100.0, n_samples)      # city to highway
    temperatures_c = np.random.uniform(-15.0, 42.0, n_samples)      # winter to summer
    weights_tonnes = np.random.uniform(7.0, 16.0, n_samples)        # empty to full load
    altitude_diffs = np.random.uniform(-100.0, 100.0, n_samples)    # downhill to uphill
    altitudes_m    = np.random.uniform(0.0, 500.0, n_samples)       # base elevation

    records = []
    for i in range(n_samples):
        dist = distances_km[i]
        speed = speeds_kmh[i]
        temp = temperatures_c[i]
        weight_t = weights_tonnes[i]
        alt_diff = altitude_diffs[i]
        alt_m = altitudes_m[i]

        cargo_kg = max((weight_t * 1000) - physics.curb_kg, 0)

        result = physics.compute(dist, speed, temp, cargo_kg, alt_diff, alt_m)

        records.append({
            "distance_km": dist,
            "avg_speed_kmh": speed,
            "temperature_c": temp,
            "weight_tonnes": weight_t,
            "altitude_diff_m": alt_diff,
            "altitude_m": alt_m,
            "energy_kwh": result["energy_kwh"],
            "energy_per_km": result["energy_per_km"],
        })

    return records


# =============================================================================
# Step 2: Define Regression Model Forms & Fit
# =============================================================================

def regression_form_exponential(X, m1, k1, m2, m3, m4, m5):
    """
    Original regression form: e_per_km = m1*exp(-k1*speed) + m2*temp + m3*weight + m4*alt_diff + m5
    Then energy_kwh = e_per_km * distance
    """
    dist, speed, temp, weight, alt_diff = X
    e_per_km = (m1 * np.exp(-k1 * speed) +
                m2 * temp +
                m3 * weight +
                m4 * alt_diff +
                m5)
    return e_per_km * dist


def regression_form_linear(X, b0, b1, b2, b3, b4, b5):
    """
    Simpler pure-linear form: e_per_km = b0 + b1*speed + b2*temp + b3*weight + b4*alt_diff + b5*speed^2
    (speed^2 captures aerodynamic drag's quadratic relationship)
    """
    dist, speed, temp, weight, alt_diff = X
    e_per_km = (b0 +
                b1 * speed +
                b2 * temp +
                b3 * weight +
                b4 * alt_diff +
                b5 * speed**2)
    return e_per_km * dist


def safe_mape(y_true, y_pred, threshold=0.5):
    """MAPE excluding near-zero true values that cause division explosion."""
    mask = np.abs(y_true) > threshold
    if mask.sum() == 0:
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def fit_model(records, model_func, p0, model_name, bounds=(-np.inf, np.inf)):
    """Fit a regression model to physics-generated data."""
    dist = np.array([r["distance_km"] for r in records])
    speed = np.array([r["avg_speed_kmh"] for r in records])
    temp = np.array([r["temperature_c"] for r in records])
    weight = np.array([r["weight_tonnes"] for r in records])
    alt_diff = np.array([r["altitude_diff_m"] for r in records])
    y = np.array([r["energy_kwh"] for r in records])

    X = (dist, speed, temp, weight, alt_diff)

    try:
        popt, pcov = curve_fit(model_func, X, y, p0=p0, maxfev=50000, bounds=bounds)
    except RuntimeError as e:
        print(f"  ⚠️  curve_fit failed for {model_name}: {e}")
        return None, None

    y_pred = model_func(X, *popt)

    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    mape = safe_mape(y, y_pred)

    return popt, {"r2": r2, "mae": mae, "mape": mape, "y_pred": y_pred, "y_true": y}


# =============================================================================
# Step 3: Main — Generate, Fit, Evaluate
# =============================================================================
def main():
    N_TRAIN = 500
    N_TEST = 200

    print("=" * 70)
    print("  TRAINING LINEAR MODEL FROM PHYSICS-BASED MODEL")
    print("=" * 70)

    # --- Generate data ---
    print(f"\n📊 Generating {N_TRAIN} training samples from PhysicsModel...")
    train_data = generate_training_data(n_samples=N_TRAIN, seed=42)
    print(f"   ✓ {len(train_data)} training samples generated")

    print(f"\n📊 Generating {N_TEST} test samples (different seed)...")
    test_data = generate_training_data(n_samples=N_TEST, seed=99)
    print(f"   ✓ {len(test_data)} test samples generated")

    # --- Show sample data ---
    print(f"\n📋 Sample training data (first 5):")
    print(f"   {'Dist':>6} {'Speed':>6} {'Temp':>6} {'Weight':>7} {'AltΔ':>6} │ {'Energy':>8} {'E/km':>7}")
    print(f"   {'─' * 60}")
    for r in train_data[:5]:
        print(f"   {r['distance_km']:>5.1f}  {r['avg_speed_kmh']:>5.1f}  "
              f"{r['temperature_c']:>5.1f}  {r['weight_tonnes']:>6.2f}  "
              f"{r['altitude_diff_m']:>+5.0f}  │ "
              f"{r['energy_kwh']:>7.2f}  {r['energy_per_km']:>6.3f}")

    # =========================================================================
    # Model A: Exponential form (same structure as original regression)
    # =========================================================================
    print(f"\n{'=' * 70}")
    print("  MODEL A: Exponential Form")
    print(f"  e/km = m1*exp(-k1*speed) + m2*temp + m3*weight + m4*alt + m5")
    print(f"{'=' * 70}")

    # Initial guesses close to the original Mercedes eActros coefficients
    # Bounds: m1>0, k1>0 to keep exponential decay meaningful
    p0_exp = [5.0, 0.1, -0.01, 0.02, 0.001, 0.7]
    bounds_exp = ([0.01, 0.001, -1, -1, -0.1, -10],   # lower
                  [50.0, 1.0,    1,  1,  0.1,  10])    # upper

    popt_exp, metrics_exp = fit_model(train_data, regression_form_exponential,
                                       p0_exp, "Exponential", bounds=bounds_exp)
    if popt_exp is not None:
        names_exp = ["m1", "k1", "m2", "m3", "m4", "m5"]
        print(f"\n  Fitted coefficients:")
        for name, val in zip(names_exp, popt_exp):
            print(f"    {name:>4} = {val:>12.6f}")

        print(f"\n  Training metrics:")
        print(f"    R²   = {metrics_exp['r2']:.6f}")
        print(f"    MAE  = {metrics_exp['mae']:.4f} kWh")
        print(f"    MAPE = {metrics_exp['mape']:.2f}%")

        # Test set evaluation
        dist_t = np.array([r["distance_km"] for r in test_data])
        speed_t = np.array([r["avg_speed_kmh"] for r in test_data])
        temp_t = np.array([r["temperature_c"] for r in test_data])
        weight_t = np.array([r["weight_tonnes"] for r in test_data])
        alt_t = np.array([r["altitude_diff_m"] for r in test_data])
        y_t = np.array([r["energy_kwh"] for r in test_data])
        X_test = (dist_t, speed_t, temp_t, weight_t, alt_t)

        y_pred_test = regression_form_exponential(X_test, *popt_exp)
        print(f"\n  Test set metrics:")
        print(f"    R²   = {r2_score(y_t, y_pred_test):.6f}")
        print(f"    MAE  = {mean_absolute_error(y_t, y_pred_test):.4f} kWh")
        print(f"    MAPE = {safe_mape(y_t, y_pred_test):.2f}%")

        # Compare with original Mercedes coefficients
        print(f"\n  Comparison — Original vs Fitted Coefficients:")
        original = [5.1304, 0.104, -0.0132, 0.0183, 0.0015, 0.7091]
        print(f"    {'Param':>4} {'Original':>12} {'Fitted':>12} {'Change':>10}")
        print(f"    {'─' * 42}")
        for name, orig, fitted in zip(names_exp, original, popt_exp):
            change = ((fitted - orig) / abs(orig) * 100) if orig != 0 else float('inf')
            print(f"    {name:>4} {orig:>12.6f} {fitted:>12.6f} {change:>+8.1f}%")

    # =========================================================================
    # Model B: Quadratic-speed form (better captures drag physics)
    # =========================================================================
    print(f"\n{'=' * 70}")
    print("  MODEL B: Quadratic-Speed Form")
    print(f"  e/km = b0 + b1*speed + b2*temp + b3*weight + b4*alt + b5*speed²")
    print(f"{'=' * 70}")

    p0_lin = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001]

    popt_lin, metrics_lin = fit_model(train_data, regression_form_linear,
                                       p0_lin, "Quadratic")
    if popt_lin is not None:
        names_lin = ["b0", "b1(speed)", "b2(temp)", "b3(weight)", "b4(alt)", "b5(speed²)"]
        print(f"\n  Fitted coefficients:")
        for name, val in zip(names_lin, popt_lin):
            print(f"    {name:>12} = {val:>12.6f}")

        print(f"\n  Training metrics:")
        print(f"    R²   = {metrics_lin['r2']:.6f}")
        print(f"    MAE  = {metrics_lin['mae']:.4f} kWh")
        print(f"    MAPE = {metrics_lin['mape']:.2f}%")

        y_pred_test_lin = regression_form_linear(X_test, *popt_lin)
        print(f"\n  Test set metrics:")
        print(f"    R²   = {r2_score(y_t, y_pred_test_lin):.6f}")
        print(f"    MAE  = {mean_absolute_error(y_t, y_pred_test_lin):.4f} kWh")
        print(f"    MAPE = {safe_mape(y_t, y_pred_test_lin):.2f}%")

    # =========================================================================
    # Summary & Export
    # =========================================================================
    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print(f"{'=' * 70}")
    if metrics_exp and metrics_lin:
        print(f"  {'Model':<30} {'Train R²':>10} {'Test MAPE':>10}")
        print(f"  {'─' * 52}")
        print(f"  {'A: Exponential':<30} {metrics_exp['r2']:>10.4f} {safe_mape(y_t, y_pred_test):>9.2f}%")
        print(f"  {'B: Quadratic-Speed':<30} {metrics_lin['r2']:>10.4f} {safe_mape(y_t, y_pred_test_lin):>9.2f}%")

    # Export fitted coefficients as JSON
    output = {}
    if popt_exp is not None:
        output["model_a_exponential"] = {
            "form": "e_per_km = m1*exp(-k1*speed) + m2*temp + m3*weight + m4*alt_diff + m5",
            "coefficients": dict(zip(["m1", "k1", "m2", "m3", "m4", "m5"],
                                     [float(v) for v in popt_exp])),
            "train_r2": float(metrics_exp["r2"]),
            "train_mape": float(metrics_exp["mape"]),
        }
    if popt_lin is not None:
        output["model_b_quadratic"] = {
            "form": "e_per_km = b0 + b1*speed + b2*temp + b3*weight + b4*alt_diff + b5*speed^2",
            "coefficients": dict(zip(["b0", "b1", "b2", "b3", "b4", "b5"],
                                     [float(v) for v in popt_lin])),
            "train_r2": float(metrics_lin["r2"]),
            "train_mape": float(metrics_lin["mape"]),
        }
    output["physics_model_params"] = {
        "Cd": 0.7, "A": 8.0, "Cr": 0.008,
        "mu_tf": 0.90, "P_acc": 2.0,
        "curb_kg": 7000, "regen": 0.5,
    }
    output["training_info"] = {
        "n_train": N_TRAIN, "n_test": N_TEST,
        "method": "scipy.optimize.curve_fit (Levenberg-Marquardt)",
    }

    with open("fitted_coefficients.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  ✓ Coefficients saved to fitted_coefficients.json")

    # =========================================================================
    # Spot Check: Compare on a realistic scenario
    # =========================================================================
    print(f"\n{'=' * 70}")
    print("  SPOT CHECK — Realistic Scenario")
    print(f"{'=' * 70}")

    scenarios = [
        {"dist": 10.0, "speed": 50.0, "temp": 20.0, "wt": 10.0, "alt": 0.0,   "label": "Flat city delivery"},
        {"dist": 30.0, "speed": 80.0, "temp": 5.0,  "wt": 14.0, "alt": 50.0,  "label": "Highway uphill, cold"},
        {"dist": 5.0,  "speed": 30.0, "temp": 35.0, "wt": 7.0,  "alt": -20.0, "label": "Short downhill, hot"},
        {"dist": 50.0, "speed": 65.0, "temp": 15.0, "wt": 12.0, "alt": 10.0,  "label": "Medium suburban"},
    ]

    physics = PhysicsModel(Cr=0.008)
    print(f"  {'Scenario':<25} {'Physics':>9} {'ModelA':>9} {'ErrA':>7} {'ModelB':>9} {'ErrB':>7}")
    print(f"  {'─' * 70}")

    for s in scenarios:
        cargo = max((s["wt"] * 1000) - 7000, 0)
        p = physics.compute(s["dist"], s["speed"], s["temp"], cargo, s["alt"])
        e_phys = p["energy_kwh"]

        X_s = (np.array([s["dist"]]), np.array([s["speed"]]),
               np.array([s["temp"]]), np.array([s["wt"]]), np.array([s["alt"]]))

        e_a = regression_form_exponential(X_s, *popt_exp)[0] if popt_exp is not None else 0
        e_b = regression_form_linear(X_s, *popt_lin)[0] if popt_lin is not None else 0

        err_a = (e_a - e_phys) / e_phys * 100 if e_phys > 0 else 0
        err_b = (e_b - e_phys) / e_phys * 100 if e_phys > 0 else 0

        print(f"  {s['label']:<25} {e_phys:>8.2f}  {e_a:>8.2f} {err_a:>+6.1f}%  {e_b:>8.2f} {err_b:>+6.1f}%")

    print(f"\n  Done! Use the fitted coefficients in your route optimizer.")
    print(f"  The physics model 'teaches' the linear model, so they produce similar energy estimates.")


if __name__ == "__main__":
    main()
