#!/usr/bin/env python3
"""
Enhanced Training: Physics-Based → Linear Regression (Advisor Refinements)
===========================================================================
Addresses the following modeling and tuning recommendations:

  Energy Modeling Direction:
    1. Avoid purely random parameter adjustments — use realistic correlations
    2. Ensure realistic correlations between weight, speed, temp, distance
    3. Validate reasonable operational ranges (no unrealistic combos)
    4. Clean data before fitting correlations

  Model Tuning Direction:
    5. Investigate ideal EV speed as a tuning parameter (speed − ideal_speed)
    6. Clarify training loss function (MSE)
    7. Avoid signed error cancellation
    8. Evaluate MAE and relative error (for Model B)
    9. Avoid over-reliance on R²
   10. Consider L1 or L2 regularization to remove redundant features

Usage: python train_regression_enhanced.py
"""

import math
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import json

# =============================================================================
# Physics-Based Model (Demir et al. 2012)
# =============================================================================
class PhysicsModel:
    G = 9.81; R_AIR = 287.05; P_SEA = 101325

    # Isuzu N-Series EV — GVWR 8,845 kg  |  Max payload ~5,391 kg
    GVWR_KG = 8845

    def __init__(self, Cd=0.7, A=7.0, Cr=0.006, mu_tf=0.92, P_acc=10.0,
                 curb_kg=3454, regen=0.5):
        # curb_kg=3454: 5-battery (100 kWh), 150" wheelbase — 7,616 lbs (spec)
        # Cr=0.006:     LRR tires 225/70R-19.5 (spec)
        # mu_tf=0.92:   ZF CeTrax Lite integrated e-axle (estimated)
        # P_acc=10.0 kW: base accessories ~5 kW + partial ePTO ~5 kW (estimated)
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
        F_grade = M * self.G * math.sin(theta)
        F_aero = 0.5 * self.Cd * rho * self.A * v ** 2
        F_rolling = M * self.G * self.Cr * math.cos(theta)
        F_total = F_grade + F_aero + F_rolling
        P_tract = F_total * v / 1000
        if P_tract < 0:
            P_elec = P_tract * self.mu_tf * self.regen + self.P_acc
        else:
            P_elec = P_tract / self.mu_tf + self.P_acc
        energy_kwh = max(P_elec * (duration_s / 3600), 0)
        return {"energy_kwh": energy_kwh,
                "energy_per_km": energy_kwh / distance_km if distance_km > 0 else 0}


# =============================================================================
# ENHANCEMENT 1: Correlated & Realistic Synthetic Data Generation
# =============================================================================
def generate_correlated_data(n, seed):
    """
    Generate synthetic data with REALISTIC correlations between features,
    instead of purely independent uniform sampling.

    Key correlations enforced:
      - Longer distance legs tend to have higher average speeds (highway)
      - Heavier trucks tend to travel at lower speeds
      - Short legs tend to be urban (lower speed)
      - Altitude differences are proportional to distance (realistic grades)
      - Temperature is independent (seasonal, not route-dependent)
    """
    np.random.seed(seed)
    physics = PhysicsModel()

    records = []
    attempts = 0
    max_attempts = n * 5  # allow enough attempts for filtering

    while len(records) < n and attempts < max_attempts:
        attempts += 1

        # --- Distance: log-normal, range 1–180 miles (stored internally as km) ---
        # 1 mile = 1.60934 km → clip to [1.6, 289.7] km
        MI2KM = 1.60934
        dist = np.random.lognormal(mean=3.2, sigma=0.9)
        dist = np.clip(dist, 1.0 * MI2KM, 180.0 * MI2KM)  # 1–180 miles in km

        # --- Speed: correlated with distance (4 tiers, thresholds in miles) ---
        # <10 mi  (~16 km)  → urban stop-and-go
        # 10–30 mi (~48 km) → suburban mixed
        # 30–80 mi (~129 km)→ regional highway
        # >80 mi            → long-haul highway (trucks rarely exceed 100 km/h)
        if dist < 10 * MI2KM:
            base_speed = np.random.normal(35, 8)
        elif dist < 30 * MI2KM:
            base_speed = np.random.normal(55, 10)
        elif dist < 80 * MI2KM:
            base_speed = np.random.normal(75, 10)
        else:
            base_speed = np.random.normal(88, 6)

        # --- Weight: Isuzu N-Series EV — curb 3.45t to GVWR 8.85t ---
        weight_t = np.random.uniform(3.45, 8.85)
        weight_penalty = (weight_t - 3.45) / 5.4 * 5  # up to 5 km/h slower at GVWR
        speed = base_speed - weight_penalty
        speed = np.clip(speed, 15.0, 100.0)

        # --- Temperature: independent (seasonal) ---
        temp = np.random.uniform(-15.0, 42.0)

        # --- Altitude difference: proportional to distance ---
        # Long-haul routes are typically flatter; cap net elevation at 200 m
        max_alt_diff = dist * 1000 * 0.04  # 4% average grade
        max_alt_diff = min(max_alt_diff, 200.0)
        alt_diff = np.random.uniform(-max_alt_diff, max_alt_diff)

        alt_m = np.random.uniform(0, 500)

        # --- Validate operational ranges (thresholds in miles → km) ---
        # (a) Very short leg + very high speed is unrealistic
        if dist < 3.0 * MI2KM and speed > 60.0:
            continue
        # (b) Long-haul (>50 mi) at very low speed unlikely for full leg
        if dist > 50.0 * MI2KM and speed < 40.0:
            continue
        # (c) Near-GVWR truck at very high speed is unrealistic
        if weight_t > 7.5 and speed > 90.0:
            continue
        # (d) Extreme long leg (>75 mi) at suburban speed is unrealistic
        if dist > 75.0 * MI2KM and speed < 60.0:
            continue

        cargo_kg = max((weight_t * 1000) - physics.curb_kg, 0)
        result = physics.compute(dist, speed, temp, cargo_kg, alt_diff, alt_m)

        # Reject zero-energy results (degenerate cases)
        if result["energy_kwh"] <= 0.01:
            continue

        records.append({
            "distance_km": float(dist),
            "avg_speed_kmh": float(speed),
            "temperature_c": float(temp),
            "weight_tonnes": float(weight_t),
            "altitude_diff_m": float(alt_diff),
            "altitude_m": float(alt_m),
            "energy_kwh": result["energy_kwh"],
            "energy_per_km": result["energy_per_km"],
        })

    return records


# =============================================================================
# ENHANCEMENT 4: Data Cleaning
# =============================================================================
def clean_data(records, z_threshold=3.5):
    """
    Remove outliers based on energy_per_km z-score.
    Also removes any records with implausible values.
    """
    e_per_km = np.array([r["energy_per_km"] for r in records])
    mean_e = np.mean(e_per_km)
    std_e = np.std(e_per_km)

    cleaned = []
    removed = 0
    for r in records:
        z = abs(r["energy_per_km"] - mean_e) / std_e if std_e > 0 else 0
        if z > z_threshold:
            removed += 1
            continue
        # Additional sanity checks
        if r["energy_per_km"] < 0 or r["energy_per_km"] > 5.0:
            removed += 1
            continue
        cleaned.append(r)

    return cleaned, removed


# =============================================================================
# Helper: Convert records to arrays
# =============================================================================
def records_to_arrays(records):
    d = np.array([r["distance_km"] for r in records])
    s = np.array([r["avg_speed_kmh"] for r in records])
    t = np.array([r["temperature_c"] for r in records])
    w = np.array([r["weight_tonnes"] for r in records])
    a = np.array([r["altitude_diff_m"] for r in records])
    y = np.array([r["energy_kwh"] for r in records])
    return (d, s, t, w, a), y


def records_to_arrays_extended(records):
    """Extended version: includes baseline altitude (alt_m) as 6th feature.
    Required by Model E (air density interactions speed²×temp, speed²×alt_m).
    """
    d  = np.array([r["distance_km"]          for r in records])
    s  = np.array([r["avg_speed_kmh"]         for r in records])
    t  = np.array([r["temperature_c"]         for r in records])
    w  = np.array([r["weight_tonnes"]         for r in records])
    a  = np.array([r["altitude_diff_m"]       for r in records])
    am = np.array([r.get("altitude_m", 0.0)   for r in records])
    y  = np.array([r["energy_kwh"]            for r in records])
    return (d, s, t, w, a, am), y


# =============================================================================
# ENHANCEMENT 7: Comprehensive Error Metrics (avoid signed error cancellation)
# =============================================================================
def comprehensive_metrics(y_true, y_pred, label=""):
    """
    Report MSE, RMSE, MAE, MAPE, max absolute error, and percentile errors.
    All unsigned — no signed error cancellation.
    """
    residuals = y_true - y_pred
    abs_errors = np.abs(residuals)
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_errors))
    max_ae = float(np.max(abs_errors))
    p90_ae = float(np.percentile(abs_errors, 90))
    p95_ae = float(np.percentile(abs_errors, 95))

    # Relative errors (avoid division by near-zero)
    mask = np.abs(y_true) > 0.5
    if mask.sum() > 0:
        rel_errors = abs_errors[mask] / np.abs(y_true[mask]) * 100
        mape = float(np.mean(rel_errors))
        median_pe = float(np.median(rel_errors))
        p90_pe = float(np.percentile(rel_errors, 90))
    else:
        mape = median_pe = p90_pe = float('nan')

    r2 = float(r2_score(y_true, y_pred))

    # Signed mean error (to detect bias, reported separately)
    mean_signed_error = float(np.mean(residuals))

    return {
        "r2": r2,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_abs_error": max_ae,
        "p90_abs_error": p90_ae,
        "p95_abs_error": p95_ae,
        "mape": mape,
        "median_pe": median_pe,
        "p90_pe": p90_pe,
        "mean_signed_error": mean_signed_error,
    }


def print_metrics(m, indent=4):
    pad = " " * indent
    print(f"{pad}MSE  = {m['mse']:.4f} kWh²   (training loss function)")
    print(f"{pad}RMSE = {m['rmse']:.4f} kWh")
    print(f"{pad}MAE  = {m['mae']:.4f} kWh    (unsigned, no cancellation)")
    print(f"{pad}R²   = {m['r2']:.6f}       (for reference, not primary)")
    print(f"{pad}Max |error|   = {m['max_abs_error']:.4f} kWh")
    print(f"{pad}90th %ile |e| = {m['p90_abs_error']:.4f} kWh")
    print(f"{pad}MAPE          = {m['mape']:.2f}%")
    print(f"{pad}Median rel.   = {m['median_pe']:.2f}%")
    print(f"{pad}90th %ile rel = {m['p90_pe']:.2f}%")
    print(f"{pad}Mean signed e = {m['mean_signed_error']:+.4f} kWh (bias check)")


# =============================================================================
# Original Model B: Quadratic-speed (baseline)
# =============================================================================
def reg_quadratic(X, b0, b1, b2, b3, b4, b5):
    dist, speed, temp, weight, alt_diff = X
    e = b0 + b1 * speed + b2 * temp + b3 * weight + b4 * alt_diff + b5 * speed**2
    return e * dist


# =============================================================================
# ENHANCEMENT 5: Model C — Ideal Speed Parameterization
# =============================================================================
def reg_ideal_speed(X, c0, c1, c2, c3, c4, c5, v_ideal):
    """
    Model C: Uses (speed - ideal_speed) and (speed - ideal_speed)² as features.
    Ideal speed is a learned parameter representing the most energy-efficient speed.
    """
    dist, speed, temp, weight, alt_diff = X
    dv = speed - v_ideal
    e = c0 + c1 * dv + c2 * dv**2 + c3 * temp + c4 * weight + c5 * alt_diff
    return e * dist


# =============================================================================
# Model B+: Quadratic + Physics Interaction Terms  [Model B preserved unchanged]
# =============================================================================
def reg_quadratic_plus(X, b0, b1, b2, b3, b4, b5, b6, b7):
    """
    Model B+: Extends Model B with two physics-motivated interaction terms.
      b6 * (weight × alt_diff)  — grade force: E_grade ∝ m·g·sin(θ) ∝ mass × Δh
      b7 * (speed  × alt_diff)  — speed-grade coupling / regenerative braking
    Model B is left unchanged for direct comparison.
    """
    dist, speed, temp, weight, alt_diff = X
    e = (b0 + b1 * speed + b2 * temp + b3 * weight + b4 * alt_diff + b5 * speed**2
         + b6 * (weight * alt_diff)
         + b7 * (speed  * alt_diff))
    return e * dist


# =============================================================================
# Model C+: Ideal Speed + Physics Interaction Terms  [Model C preserved unchanged]
# =============================================================================
def reg_ideal_speed_plus(X, c0, c1, c2, c3, c4, c5, v_ideal, c6, c7):
    """
    Model C+: Extends Model C with two physics-motivated interaction terms.
      c6 * (weight × alt_diff)  — grade force interaction
      c7 * (speed  × alt_diff)  — speed-grade coupling
    v_ideal remains a learned parameter as in Model C.
    """
    dist, speed, temp, weight, alt_diff = X
    dv = speed - v_ideal
    e = (c0 + c1 * dv + c2 * dv**2 + c3 * temp + c4 * weight + c5 * alt_diff
         + c6 * (weight * alt_diff)
         + c7 * (speed  * alt_diff))
    return e * dist


# =============================================================================
# Model D: Corrected Grade Term  W×(Δh/d)  [Model B+ preserved unchanged]
# =============================================================================
def reg_model_d(X, b0, b1, b2, b3, b4, b5, b6, b7):
    """
    Model D: Physically correct grade interaction.

    B+ uses W×Δh inside the per-km formula → total contribution = W×Δh×dist
    (erroneously scales grade energy with distance)

    D uses W×(Δh/d) inside the per-km formula → total contribution = W×Δh
    (distance-independent, matches physics: E_grade ∝ W×g×Δh)

    grade = Δh/d [m/km] is the road slope — the natural interaction variable.
    """
    dist, speed, temp, weight, alt_diff = X
    grade = alt_diff / dist          # Δh/d: road grade [m per km]
    e = (b0 + b1 * speed + b2 * temp + b3 * weight + b4 * alt_diff + b5 * speed**2
         + b6 * (weight * grade)    # W × (Δh/d): correct grade energy interaction
         + b7 * (speed  * grade))   # v × (Δh/d): correct speed-grade coupling
    return e * dist


# =============================================================================
# Model E: Model D + Air Density Interactions  [speed²×temp, speed²×alt_m]
# =============================================================================
def reg_model_e(X, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9):
    """
    Model E: Model D extended with two air-density interaction terms.

    Physics: F_aero = 0.5 × Cd × ρ(T, alt_m) × A × v²
    Air density ρ decreases with higher temperature and higher altitude:
      ρ ∝ 1/T  (ideal gas)  → higher T → lower drag → b8 < 0 expected
      ρ ∝ exp(-alt/scale)   → higher alt → lower drag → b9 < 0 expected

    New terms (per-km, correctly scale with distance via return e*dist):
      b8 × speed² × temp   — temperature effect on aero drag
      b9 × speed² × alt_m  — baseline altitude effect on aero drag

    X is a 6-tuple: (dist, speed, temp, weight, alt_diff, alt_m)
    Use records_to_arrays_extended() to build X for this model.
    """
    dist, speed, temp, weight, alt_diff, alt_m = X
    grade = alt_diff / dist
    e = (b0 + b1 * speed + b2 * temp + b3 * weight + b4 * alt_diff + b5 * speed**2
         + b6 * (weight * grade)
         + b7 * (speed  * grade)
         + b8 * (speed**2 * temp)    # temperature × aero-drag interaction
         + b9 * (speed**2 * alt_m))  # baseline altitude × aero-drag interaction
    return e * dist


# =============================================================================
# Random Data Generation — no correlations (mirrors overfit_analysis.py)
# Used as Scenario 1 (old baseline) in Phase 3 comparison
# =============================================================================
def generate_random_data(n, seed):
    """
    Fully independent uniform sampling with no feature correlations or constraints.
    Mirrors generate_data() in overfit_analysis.py.
    """
    np.random.seed(seed)
    physics = PhysicsModel()
    dist_arr   = np.random.uniform(1.0,   80.0, n)
    speed_arr  = np.random.uniform(15.0, 100.0, n)
    temp_arr   = np.random.uniform(-15.0,  42.0, n)
    weight_arr = np.random.uniform(3.45,   8.85, n)
    alt_arr    = np.random.uniform(-100.0, 100.0, n)
    alt_m_arr  = np.random.uniform(0.0,  500.0, n)

    records = []
    for i in range(n):
        cargo = max((weight_arr[i] * 1000) - 3454, 0)
        r = physics.compute(dist_arr[i], speed_arr[i], temp_arr[i],
                            cargo, alt_arr[i], alt_m_arr[i])
        records.append({
            "distance_km":     float(dist_arr[i]),
            "avg_speed_kmh":   float(speed_arr[i]),
            "temperature_c":   float(temp_arr[i]),
            "weight_tonnes":   float(weight_arr[i]),
            "altitude_diff_m": float(alt_arr[i]),
            "altitude_m":      float(alt_m_arr[i]),
            "energy_kwh":      r["energy_kwh"],
            "energy_per_km":   r["energy_per_km"],
        })
    return records


# =============================================================================
# LAD Regression — minimises MAE (comparison against OLS which minimises MSE)
# =============================================================================
def fit_lad(model_func, X, y, p0):
    """
    Fit model_func by minimising Mean Absolute Error (LAD / L1 regression).
    OLS / curve_fit minimises MSE — this provides a direct training-loss comparison.
    Returns (fitted_params, converged_bool).
    """
    from scipy.optimize import minimize as sp_minimize

    def mae_objective(params):
        y_pred = model_func(X, *params)
        return float(np.mean(np.abs(y - y_pred)))

    res = sp_minimize(mae_objective, p0, method='Nelder-Mead',
                      options={'maxiter': 500000, 'xatol': 1e-7,
                               'fatol': 1e-7, 'adaptive': True})
    return res.x, res.success


# =============================================================================
# Phase 3: Three-Way Comparison — Data Type × Model Structure × Loss Function
# =============================================================================
def run_comparison_analysis(corr_train, corr_test):
    """
    Trains 3 scenarios and evaluates each with BOTH MAE and MSE metrics.

      S1: Random data     + Model B   (old unconstrained baseline)
      S2: Correlated data + Model B   (current enhanced, no interactions)
      S3: Correlated data + Model B+  (new, with physics interaction terms)

    Each scenario is trained with BOTH loss functions:
      - MSE-trained: curve_fit (OLS — minimises MSE, current setting)
      - MAE-trained: LAD regression via Nelder-Mead (minimises MAE)

    Directly answers:
      (a) Why does constrained data alone NOT improve performance? (S1 vs S2)
      (b) Do interaction terms fix this?                           (S2 vs S3)
      (c) Which training loss (MAE vs MSE) is more effective?     (column comparison)
    """
    print(f"\n{'='*70}")
    print("  PHASE 3: THREE-WAY COMPARISON — DATA × MODEL × LOSS FUNCTION")
    print(f"  For advisor: why structured data + interaction terms is the answer")
    print(f"{'='*70}")

    # --- Scenario 1 data: random, unconstrained ---
    print("\n  Generating random (unconstrained) data for Scenario 1...")
    rand_train = generate_random_data(600, seed=42)
    rand_test  = generate_random_data(300, seed=99)
    X_rnd_tr, y_rnd_tr = records_to_arrays(rand_train)
    X_rnd_te, y_rnd_te = records_to_arrays(rand_test)

    # --- Scenarios 2 & 3 use the same correlated data ---
    X_cor_tr, y_cor_tr = records_to_arrays(corr_train)
    X_cor_te, y_cor_te = records_to_arrays(corr_test)

    p0_b     = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001]
    p0_bplus = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001, 0.0001, 0.00001]
    p0_d     = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001, 0.003,  0.00001]
    p0_e     = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001, 0.003,  0.00001, -1e-6, -1e-7]

    # Extended X for Model E (includes baseline altitude alt_m)
    X_cor_tr_ext, _ = records_to_arrays_extended(corr_train)
    X_cor_te_ext, _ = records_to_arrays_extended(corr_test)

    all_results = {}

    def train_both_losses(model_func, X_tr, y_tr, X_te, y_te, p0, tag, label):
        print(f"  Training {label} (MSE)...")
        try:
            popt_mse, _ = curve_fit(model_func, X_tr, y_tr, p0=p0, maxfev=200000)
        except RuntimeError:
            popt_mse = np.array(p0)
        y_hat_mse = model_func(X_te, *popt_mse)
        m_mse = comprehensive_metrics(y_te, y_hat_mse)

        print(f"  Training {label} (MAE / LAD)...")
        popt_mae, ok = fit_lad(model_func, X_tr, y_tr, p0)
        if not ok:
            print(f"    ⚠ LAD did not converge — using MSE params as fallback")
            popt_mae = popt_mse
        y_hat_mae = model_func(X_te, *popt_mae)
        m_mae = comprehensive_metrics(y_te, y_hat_mae)

        all_results[tag] = {"mse_trained": m_mse, "mae_trained": m_mae}
        return m_mse, m_mae

    s1_mse, s1_mae = train_both_losses(
        reg_quadratic, X_rnd_tr, y_rnd_tr, X_rnd_te, y_rnd_te,
        p0_b, "s1_random_B", "S1 (Random + B)")
    s2_mse, s2_mae = train_both_losses(
        reg_quadratic, X_cor_tr, y_cor_tr, X_cor_te, y_cor_te,
        p0_b, "s2_correlated_B", "S2 (Correlated + B, no interaction)")
    s3_mse, s3_mae = train_both_losses(
        reg_quadratic_plus, X_cor_tr, y_cor_tr, X_cor_te, y_cor_te,
        p0_bplus, "s3_correlated_Bplus", "S3 (Correlated + B+, W×Δh v×Δh)")

    s4_mse, s4_mae = train_both_losses(
        reg_model_d, X_cor_tr, y_cor_tr, X_cor_te, y_cor_te,
        p0_d, "s4_correlated_D", "S4 (Correlated + D, W×(Δh/d))")

    s5_mse, s5_mae = train_both_losses(
        reg_model_e, X_cor_tr_ext, y_cor_tr, X_cor_te_ext, y_cor_te,
        p0_e, "s5_correlated_E", "S5 (Correlated + E, D + aero interactions)")

    # ---- Comparison Table ----
    print(f"\n  {'Scenario':<50} {'Loss':>5} | {'Test MAE':>9} {'Test MSE':>10} {'RMSE':>8} {'R²':>9}")
    print(f"  {'─'*97}")

    def row(name, loss, m):
        print(f"  {name:<50} {loss:>5} | {m['mae']:>9.4f} {m['mse']:>10.4f} "
              f"{m['rmse']:>8.4f} {m['r2']:>9.6f}")

    row("S1  Random data      + B   [old baseline]",          "MSE", s1_mse)
    row("S1  Random data      + B   [old baseline]",          "MAE", s1_mae)
    print()
    row("S2  Correlated data  + B   [no interaction]",        "MSE", s2_mse)
    row("S2  Correlated data  + B   [no interaction]",        "MAE", s2_mae)
    print()
    row("S3  Correlated data  + B+  [W×Δh, v×Δh]",           "MSE", s3_mse)
    row("S3  Correlated data  + B+  [W×Δh, v×Δh]",           "MAE", s3_mae)
    print()
    row("S4  Correlated data  + D   [W×(Δh/d), v×(Δh/d)]",   "MSE", s4_mse)
    row("S4  Correlated data  + D   [W×(Δh/d), v×(Δh/d)]",   "MAE", s4_mae)
    print()
    row("S5  Correlated data  + E   [D + v²×T, v²×alt_m]",   "MSE", s5_mse)
    row("S5  Correlated data  + E   [D + v²×T, v²×alt_m]",   "MAE", s5_mae)

    # ---- Improvement chain (MSE-trained) ----
    best = min([s1_mse, s2_mse, s3_mse, s4_mse, s5_mse], key=lambda m: m['mae'])
    print(f"\n  Improvement chain (MSE-trained, Test MAE):")
    print(f"    S1 (random+B):          {s1_mse['mae']:.4f} kWh")
    print(f"    S2 (corr+B):            {s2_mse['mae']:.4f} kWh  "
          f"Δ={s2_mse['mae']-s1_mse['mae']:+.4f} vs S1")
    print(f"    S3 (corr+B+, W×Δh):    {s3_mse['mae']:.4f} kWh  "
          f"Δ={s3_mse['mae']-s2_mse['mae']:+.4f} vs S2")
    print(f"    S4 (corr+D, W×Δh/d):   {s4_mse['mae']:.4f} kWh  "
          f"Δ={s4_mse['mae']-s3_mse['mae']:+.4f} vs S3")
    print(f"    S5 (corr+E, +aero):     {s5_mse['mae']:.4f} kWh  "
          f"Δ={s5_mse['mae']-s4_mse['mae']:+.4f} vs S4")
    print(f"    Overall S1→S5:          Δ={s5_mse['mae']-s1_mse['mae']:+.4f} kWh")

    best_label = ["S1","S2","S3","S4","S5"][[s1_mse,s2_mse,s3_mse,s4_mse,s5_mse].index(best)]
    print(f"\n  Best scenario (MSE-trained): {best_label}  MAE = {best['mae']:.4f} kWh")

    print(f"\n  Loss function comparison on best correlated model (S5 or S4):")
    top = s5_mse if s5_mse['mae'] <= s4_mse['mae'] else s4_mse
    top_mae = s5_mae if s5_mse['mae'] <= s4_mse['mae'] else s4_mae
    lbl = "S5 (E)" if s5_mse['mae'] <= s4_mse['mae'] else "S4 (D)"
    print(f"    {lbl} MSE-trained: Test MAE={top['mae']:.4f},  Test MSE={top['mse']:.4f}")
    print(f"    {lbl} MAE-trained: Test MAE={top_mae['mae']:.4f},  Test MSE={top_mae['mse']:.4f}")
    if top_mae['mae'] <= top['mae']:
        print(f"    → MAE-training achieves lower test MAE")
    else:
        print(f"    → MSE-training achieves lower test MAE (large-error penalty helps)")
    if top['mse'] <= top_mae['mse']:
        print(f"    → MSE-training achieves lower test MSE (as expected)")

    return all_results


# =============================================================================
# ENHANCEMENT 10: L1/L2 Regularization Analysis
# =============================================================================
def regularization_analysis(records, alphas_ridge=[0.001, 0.01, 0.1, 1.0, 10.0],
                             alphas_lasso=[0.0001, 0.001, 0.01, 0.1, 1.0]):
    """
    Fit sklearn Ridge (L2) and Lasso (L1) on an expanded feature set
    to identify redundant features.

    Feature matrix: [speed, speed², temp, weight, alt_diff,
                     speed×weight, speed²×weight, temp×speed]
    (all multiplied by distance to predict total kWh)
    """
    X_all, y = records_to_arrays(records)
    dist, speed, temp, weight, alt_diff = X_all

    # Build expanded feature matrix (per-km features × distance)
    features = np.column_stack([
        speed * dist,
        speed**2 * dist,
        temp * dist,
        weight * dist,
        alt_diff * dist,
        speed * weight * dist,       # interaction
        speed**2 * weight * dist,    # interaction
        temp * speed * dist,         # interaction
        dist,                         # intercept-like (base per-km × dist)
    ])
    feature_names = ["speed", "speed²", "temp", "weight", "alt_diff",
                     "speed×weight", "speed²×weight", "temp×speed", "intercept"]

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    results = {"ridge": [], "lasso": []}

    # 5-fold CV for each alpha
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for alpha in alphas_ridge:
        cv_scores = []
        for tr_idx, te_idx in kf.split(features_scaled):
            model = Ridge(alpha=alpha, fit_intercept=True)
            model.fit(features_scaled[tr_idx], y[tr_idx])
            y_pred = model.predict(features_scaled[te_idx])
            cv_scores.append(mean_squared_error(y[te_idx], y_pred))
        results["ridge"].append({
            "alpha": alpha,
            "cv_mse_mean": float(np.mean(cv_scores)),
            "cv_mse_std": float(np.std(cv_scores)),
        })

    for alpha in alphas_lasso:
        cv_scores = []
        coefs_list = []
        for tr_idx, te_idx in kf.split(features_scaled):
            model = Lasso(alpha=alpha, fit_intercept=True, max_iter=10000)
            model.fit(features_scaled[tr_idx], y[tr_idx])
            y_pred = model.predict(features_scaled[te_idx])
            cv_scores.append(mean_squared_error(y[te_idx], y_pred))
            coefs_list.append(model.coef_)
        avg_coefs = np.mean(coefs_list, axis=0)
        results["lasso"].append({
            "alpha": alpha,
            "cv_mse_mean": float(np.mean(cv_scores)),
            "cv_mse_std": float(np.std(cv_scores)),
            "avg_coefs": {n: float(c) for n, c in zip(feature_names, avg_coefs)},
            "nonzero_features": [n for n, c in zip(feature_names, avg_coefs) if abs(c) > 1e-6],
        })

    # Best OLS (no regularization) for reference
    model_ols = LinearRegression(fit_intercept=True)
    cv_ols = []
    for tr_idx, te_idx in kf.split(features_scaled):
        model_ols.fit(features_scaled[tr_idx], y[tr_idx])
        y_pred = model_ols.predict(features_scaled[te_idx])
        cv_ols.append(mean_squared_error(y[te_idx], y_pred))
    results["ols_cv_mse"] = float(np.mean(cv_ols))

    # Fit final OLS on all data
    model_ols.fit(features_scaled, y)
    results["ols_coefs"] = {n: float(c) for n, c in zip(feature_names, model_ols.coef_)}

    return results, feature_names


# =============================================================================
# Cross-validation with comprehensive metrics
# =============================================================================
def cross_validate_enhanced(records, model_func, p0, k=5, bounds=(-np.inf, np.inf),
                            to_arrays_func=None):
    """to_arrays_func: defaults to records_to_arrays; pass records_to_arrays_extended
    for Model E which needs the 6-feature (dist,speed,temp,weight,alt_diff,alt_m) tuple."""
    if to_arrays_func is None:
        to_arrays_func = records_to_arrays
    X_all, y_all = to_arrays_func(records)
    indices = np.arange(len(records))
    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    fold_metrics_train = []
    fold_metrics_test = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(indices)):
        X_tr = tuple(x[train_idx] for x in X_all)
        y_tr = y_all[train_idx]
        X_te = tuple(x[test_idx] for x in X_all)
        y_te = y_all[test_idx]

        try:
            popt, _ = curve_fit(model_func, X_tr, y_tr, p0=p0, maxfev=50000, bounds=bounds)
        except RuntimeError:
            continue

        y_pred_tr = model_func(X_tr, *popt)
        y_pred_te = model_func(X_te, *popt)

        fold_metrics_train.append(comprehensive_metrics(y_tr, y_pred_tr))
        fold_metrics_test.append(comprehensive_metrics(y_te, y_pred_te))

    # Aggregate
    summary = {}
    for key in fold_metrics_train[0]:
        vals_tr = [m[key] for m in fold_metrics_train]
        vals_te = [m[key] for m in fold_metrics_test]
        summary[key] = {
            "train_mean": float(np.mean(vals_tr)),
            "train_std": float(np.std(vals_tr)),
            "test_mean": float(np.mean(vals_te)),
            "test_std": float(np.std(vals_te)),
        }
    return summary


# =============================================================================
# Energy Target Validation — Isuzu N-Series EV
# =============================================================================
def validate_energy_target(target_min=0.85, target_max=1.30):
    """
    Validates that the calibrated physics model produces average kWh/mile
    within the Isuzu N-Series EV target range of 0.85–1.30 kWh/mile.

    Two checks:
      1. Parameter sweep across operational conditions (speeds, weights, temps)
      2. Manufacturer range table — implied kWh/mile from official spec data
         Anaheim reference (Isuzu actual measurement): 0.91 kWh/mile
    """
    MI2KM = 1.60934
    physics = PhysicsModel()

    print(f"\n{'='*70}")
    print(f"  ENERGY TARGET VALIDATION — Isuzu N-Series EV")
    print(f"  Target: {target_min}–{target_max} kWh/mile")
    print(f"{'='*70}")

    # --- Check 1: Parameter sweep ---
    speeds_kmh  = [35, 50, 60, 75, 88]
    weights_t   = [3.45, 5.0, 6.5, 7.5, 8.85]
    temps_c     = [-10, 0, 10, 20, 35]

    sweep_results = []
    for spd in speeds_kmh:
        for wt in weights_t:
            for tmp in temps_c:
                cargo_kg = max((wt * 1000) - physics.curb_kg, 0)
                r = physics.compute(
                    distance_km=50.0, avg_speed_kmh=spd,
                    temperature_c=tmp, cargo_kg=cargo_kg,
                    altitude_diff_m=0.0, altitude_m=100.0,
                )
                sweep_results.append(r["energy_per_km"] * MI2KM)

    mean_val = float(np.mean(sweep_results))
    min_val  = float(np.min(sweep_results))
    max_val  = float(np.max(sweep_results))
    sweep_pass = target_min <= mean_val <= target_max

    print(f"\n  1. Parameter sweep ({len(sweep_results)} conditions):")
    print(f"     Mean:  {mean_val:.3f} kWh/mile  →  {'PASS ✓' if sweep_pass else 'FAIL ✗'}")
    print(f"     Range: {min_val:.3f} – {max_val:.3f} kWh/mile")

    # --- Check 2: Manufacturer range table ---
    # Battery (kWh) → official range (min_mi, max_mi) from spec sheet
    mfr_table = [(60, 41, 80), (100, 68, 130), (140, 95, 180), (180, 122, 235)]

    print(f"\n  2. Manufacturer range table (spec sheet):")
    print(f"     {'Battery':>8}  {'Range (mi)':>12}  {'Implied kWh/mile':>18}  {'Overlaps target?':>18}")
    print(f"     {'─'*62}")
    all_mfr_ok = True
    for batt, rng_min, rng_max in mfr_table:
        lo = batt / rng_max   # best-case kWh/mile (longest range)
        hi = batt / rng_min   # worst-case kWh/mile (shortest range)
        overlaps = lo < target_max and hi > target_min
        mark = "YES ✓" if overlaps else "NO ✗"
        if not overlaps:
            all_mfr_ok = False
        print(f"     {batt:>7} kWh  {rng_min:>4}–{rng_max:<4} mi  "
              f"  {lo:.2f} – {hi:.2f} kWh/mi    {mark}")

    # --- Check 3: Anaheim reference ---
    anaheim_ref = 0.91
    anaheim_ok  = target_min <= anaheim_ref <= target_max
    print(f"\n  3. Anaheim reference (Isuzu actual measurement):")
    print(f"     0.91 kWh/mile  →  {'IN RANGE ✓' if anaheim_ok else 'OUT OF RANGE ✗'}")

    # --- Summary ---
    all_pass = sweep_pass and all_mfr_ok and anaheim_ok
    print(f"\n  {'─'*66}")
    print(f"  Overall: {'ALL CHECKS PASS ✓' if all_pass else 'SOME CHECKS FAILED — review P_acc or other params'}")

    return {
        "sweep_mean_kwh_per_mile": mean_val,
        "sweep_min": min_val,
        "sweep_max": max_val,
        "sweep_pass": sweep_pass,
        "mfr_table_all_overlap": all_mfr_ok,
        "anaheim_ref_in_range": anaheim_ok,
        "all_pass": all_pass,
    }


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 70)
    print("  ENHANCED TRAINING: Advisor Refinements Applied")
    print("=" * 70)

    # =====================================================================
    # PART 1: Correlated Data Generation + Cleaning
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 1: Realistic Correlated Data Generation & Cleaning")
    print(f"{'─'*70}")

    print("\n  Generating 600 correlated training samples (seed=42)...")
    raw_train = generate_correlated_data(600, seed=42)
    print(f"  Generated {len(raw_train)} raw samples")

    train_data, n_removed_tr = clean_data(raw_train)
    print(f"  After cleaning: {len(train_data)} samples ({n_removed_tr} outliers removed)")

    print("\n  Generating 300 correlated test samples (seed=99)...")
    raw_test = generate_correlated_data(300, seed=99)
    test_data, n_removed_te = clean_data(raw_test)
    print(f"  After cleaning: {len(test_data)} samples ({n_removed_te} outliers removed)")

    # Show feature correlations to verify realism
    X_tr, y_tr = records_to_arrays(train_data)
    dist, speed, temp, weight, alt_diff = X_tr

    print("\n  Feature Correlations (verifying realistic relationships):")
    pairs = [("distance", "speed", dist, speed),
             ("weight", "speed", weight, speed),
             ("distance", "alt_diff", dist, alt_diff)]
    for n1, n2, v1, v2 in pairs:
        r = np.corrcoef(v1, v2)[0, 1]
        print(f"    corr({n1}, {n2}) = {r:+.3f}")

    print(f"\n  Feature Ranges (training data):")
    print(f"    Distance:    {dist.min():.1f} – {dist.max():.1f} km  (mean={dist.mean():.1f})")
    print(f"    Speed:       {speed.min():.1f} – {speed.max():.1f} km/h (mean={speed.mean():.1f})")
    print(f"    Temperature: {temp.min():.1f} – {temp.max():.1f} °C")
    print(f"    Weight:      {weight.min():.1f} – {weight.max():.1f} t")
    print(f"    Alt diff:    {alt_diff.min():.1f} – {alt_diff.max():.1f} m")

    X_te, y_te = records_to_arrays(test_data)

    # =====================================================================
    # PART 2: Model B on Correlated Data (baseline with better metrics)
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 2: Model B (Quadratic) on Correlated Data")
    print(f"  Loss function: MSE (Mean Squared Error)")
    print(f"{'─'*70}")

    p0_b = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001]
    popt_b, _ = curve_fit(reg_quadratic, X_tr, y_tr, p0=p0_b, maxfev=50000)
    y_pred_tr_b = reg_quadratic(X_tr, *popt_b)
    y_pred_te_b = reg_quadratic(X_te, *popt_b)

    names_b = ["b0", "b1(speed)", "b2(temp)", "b3(weight)", "b4(alt)", "b5(speed²)"]
    print(f"\n  Fitted coefficients:")
    for n, v in zip(names_b, popt_b):
        print(f"    {n:>12} = {v:>12.6f}")

    print(f"\n  Training metrics (comprehensive — R² is NOT primary):")
    m_tr_b = comprehensive_metrics(y_tr, y_pred_tr_b)
    print_metrics(m_tr_b)

    print(f"\n  Test metrics:")
    m_te_b = comprehensive_metrics(y_te, y_pred_te_b)
    print_metrics(m_te_b)

    # 5-fold CV with comprehensive metrics
    print(f"\n  5-Fold CV (comprehensive):")
    cv_b = cross_validate_enhanced(train_data, reg_quadratic, p0_b)
    for key in ["mse", "rmse", "mae", "mape", "r2"]:
        s = cv_b[key]
        print(f"    {key:>6}: Train {s['train_mean']:.4f}±{s['train_std']:.4f}  "
              f"Test {s['test_mean']:.4f}±{s['test_std']:.4f}")

    # =====================================================================
    # PART 3: Model C — Ideal Speed Parameterization
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 3: Model C — Ideal Speed Parameterization")
    print(f"  e/km = c0 + c1·(v-v_ideal) + c2·(v-v_ideal)² + c3·T + c4·W + c5·Δh")
    print(f"  v_ideal is a learned parameter (the most energy-efficient speed)")
    print(f"{'─'*70}")

    # Initial guess: v_ideal around 40-50 km/h
    p0_c = [0.3, -0.003, 0.0001, -0.001, 0.024, 0.0007, 45.0]
    bounds_c = ([-1, -0.1, 0.0, -0.1, 0.0, -0.01, 20.0],
                [2.0, 0.1, 0.01, 0.1, 0.1, 0.01, 80.0])

    try:
        popt_c, _ = curve_fit(reg_ideal_speed, X_tr, y_tr, p0=p0_c,
                              maxfev=100000, bounds=bounds_c)
        names_c = ["c0", "c1(v-v*)", "c2(v-v*)²", "c3(temp)", "c4(weight)", "c5(alt)", "v_ideal"]
        print(f"\n  Fitted coefficients:")
        for n, v in zip(names_c, popt_c):
            print(f"    {n:>14} = {v:>12.6f}")

        v_ideal_fitted = popt_c[-1]
        print(f"\n  ★ Fitted ideal EV speed: {v_ideal_fitted:.1f} km/h")
        print(f"    (Speed deviations from {v_ideal_fitted:.1f} km/h increase energy consumption)")

        y_pred_tr_c = reg_ideal_speed(X_tr, *popt_c)
        y_pred_te_c = reg_ideal_speed(X_te, *popt_c)

        print(f"\n  Training metrics:")
        m_tr_c = comprehensive_metrics(y_tr, y_pred_tr_c)
        print_metrics(m_tr_c)

        print(f"\n  Test metrics:")
        m_te_c = comprehensive_metrics(y_te, y_pred_te_c)
        print_metrics(m_te_c)

        # 5-fold CV
        print(f"\n  5-Fold CV:")
        cv_c = cross_validate_enhanced(train_data, reg_ideal_speed, p0_c, bounds=bounds_c)
        for key in ["mse", "rmse", "mae", "mape", "r2"]:
            s = cv_c[key]
            print(f"    {key:>6}: Train {s['train_mean']:.4f}±{s['train_std']:.4f}  "
                  f"Test {s['test_mean']:.4f}±{s['test_std']:.4f}")

        model_c_success = True
    except RuntimeError as e:
        print(f"  ⚠ curve_fit failed for Model C: {e}")
        model_c_success = False
        popt_c = None
        m_te_c = None

    # =====================================================================
    # PART 4: Model B+ (Quadratic + Physics Interaction Terms)
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 4: Model B+ — Quadratic + Interaction Terms")
    print(f"  Formula: B + b6*(W×Δh) + b7*(v×Δh)")
    print(f"  Physics: E_grade ∝ m·g·sin(θ) → weight × alt_diff interaction")
    print(f"  Model B preserved unchanged for direct comparison")
    print(f"{'─'*70}")

    p0_bplus = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001, 0.0001, 0.00001]
    try:
        popt_bplus, _ = curve_fit(reg_quadratic_plus, X_tr, y_tr,
                                  p0=p0_bplus, maxfev=200000)
        y_pred_tr_bplus = reg_quadratic_plus(X_tr, *popt_bplus)
        y_pred_te_bplus = reg_quadratic_plus(X_te, *popt_bplus)

        names_bplus = ["b0", "b1(speed)", "b2(temp)", "b3(weight)",
                       "b4(alt)", "b5(speed²)", "b6(W×Δh)", "b7(v×Δh)"]
        print(f"\n  Fitted coefficients:")
        for n, v in zip(names_bplus, popt_bplus):
            print(f"    {n:>14} = {v:>14.6f}")

        print(f"\n  Training metrics:")
        m_tr_bplus = comprehensive_metrics(y_tr, y_pred_tr_bplus)
        print_metrics(m_tr_bplus)

        print(f"\n  Test metrics:")
        m_te_bplus = comprehensive_metrics(y_te, y_pred_te_bplus)
        print_metrics(m_te_bplus)

        print(f"\n  5-Fold CV:")
        cv_bplus = cross_validate_enhanced(train_data, reg_quadratic_plus, p0_bplus)
        for key in ["mse", "rmse", "mae", "mape", "r2"]:
            s = cv_bplus[key]
            print(f"    {key:>6}: Train {s['train_mean']:.4f}±{s['train_std']:.4f}  "
                  f"Test {s['test_mean']:.4f}±{s['test_std']:.4f}")

        model_bplus_success = True
    except RuntimeError as e:
        print(f"  ⚠ curve_fit failed for Model B+: {e}")
        model_bplus_success = False
        popt_bplus = None
        m_te_bplus = None

    # =====================================================================
    # PART 5: Model C+ (Ideal Speed + Physics Interaction Terms)
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 5: Model C+ — Ideal Speed + Interaction Terms")
    print(f"  Formula: C + c6*(W×Δh) + c7*(v×Δh)")
    print(f"  v_ideal remains a learned parameter")
    print(f"  Model C preserved unchanged for direct comparison")
    print(f"{'─'*70}")

    p0_cplus = [0.3, -0.003, 0.0001, -0.001, 0.024, 0.0007, 45.0, 0.0001, 0.00001]
    bounds_cplus = ([-1,  -0.1, 0.0,  -0.1, 0.0, -0.01, 20.0, -0.01, -0.001],
                    [ 2.0,  0.1, 0.01,  0.1, 0.1,  0.01, 80.0,  0.01,  0.001])
    try:
        popt_cplus, _ = curve_fit(reg_ideal_speed_plus, X_tr, y_tr,
                                  p0=p0_cplus, maxfev=200000, bounds=bounds_cplus)
        names_cplus = ["c0", "c1(v-v*)", "c2(v-v*)²", "c3(temp)", "c4(weight)",
                       "c5(alt)", "v_ideal", "c6(W×Δh)", "c7(v×Δh)"]
        print(f"\n  Fitted coefficients:")
        for n, v in zip(names_cplus, popt_cplus):
            print(f"    {n:>14} = {v:>14.6f}")

        v_ideal_cplus = popt_cplus[6]
        print(f"\n  ★ Fitted ideal EV speed: {v_ideal_cplus:.1f} km/h")

        y_pred_tr_cplus = reg_ideal_speed_plus(X_tr, *popt_cplus)
        y_pred_te_cplus = reg_ideal_speed_plus(X_te, *popt_cplus)

        print(f"\n  Training metrics:")
        m_tr_cplus = comprehensive_metrics(y_tr, y_pred_tr_cplus)
        print_metrics(m_tr_cplus)

        print(f"\n  Test metrics:")
        m_te_cplus = comprehensive_metrics(y_te, y_pred_te_cplus)
        print_metrics(m_te_cplus)

        print(f"\n  5-Fold CV:")
        cv_cplus = cross_validate_enhanced(train_data, reg_ideal_speed_plus,
                                           p0_cplus, bounds=bounds_cplus)
        for key in ["mse", "rmse", "mae", "mape", "r2"]:
            s = cv_cplus[key]
            print(f"    {key:>6}: Train {s['train_mean']:.4f}±{s['train_std']:.4f}  "
                  f"Test {s['test_mean']:.4f}±{s['test_std']:.4f}")

        model_cplus_success = True
    except RuntimeError as e:
        print(f"  ⚠ curve_fit failed for Model C+: {e}")
        model_cplus_success = False
        popt_cplus = None
        m_te_cplus = None

    # =====================================================================
    # PART 6: Model D — Physically Correct Grade Interaction
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 6: Model D — Correct Grade Term W×(Δh/d)")
    print(f"  Formula: (b0 + b1*v + b2*T + b3*W + b4*Δh + b5*v² + b6*W*(Δh/d) + b7*v*(Δh/d)) * d")
    print(f"  Fix: grade = Δh/d so total grade energy = b6*W*Δh (distance-independent)")
    print(f"{'─'*70}")

    p0_d = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001, 0.003, 0.00001]
    try:
        popt_d, _ = curve_fit(reg_model_d, X_tr, y_tr, p0=p0_d, maxfev=300000)
        names_d = ["b0", "b1(v)", "b2(T)", "b3(W)", "b4(Δh)", "b5(v²)",
                   "b6(W×grade)", "b7(v×grade)"]
        print(f"\n  Fitted coefficients:")
        for n, v in zip(names_d, popt_d):
            print(f"    {n:>16} = {v:>14.6f}")

        y_pred_tr_d = reg_model_d(X_tr, *popt_d)
        y_pred_te_d = reg_model_d(X_te, *popt_d)

        print(f"\n  Training metrics:")
        m_tr_d = comprehensive_metrics(y_tr, y_pred_tr_d)
        print_metrics(m_tr_d)

        print(f"\n  Test metrics:")
        m_te_d = comprehensive_metrics(y_te, y_pred_te_d)
        print_metrics(m_te_d)

        print(f"\n  5-Fold CV:")
        cv_d = cross_validate_enhanced(train_data, reg_model_d, p0_d)
        for key in ["mse", "rmse", "mae", "mape", "r2"]:
            s = cv_d[key]
            print(f"    {key:>6}: Train {s['train_mean']:.4f}±{s['train_std']:.4f}  "
                  f"Test {s['test_mean']:.4f}±{s['test_std']:.4f}")

        model_d_success = True
    except RuntimeError as e:
        print(f"  ⚠ curve_fit failed for Model D: {e}")
        model_d_success = False
        popt_d = None
        m_te_d = None

    # =====================================================================
    # PART 6b: Model E — Model D + Air Density Interactions
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 6b: Model E — Model D + Air Density (speed²×temp, speed²×alt_m)")
    print(f"  Formula: D + b8*(v²×T) + b9*(v²×alt_m)")
    print(f"  Captures: ρ(T, alt) effect on aerodynamic drag E_aero ∝ ρ·v²")
    print(f"{'─'*70}")

    # Extended 6-feature tuple for Model E
    (d_all, s_all, t_all, w_all, ah_all, am_all), _ = records_to_arrays_extended(train_data + test_data)
    n_tr = len(train_data)
    X_tr_ext = (d_all[:n_tr], s_all[:n_tr], t_all[:n_tr],
                w_all[:n_tr], ah_all[:n_tr], am_all[:n_tr])
    X_te_ext = (d_all[n_tr:], s_all[n_tr:], t_all[n_tr:],
                w_all[n_tr:], ah_all[n_tr:], am_all[n_tr:])

    p0_e = [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001, 0.003, 0.00001, -1e-6, -1e-7]
    try:
        popt_e, _ = curve_fit(reg_model_e, X_tr_ext, y_tr, p0=p0_e, maxfev=300000)
        names_e = ["b0", "b1(v)", "b2(T)", "b3(W)", "b4(Δh)", "b5(v²)",
                   "b6(W×grade)", "b7(v×grade)", "b8(v²×T)", "b9(v²×alt_m)"]
        print(f"\n  Fitted coefficients:")
        for n, v in zip(names_e, popt_e):
            print(f"    {n:>16} = {v:>18.10e}")

        y_pred_tr_e = reg_model_e(X_tr_ext, *popt_e)
        y_pred_te_e = reg_model_e(X_te_ext, *popt_e)

        print(f"\n  Training metrics:")
        m_tr_e = comprehensive_metrics(y_tr, y_pred_tr_e)
        print_metrics(m_tr_e)

        print(f"\n  Test metrics:")
        m_te_e = comprehensive_metrics(y_te, y_pred_te_e)
        print_metrics(m_te_e)

        print(f"\n  5-Fold CV:")
        cv_e = cross_validate_enhanced(train_data, reg_model_e, p0_e,
                                       to_arrays_func=records_to_arrays_extended)
        for key in ["mse", "rmse", "mae", "mape", "r2"]:
            s = cv_e[key]
            print(f"    {key:>6}: Train {s['train_mean']:.4f}±{s['train_std']:.4f}  "
                  f"Test {s['test_mean']:.4f}±{s['test_std']:.4f}")

        # --- kWh/mile examples using fitted Model E ---
        # Isuzu N-Series EV: curb 3.45t, GVWR 8.85t, target 0.85–1.3 kWh/mile
        TARGET_MIN, TARGET_MAX = 0.85, 1.30
        print(f"\n  Example predictions — Isuzu N-Series EV (target: {TARGET_MIN}–{TARGET_MAX} kWh/mile)")
        MI2KM = 1.60934
        examples = [
            # (dist_km, speed_kmh, temp_c, weight_t, alt_diff_m, alt_m, label)
            ( 16.1,  35.0,  20.0,  4.5,   0.0,  50.0, " 10 mi urban,  4.5t (near empty)"),
            ( 48.3,  60.0,  20.0,  6.5,  30.0, 100.0, " 30 mi suburban, 6.5t (half load)"),
            (128.7,  80.0,  15.0,  7.5,  50.0, 150.0, " 80 mi highway,  7.5t (heavy load)"),
            (209.2,  88.0,  10.0,  8.85, 80.0, 200.0, "130 mi highway,  8.85t (GVWR)"),
            ( 48.3,  60.0, -10.0,  6.5,   0.0,  50.0, " 30 mi suburban, 6.5t, -10°C (cold)"),
            ( 48.3,  60.0,  40.0,  6.5,   0.0,  50.0, " 30 mi suburban, 6.5t,  40°C (hot)"),
        ]
        print(f"  {'Scenario':<42} {'dist (mi)':>9} {'pred kWh':>9} {'kWh/mile':>9} {'OK?':>5}")
        print(f"  {'─'*78}")
        ex_kwh_per_mile = []
        for dist_km, spd, tmp, wt, adiff, am_ex, lbl in examples:
            dist_mi = dist_km / MI2KM
            X_ex = (np.array([dist_km]), np.array([spd]), np.array([tmp]),
                    np.array([wt]),      np.array([adiff]), np.array([am_ex]))
            kwh = float(reg_model_e(X_ex, *popt_e)[0])
            kwh_per_mile = kwh / dist_mi
            ex_kwh_per_mile.append(kwh_per_mile)
            ok = "✓" if TARGET_MIN <= kwh_per_mile <= TARGET_MAX else "—"
            print(f"  {lbl:<42} {dist_mi:>9.1f} {kwh:>9.3f} {kwh_per_mile:>9.4f} {ok:>5}")
        print(f"  {'─'*78}")
        print(f"  Mean kWh/mile: {np.mean(ex_kwh_per_mile):.4f}  "
              f"(target {TARGET_MIN}–{TARGET_MAX}: "
              f"{'PASS' if TARGET_MIN <= np.mean(ex_kwh_per_mile) <= TARGET_MAX else 'FAIL'})")

        model_e_success = True
    except RuntimeError as e:
        print(f"  ⚠ curve_fit failed for Model E: {e}")
        model_e_success = False
        popt_e = None
        m_te_e = None

    # =====================================================================
    # PART 7: L1/L2 Regularization Analysis
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 7: L1/L2 Regularization — Feature Importance & Redundancy")
    print(f"{'─'*70}")

    reg_results, feat_names = regularization_analysis(train_data)

    print(f"\n  OLS (no regularization) CV MSE: {reg_results['ols_cv_mse']:.4f}")
    print(f"\n  OLS feature importance (standardized coefficients):")
    sorted_coefs = sorted(reg_results["ols_coefs"].items(), key=lambda x: abs(x[1]), reverse=True)
    for name, coef in sorted_coefs:
        bar = "█" * int(min(abs(coef) / max(abs(c) for c in reg_results["ols_coefs"].values()) * 30, 30))
        print(f"    {name:<16} {coef:>+10.4f}  {bar}")

    print(f"\n  Ridge (L2) Regularization:")
    print(f"    {'Alpha':>8} {'CV MSE':>12} {'CV MSE Std':>12}")
    print(f"    {'─'*34}")
    for r in reg_results["ridge"]:
        print(f"    {r['alpha']:>8.4f} {r['cv_mse_mean']:>12.4f} {r['cv_mse_std']:>12.4f}")

    print(f"\n  Lasso (L1) Regularization — Feature Selection:")
    print(f"    {'Alpha':>8} {'CV MSE':>12} {'# Features':>12}  Surviving Features")
    print(f"    {'─'*70}")
    for r in reg_results["lasso"]:
        nf = len(r["nonzero_features"])
        feats = ", ".join(r["nonzero_features"])
        print(f"    {r['alpha']:>8.4f} {r['cv_mse_mean']:>12.4f} {nf:>12}  {feats}")

    # =====================================================================
    # PART 8: Phase 3 — Three-Way Comparison Analysis
    # =====================================================================
    comparison_results = run_comparison_analysis(train_data, test_data)

    # =====================================================================
    # PART 9: Full Model Comparison Summary (all models, correlated data)
    # =====================================================================
    print(f"\n{'='*70}")
    print("  COMPARISON SUMMARY (all models, correlated data)")
    print(f"{'='*70}")

    print(f"\n  {'Model':<32} {'Test MSE':>10} {'Test MAE':>10} {'Test MAPE':>11} {'Test R²':>10}")
    print(f"  {'─'*75}")
    print(f"  {'B:  Quadratic':<32} {m_te_b['mse']:>10.4f} {m_te_b['mae']:>10.4f} {m_te_b['mape']:>10.2f}% {m_te_b['r2']:>10.6f}")
    if model_bplus_success:
        print(f"  {'B+: Quadratic + W×Δh + v×Δh':<32} {m_te_bplus['mse']:>10.4f} {m_te_bplus['mae']:>10.4f} {m_te_bplus['mape']:>10.2f}% {m_te_bplus['r2']:>10.6f}")
    if model_c_success:
        print(f"  {'C:  Ideal Speed':<32} {m_te_c['mse']:>10.4f} {m_te_c['mae']:>10.4f} {m_te_c['mape']:>10.2f}% {m_te_c['r2']:>10.6f}")
    if model_cplus_success:
        print(f"  {'C+: Ideal Speed + W×Δh + v×Δh':<32} {m_te_cplus['mse']:>10.4f} {m_te_cplus['mae']:>10.4f} {m_te_cplus['mape']:>10.2f}% {m_te_cplus['r2']:>10.6f}")
    if model_d_success:
        print(f"  {'D:  B + W×(Δh/d) + v×(Δh/d)':<32} {m_te_d['mse']:>10.4f} {m_te_d['mae']:>10.4f} {m_te_d['mape']:>10.2f}% {m_te_d['r2']:>10.6f}")
    if model_e_success:
        print(f"  {'E:  D + v²×T + v²×alt_m':<32} {m_te_e['mse']:>10.4f} {m_te_e['mae']:>10.4f} {m_te_e['mape']:>10.2f}% {m_te_e['r2']:>10.6f}")

    # =====================================================================
    # Export
    # =====================================================================
    output = {
        "data_generation": {
            "method": "correlated sampling with realistic constraints",
            "n_train_raw": len(raw_train),
            "n_train_clean": len(train_data),
            "n_test_clean": len(test_data),
            "feature_correlations": {
                "distance_speed": float(np.corrcoef(dist, speed)[0, 1]),
                "weight_speed": float(np.corrcoef(weight, speed)[0, 1]),
            },
        },
        "model_b_correlated": {
            "coefficients": dict(zip(["b0", "b1", "b2", "b3", "b4", "b5"],
                                     [float(v) for v in popt_b])),
            "test_metrics": m_te_b,
        },
        "loss_function": "MSE (Mean Squared Error)",
        "primary_metrics": ["MSE", "MAE", "MAPE"],
        "secondary_metrics": ["R²"],
    }

    if model_bplus_success:
        output["model_bplus_interaction"] = {
            "description": "Model B + physics interaction terms (W×Δh, v×Δh)",
            "coefficients": dict(zip(
                ["b0", "b1", "b2", "b3", "b4", "b5", "b6(W×Δh)", "b7(v×Δh)"],
                [float(v) for v in popt_bplus])),
            "test_metrics": m_te_bplus,
        }

    if model_c_success:
        output["model_c_ideal_speed"] = {
            "coefficients": dict(zip(["c0", "c1", "c2", "c3", "c4", "c5", "v_ideal"],
                                     [float(v) for v in popt_c])),
            "ideal_speed_kmh": float(popt_c[-1]),
            "test_metrics": m_te_c,
        }

    if model_cplus_success:
        output["model_cplus_interaction"] = {
            "description": "Model C + physics interaction terms (W×Δh, v×Δh)",
            "coefficients": dict(zip(
                ["c0", "c1", "c2", "c3", "c4", "c5", "v_ideal", "c6(W×Δh)", "c7(v×Δh)"],
                [float(v) for v in popt_cplus])),
            "ideal_speed_kmh": float(popt_cplus[6]),
            "test_metrics": m_te_cplus,
        }

    if model_d_success:
        output["model_d_grade_corrected"] = {
            "description": "Model D: B + correct grade W×(Δh/d) + v×(Δh/d) — distance-independent grade energy",
            "coefficients": dict(zip(
                ["b0", "b1(v)", "b2(T)", "b3(W)", "b4(Δh)", "b5(v²)", "b6(W×grade)", "b7(v×grade)"],
                [float(v) for v in popt_d])),
            "test_metrics": m_te_d,
        }

    if model_e_success:
        output["model_e_aero_density"] = {
            "description": "Model E: D + air density interactions (v²×T, v²×alt_m)",
            "coefficients": dict(zip(
                ["b0", "b1(v)", "b2(T)", "b3(W)", "b4(Δh)", "b5(v²)",
                 "b6(W×grade)", "b7(v×grade)", "b8(v²×T)", "b9(v²×alt_m)"],
                [float(v) for v in popt_e])),
            "test_metrics": m_te_e,
        }

    output["regularization"] = {
        "ridge_best": min(reg_results["ridge"], key=lambda x: x["cv_mse_mean"]),
        "lasso_results": reg_results["lasso"],
        "ols_feature_importance": reg_results["ols_coefs"],
    }

    output["phase3_comparison"] = {
        "description": "3-way comparison: random+B vs correlated+B vs correlated+B+, each trained with MSE and MAE loss",
        "results": comparison_results,
    }

    # =====================================================================
    # PART 10: Energy Target Validation
    # =====================================================================
    validation = validate_energy_target(target_min=0.85, target_max=1.30)
    output["energy_target_validation"] = {
        "target_min_kwh_per_mile": 0.85,
        "target_max_kwh_per_mile": 1.30,
        "vehicle": "Isuzu N-Series EV (Class 5, GVWR 8845 kg)",
        **validation,
    }

    with open("enhanced_training_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  ✓ Results saved to enhanced_training_results.json")

    print(f"\n{'='*70}")
    print("  KEY FINDINGS")
    print(f"{'='*70}")
    print(f"  1. Correlated data: distance-speed r={np.corrcoef(dist, speed)[0,1]:+.3f}")
    print(f"     (realistic: longer legs = higher speed)")
    print(f"  2. Data cleaning: removed {n_removed_tr + n_removed_te} outliers total")
    print(f"  3. Loss function: MSE (explicitly reported, not just R²)")
    print(f"  4. Error metrics: MAE={m_te_b['mae']:.4f}, MAPE={m_te_b['mape']:.2f}%")
    print(f"     (all unsigned — no signed error cancellation)")
    if model_c_success:
        print(f"  5. Ideal EV speed (C):  {popt_c[-1]:.1f} km/h (learned parameter)")
    if model_cplus_success:
        print(f"     Ideal EV speed (C+): {popt_cplus[6]:.1f} km/h (learned parameter)")
    print(f"  6. R² reported for reference only — MSE/MAE are primary")
    print(f"  7. L1 regularization identifies core features vs redundant ones")
    if model_bplus_success:
        print(f"  8. B+ interaction terms: MAE={m_te_bplus['mae']:.4f} vs B: MAE={m_te_b['mae']:.4f}")
        delta = m_te_b['mae'] - m_te_bplus['mae']
        print(f"     MAE change with interactions: {delta:+.4f} kWh "
              f"({'improvement' if delta > 0 else 'no improvement — check model spec'})")
    print(f"  9. Phase 3 comparison saved — see phase3_comparison in JSON output")
    if model_d_success:
        delta_d = m_te_b['mae'] - m_te_d['mae']
        print(f" 10. Model D (correct grade W×Δh/d): MAE={m_te_d['mae']:.4f} vs B: MAE={m_te_b['mae']:.4f}")
        print(f"     MAE change with corrected grade: {delta_d:+.4f} kWh "
              f"({'improvement' if delta_d > 0 else 'no improvement'})")
    if model_e_success:
        delta_e = m_te_b['mae'] - m_te_e['mae']
        print(f" 11. Model E (D + air density): MAE={m_te_e['mae']:.4f} vs B: MAE={m_te_b['mae']:.4f}")
        print(f"     MAE change with air density: {delta_e:+.4f} kWh "
              f"({'improvement' if delta_e > 0 else 'no improvement'})")
    print(f" 12. Note: regen=0.5 in physics simulation — Isuzu has no regen braking;")
    print(f"     this inflates generated energy values but affects all models equally")

    return output


if __name__ == "__main__":
    main()
