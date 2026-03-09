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

        # --- Distance: log-normal to have more short legs ---
        dist = np.random.lognormal(mean=2.5, sigma=0.8)
        dist = np.clip(dist, 1.0, 80.0)

        # --- Speed: correlated with distance ---
        # Short legs → urban (20-50 km/h), long legs → highway (50-90 km/h)
        if dist < 10:
            base_speed = np.random.normal(35, 8)
        elif dist < 30:
            base_speed = np.random.normal(50, 12)
        else:
            base_speed = np.random.normal(70, 12)

        # --- Weight: heavier trucks → slightly lower speed ---
        weight_t = np.random.uniform(7.0, 16.0)
        weight_penalty = (weight_t - 7.0) / 9.0 * 5  # up to 5 km/h slower
        speed = base_speed - weight_penalty
        speed = np.clip(speed, 15.0, 95.0)

        # --- Temperature: independent (seasonal) ---
        temp = np.random.uniform(-15.0, 42.0)

        # --- Altitude difference: proportional to distance ---
        # Maximum realistic grade ≈ 6% for truck routes
        max_alt_diff = dist * 1000 * 0.06  # 6% grade
        max_alt_diff = min(max_alt_diff, 150.0)
        alt_diff = np.random.uniform(-max_alt_diff, max_alt_diff)

        alt_m = np.random.uniform(0, 500)

        # --- ENHANCEMENT 3: Validate operational ranges ---
        # Reject unrealistic combinations:
        # (a) Very short distance + very high speed is unrealistic
        if dist < 3.0 and speed > 60.0:
            continue
        # (b) Very long distance at very low speed is unlikely on highways
        if dist > 50.0 and speed < 25.0:
            continue
        # (c) Very heavy truck at very high speed is unrealistic
        if weight_t > 14.0 and speed > 85.0:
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
def cross_validate_enhanced(records, model_func, p0, k=5, bounds=(-np.inf, np.inf)):
    X_all, y_all = records_to_arrays(records)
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
    # PART 4: L1/L2 Regularization Analysis
    # =====================================================================
    print(f"\n{'─'*70}")
    print("  PART 4: L1/L2 Regularization — Feature Importance & Redundancy")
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
    # PART 5: Model Comparison Summary
    # =====================================================================
    print(f"\n{'='*70}")
    print("  COMPARISON SUMMARY")
    print(f"{'='*70}")

    print(f"\n  {'Model':<30} {'Test MSE':>10} {'Test MAE':>10} {'Test MAPE':>11} {'Test R²':>10}")
    print(f"  {'─'*73}")
    print(f"  {'B: Quadratic (baseline)':<30} {m_te_b['mse']:>10.4f} {m_te_b['mae']:>10.4f} {m_te_b['mape']:>10.2f}% {m_te_b['r2']:>10.6f}")
    if model_c_success:
        print(f"  {'C: Ideal Speed':<30} {m_te_c['mse']:>10.4f} {m_te_c['mae']:>10.4f} {m_te_c['mape']:>10.2f}% {m_te_c['r2']:>10.6f}")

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

    if model_c_success:
        output["model_c_ideal_speed"] = {
            "coefficients": dict(zip(["c0", "c1", "c2", "c3", "c4", "c5", "v_ideal"],
                                     [float(v) for v in popt_c])),
            "ideal_speed_kmh": float(popt_c[-1]),
            "test_metrics": m_te_c,
        }

    output["regularization"] = {
        "ridge_best": min(reg_results["ridge"], key=lambda x: x["cv_mse_mean"]),
        "lasso_results": reg_results["lasso"],
        "ols_feature_importance": reg_results["ols_coefs"],
    }

    with open("enhanced_training_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  ✓ Results saved to enhanced_training_results.json")

    print(f"\n{'='*70}")
    print("  KEY FINDINGS (per advisor suggestions)")
    print(f"{'='*70}")
    print(f"  1. Correlated data: distance-speed r={np.corrcoef(dist, speed)[0,1]:+.3f}")
    print(f"     (realistic: longer legs = higher speed)")
    print(f"  2. Data cleaning: removed {n_removed_tr + n_removed_te} outliers total")
    print(f"  3. Loss function: MSE (explicitly reported, not just R²)")
    print(f"  4. Error metrics: MAE={m_te_b['mae']:.4f}, MAPE={m_te_b['mape']:.2f}%")
    print(f"     (all unsigned — no signed error cancellation)")
    if model_c_success:
        print(f"  5. Ideal EV speed: {popt_c[-1]:.1f} km/h (learned parameter)")
    print(f"  6. R² reported for reference only — MSE/MAE are primary")
    print(f"  7. L1 regularization identifies core features vs redundant ones")

    return output


if __name__ == "__main__":
    main()
