#!/usr/bin/env python3
"""
Train Linear Regression from Physics Model — with Overfitting Analysis
=======================================================================
Generates synthetic data from physics model, fits regression coefficients,
and performs rigorous overfitting checks: cross-validation, learning curves,
residual analysis.
"""

import math
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import KFold
import json
import os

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
        return {"energy_kwh": energy_kwh, "energy_per_km": energy_kwh / distance_km if distance_km > 0 else 0}


# =============================================================================
# Data Generation
# =============================================================================
def generate_data(n, seed):
    np.random.seed(seed)
    physics = PhysicsModel()
    dist = np.random.uniform(1.0, 80.0, n)
    speed = np.random.uniform(15.0, 100.0, n)
    temp = np.random.uniform(-15.0, 42.0, n)
    weight = np.random.uniform(7.0, 16.0, n)
    alt_diff = np.random.uniform(-100.0, 100.0, n)
    alt = np.random.uniform(0.0, 500.0, n)

    records = []
    for i in range(n):
        cargo = max((weight[i] * 1000) - 7000, 0)
        r = physics.compute(dist[i], speed[i], temp[i], cargo, alt_diff[i], alt[i])
        records.append({
            "distance_km": dist[i], "avg_speed_kmh": speed[i],
            "temperature_c": temp[i], "weight_tonnes": weight[i],
            "altitude_diff_m": alt_diff[i], "energy_kwh": r["energy_kwh"],
            "energy_per_km": r["energy_per_km"],
        })
    return records


def records_to_arrays(records):
    d = np.array([r["distance_km"] for r in records])
    s = np.array([r["avg_speed_kmh"] for r in records])
    t = np.array([r["temperature_c"] for r in records])
    w = np.array([r["weight_tonnes"] for r in records])
    a = np.array([r["altitude_diff_m"] for r in records])
    y = np.array([r["energy_kwh"] for r in records])
    return (d, s, t, w, a), y


def safe_mape(y_true, y_pred, threshold=0.5):
    mask = np.abs(y_true) > threshold
    if mask.sum() == 0: return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


# =============================================================================
# Regression Forms
# =============================================================================
def reg_exponential(X, m1, k1, m2, m3, m4, m5):
    dist, speed, temp, weight, alt_diff = X
    e = m1 * np.exp(-k1 * speed) + m2 * temp + m3 * weight + m4 * alt_diff + m5
    return e * dist

def reg_quadratic(X, b0, b1, b2, b3, b4, b5):
    dist, speed, temp, weight, alt_diff = X
    e = b0 + b1 * speed + b2 * temp + b3 * weight + b4 * alt_diff + b5 * speed**2
    return e * dist


# =============================================================================
# 1. K-Fold Cross-Validation
# =============================================================================
def cross_validate(records, model_func, p0, k=5, bounds=(-np.inf, np.inf)):
    X_all, y_all = records_to_arrays(records)
    indices = np.arange(len(records))
    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    train_r2s, test_r2s = [], []
    train_maes, test_maes = [], []
    train_mapes, test_mapes = [], []
    all_coeffs = []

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

        train_r2s.append(r2_score(y_tr, y_pred_tr))
        test_r2s.append(r2_score(y_te, y_pred_te))
        train_maes.append(mean_absolute_error(y_tr, y_pred_tr))
        test_maes.append(mean_absolute_error(y_te, y_pred_te))
        train_mapes.append(safe_mape(y_tr, y_pred_tr))
        test_mapes.append(safe_mape(y_te, y_pred_te))
        all_coeffs.append(popt)

    return {
        "train_r2": (np.mean(train_r2s), np.std(train_r2s)),
        "test_r2": (np.mean(test_r2s), np.std(test_r2s)),
        "train_mae": (np.mean(train_maes), np.std(train_maes)),
        "test_mae": (np.mean(test_maes), np.std(test_maes)),
        "train_mape": (np.mean(train_mapes), np.std(train_mapes)),
        "test_mape": (np.mean(test_mapes), np.std(test_mapes)),
        "coefficients": all_coeffs,
    }


# =============================================================================
# 2. Learning Curve (vary N)
# =============================================================================
def learning_curve(model_func, p0, bounds, sizes=[50, 100, 200, 500, 1000, 2000]):
    results = []
    test_data = generate_data(500, seed=999)  # fixed holdout
    X_te, y_te = records_to_arrays(test_data)

    for n in sizes:
        train_data = generate_data(n, seed=42)
        X_tr, y_tr = records_to_arrays(train_data)
        try:
            popt, _ = curve_fit(model_func, X_tr, y_tr, p0=p0, maxfev=50000, bounds=bounds)
            y_pred_tr = model_func(X_tr, *popt)
            y_pred_te = model_func(X_te, *popt)
            results.append({
                "n": n,
                "train_r2": r2_score(y_tr, y_pred_tr),
                "test_r2": r2_score(y_te, y_pred_te),
                "train_mae": mean_absolute_error(y_tr, y_pred_tr),
                "test_mae": mean_absolute_error(y_te, y_pred_te),
                "train_mape": safe_mape(y_tr, y_pred_tr),
                "test_mape": safe_mape(y_te, y_pred_te),
                "coefficients": [float(v) for v in popt],
            })
        except RuntimeError:
            results.append({"n": n, "error": True})
    return results


# =============================================================================
# 3. Residual Analysis
# =============================================================================
def residual_analysis(records, model_func, popt):
    X, y = records_to_arrays(records)
    y_pred = model_func(X, *popt)
    residuals = y - y_pred

    dist, speed, temp, weight, alt_diff = X

    # Check correlation of residuals with features
    correlations = {
        "distance": float(np.corrcoef(dist, residuals)[0, 1]),
        "speed": float(np.corrcoef(speed, residuals)[0, 1]),
        "temperature": float(np.corrcoef(temp, residuals)[0, 1]),
        "weight": float(np.corrcoef(weight, residuals)[0, 1]),
        "altitude_diff": float(np.corrcoef(alt_diff, residuals)[0, 1]),
        "y_pred": float(np.corrcoef(y_pred, residuals)[0, 1]),
    }

    return {
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals)),
        "max_abs": float(np.max(np.abs(residuals))),
        "correlations": correlations,
        "residuals": residuals,
        "y_pred": y_pred,
        "y_true": y,
    }


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 70)
    print("  PHYSICS → REGRESSION: TRAINING + OVERFITTING ANALYSIS")
    print("=" * 70)

    # ---- Full dataset fit ----
    train_data = generate_data(500, seed=42)
    test_data = generate_data(200, seed=99)
    X_tr, y_tr = records_to_arrays(train_data)
    X_te, y_te = records_to_arrays(test_data)

    # Bounds for exponential model
    bounds_exp = ([0.01, 0.001, -1, -1, -0.1, -10], [50, 1, 1, 1, 0.1, 10])

    models = {
        "A_exponential": {
            "func": reg_exponential,
            "p0": [5.0, 0.1, -0.01, 0.02, 0.001, 0.7],
            "bounds": bounds_exp,
            "names": ["m1", "k1", "m2", "m3", "m4", "m5"],
        },
        "B_quadratic": {
            "func": reg_quadratic,
            "p0": [1.0, -0.01, -0.005, 0.05, 0.001, 0.0001],
            "bounds": (-np.inf, np.inf),
            "names": ["b0", "b1(speed)", "b2(temp)", "b3(weight)", "b4(alt)", "b5(speed²)"],
        },
    }

    all_results = {}

    for model_name, cfg in models.items():
        print(f"\n{'='*70}")
        print(f"  MODEL: {model_name}")
        print(f"{'='*70}")

        # -- Fit --
        popt, _ = curve_fit(cfg["func"], X_tr, y_tr, p0=cfg["p0"],
                            maxfev=50000, bounds=cfg["bounds"])
        y_pred_tr = cfg["func"](X_tr, *popt)
        y_pred_te = cfg["func"](X_te, *popt)

        train_r2 = r2_score(y_tr, y_pred_tr)
        test_r2 = r2_score(y_te, y_pred_te)
        train_mae = mean_absolute_error(y_tr, y_pred_tr)
        test_mae = mean_absolute_error(y_te, y_pred_te)
        train_mape = safe_mape(y_tr, y_pred_tr)
        test_mape = safe_mape(y_te, y_pred_te)

        print(f"\n  Coefficients:")
        for n, v in zip(cfg["names"], popt):
            print(f"    {n:>12} = {v:>12.6f}")

        print(f"\n  {'Metric':<12} {'Train':>10} {'Test':>10} {'Gap':>10}")
        print(f"  {'─'*42}")
        print(f"  {'R²':<12} {train_r2:>10.4f} {test_r2:>10.4f} {train_r2 - test_r2:>10.4f}")
        print(f"  {'MAE (kWh)':<12} {train_mae:>10.4f} {test_mae:>10.4f} {test_mae - train_mae:>10.4f}")
        print(f"  {'MAPE (%)':<12} {train_mape:>10.2f} {test_mape:>10.2f} {test_mape - train_mape:>10.2f}")

        # -- 5-Fold CV --
        print(f"\n  5-Fold Cross-Validation:")
        cv = cross_validate(train_data, cfg["func"], cfg["p0"], k=5, bounds=cfg["bounds"])
        print(f"    {'Metric':<12} {'Mean±Std (Train)':>22} {'Mean±Std (Test)':>22}")
        print(f"    {'─'*58}")
        print(f"    {'R²':<12} {cv['train_r2'][0]:>8.4f} ± {cv['train_r2'][1]:.4f}   {cv['test_r2'][0]:>8.4f} ± {cv['test_r2'][1]:.4f}")
        print(f"    {'MAE':<12} {cv['train_mae'][0]:>8.4f} ± {cv['train_mae'][1]:.4f}   {cv['test_mae'][0]:>8.4f} ± {cv['test_mae'][1]:.4f}")
        print(f"    {'MAPE':<12} {cv['train_mape'][0]:>8.2f} ± {cv['train_mape'][1]:.2f}     {cv['test_mape'][0]:>8.2f} ± {cv['test_mape'][1]:.2f}")

        # Coefficient stability across folds
        print(f"\n  Coefficient Stability Across Folds:")
        coeffs_arr = np.array(cv["coefficients"])
        print(f"    {'Param':<12} {'Mean':>12} {'Std':>12} {'CV%':>8}")
        print(f"    {'─'*46}")
        for j, name in enumerate(cfg["names"]):
            cmean = np.mean(coeffs_arr[:, j])
            cstd = np.std(coeffs_arr[:, j])
            cv_pct = abs(cstd / cmean * 100) if cmean != 0 else float('inf')
            print(f"    {name:<12} {cmean:>12.6f} {cstd:>12.6f} {cv_pct:>7.2f}%")

        # -- Learning Curve --
        print(f"\n  Learning Curve:")
        lc = learning_curve(cfg["func"], cfg["p0"], cfg["bounds"])
        print(f"    {'N':>6} {'Train R²':>10} {'Test R²':>10} {'Gap':>8} {'Test MAE':>10}")
        print(f"    {'─'*48}")
        for r in lc:
            if r.get("error"):
                print(f"    {r['n']:>6} — fit failed —")
            else:
                print(f"    {r['n']:>6} {r['train_r2']:>10.4f} {r['test_r2']:>10.4f} {r['train_r2']-r['test_r2']:>8.4f} {r['test_mae']:>10.4f}")

        # -- Residual Analysis --
        print(f"\n  Residual Analysis (on test set):")
        ra = residual_analysis(test_data, cfg["func"], popt)
        print(f"    Mean residual: {ra['mean']:.4f} kWh")
        print(f"    Std residual:  {ra['std']:.4f} kWh")
        print(f"    Max |residual|: {ra['max_abs']:.4f} kWh")
        print(f"    Residual-feature correlations:")
        for feat, corr in ra["correlations"].items():
            flag = " ⚠️" if abs(corr) > 0.3 else ""
            print(f"      {feat:<15} r = {corr:>+.4f}{flag}")

        # Store results
        all_results[model_name] = {
            "coefficients": {n: float(v) for n, v in zip(cfg["names"], popt)},
            "train": {"r2": train_r2, "mae": train_mae, "mape": train_mape},
            "test": {"r2": test_r2, "mae": test_mae, "mape": test_mape},
            "cv_test_r2_mean": cv["test_r2"][0],
            "cv_test_r2_std": cv["test_r2"][1],
            "cv_test_mape_mean": cv["test_mape"][0],
            "cv_test_mape_std": cv["test_mape"][1],
            "learning_curve": lc,
            "residual_correlations": ra["correlations"],
        }

    # -- Save --
    with open("overfitting_analysis.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n✓ Full results saved to overfitting_analysis.json")

    # -- Final Summary --
    print(f"\n{'='*70}")
    print(f"  OVERFITTING VERDICT")
    print(f"{'='*70}")
    for name, res in all_results.items():
        gap = res["train"]["r2"] - res["test"]["r2"]
        cv_std = res["cv_test_r2_std"]
        print(f"\n  {name}:")
        print(f"    Train-Test R² gap:     {gap:.4f}  {'✓ OK' if gap < 0.02 else '⚠️ possible overfit'}")
        print(f"    CV test R² std:        {cv_std:.4f}  {'✓ stable' if cv_std < 0.01 else '⚠️ unstable'}")

        # Check if learning curve converges
        lc = [r for r in res["learning_curve"] if not r.get("error")]
        if len(lc) >= 2:
            last_gap = lc[-1]["train_r2"] - lc[-1]["test_r2"]
            print(f"    Learning curve gap@N={lc[-1]['n']}: {last_gap:.4f}  {'✓ converged' if last_gap < 0.02 else '⚠️ not converged'}")

        # Check residual correlations
        max_corr_feat = max(res["residual_correlations"].items(), key=lambda x: abs(x[1]))
        print(f"    Max residual corr:     {max_corr_feat[0]}={max_corr_feat[1]:+.4f}  {'✓ OK' if abs(max_corr_feat[1]) < 0.3 else '⚠️ systematic pattern'}")


if __name__ == "__main__":
    main()
