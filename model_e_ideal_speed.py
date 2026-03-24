#!/usr/bin/env python3
"""
Model E+ — Ideal Speed Parameterisation
========================================
像 Model C 一样，把 b1*v + b5*v² 替换成 c1*(v-v_ideal) + c2*(v-v_ideal)²，
让 v_ideal 成为一个待拟合的参数，从数据中直接学出来。

与原始 Model E 保持完全相同的其他项（grade 修正、空气密度交互项）。

用法:
    python model_e_ideal_speed.py
"""

import numpy as np
from scipy.optimize import curve_fit

# 从已有训练脚本中复用数据生成和辅助函数
from train_regression_enhanced import (
    PhysicsModel,
    generate_correlated_data,
    clean_data,
    records_to_arrays_extended,
    comprehensive_metrics,
    print_metrics,
)


# =============================================================================
# Model E+: Model E + Ideal Speed Parameterisation
# =============================================================================
def reg_model_e_ideal_speed(X, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, v_ideal):
    """
    e/km = c0
         + c1*(v - v_ideal)            ← linear deviation  (cf. Model C)
         + c2*(v - v_ideal)²           ← quadratic deviation
         + c3*T + c4*W + c5*Δh
         + c6*(W × grade)              ← grade energy  (from Model D)
         + c7*(v × grade)              ← speed-grade coupling
         + c8*(v² × T)                 ← air-density × temperature
         + c9*(v² × alt_m)             ← air-density × baseline altitude
    energy_kwh = e/km × dist
    """
    dist, speed, temp, weight, alt_diff, alt_m = X
    grade = alt_diff / dist
    dv = speed - v_ideal
    e = (c0
         + c1 * dv
         + c2 * dv**2
         + c3 * temp
         + c4 * weight
         + c5 * alt_diff
         + c6 * (weight * grade)
         + c7 * (speed  * grade)   # raw speed: grade coupling physics
         + c8 * (speed**2 * temp)  # raw speed²: aero-drag × temp
         + c9 * (speed**2 * alt_m))# raw speed²: aero-drag × altitude
    return e * dist


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 65)
    print("  Model E+ — Ideal Speed Parameterisation")
    print("=" * 65)

    # ── 数据（与 train_regression_enhanced.py 完全相同的种子）──────────────
    print("\n  Generating training / test data (same seeds as enhanced script)...")
    raw_train = generate_correlated_data(600, seed=42)
    raw_test  = generate_correlated_data(300, seed=99)

    train_data, _ = clean_data(raw_train)
    test_data,  _ = clean_data(raw_test)
    print(f"  Train: {len(train_data)} samples   Test: {len(test_data)} samples")

    # ── 构建特征矩阵（6 维，含 alt_m）────────────────────────────────────────
    all_data = train_data + test_data
    (d_all, s_all, t_all, w_all, ah_all, am_all), y_all = records_to_arrays_extended(all_data)
    n_tr = len(train_data)

    X_tr = (d_all[:n_tr], s_all[:n_tr], t_all[:n_tr],
            w_all[:n_tr], ah_all[:n_tr], am_all[:n_tr])
    X_te = (d_all[n_tr:], s_all[n_tr:], t_all[n_tr:],
            w_all[n_tr:], ah_all[n_tr:], am_all[n_tr:])
    y_tr = y_all[:n_tr]
    y_te = y_all[n_tr:]

    # ── 拟合 ──────────────────────────────────────────────────────────────────
    # 初始猜测：v_ideal 从 42 km/h 开始（参考 Model C 的结果）
    # 参数顺序: c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 v_ideal
    p0 = [0.12, 0.005, 1e-4, 1e-6, 0.024, 1e-5,
          0.003, -4e-6, -2.8e-7, -9.7e-9, 42.0]

    bounds = (
        # lower: c0   c1     c2    c3    c4    c5     c6     c7      c8      c9     v_ideal
        [  0.0, -0.1,  0.0, -0.1,  0.0, -0.1,  0.0, -0.01, -1e-4, -1e-6,  20.0 ],
        # upper:
        [  2.0,  0.1,  0.01, 0.1,  0.1,  0.1,  0.01,  0.01,  0.0,   0.0,  80.0 ],
    )

    print("\n  Fitting Model E+ with v_ideal as free parameter ...")
    try:
        popt, _ = curve_fit(reg_model_e_ideal_speed, X_tr, y_tr,
                            p0=p0, bounds=bounds, maxfev=500000)
    except RuntimeError as exc:
        print(f"\n  ⚠ curve_fit failed: {exc}")
        return

    # ── 结果 ──────────────────────────────────────────────────────────────────
    names = ["c0", "c1(v-v*)", "c2(v-v*)²", "c3(T)", "c4(W)", "c5(Δh)",
             "c6(W×grade)", "c7(v×grade)", "c8(v²×T)", "c9(v²×alt_m)", "v_ideal"]

    print("\n  Fitted coefficients:")
    for name, val in zip(names, popt):
        print(f"    {name:>14} = {val:>18.8e}")

    v_ideal = popt[-1]
    print(f"\n  ★  Model E+ ideal speed:  {v_ideal:.2f} km/h")
    print(f"     (cf. Model C ideal speed: 42.54 km/h)")

    # ── 精度指标 ──────────────────────────────────────────────────────────────
    y_pred_tr = reg_model_e_ideal_speed(X_tr, *popt)
    y_pred_te = reg_model_e_ideal_speed(X_te, *popt)

    print("\n  Training metrics:")
    print_metrics(comprehensive_metrics(y_tr, y_pred_tr))

    print("\n  Test metrics:")
    print_metrics(comprehensive_metrics(y_te, y_pred_te))

    # ── 与原始 Model E 的对比说明 ─────────────────────────────────────────────
    print(f"""
  Note
  ────
  Model E  (original) uses:  b1·v + b5·v²  (raw speed terms)
  Model E+ (this fit)  uses:  c1·(v-v*) + c2·(v-v*)²  (deviation from v_ideal)

  Both parameterisations span the same function space; the difference is
  interpretive: v_ideal = {v_ideal:.2f} km/h is the reference speed at which
  the baseline deviation energy is zero (the "centre" of the parabola).

  The true energy minimum of Model E+ w.r.t. speed (at flat grade,
  T=20 °C, alt=0 m) lies at:
      v_min = v_ideal - c1 / (2*c2)
            = {v_ideal:.2f} - {popt[1]:.6f} / (2 * {popt[2]:.8f})
            = {v_ideal - popt[1]/(2*popt[2]):.2f} km/h
""")


if __name__ == "__main__":
    main()
