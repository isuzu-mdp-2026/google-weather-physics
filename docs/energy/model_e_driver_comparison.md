# Model E-Driver 与 Model F 对比

日期：2026-09-29。结论只针对共同的合成、`regen=0` physics simulator，不能解释为真实 Isuzu 精度。

## 1. 本次试验改了什么

Model E-Driver 保留 Model E 的路线级线性回归思路，但没有为 Eco、Normal、Aggressive 分别拟合三套系数。三个 profile 先生成不同的速度轨迹，再通过同一套系数影响以下连续特征：

- 平均速度；
- 空气阻力等效速度平方；
- 累计爬升与累计下降；
- 正加速机械功；
- 距离、温度、重量与基准海拔。

旧 Model E 中所有平均速度平方项都被下式直接替换，没有同时保留两个平方项：

\[
v_{\mathrm{aero}}^2=\frac{\sum_i v_i^3\Delta t_i}{\sum_i v_i\Delta t_i}
\]

因此，速度忽快忽慢时增加的空气阻力不会再被 \(\bar v^2\) 隐藏。温度以 68 °F 为中心，重量用 klb、海拔用 kft 表示；这只改善数值尺度，不改变线性函数的表达能力。

拟合的是 propulsion energy：

\[
E_{\mathrm{prop,raw}}=\sum_j \beta_j x_j
\]

\[
E_{\mathrm{total}}=\max(0,E_{\mathrm{prop,raw}})
+(P_{\mathrm{base}}+P_{\mathrm{ePTO}}+P_{\mathrm{HVAC}})t
\]

Base、ePTO 和 HVAC 均按 `kW × hours` 直接相加，不进入 regression。HVAC 的四个重复场景也没有重复参与 propulsion fitting。

## 2. 公平比较方法

- 800 个相同基础路线；
- 每条路线 3 个 driver profile × 2 个 realization，共 4,800 条 propulsion 轨迹；
- 相同的 560/120/120 route-level train/validation/test split；
- test 有 720 条轨迹，且 E-Driver 与 F 使用完全相同的 physics labels；
- 5-fold `GroupKFold(route_id)` 和 one-standard-error rule 选择 Ridge alpha；
- 最终 alpha 为 1.0；
- 200 次 route-level bootstrap；
- 不使用 driver one-hot、profile-specific coefficients 或 profile offset。

## 3. Held-out test 结果

| 模型 | MAE (kWh) | RMSE (kWh) | MAPE | P90 absolute error (kWh) | Mean signed error (kWh) |
|---|---:|---:|---:|---:|---:|
| 只用平均速度的 Model E-style baseline | 1.571 | 2.295 | 7.038% | 3.769 | -0.516 |
| Model E-Driver | 0.449 | 0.788 | 1.415% | 1.184 | +0.008 |
| Model F v2 | **≈ 0** | **≈ 0** | **≈ 0%** | **≈ 0** | ≈ 0 |

E-Driver 相比平均速度 baseline 将 MAE 降低约 71.4%，说明替换 `v²`、拆开上下坡、加入 acceleration work 的方向有效。Model F v2 的实际数值 MAE 为 `3.85e-9 kWh`，仅为浮点误差。

这个接近零的结果不能称为现实世界 accuracy：Model F v2 的 feature 与 synthetic label 使用同一个逐时间步 `max(Fv, 0)` 物理积分，回归只学习 wheel work 到 battery energy 的共同倍率。它证明修复后的实现与 simulator 一致，而不是证明真实车辆误差为零。

修复前后的 Model F 对比：

| Model F 版本 | Overall MAE | Urban MAE | 问题 |
|---|---:|---:|---|
| v1 | 0.238 kWh | 0.203 kWh | 整段相加后截断，下坡可能抵消局部正牵引 |
| v2 | ≈ 0 | ≈ 0 | 每个 interval 先截断，再累计 positive wheel work |

### Route class

| Route class | Baseline MAE | E-Driver MAE | Model F MAE | 更优模型 |
|---|---:|---:|---:|---|
| Urban | 1.205 | 0.160 | **≈ 0** | Model F v2 |
| Suburban | 1.495 | 0.430 | **≈ 0** | Model F v2 |
| Highway | 2.229 | 0.924 | **≈ 0** | Model F v2 |

原先 E-Driver 在 urban slice 上看似更好，是因为 Model F v1 的少数拥堵下坡 outlier。修复后该差异消失。

### Driver profile

| Driver profile | Baseline MAE | E-Driver MAE | Model F MAE |
|---|---:|---:|---:|
| Eco | 1.489 | 0.409 | **≈ 0** |
| Normal | 1.601 | 0.446 | **≈ 0** |
| Aggressive | 1.623 | 0.490 | **≈ 0** |

Model F 在三个 profile 上均更好。两个新模型都没有使用 profile-specific energy coefficients；差异来自速度轨迹本身。

## 4. E-Driver 最终系数

| Feature | Coefficient | 解释 |
|---|---:|---|
| distance_miles | 0.040559 | 68 °F 参考条件下每 mile 的基础回归项 |
| average_speed × distance | -0.001839 | 在其他项固定后的线性速度修正，不应单独作因果解释 |
| temperature_delta × distance | 0.0000571 | 非空气阻力的温度残差项；bootstrap interval 跨 0 |
| weight_klb × distance | 0.012014 | 重量/滚阻代理 |
| `v_aero² × distance` | 0.00030582 | 速度波动感知的空气阻力主项 |
| `v_aero² × temperature_delta × distance` | -0.000000599 | 高温降低空气密度的交互项 |
| `v_aero² × altitude_kft × distance` | -0.000006447 | 高海拔降低空气密度的交互项 |
| weight_klb × gain_kft | 0.347229 | 累计上坡项 |
| weight_klb × loss_kft | -0.288439 | 累计下坡 relief；最终 propulsion 仍设非负下限 |
| positive acceleration work | 0.817095 | 正加速机械 kWh 到 battery propulsion 的回归倍率 |

这些是联合回归系数，尤其是 distance、average speed、temperature 与 aerodynamic interactions 互相关联。不能把某一个系数孤立解释为真实车辆常数。`Cr`、`Cd`、frontal area 和 drivetrain efficiency 仍用于生成 physics labels；Model E-Driver 的 weight-distance 和 aerodynamic polynomial 是它们的回归代理，而 Model F 则把相应物理 work 明确算入 feature。

## 5. 过拟合与非负检查

- Train+validation 与 test 的 MAPE gap 为 0.313 percentage points，小于 2 pp 门槛。
- 所有主要 route/profile/HVAC slice 的 signed bias 均小于该 slice 平均能耗的 5%。
- Test 中 raw negative propulsion 为 0；加非负 floor 后 negative total 同样为 0。
- 200 次 route bootstrap 显示 weight、aerodynamic、gain、loss 和 acceleration 主项符号稳定；单独 temperature residual 的 95% interval 跨 0，符合它主要由空气密度 interaction 表达的预期。

## 6. 建议

保留 E-Driver 作为可解释的 Model E 改进实验和 ablation；当前 driver-aware 主路线使用 Model F v2。E-Driver 证明了三件事：`v_aero²` 比平均速度平方更合适、上下坡必须拆开、加速功不能省略。Model F v2 则直接在每个 interval 计算 positive tractive work，避免路线级 signed terms 的抵消错误。

下一步真正有意义的误差评估必须使用真实车辆 energy/telemetry；届时 Model F 的共享倍率不应固定为 synthetic `1/0.92`，而应由真实 battery energy 重新校准。

数值来源：`model_e_driver_results.json`。逐条 test 对比：`analysis/results/model_e_driver_vs_f_test.csv`。
