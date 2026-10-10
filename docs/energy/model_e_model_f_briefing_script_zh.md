# Model E 更新与 Model F 中文汇报讲稿

建议时长：6–8 分钟。对应英文 Word 汇报的章节顺序。

## 开场

大家好，这次我主要汇报三个内容：第一，原来的 Model E 做了哪些更新；第二，新的 Model F 为什么更适合模拟不同驾驶行为；第三，我们怎么生成合成数据，以及目前得到的结果。

先讲结论。Model E-Driver 仍然是一套共享系数的线性回归，但加入了速度波动、累计上下坡和加速功，因此比只使用平均速度的 baseline 明显更好。Model F 则先模拟逐秒驾驶轨迹，再按物理公式计算每个时间步的牵引功率。现在我们推荐 Model F v2 作为主要的 driver-aware simulation，Model E-Driver 保留为容易解释的对照模型。

## 1. 为什么更新 Model E

原 Model E 最大的问题是它主要看到路线距离和平均速度。两辆车平均速度都可能是 25 mph，但一辆车匀速行驶，另一辆车不断加速和刹车，它们的能耗不会相同。

所以我们做了四个主要更新。

第一，把原来的平均速度平方替换成空气阻力等效速度平方。它使用速度三次方积分，因此能识别速度波动造成的额外空气阻力。

第二，不再只使用净海拔差，而是把累计上升和累计下降分开。比如先上坡 500 ft、再下坡 500 ft，虽然净海拔变化是零，但显然不等同于全程平路。

第三，加入 positive acceleration work，也就是所有正加速所需要的动能。

第四，base electronics、ePTO 和 HVAC 不再让回归模型猜，而是直接按照功率乘时间相加。

Eco、Normal 和 Aggressive 没有三套不同的能耗系数。它们通过速度目标、加速度、减速度、提前滑行和速度波动，生成不同的轨迹，再进入同一套模型。这样可以避免把路线或者交通差异误认为司机差异。

Model E-Driver 当前的完整展开式也放在英文报告里。为了方便解释，我们定义：`d` 是 miles，`v̄` 是平均 mph，`ΔT` 是温度减去 68 °F，`w` 是千磅，`q` 是空气阻力等效速度平方，`h₀` 是千英尺基准海拔，`G` 和 `L` 是累计上升和下降千英尺，`K⁺` 是正加速机械能 kWh。

完整公式是：

```text
E_prop,raw =
  0.0405587424 d
− 0.0018390557 (v̄ d)
+ 0.0000571043 (ΔT d)
+ 0.0120140460 (w d)
+ 0.0003058205 (q d)
− 0.000000599389 (q ΔT d)
− 0.000006446733 (q h₀ d)
+ 0.3472292212 (w G)
− 0.2884390204 (w L)
+ 0.8170952530 K⁺

E_propulsion = max(0, E_prop,raw)
E_total = E_propulsion + (P_base + P_ePTO + P_HVAC) × time
```

这些系数是一起拟合的，所以不能单独把某一个系数理解成车辆真实物理常数。比如线性平均速度系数是负数，并不表示开快一定省电；它只是在空气阻力、重量、温度和其他项固定以后做剩余修正。

## 2. Model F 怎么计算

Model F 在每个时间步计算四类力：加速惯性力、滚动阻力、坡度力和空气阻力。

完整计算式是：

```text
ρ = P(h) / (R_air T_K)
P(h) = 101325 × (1 − 2.25577×10⁻⁵ h_m)^5.25588

F = m a + m g C_r cos(θ) + m g sin(θ) + 0.5 ρ C_d A v²
P_wheel,+ = max(F v, 0)
W_positive = Σ(P_wheel,+ Δt) / 3,600,000
E_propulsion = 1.0869565216 × W_positive
E_total = E_propulsion + 5t + 5t + P_HVAC t
```

这里 `t` 使用小时。当前 `C_d=0.7`、迎风面积 `A=7.0 m²`、滚阻 `C_r=0.006`、`g=9.81 m/s²`。Base electronics 是 5 kW，ePTO 是 5 kW，HVAC Off、Eco、Normal、Max 分别是 0、2、4、6 kW，regen efficiency 固定为零。

上坡时，坡度力为正，所以会增加能耗。下坡时，坡度力为负，只会减少当前需要的牵引功率。因为我们已经确认 regen 等于零，所以即使车辆在下坡或者刹车，也不会产生负电池能耗或者给电池充电。

这里最重要的是运算顺序。我们现在是在每一个时间步先计算 `max(F × v, 0)`，然后再把所有时间步相加。

旧版本是先把整条路线的上坡、下坡、滚阻和加速项相加，最后才取非负值。这样一条总体下坡的路线，可能把中途起步、平路和短上坡的正能耗全部抵消掉。修复以后，这些局部的正牵引能量会被保留下来。

Model F 最后只有一个共享的校准系数，目前是 1.08696。它等于 1 除以 0.92，表示在当前假设下，车轮每需要 1 kWh 机械能，电池需要提供大约 1.087 kWh。

这里要特别说明，0.92 不是 Isuzu 实测值，而是旧 physics model 继承下来的未校准假设。所以这个系数以后必须用真实车辆数据重新校准。

## 3. 合成数据怎么生成

我们首先生成了 800 条基础路线，其中 40% 是 Urban，35% 是 Suburban，25% 是 Highway。

Urban 距离是 1 到 20 miles，自由流速度是 15 到 35 mph，而且停车密度较高。Suburban 是 5 到 60 miles、30 到 50 mph。Highway 是 15 到 180 miles、45 到 62 mph，停车最少。

车辆总重覆盖 7,616 到 19,500 lb，温度覆盖 5 到 108 华氏度，海拔是 0 到 1,640 ft，坡度限制在正负 4%。每条路线还随机生成 free-flow、moderate 或 congested 交通状态，以及停车位置和停车时间。

每条路线分别生成 Eco、Normal 和 Aggressive 三种 profile，每种生成两个 realization，所以一共有 4,800 条独立 propulsion traces。

Eco 的目标速度较低、加速度较小、提前滑行时间较长；Aggressive 的目标速度较高、加速度和减速度更大、速度波动也更明显。

具体分布是：Eco、Normal、Aggressive 的目标速度比例分别为 `0.90±0.03`、`0.97±0.02`、`1.00±0.02`；加速度分别为 `1.23±0.22`、`2.01±0.34`、`2.91±0.45 mph/s`；减速度分别为 `1.34±0.22`、`2.13±0.34`、`3.24±0.56 mph/s`；提前滑行分别为 `8.0±1.5`、`5.0±1.0`、`2.0±0.5 秒`。速度扰动标准差分别为 0.3、0.6 和 1.2 mph。

然后每条轨迹再计算 HVAC Off、Eco、Normal 和 Max 四个档位，所以评估数据一共有 19,200 条场景。不过这四个 HVAC 场景不会重复进入 propulsion 拟合，因为 HVAC 只是独立的功率乘时间。

## 4. 合成数据的例子

英文汇报里给了三条真实生成记录，分别是 Urban、Suburban 和 Highway。每条记录都包含距离、平均速度、车辆重量、净海拔、PKE 和总能耗。

另外我们固定同一条 Urban moderate 路线，只改变 driver profile。Eco 的平均速度大约是 17.1 mph，PKE 是 0.023；Aggressive 的平均速度接近 19.8 mph，PKE 增加到 0.029，propulsion energy 也更高。

但是这条路线的 Eco 总能耗反而略高，因为 Eco 行驶时间更长，而 base electronics 和 ePTO 一直在耗电。这说明我们不应该强制要求每条路线都满足 Aggressive 总能耗一定高于 Eco。驾驶行为同时改变 propulsion 和 travel time，HVAC 又是独立因素。

## 5. 当前结果

三个模型使用完全相同的 held-out test routes，一共有 720 条测试轨迹。

只使用平均速度的 Model E-style baseline，MAE 是 1.571 kWh，MAPE 是 7.04%。

Model E-Driver 的 MAE 降到 0.449 kWh，MAPE 是 1.42%。也就是说，相比平均速度 baseline，MAE 降低了大约 71%。这证明加入速度波动、上下坡分离和 acceleration work 是有效的。

Model F v2 相对于同一个 synthetic physics simulator 的误差接近零。旧 Model F 的整体 MAE 是 0.238 kWh，它的 Urban MAE 是 0.203 kWh。修复逐时间步截断以后，已知下坡路线从错误的 0 kWh propulsion 修正到了 1.646 kWh，与逐秒 physics 一致。

但是这里不能说 Model F 在现实世界中误差为零。因为 Model F 的 positive wheel work 和 synthetic label 使用的是同一套物理公式，这个结果只能证明实现是一致的，不能证明 Cd、迎风面积、滚阻、辅助负载或者 0.92 效率是正确的。

目前 Normal、平路、HVAC Off 的 sanity-check 中位数是 0.863 kWh/mile，在 0.85 到 1.30 的参考区间内。全部 driver 和 HVAC 场景的中位数是 1.078 kWh/mile。Anaheim 的 0.914 kWh/mile 仍然只能叫 plausibility anchor，不能叫 validation data。

## 6. 结论和下一步

最后总结一下。

第一，Model E-Driver 是一个明显更好的路线级线性回归，可以作为解释性较强的 benchmark。

第二，Model F v2 更适合作为主要的 driver-aware simulation，因为它在每一个时间步处理上坡、下坡、加速和刹车，避免整条路线相互抵消。

第三，目前所有 driver profile、车辆参数和能耗标签仍然是模拟数据。Monte Carlo 区间表示模拟驾驶行为的变化，不代表完整的真实世界误差。

下一步最重要的是收集同步的速度、海拔、车辆总重、温度、HVAC、ePTO 和电池能耗数据。拿到真实数据以后，我们首先重新拟合 Model F 的共享效率系数，然后按 Urban、Suburban、Highway 和不同驾驶行为报告真正的 held-out error。

我的汇报结束，谢谢。

## 当前公式与系数速查表

### Model E-Driver regression coefficients

| Feature | Coefficient | Coefficient units |
|---|---:|---|
| distance_miles | 0.0405587424 | kWh/mile |
| average_speed_mph × distance_miles | -0.0018390557 | kWh/(mph·mile) |
| temperature_delta_f × distance_miles | 0.0000571043 | kWh/(°F·mile) |
| weight_klb × distance_miles | 0.0120140460 | kWh/(klb·mile) |
| v_aero² × distance_miles | 0.0003058205 | kWh/(mph²·mile) |
| v_aero² × temperature_delta_f × distance | -0.000000599389 | kWh/(mph²·°F·mile) |
| v_aero² × altitude_kft × distance | -0.000006446733 | kWh/(mph²·kft·mile) |
| weight_klb × elevation_gain_kft | 0.3472292212 | kWh/(klb·kft) |
| weight_klb × elevation_loss_kft | -0.2884390204 | kWh/(klb·kft) |
| positive_acceleration_work_kwh | 0.8170952530 | battery kWh/mechanical kWh |

训练设置：Ridge alpha 为 1.0，`fit_intercept=False`，所有 driver profile 共用这一套系数。

### Model F v2 parameters

| Parameter | Current value | Status |
|---|---:|---|
| Gravity g | 9.81 m/s² | Physical constant |
| Air constant R_air | 287.05 J/(kg·K) | Physical constant |
| Sea-level pressure | 101,325 Pa | Physical constant |
| Drag coefficient Cd | 0.7 | Estimated / uncalibrated |
| Frontal area A | 7.0 m² | Estimated / uncalibrated |
| Rolling resistance Cr | 0.006 | Tire-class assumption |
| Drivetrain efficiency η | 0.92 | Uncalibrated assumption |
| Shared coefficient β | 1.0869565216 | Synthetic fit; approximately 1/η |
| Base electronics | 5 kW | Uncalibrated assumption |
| ePTO | 5 kW | Uncalibrated assumption |
| HVAC | 0 / 2 / 4 / 6 kW | Scenario assumption |
| Regen efficiency | 0 | Fixed based on current project decision |

## 可能被问到的问题

### 为什么不直接给 Eco、Normal、Aggressive 三套能耗系数？

因为目前没有真实的 driver-level telemetry。三套系数很容易把交通和路线差异误学成司机差异。现在让 profile 改变连续行为参数，再共享能耗模型，更容易解释，也更不容易过拟合。

### 为什么 Model F 的 synthetic error 接近零？

因为 feature 和 label 使用同一个逐时间步 physics integration。它是 implementation consistency check，不是现实验证。

### 0.92 是哪里来的？

它是旧 physics model 中的估计值，不是 Isuzu 实测值。当前报告已经明确标为 uncalibrated assumption，未来需要用真实 battery telemetry 校准。

### 为什么 Eco 不一定比 Aggressive 总能耗低？

Eco 通常 propulsion 更低，但可能行驶更久，使 base、ePTO 和 HVAC 消耗更多。因此不应该强制每条路线的 total energy 都严格排序。
