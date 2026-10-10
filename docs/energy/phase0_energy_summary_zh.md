# Energy Phase 0 简报（40 h，分支 `google_maps`）

日期：2026-09-15。四项非 EB 交付全部完成，代码与文档在 `docs/energy/`、`analysis/`、`energy_model/`、`tests/`。全部 71 个测试通过；改动尚未 commit，等你 review。

## 0. 基线复现

- 装了 `numpy / scipy / scikit-learn / pytest`（`.venv`），跑 `train_regression_enhanced.py` 两次：两次结果逐位相同；与原提交的 JSON 相比，Model E 系数相对差 ≤ 1.5e-5（`curve_fit` 平台浮点噪声）。重新生成的 `enhanced_training_results.json` 是唯一数值来源。
- Model E 测试集：MAE 0.2696 kWh、MAPE 3.46 %、R² 0.99977。这是相对**物理模型合成数据**的精度，不是相对真车。旧 DOCX 的历史 MAE 不再引用（有测试守着）。
- `energy-model-physics.py` 里硬编码的 Google API key 已删，改读 `GOOGLE_MAPS_API_KEY`。**那个 key 已经泄露在 git 历史里，需要你在 Google Cloud 撤销。**

## 1. Model E assumptions（`model_e_assumptions.md`）

- 做了什么：完整公式、10 个系数、6 个输入和单位；参数来源分级（Isuzu spec：curb 3454 kg、GVWR 8845 kg、Cr 0.006；估计值：Cd 0.7、A 7 m²、μ 0.92、P_acc 10 kW、regen 0.5；派生值：cargo、grade、空气密度）；数据生成假设、物理简化、忽略因素、适用边界、可追溯表。系数表由 `analysis/render_model_e_tables.py` 从 JSON 渲染，测试校验不漂移。
- 抽出纯函数 `energy_model.predict_model_e(...)`，与 `reg_model_e` 在 25 个域内点上一致到 1e-12；拒绝 d ≤ 0、NaN、Inf、字符串；不裁剪、不改预测。
- 要注意：训练脚本自己的注释说 "Isuzu 没有 regen"，但物理模型用 regen = 0.5，需要 sponsor 确认；Cd/A/μ/P_acc 全是估计值；MAE 是"整段总能耗误差"，不是 kWh/mile。

## 2. 交通模式对能耗的影响（`traffic_effects_on_energy.md`）

- 做了什么：9 个来源（8 个一手：Barth 2008、Fiori 2016、Wu 2015、Qi 2018、Al-Wreikat 2021、Demir 2014、Ahn 2002、NREL 2016；1 个二手：AAA 2019），全部核过 DOI/出版页；六类交通模式逐一写了 Model E 能/不能捕获什么、偏差方向、是否需要遥测；给出 Phase 1 的 9 个候选特征。
- 关键结论：**同样平均速度不同速度轨迹能耗不同**（Leaf 真实路段：平均速度多项式 R² 0.62，加减速能量分解 R² 0.80）；拥堵在 10–60 mph 区间使真车能耗上升（最高 +19 %/+40 %），而 Model E 和物理模型都是**反方向**（见第 3 项）。NREL Class 6 电动配送车实测 1.40 kWh/mi（平均 21.5 mph、1.38 停/mile），Model E 在同速度区间只给 0.79–0.92，方向上印证低速被低估。
- 缺什么：没有任何 Class 5 Isuzu 的实测文献；BEV 交通效应数字全来自乘用车，我们的车重 4–6 倍，只能当下限；Al-Wreikat 19 % 与 40 % 两个数没拿到全文无法对齐。

## 3. Model E 敏感性分析（`model_e_sensitivity.md` + `analysis/results/`）

- 做了什么：基准 48.3 km / 60 km/h / 20 °C / 6.5 t / Δh 0 / 100 m；六个单变量扫描、±10 % 局部弹性排序、四个交互网格、三个交通代理场景，每个点同时算物理模型作对照；184 个点，0 个非有限值。
- 结果：基准 25.64 kWh（0.854 kWh/mile），物理模型 25.44。弹性排序：距离 1.00 > 速度 0.53 > 重量 0.22 > Δh 0.15 > 温度 −0.03 > 海拔 −0.006。速度 U 形，最低点约 39 km/h，100 km/h 比基准 +72 %；空载→满载 +20.6 %；−15→42 °C 只有 −8 %（纯空气密度，没有 HVAC）。
- 发现的问题：
  1. **坡度项线性对称，会出负值**：5 km 下坡 −4 %（域内）预测 −1.0 kWh，物理模型截断为 0。下坡陡于 −2 % 的路段不可信。
  2. **低速拟合差**：15 km/h 时比物理模型低 29 %（P_acc·d/v 是双曲线，二次式跟不上；训练数据也很少有长距离低速）。这正好是城市配送速度区。
  3. **交通代理方向错误**：距离不变、时间 ×1.3/×1.8，Model E 预测能耗 −7.8 %/−7.1 %，与文献相反。所以**不能用降低平均速度来表示拥堵**。
  4. 48 km 上 ±2–4 % 平均坡度对应 ±966–1932 m，远超训练上限 ±200 m，全部标 ⚠。

## 4. 交通数据可用性（`traffic_data_availability.md` + `analysis/traffic_data_probe.py`）

- 做了什么：Google Routes / Distance Matrix(Legacy) / Roads / TomTom Flow、Routing、Traffic Stats / HERE Traffic v7、Routing v8、Traffic Analytics / Caltrans PeMS、Traffic Census / NPMRDS / Uber Movement 的评估矩阵，全部对照官方文档；写了 Routes API 探针（`DRIVE + TRAFFIC_AWARE_OPTIMAL + BEST_GUESS`，读 `distanceMeters / duration / staticDuration / fallbackInfo`），输出标准化 JSON，key 只读环境变量，`--dry-run` 脱敏，缺 key / 403 / 429 / 超时 / 缺字段 / fallback 各有明确错误码，24 个 mock 测试。
- 结论：Phase 0 用 Google Routes（Distance Matrix 自 2025-03-01 起 Legacy，新项目不可用）；Google 只能给路段级拥堵比和交通平均速度，**没有数值段速（只有 NORMAL/SLOW/JAM 类别）、没有停车数、DRIVE 不支持过去的 departureTime（无法回放历史）**；Phase 1 做 stop-and-go 必须先拿 Isuzu GPS/CAN 遥测。费用：traffic-aware 走 Pro SKU，$10/1000，每月 5000 免费，探针几乎零成本；矩阵用 TRAFFIC_AWARE_OPTIMAL 每次 ≤ 100 元素。
- 要注意（进 EB 风险表）：Routes 内容不能显示在非 Google 地图上；条款只明确允许缓存 lat/lng 30 天和 place ID，**用 API 返回的 duration 建训练集是否合规未写明**，Phase 1 前要法务确认。
- Live smoke test 已于 2026-09-15 使用现有 key 成功执行：所需字段齐全、没有 fallback；该次请求的拥堵比为 0.895，说明 traffic-aware duration 可能短于 `staticDuration`，所以 `traffic_delay_s` 是可为负的有符号时间差，不能假设一定是延误。原始时变响应和 key 均未写入仓库。仍缺 TomTom/HERE 单价、Google DRIVE 最大未来时间和 HERE Routing v8 过去时间行为等官方信息。

## 5. 下一步建议

1. Live smoke test 已完成；仍应撤销 git 历史中泄露的旧 API key，并为后续调用创建受 API 和来源限制的新 key。
2. 向 sponsor 确认 regen、Cd、A、P_acc、μ 五个估计参数。
3. Phase 1 前决定：给物理模型加加速/怠速项再重拟合，或直接用遥测拟合；两者都需要先拿到 Isuzu 遥测。
4. Model E 修补优先级：下坡 ≥ 0 截断或分段坡度项 > 低速区（加 1/v 项或提高低速采样）> 温度 HVAC 项。
5. Review 后 commit 到 `google_maps`。
