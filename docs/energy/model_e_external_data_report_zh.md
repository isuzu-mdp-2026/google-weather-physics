# Model E 外部数据核验简报

日期：2026-09-22。范围：公开资料核验、合成输入分布检查、现有预测回归测试；未修改 Model E 公式或系数。

## 主要结论

1. **Öko-Institut 可作真实卡车趋势参考，不能作 Isuzu 逐条验证。**[报告](https://www.oeko.de/fileadmin/oekodoc/Real-world-data-analysis-of-battery-electric-trucks.pdf)研究 19 辆 eActros。其出版页只提供 [PDF](https://www.oeko.de/publikation/real-world-data-analysis-of-energy-consumption-activity-and-charging-patterns-of-battery-electric-trucks-operating-in-germany/)；本轮未找到可下载的逐次行程 CSV。0.96 kWh/km 是筛选后 211 条、11–18 吨、19–21 °C 等条件下的均值，不是全部 807 次行程的均值。其回归表给出 R² = 0.474，正文又写 0.463；两者都表示只能粗略解释总体变化，不能视为可靠的单次预测器。报告的 807 次行程与回归用 5,431 行也是不同统计口径，缺少公开原始数据无法复核。当前后端的 Mercedes 公式使用 `k1=0.104`，报告正文写 `k1≈0.17`，因此也不能把后端实现当作这篇报告的精确复现。
2. **截图的 Figure 3-4 不适合生成 Model E 训练标签。**可从图上近似读取“净海拔差、kWh/km”两个坐标，但图中样本是约 17 吨 eActros，只有速度和温度区间，缺少每点精确距离、速度、温度及 Model E 所需的基准海拔。点有重叠，读图会增加误差；海拔差也不能代替整段坡度轨迹。把这些二维点填上猜测值扩成六维 Isuzu 样本，会制造伪精度。报告公布的坡度趋势可用作定性检查，不能转成 Isuzu 实测能耗。
3. **[Fleet DNA](https://www.nlr.gov/transportation/fleettest-fleet-dna)可检查驾驶模式。**本轮下载配送卡车和配送厢式车 CSV，并按[字段字典](https://www.nlr.gov/docs/fy14osti/62572.pdf)筛选 Class 5。卡车样本为 244 个车辆日、10 辆车；厢式车为 238 个车辆日、18 辆车，所下载样本的燃料类型均为柴油。Class 5 是车型重量等级，不是每次行程的实际载重。卡车记录日平均速度中位数 30.4 km/h，厢式车 16.5 km/h；合成训练路段的中位数为 49.8 km/h。低于 25 km/h 的比例分别是 40.6%、88.7% 和 6.0%。卡车停车密度中位数为 0.80 次/英里；合成模型没有停车输入。车辆日与路段粒度不同，且卡车样本的记录时长/实际时长比中位数仅 0.144，因此这些数值是**采样偏差线索**，不是可直接迁移的校准系数或能耗误差。详见[可复现统计](../../analysis/results/fleet_dna_input_check.json)。
4. **另有公开驾驶循环可作场景测试。**[NLR DriveCAT](https://www.nlr.gov/transportation/drive-cycle-tool)列出 Baltimore 包裹配送卡车循环（20.46 英里、平均 19.11 mph、41 次停车）及 Class 6 EV 循环（16.09 英里、平均 15.66 mph、26 次停车）。它们比 Öko 的二维图更适合检查配送速度和停车场景，但仍不是 Isuzu 逐次输入与电池 kWh 的配对验证数据。
5. **已知 Model E 故障得到固定回归样例保护。**5 km、60 km/h、6.5 吨、净下坡 200 m 时，它在标称输入域内预测 −0.999 kWh，而物理模型因非负截断给出 0 kWh。物理模型本身也是估算，0 不是实测真值；15 km/h 的示例中 Model E 比该物理模型低约 29%。[回归样例](../../tests/fixtures/model_e_regression_cases.json)锁定这些现状，供未来修补时明确审查。
6. **[Amazon Last Mile](https://registry.opendata.aws/amazon-last-mile-challenges/)可以测试路线和时间逻辑。**其 9,184 条历史路线包括站点、[实际访问顺序、历史行驶时间、时间窗及包裹级计划服务时间](https://github.com/MIT-CAVE/rc-cli/blob/main/templates/data_structures.md)。可在未来构造离线路线基准，测试停靠顺序、行程时间和时间窗处理，并评估用计划服务时间替代固定时长会怎样改变排程。当前后端没有完整的服务时间/时间窗排程接口，需要先做数据适配。Amazon 的包裹配送与 Isuzu 商业配送不同，且没有电池 kWh，因此不能用它评分能耗预测或估计 Isuzu 实际卸货时间；[AWS 示例仓库](https://github.com/aws-samples/amazon-sagemaker-amazon-routing-challenge-sol)主要提供下载、预处理和路线排序参考。

## 建议的下一步

- 若要真正验证 Isuzu，请取得同一路段的距离、时间/速度轨迹、载重、温度、海拔轨迹，以及电池侧实测 kWh。公开资料检索中尚未找到同时具备这些字段的 Isuzu N-Series EV 逐次数据。
- **先避免对外输出负能耗。**未来 API 应保证展示/返回的能耗非负，同时保留原始预测和“下坡/低可信”标记，避免把截断后的 0 解释成准确值；再评估上下坡分段或带物理约束的模型。本轮按既定范围仅测试和记录，未改预测函数。
- **只增加同一物理模型生成的 synthetic data，很难提高真车准确性。**调整 Fleet DNA 引导的采样可改善某些区间的拟合，但标签仍继承现有物理模型的遗漏。与 Donghua 一起确定交通与驾驶行为特征，例如停车密度、速度波动、加减速、怠速时长，并确认 Isuzu 遥测能否提供这些输入，再决定扩展物理模型还是用实测能耗校准。
- **用 Amazon 做未来的离线路线测试。**先把站点、实际顺序、历史行驶时间和计划服务时间映射到本项目的路线/排程输入，比较行程时间、时间窗可行性和停靠时间敏感性；明确不把这些测试称为 Model E 的能耗验证。
