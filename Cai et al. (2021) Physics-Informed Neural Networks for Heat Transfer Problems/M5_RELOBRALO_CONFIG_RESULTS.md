# Inverse Type III：ReLoBRaLo 与 M5 混合消融

## 结论

此前的 M2 **不是 ReLoBRaLo**。M2 沿用作者代码的梯度统计权重：以 PDE 梯度绝对值最大值与 data 梯度绝对值均值之比调整 data loss，并用 `beta=0.9` 平滑。为避免混淆，本轮先独立训练 M3.4 ReLoBRaLo，再训练 M5（ReLoBRaLo → ConFIG）。

所有比较均为同一 Inverse Type III、seed 1234、40,000 步、batch 128、Softplus 正值扩散率和 Adam；学习率均为 `1e-3 * 0.9^(step/1000)`。

| 方法 | loss/梯度策略 | alpha1 | alpha2 | u 相对 L2 | s 相对 L2 | 时间(s) |
|---|---|---:|---:|---:|---:|---:|
| M1 | 等权求和 | 1.592408 | 1.130548 | 1.47e-2 | 8.63e-3 | 393.967 |
| M2 | 作者梯度统计权重 | 1.975582 | 1.000011 | 2.13e-3 | 6.56e-4 | 425.908 |
| M3.4 | ReLoBRaLo 全程 | 1.566111 | 1.128003 | 1.56e-2 | 9.21e-3 | 413.917 |
| M4 | ConFIG 全程 | 1.940361 | 1.017906 | 2.67e-3 | 1.07e-3 | 480.240 |
| **M5** | **4k ReLoBRaLo + 36k ConFIG** | **1.918764** | **1.053263** | **2.66e-3** | **4.46e-4** | **385.105** |

M5 的界面误差是这些实验中最低的，但参数恢复仍不及 M2：`alpha1`、`alpha2` 相对误差分别约 4.06% 和 5.33%，而 M2 分别约 1.22% 和 0.001%。因此 M5 不能取代 M2 作为当前综合最佳方法；它说明短暂的 loss 平衡预热能够改善 ConFIG 的界面恢复，但对扩散率辨识存在取舍。

## 为什么切成 4,000 + 36,000

独立 M3.4 的轨迹显示 ReLoBRaLo 在约 4,000 步时权重已接近稳定（切换前记录约为 `0.9907, 0.9968, 1.0125`），但其 40k 最终表现甚至略弱于 M1。继续给第一阶段 10k 或 20k 会消耗较大预算，却没有证据表明能改善参数辨识。因此使用 10% 预算做尺度预热，将 90% 留给直接处理多目标梯度方向的 ConFIG。

切换时没有重建优化器：两个阶段共用同一个 Adam 实例、动量槽、`global_step` 与学习率曲线。第 4,000 步学习率约为 `6.56e-4`。短程双阶段测试也验证了切换时没有变量冲突。

## 方法实现

ReLoBRaLo 每步基于 boundary/interface、data、PDE 三项当前 loss 与上一步/初始 loss 的相对比值更新权重，使用 `temperature=1`、`alpha=0.999`、随机回看概率 `rho=0.999`，权重和保持为 3。独立 `RandomState(1234)` 避免随机回看改变训练采样序列。

ConFIG 阶段分别计算三项 loss 对全部可训练变量的梯度，通过归一化梯度 Gram 矩阵的伪逆构造共同方向。M5 在第 4,000 步及之后记录的三个目标方向内积均为正；最终记录为 `4.56e-3, 1.72e-3, 7.22e-3`。

Softplus 约束为 `alpha=softplus(theta)>0`，它是物理参数化，不是 loss 动态权重。

## 输出

- 正式结果：`results/inverse_iii_m5_relobralo4000_config36000_softplus_40000_cpu/`
- 独立 ReLoBRaLo：`results/inverse_iii_ablation_m34_relobralo_softplus_40000_cpu/`
- 对比图：`results/inverse_iii_m5_hybrid_summary/m5_parameters_and_loss.png`
- 阶段诊断：`results/inverse_iii_m5_hybrid_summary/m5_phase_diagnostics.png`
- 分析脚本：`experiments/analyze_m5_hybrid.py`

参考：ReLoBRaLo 原论文与作者实现；ConFIG 方法说明见官方项目文档。
