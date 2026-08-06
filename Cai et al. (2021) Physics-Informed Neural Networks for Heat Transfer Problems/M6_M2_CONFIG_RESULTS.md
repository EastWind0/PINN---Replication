# M6：M2 → ConFIG 两阶段消融

## 设置

M6 在 Inverse Type III 上使用 40,000 步、seed 1234、batch 128、Softplus 正值约束和同一 Adam 优化器：

- 0–19,999：M2 梯度统计动态 data-loss 权重；
- 20,000–39,999：ConFIG 三目标共同下降方向；
- 学习率始终为 `1e-3 * 0.9^(global_step/1000)`；切换时不重置 Adam 动量或全局步数。

选择 20k/20k 是因为现有 M2 在 4k 时仅达到 `alpha1=0.9704`，在 20k 已达到 `alpha1=1.9179, alpha2=1.0257`；M2 的参数辨识改善贯穿前半程，不适合像 M5 的 ReLoBRaLo 那样只保留 4k。

## 结果

| 方法 | alpha1 | alpha2 | u 相对 L2 | s 相对 L2 | 时间(s) |
|---|---:|---:|---:|---:|---:|
| M2 全程 | 1.975582 | 1.000011 | **2.13e-3** | **6.56e-4** | 425.908 |
| M4 ConFIG 全程 | 1.940361 | 1.017906 | 2.67e-3 | 1.07e-3 | 480.240 |
| M5 ReLoBRaLo→ConFIG | 1.918764 | 1.053263 | 2.66e-3 | 4.46e-4 | 385.105 |
| **M6 M2→ConFIG** | **1.967189** | **1.003647** | **2.42e-3** | **8.53e-4** | **376.962** |

M6 的扩散率相对误差约为 `alpha1: 1.64%`、`alpha2: 0.365%`。它优于纯 ConFIG 和 M5 的参数识别，但仍略逊于全程 M2；温度和界面误差也没有超过 M2。因此当前综合最佳仍是 M2，而 M6 是速度更快、参数精度接近 M2 的折中方案。

切换前（19,990 步）参数为 `1.917928, 1.025747`；ConFIG 后半程将其推进至 `1.967189, 1.003647`。ConFIG 阶段记录 2,000 组三目标内积，最小值 `1.8749e-4`，非正值为 0，说明共同方向构造正常。

## 输出

- 正式结果：`results/inverse_iii_m6_m2_20000_config20000_softplus_40000_cpu/`
- 参数与 loss：`results/inverse_iii_m6_m2_config_summary/m6_parameters_and_loss.png`
- 阶段诊断：`results/inverse_iii_m6_m2_config_summary/m6_phase_diagnostics.png`
- 分析脚本：`experiments/analyze_m6_m2_config.py`
