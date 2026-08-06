# M3.2、M3.3 与 M4 动态优化消融

更新日期：2026-08-07

## 共同设置

所有 40000 步主实验均使用相同的 Inverse Type III 双网络、softplus 正扩散率、200 个温度观测、batch size 128、seed 1234、CPU 和 Adam。学习率与 M2 完全一致：

`lr = 1e-3 * 0.9^(global_step/1000)`，`staircase=False`。

三组目标均定义为 boundary/interface loss、data loss 和 PDE residual loss。

## 方法定义

### M3.2：Normalized SoftAdapt

每 10 步计算三个 loss 的相邻变化率 `s`，先做 L1 归一化：

`s_norm = s / (sum(abs(s)) + 1e-8)`

然后用 `beta=0.1` 计算 softmax，权重总和缩放为 3。归一化的目的，是在绝对变化率已经很小时仍保留三个分量的相对变化差异。

### M3.3：Loss-weighted SoftAdapt

每 10 步计算变化率，并以最近两个记录点的平均 loss `f_i` 修正 softmax：

`w_i = 3 * f_i * exp(beta*s_i) / sum_j(f_j*exp(beta*s_j))`

`beta=0.1`。它同时考虑收敛速度和当前 loss 量级；接近最小值的分量会获得更小权重。

### M4：ConFIG

每一步分别计算三组 loss 对全部网络参数和两个底层扩散率参数的梯度。令归一化梯度构成矩阵 `G`，本实现通过 3×3 Gram 矩阵伪逆求最小范数逆梯度方向：

`g_u = normalize(G * pinv(G^T G) * 1)`

再按各原始梯度在 `g_u` 上投影之和缩放方向，并把合成梯度交给 Adam。该实现等价于官方公式的低维 Gram 形式，避免对约 4.1 万维矩阵直接求伪逆。

## 40000 步主结果

精确参数为 alpha1=2、alpha2=1。

| 方法 | alpha1 | alpha2 | 温度相对 L2 | 界面相对 L2 | 最终记录 loss | 耗时/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1/softplus | 1.592408 | 1.130548 | 1.47e-2 | 8.63e-3 | 1.153e-4 | 393.967 |
| M2/softplus | 1.975582 | 1.000011 | 2.13e-3 | 6.56e-4 | 2.436e-5 | 425.908 |
| M3/original SoftAdapt | 1.592846 | 1.131197 | 1.46e-2 | 8.54e-3 | 1.147e-4 | 317.766 |
| M3.2/Normalized | 1.592586 | 1.136233 | 1.47e-2 | 8.29e-3 | 1.171e-4 | 416.930 |
| M3.3/Loss-weighted | 1.775817 | 1.105355 | 7.35e-3 | 3.42e-3 | 5.438e-5 | 367.631 |
| M4/ConFIG | 1.940361 | 1.017906 | 2.67e-3 | 1.07e-3 | 1.638e-5 | 480.240 |

注意：不同动态方法的“总 loss”定义或权重不同，最终 loss 数值不能脱离各分量权重直接横向排序。场误差、参数误差和物理可行性是更可靠的比较指标。

## ConFIG 冲突检查

M4 每 10 步记录合成方向与 boundary/interface、data、PDE 三组原始梯度的点积：

- 记录点积总数：12000；
- 非正点积数量：0；
- 最小记录点积：2.507599e-4。

因此在全部记录点上，ConFIG 更新方向都与三组目标保持正内积，满足本实验所需的 conflict-free 判据。

## 4000 步早期收敛对照

M4 初次短测预估开销偏高，因此还建立了独立的 4000 步公平 baseline：

| 方法 | alpha1 | alpha2 | 温度相对 L2 | 界面相对 L2 | 耗时/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1/softplus | 0.670565 | 0.924282 | 9.02e-2 | 4.64e-2 | 52.220 |
| M2/softplus | 0.970428 | 1.014857 | 3.89e-2 | 3.57e-2 | 64.902 |
| M4/ConFIG | 0.753733 | 1.000407 | 5.77e-2 | 4.83e-2 | 80.888 |

在 4000 步时 M2 收敛最快；M4 的 alpha2 已非常接近 1，但 alpha1 和场误差仍落后于 M2。M4 到 40000 步后明显追近 M2。

## 结论

1. Normalized SoftAdapt 成功避免权重完全退化为 1，但没有转化为更好的参数或温度误差；单纯放大相对变化率不足以解决本问题的梯度尺度失衡。
2. Loss-weighted SoftAdapt 是三个 SoftAdapt 版本中最有效的：温度误差较 M1 降低 50%，但仍约为 M2 的 3.45 倍。
3. ConFIG 是除 M2 外表现最好的方法。其 alpha1/alpha2 和场误差接近 M2，但温度误差仍比 M2 高约 25%，界面误差高约 63%。
4. M2 在本算例上仍是综合最优；它针对 PDE/data 梯度尺度直接调整 data 权重，与 Type III 参数辨识问题更匹配。
5. ConFIG 的优势是显式消除多目标方向冲突，不依赖 SoftAdapt 的 beta；代价是计算每项 loss 的全参数梯度，40k 耗时比 M2 高约 12.8%。

## 输出文件

- 机器可读主表：`results/inverse_iii_m32_m33_m4_summary/summary_40000.csv`
- 4000 步表：`results/inverse_iii_m32_m33_m4_summary/summary_config_4000.csv`
- 主对比图：`results/inverse_iii_m32_m33_m4_summary/all_methods_40000.png`
- 动态权重与 ConFIG 点积：`results/inverse_iii_m32_m33_m4_summary/dynamic_weights_and_config_dots.png`
- ConFIG 检查：`results/inverse_iii_m32_m33_m4_summary/config_diagnostics.txt`

方法来源：[SoftAdapt 原论文](https://arxiv.org/abs/1912.12355)，[ConFIG 官方文档与论文入口](https://tum-pbs.github.io/ConFIG/)。
