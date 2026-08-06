# 四种两相 Stefan 模型与归纳偏置

## 先澄清本次 baseline

`results/original_baseline_40000_gpu` **不是正问题（Direct）**。它运行的是
`src/deepstefan_tf2_compat/Stefan1D_2P_inverse_III.py`，对应 **Inverse Type III**：由 200 个域内温度观测，同时恢复两相温度场 `u1,u2`、移动界面 `s(t)` 和两个常数热扩散率 `alpha_1,alpha_2`。

这里的 baseline 表示后续修改所比较的原始公开实现基准，并不表示正问题。目前四个入口均已完成 40000 步训练并通过结果完整性验证；汇总见 `BASELINE_RESULTS.md`。

README 开头列出的四点是四个关注目标，并非四个互斥算例：本次 Type III 同时涉及两相 Stefan、inverse 以及同时恢复温度、界面和扩散率。代码中真正并列的四种 1D 两相问题是 Direct、Inverse Type I、Inverse Type II、Inverse Type III。

## 四种问题的共同模型结构

| 子模型 | 输入与输出 | 结构 | 激活/初始化 | 主要归纳偏置 |
| --- | --- | --- | --- | --- |
| 温度网络 | `(x,t) -> (u1,u2)` | `[2,100,100,100,2]` | 隐层 `tanh`，线性输出，Xavier 权重、零偏置 | 两相共享三层特征表示但保留两个输出；光滑激活便于求一、二阶导数 |
| 界面网络 | `t -> s(t)` | `[1,100,100,100,1]` | 隐层 `tanh`，线性输出，Xavier 权重、零偏置 | 假设界面是单值时间函数，不允许翻卷、多值界面或显式空间依赖 |

共同归纳偏置：

1. **控制方程偏置**：两相热方程残差进入 MSE loss，通过自动微分计算 `u_t,u_x,u_xx`。
2. **界面物理偏置**：软约束 `u1(s(t),t)=u2(s(t),t)=0`、`s(0)=0.5` 和 Stefan 条件 `s_t-u2_x+2u1_x=0`。
3. **分相偏置**：整体温度按预测界面两侧用符号门控拼接 `u1,u2`；预设恰好两个相区和一条尖锐界面。
4. **平滑性偏置**：`tanh` MLP 倾向于光滑温度和界面，也使二阶 PDE 导数可计算。
5. **低维界面偏置**：独立网络只用 `t` 表示 `s(t)`，将自由边界搜索限制为一维函数学习。
6. **共享表示偏置**：`u1,u2` 是一个共享主干的双输出网络，而非两个独立网络，鼓励两相复用特征。
7. **尺度偏置**：坐标按采样统计量标准化，使输入及梯度尺度更接近。
8. **软约束与等权偏置**：主要损失项以 MSE 相加，不硬编码满足边界条件。本次 Type III 使用 `M1`，数据权重恒为 1。
9. **采样偏置**：在矩形时空域随机均匀采样，batch size 128；模型更重视采样密度高的区域。
10. **参数化偏置**：Direct、Type I、Type II 固定 `alpha_1=2,alpha_2=1`；Type III 假设二者为全域常数标量，从 `0.1,0.1` 初始化，且没有正值变换或显式上下界。

这些是模型、损失和数据表示带来的归纳偏置。Adam、学习率衰减和初始化更准确地说属于**优化偏置**，但也会影响最终解，因此一并记录。

## 四个入口各自的额外归纳偏置

| 问题 | 已知信息与 loss | 待恢复量 | 特有的归纳偏置 |
| --- | --- | --- | --- |
| Direct（正问题） | 初始两相温度、两端边界温度、两相 PDE、界面温度、`s(0)`、Stefan 条件 | `u1,u2,s` | 用初值和空间边界确定时间演化；物理系数固定；不依赖域内温度观测 |
| Inverse Type I | 初始温度、最终时刻温度、两相 PDE、界面条件、`s(0)` | `u1,u2,s` | 用时间区间两端的完整温度约束中间过程；扩散率固定；无稀疏域内传感器数据 |
| Inverse Type II | 40 个随机域内温度观测、两相 PDE、界面条件、`s(0)` | `u1,u2,s` | 假设少量内部温度与已知物理足以识别界面；扩散率固定；原实现对两个 PDE 残差使用同一批域点 |
| Inverse Type III | 200 个随机域内温度观测、两相 PDE、界面条件、`s(0)` | `u1,u2,s,alpha_1,alpha_2` | 扩散率被限制为常数；每步按当前预测界面动态分配两相残差点；参数从 0.1 初始化；本次 M1 不启用自适应数据权重 |

Type III 还提供 `M2`：依据 PDE loss 与 data loss 对温度网络权重的梯度比更新数据项权重，并以 `beta=0.9` 平滑。但本次入口设置 `method='M1'`，日志中的 `Adaptive Constant: 1.000` 始终不变，因此 M2 不是当前 baseline 的组成部分。

## 优化器与本次运行设置

- 优化器：TensorFlow 1.x 风格 `tf.train.AdamOptimizer`；**没有 L-BFGS**。
- 初始学习率：`1e-3`。
- 调度：连续指数衰减 `lr = 1e-3 * 0.9^(global_step/1000)`，`staircase=False`。
- 训练：40000 Adam steps，batch size 128，float32，seed 1234。
- 设备：WSL2 TensorFlow 2.21 compatibility mode，RTX 3060 Laptop GPU。
- 结果：`u` relative L2 `1.04e-2`，`s` relative L2 `3.05e-3`；`alpha_1=1.73885`，`alpha_2=1.19193`。

## 代码与结果证据

- 四个原始入口：`external/DeepStefan/Stefan 1D2P/Stefan1D_2P_{direct,inverse_I,inverse_II,inverse_III}.py`
- 共同模型：`external/DeepStefan/Stefan 1D2P/Stefan1D_2p_models_tf.py`
- 本次兼容入口：`src/deepstefan_tf2_compat/Stefan1D_2P_inverse_III.py`
- loss 数据：`results/original_baseline_40000_gpu/loss.csv`
- loss 图：`results/original_baseline_40000_gpu/figures/loss_curve.png`
