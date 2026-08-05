# Raissi et al. (2019) PINN 论文复现任务书

> 本文件既是项目 README，也是交给 Codex 的执行 Prompt。请在本仓库中直接完成代码、实验与文档，不要只给出实现建议。

## 1. 项目目标

使用现代 **PyTorch** 从零复现 Raissi, Perdikaris & Karniadakis (2019) 的经典论文：

> *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations*

本阶段只复现论文中的：

- 连续时间（continuous-time）PINN；
- 一维黏性 Burgers 方程；
- 正问题（forward problem / data-driven solution）；
- 已知 PDE 参数，不进行参数反演。

最终目标不是简单“跑通一份 PINN 代码”，而是形成一个可检查、可复现、可扩展的基线项目，为后续参数化 PINN 和氧化镓晶体生长问题做准备。

## 2. Codex 的工作方式

请直接检查并修改当前仓库，持续推进到达到验收标准。工作时遵守以下原则：

1. 先检查现有目录、代码、数据与依赖，不覆盖用户已有成果。
2. 若仓库为空，按本 README 建立完整项目。
3. 分阶段实现，每完成一个阶段就运行相应测试或实验，不要一次性生成所有代码后再验证。
4. 遇到报错时先定位根因并修复，不要通过删除功能或绕过测试来制造“通过”。
5. 对论文未明确规定的工程细节，采用合理默认值，并在实验配置或文档中明确记录。
6. 固定随机种子，记录设备、dtype、超参数、训练耗时和最终指标。
7. 数学公式、代码变量和张量维度应保持一致；关键函数必须有简短 docstring 和形状说明。
8. 首先保证 CPU 可以运行；若存在 CUDA，则自动使用，但不能把 CUDA 设为硬依赖。
9. 不要调用现成 PINN 框架替代核心实现。网络、自动微分残差、采样和训练循环必须使用 PyTorch 自行实现。
10. 不要擅自扩展到整篇论文的其他方程；先完整做好 Burgers 正问题。

如存在不影响核心路线的小歧义，请采用合理假设继续执行，并记录假设；只有会显著改变实验目标或需要外部权限时才询问用户。

## 3. 数学问题

求解一维黏性 Burgers 方程：

$$
u_t + u u_x - \nu u_{xx}=0,
\qquad \nu=\frac{0.01}{\pi}.
$$

定义域：

$$
x\in[-1,1],\qquad t\in[0,1].
$$

初始条件：

$$
u(0,x)=-\sin(\pi x).
$$

Dirichlet 边界条件：

$$
u(t,-1)=u(t,1)=0.
$$

神经网络近似解记为：

$$
u_\theta(t,x).
$$

通过 PyTorch 自动微分计算：

$$
u_t,\quad u_x,\quad u_{xx},
$$

并构造 PDE 残差：

$$
f_\theta(t,x)
=u_t+u_\theta u_x-\nu u_{xx}.
$$

## 4. 损失函数

实现并分别记录以下三项损失：

$$
\mathcal L
=\lambda_{IC}\mathcal L_{IC}
+\lambda_{BC}\mathcal L_{BC}
+\lambda_f\mathcal L_f.
$$

其中：

$$
\mathcal L_{IC}
=\frac{1}{N_0}\sum_i
\left[u_\theta(0,x_i)+\sin(\pi x_i)\right]^2,
$$

$$
\mathcal L_{BC}
=\frac{1}{N_b}\sum_i
\left(u_\theta(t_i,-1)^2+u_\theta(t_i,1)^2\right),
$$

$$
\mathcal L_f
=\frac{1}{N_f}\sum_i f_\theta(t_i,x_i)^2.
$$

基线实验令三个权重均为 1。代码中保留可配置接口，以便后续进行损失权重实验。

必须分开计算初始条件、左右边界和内部配点，不能因为它们都属于训练点就混成一个含义不清的张量。

## 5. 基线实验配置

尽量对齐论文中的经典 Burgers 连续时间实验：

| 项目 | 基线设置 |
|---|---:|
| 网络输入 | `(t, x)` 或 `(x, t)`，全项目必须统一并写清 |
| 网络输出 | `u` |
| 隐藏层 | 8 层 |
| 每层宽度 | 20 |
| 激活函数 | `tanh` |
| 输入归一化 | 将时空输入线性映射到 `[-1, 1]` |
| 参数初始化 | Xavier/Glorot |
| 初始/边界观测点 | 总计约 100 个，从 IC 与两侧 BC 候选点抽样 |
| PDE 配点 | 10,000 个 |
| 配点方法 | Latin Hypercube Sampling（LHS） |
| 第一阶段优化器 | Adam |
| 第二阶段优化器 | L-BFGS |
| 默认浮点精度 | 优先 `float64` 作为论文复现基线，同时允许配置 `float32` |
| PDE 参数 | `nu = 0.01 / pi` |

注意：Adam 训练轮数、学习率、L-BFGS 的迭代上限等工程细节应写入独立配置。选择可行默认值后先做小规模 smoke test，再运行正式实验。不得为了追求与某个非官方实现完全相同而隐藏超参数。

## 6. 建议项目结构

在不与现有仓库结构冲突的前提下，建议建立：

```text
.
├── README.md
├── requirements.txt 或 pyproject.toml
├── configs/
│   ├── burgers_smoke.yaml
│   └── burgers_baseline.yaml
├── data/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── model.py
│   ├── sampling.py
│   ├── physics.py
│   ├── losses.py
│   ├── trainer.py
│   ├── reference.py
│   └── visualization.py
├── scripts/
│   ├── train_burgers.py
│   ├── evaluate_burgers.py
│   └── generate_reference.py
├── tests/
│   ├── test_model.py
│   ├── test_derivatives.py
│   ├── test_sampling.py
│   └── test_smoke_train.py
└── outputs/
    └── <experiment_name>/
        ├── config.yaml
        ├── metrics.json
        ├── training_history.csv
        ├── checkpoints/
        └── figures/
```

若采用不同结构，应保证职责同样清晰，并在 README 中更新实际结构。

## 7. 实现要求

### 7.1 神经网络

- 使用全连接 MLP：2 维输入、8 个隐藏层、每层 20 个神经元、1 维输出。
- 隐藏层使用 `tanh`。
- 对输入进行基于定义域上下界的归一化。
- 使用 Xavier 初始化，偏置初始化为 0。
- 网络前向输出形状为 `(N, 1)`。
- 明确全项目输入列的顺序，并通过测试防止 `x/t` 写反。

### 7.2 自动微分和 PDE 残差

- 使用 `torch.autograd.grad` 计算一阶与二阶导数。
- 配点输入必须正确设置 `requires_grad_(True)`。
- 计算二阶导数时保留必要的计算图。
- `burgers_residual(...)` 至少返回残差；调试时允许额外返回 `u, u_t, u_x, u_xx`。
- 不使用有限差分近似 PINN 训练所需导数。

### 7.3 采样

- 实现或使用可靠库完成二维 LHS，映射到 `[0,1] × [-1,1]`。
- 初始点位于 `t=0`，左右边界点严格位于 `x=-1` 与 `x=1`。
- 采样可由随机种子完全复现。
- 将训练点和用于绘图/评估的规则网格区分开。

### 7.4 训练

- 先用 Adam 预训练，再用 PyTorch L-BFGS 精调。
- 正确实现 L-BFGS closure：清空梯度、前向计算、反向传播并返回 loss。
- 每隔可配置步数记录总损失、IC 损失、BC 损失和 PDE 损失。
- 保存最佳或最终模型 checkpoint、完整配置、训练历史和指标。
- 训练脚本支持命令行参数指定配置文件、设备、随机种子和输出目录。
- smoke 配置必须能在 CPU 上较快完成，仅用于验证流程；baseline 配置用于正式复现。

### 7.5 参考解

优先支持读取论文作者常用的 `burgers_shock.mat` 参考数据。如果仓库中没有该文件或无法可靠获取，则实现一个独立的高精度数值参考解生成器，或明确记录所采用的可信来源。

参考解与 PINN 预测必须在相同的 `(t,x)` 网格和相同轴顺序上比较。需要专门检查 `.mat` 文件中的矩阵转置问题，不能仅凭图像“看起来正确”。

不要使用参考解作为内部配点的监督标签；参考解只能用于评估和绘图。IC 与 BC 数据仍来自解析条件。

### 7.6 指标与可视化

至少生成：

1. PINN 预测的 `u(t,x)` 时空热图；
2. 参考解时空热图；
3. 绝对误差热图；
4. 若干固定时刻（建议 `t = 0.25, 0.50, 0.75`）的 PINN 与参考解曲线对比；
5. 总损失、IC、BC、PDE 损失曲线，纵轴使用对数尺度；
6. 训练点分布图，区分 IC、BC 与内部配点。

计算全网格相对误差：

$$
\text{Relative }L_2
=\frac{\lVert u_{PINN}-u_{ref}\rVert_2}
{\lVert u_{ref}\rVert_2}.
$$

同时报告最大绝对误差和均方误差。所有图保存为高分辨率 PNG，坐标轴和 colorbar 必须有名称。

## 8. 测试要求

至少编写并运行以下测试：

1. **网络形状测试**：输入 `(N,2)`，输出必须为 `(N,1)`。
2. **解析导数测试**：对人工函数（例如 `u=t*x^2`）使用自动微分，检查 `u_t`、`u_x` 和 `u_xx` 是否与解析结果一致。
3. **残差测试**：使用一个残差已知的简单函数，验证 Burgers 残差符号和黏性项系数。
4. **采样范围测试**：检查 IC、BC、LHS 点的位置、范围、形状与复现性。
5. **smoke training 测试**：小网络、小样本、少量迭代可以完成前向、反向、Adam、L-BFGS、保存和重新加载；loss 必须为有限数。
6. **配置测试**：配置中定义域、黏性系数和输入顺序能够正确传入模型与残差函数。

若正式训练耗时较长，不要把完整 baseline 训练放入常规单元测试。

## 9. 分阶段执行计划

### 阶段 A：仓库检查与最小实现

- 检查现有文件和依赖；
- 建立项目结构与环境文件；
- 实现配置、MLP、输入归一化和基本测试；
- 运行测试。

### 阶段 B：物理残差与采样

- 实现自动微分；
- 实现 Burgers PDE 残差；
- 实现 IC、BC 和 LHS 配点采样；
- 用解析函数验证导数与残差。

### 阶段 C：训练最小闭环

- 实现三类损失；
- 实现 Adam 训练；
- 使用 smoke 配置确认 loss 可正常反向传播并下降；
- 完成 checkpoint 和训练历史保存。

### 阶段 D：加入 L-BFGS

- 实现并验证 closure；
- 完成 Adam → L-BFGS 两阶段训练；
- 检查进入 L-BFGS 前后各损失变化。

### 阶段 E：参考解、评估与正式实验

- 准备参考解；
- 实现网格评估、指标和全部图表；
- 运行 baseline；
- 保存实验配置、日志、模型、指标与图表。

### 阶段 F：复现报告与可靠性检查

- 对照论文设置和结果；
- 解释未完全一致之处；
- 至少用 3 个随机种子重复正式实验（如果计算资源允许）；
- 汇总均值、标准差、训练时间和失败情况；
- 更新本 README 的“复现结果”部分。

## 10. 验收标准

项目完成时必须同时满足：

- `pytest` 测试通过；
- smoke experiment 可通过一条明确命令运行；
- baseline experiment 可通过一条明确命令运行；
- Adam 和 L-BFGS 都被实际执行，而非只存在于代码中；
- 输出 IC、BC、PDE 与总损失的训练历史；
- 输出预测场、参考场、误差场、时间切片和损失曲线；
- 报告 relative L2、MSE、max absolute error；
- 保存运行所用完整配置和随机种子；
- README 中写明安装、训练、评估、测试和结果复现命令；
- 清楚说明参考解来源；
- 不将参考解内部标签用于 PINN 训练；
- 代码中没有静默失败、硬编码绝对路径或必须依赖某台机器的设置。

目标是尽可能接近论文报告的精度，但不能为了得到某个漂亮误差数字而数据泄漏。若误差偏高，保留真实结果，系统排查采样、输入顺序、归一化、dtype、优化器、训练步数和参考解轴顺序，并记录分析。

## 11. 必做对照与可选消融

完成基线后，至少做以下一个轻量对照：

- 仅 Adam vs. Adam + L-BFGS；或
- `float32` vs. `float64`；或
- 随机均匀采样 vs. LHS；或
- 不同配点数 `N_f` 对精度和训练时间的影响。

对照实验必须一次只改变一个主要因素，并保存各自配置。不要在基线完成前进行大规模超参数搜索。

## 12. README 最终需要补充的内容

实现结束后，在本文件中继续补充：

- 实际环境与安装方式；
- 最终目录结构；
- 测试、smoke、baseline、评估命令；
- 实际超参数；
- 参考数据来源与预处理方式；
- 结果表格与主要图片；
- 与论文结果的差异；
- 已知限制；
- 下一步迁移到 Burgers 逆问题、参数化 PINN 和氧化镓晶体生长问题的建议。

## 13. 参考资料

- 论文：<https://doi.org/10.1016/j.jcp.2018.10.045>
- 作者 PINNs 仓库：<https://github.com/maziarraissi/PINNs>
- Burgers 连续时间原始实现目录：<https://github.com/maziarraissi/PINNs/tree/master/appendix/continuous_time_inference%20%28Burgers%29>

作者代码基于旧版 TensorFlow。它用于核对实验语义和配置，不要求逐行翻译。当前项目应使用现代 PyTorch 实现，并清楚记录所有差异。

## 14. Codex 完成每轮工作后的汇报格式

每轮结束时请简洁汇报：

1. 本轮实际完成了什么；
2. 修改或新增了哪些关键文件；
3. 运行了哪些命令，结果如何；
4. 当前实验指标或观察；
5. 尚未完成的事项与下一步；
6. 如果受阻，说明具体原因和已经排除的可能性。

不要只说“代码已经准备好”；必须给出可验证的测试或运行结果。

## Burgers 逆问题扩展

本仓库现已支持从内部时空观测联合学习解场与未知黏性系数。逆问题采用 softplus 正值参数化，严格分离带标签观测和无标签 PDE 配点，并保存包含未知参数的 checkpoint。

完整数学说明、数据流、配置、命令、输出与限制见 [BURGERS_INVERSE.md](BURGERS_INVERSE.md)。快速验证命令：

```powershell
conda activate Virtual_Metrology
python scripts/train_burgers_inverse.py --config configs/burgers_inverse_smoke.yaml --device cuda
```

正式配置位于 `configs/burgers_inverse_baseline.yaml`。按照任务要求，不会未经确认自动运行正式逆问题实验。
