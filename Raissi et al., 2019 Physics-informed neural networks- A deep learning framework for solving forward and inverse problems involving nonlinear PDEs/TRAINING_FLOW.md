# Burgers PINN 训练流程综述

## 1. 训练目标

神经网络 `u_theta(t, x)` 直接近似整个时空区域中的速度场，而不是逐时间步推进。训练时不向内部配点提供数值解标签，而是要求网络同时满足初始条件、左右边界条件和 Burgers 方程：

```text
配置 → 独立采样 IC / BC / PDE 点 → MLP 预测 u
                                  ↓
解析初值误差 + 边界误差 + 自动微分 PDE 残差
                                  ↓
                      Adam 预训练 → L-BFGS 精调
                                  ↓
                 保存模型 → 独立参考解 → 指标与图表
```

全项目默认输入列顺序是 `(t, x)`，输出形状是 `(N, 1)`。方程为：

$$
u_t + u u_x - \nu u_{xx}=0,\qquad \nu=0.01/\pi.
$$

## 2. 配置与可复现性

训练入口首先读取 YAML，并构造成定义域、网络和训练三个嵌套配置。随后校验输入顺序、浮点精度、定义域和黏性系数。命令行可以覆盖设备、随机种子和输出目录；最终保存的是覆盖后的实际配置。

随机种子同时作用于 Python、NumPy 和 PyTorch。默认采用 `float64`；设备为 `auto` 时，有 CUDA 就使用 CUDA，否则使用 CPU。模型参数和所有训练点必须位于相同的 dtype 与 device。

相关代码：`src/config.py`、`src/trainer.py:set_seed`、`scripts/train_burgers.py`。

## 3. 训练点采样

四组训练点分别创建，保持物理含义清晰：

| 点集       | 坐标约束                | 监督信息         |
| ---------- | ----------------------- | ---------------- |
| IC         | `t=0`，随机采样 `x` | `u=-sin(pi*x)` |
| 左 BC      | 随机采样`t`，`x=-1` | `u=0`          |
| 右 BC      | 随机采样`t`，`x=1`  | `u=0`          |
| PDE 内部点 | 二维 LHS 后映射到物理域 | 仅要求`f=0`    |

Latin Hypercube Sampling 在每个维度的每个分层中恰好放置一个样本，比简单均匀随机采样更均匀。参考解不参与上述任何采样或训练监督。

相关代码：`src/sampling.py`。

## 4. 网络前向计算

MLP 接收 `(t, x)`，先根据定义域上下界把两列分别线性映射到 `[-1, 1]`，再经过若干 `Linear + tanh` 隐藏层，最后输出标量 `u`。baseline 使用 8 个隐藏层、每层 20 个神经元。权重用 Xavier 初始化，偏置初始化为零。

归一化不会改变物理导数的正确性：归一化操作位于网络计算图内部，PyTorch 会通过链式法则自动包含坐标缩放因子。

相关代码：`src/model.py`。

## 5. 自动微分与 PDE 残差

内部配点开启 `requires_grad` 后，流程依次为：

1. 前向计算 `u=model(points)`；
2. 对输入求梯度并按列取出 `u_t`、`u_x`；
3. 再对 `u_x` 求梯度得到 `u_xx`；
4. 构造 `f=u_t+u*u_x-nu*u_xx`。

两次 `autograd.grad` 都保留计算图，因为既需要二阶空间导数，也需要从最终残差损失继续反向传播到网络参数。这里没有使用有限差分近似 PINN 的训练导数。

相关代码：`src/physics.py`。

## 6. 损失函数

每轮前向分别计算：

$$
L_{IC}=\operatorname{MSE}(u_\theta(0,x),-\sin(\pi x)),
$$

$$
L_{BC}=\operatorname{mean}(u_\theta(t,-1)^2+u_\theta(t,1)^2),
$$

$$
L_f=\operatorname{MSE}(f_\theta(t,x),0).
$$

总损失为 `lambda_ic*L_IC + lambda_bc*L_BC + lambda_f*L_f`。baseline 三个权重都是 1，但配置接口允许后续进行权重消融或自适应加权。

相关代码：`src/losses.py`。

## 7. Adam 阶段

Adam 作为第一阶段优化器，提供相对稳定的初始搜索。每一步严格执行：

1. 清空旧梯度；
2. 重新计算三项损失和总损失；
3. 反向传播；
4. 更新参数；
5. 按 `log_every` 记录总损失、IC、BC 和 PDE 损失。

smoke 配置只跑少量步骤来验证流程；baseline 默认运行 10,000 步。

## 8. L-BFGS 阶段

Adam 结束后，使用全批量 L-BFGS 和强 Wolfe 线搜索精调。PyTorch 的 L-BFGS 需要 closure，因为线搜索会多次尝试参数并重新询问损失和梯度。每次 closure 都必须：

1. 清空梯度；
2. 完整重新前向计算；
3. 反向传播；
4. 返回总损失。

closure 调用次数可能大于用户理解的“优化步数”，所以项目单独记录 `lbfgs_closure_calls`。Adam-only 对照把 `lbfgs_max_iter` 设为零，此时不会虚假执行第二阶段。

相关代码：`src/trainer.py`。

## 9. 保存与恢复

训练过程中维护最低记录损失对应的参数副本。训练结束保存：

- `checkpoints/final.pt`：最终参数；
- `checkpoints/best.pt`：记录到的最低总损失参数；
- `training_history.csv`：四类损失和优化阶段；
- `config.yaml`：实际运行配置；
- `metrics.json`：设备、dtype、版本、耗时及误差指标。

checkpoint 加载测试会用同一输入比较保存前后的预测，防止只验证“文件存在”却没有验证内容。

## 10. 参考解与评估

训练完成后才生成独立数值参考解。当前实际入口为 `src/reference/__init__.py`，使用：

- 二阶符号感知迎风格式离散非线性对流；
- 二阶中心格式离散黏性扩散；
- 隐式 BDF 积分时间；
- 严格为零的 Dirichlet 边界。

参考数组形状固定为 `(nt, nx)`，即先时间、后空间。PINN 在完全相同的规则网格上预测，并计算 relative L2、MSE 和最大绝对误差。参考解只用于此阶段，不会发生内部标签泄漏。

## 11. 可视化与输出

一次完整训练生成：预测热图、参考热图、绝对误差热图、三个固定时刻的曲线对比、四类损失对数曲线，以及区分 IC/BC/PDE 的训练点分布图。原始预测与参考场保存在 `evaluation.npz`，便于后续重新绘图而无需重新训练。

## 12. 如何运行

使用已有 Anaconda 环境：

```powershell
conda activate Virtual_Metrology

# 单元测试
pytest -q

# 快速验证完整流程
python scripts/train_burgers.py --config configs/burgers_smoke.yaml

# 正式基线
python scripts/train_burgers.py --config configs/burgers_baseline.yaml

# Adam-only 对照
python scripts/train_burgers.py --config configs/burgers_adam_only.yaml
```

阅读代码时，建议按照 `scripts/train_burgers.py → sampling.py → model.py → physics.py → losses.py → trainer.py → reference → visualization.py` 的顺序，这与真实运行的数据流一致。
