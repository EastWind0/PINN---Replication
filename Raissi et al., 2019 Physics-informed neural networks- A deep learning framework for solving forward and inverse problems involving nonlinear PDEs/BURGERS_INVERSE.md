# Burgers 逆问题实现与运行指南

## 正问题与逆问题

正问题已知黏性系数 `nu`，只学习解场 `u_theta(t,x)`；逆问题固定 `lambda1=1`，同时学习解场与未知黏性系数 `lambda2`：

$$u_t+\lambda_1uu_x-\lambda_2u_{xx}=0.$$

逆问题的训练信息来自两类严格分离的点：

- 带标签内部观测点 `(t_u,x_u,u_observed)` 用于 data loss；
- 无标签 LHS 配点 `(t_f,x_f)` 只用于 PDE residual loss。

内部时空观测是识别黏性的关键。只有 IC/BC 时，不同黏度可能满足相同初边值条件；内部演化和冲击展宽才包含对黏性的辨识信息。

## 正值参数化

默认采用：

```text
lambda2 = softplus(raw_lambda2) + epsilon
```

`raw_lambda2` 是注册到模型中的 `nn.Parameter`，会和网络权重一起进入 Adam 与 L-BFGS。softplus 比直接训练无约束标量安全，不会产生负黏度；相较纯指数，它在 raw 参数较大时增长更平缓，数值更稳定，同时可以从 YAML 初始值反算 raw 参数。

## 数据和损失流程

1. 独立数值求解器生成完整参考场；
2. 排除 `t=0` 与左右边界后，从内部规则网格无放回抽取 `N_u` 个观测；
3. 按 `noise_level * std(u_clean)` 添加可复现高斯噪声；
4. 独立生成 `N_f` 个 LHS 配点；
5. 网络在观测点计算 data MSE，在配点通过自动微分计算 PDE MSE；
6. 优化 `weight_data*L_data + weight_pde*L_pde`；
7. 训练后才在完整规则网格上评价解误差。

参考场不会作为 collocation point 的监督标签。

## 运行命令

使用现有环境：

```powershell
conda activate Virtual_Metrology

# 全部测试
pytest -q

# 快速闭环验证
python scripts/train_burgers_inverse.py `
  --config configs/burgers_inverse_smoke.yaml `
  --device cuda

# 正式配置（仅在确认后运行）
python scripts/train_burgers_inverse.py `
  --config configs/burgers_inverse_baseline.yaml `
  --device cuda

# 独立恢复和评估 checkpoint
python scripts/evaluate_burgers_inverse.py `
  --config outputs/burgers_inverse_baseline/config.yaml `
  --checkpoint outputs/burgers_inverse_baseline/checkpoints/final.pt `
  --device cuda
```

正式配置为 `N_u=2000`、`N_f=10000`、无噪声、`lambda2_init=0.01`、float64、Adam 10000 步及 L-BFGS 最多 1000 个接受迭代。

## 输出

每个输出目录包含：

- 实际运行的 `config.yaml`；
- Adam 结束、progress、best 和 final checkpoint；
- `training_history.csv` 与独立的 `lambda2_history.csv`；
- `metrics.json` 和规则网格 `evaluation.npz`；
- 损失曲线、lambda2 轨迹、参考/预测/误差场、时间切片和观测分布图。

指标包括 lambda2 真值、估计值、绝对/相对误差，解的 relative L2/MSE/max error，最终 data/PDE loss，以及 Adam/L-BFGS 分阶段耗时和 closure 次数。

## 噪声和观测数量实验

复制 baseline YAML，并一次只修改一个变量：

```yaml
training:
  n_u: 1000       # 或 500、2000、5000
  noise_level: 0.01
```

噪声水平是相对于所抽观测标准差的比例。不同实验必须使用不同输出目录；比较时保持 seed、网络、配点和优化器设置一致。

## 与 Raissi 原始逆问题实验的差异

- 当前第一阶段只识别 `lambda2`，固定 `lambda1=1`；原论文还展示同时识别两个系数。
- 当前参考数据由仓库内方法线求解器生成，不使用作者的 `burgers_shock.mat`。
- 当前强制 lambda2 为正；原始实现通常直接优化 PDE 系数。
- 当前使用现代 PyTorch、可恢复分块 L-BFGS；原实现使用旧版 TensorFlow 和连续 L-BFGS。
- 当前观测明确限制为内部点，以突出时空演化的可辨识性。

## 已知风险

- 参数识别依赖参考解空间离散误差，尤其是冲击附近；
- data/PDE 损失尺度不平衡可能使 lambda2 收敛慢或产生偏差；
- 噪声、观测覆盖不足以及初值猜测都会影响可辨识性；
- 分块 checkpoint 会在块之间重建 L-BFGS，不能完整保留跨块曲率历史；
- smoke 迭代极少，只验证梯度和保存流程，不代表参数识别精度。
