# 实现与复现记录

项目统一采用 `(t, x)` 输入，已实现 PyTorch MLP、自动微分 Burgers 残差、可复现 LHS、分离的 IC/左右 BC/PDE 损失、Adam→L-BFGS、checkpoint、数值参考解、指标与验收图表。

使用现有环境（不要重复创建环境）：

```powershell
conda activate Virtual_Metrology
pytest -q
python scripts/train_burgers.py --config configs/burgers_smoke.yaml
python scripts/train_burgers.py --config configs/burgers_baseline.yaml
python scripts/train_burgers.py --config configs/burgers_adam_only.yaml
python scripts/evaluate_burgers.py --config outputs/burgers_baseline/config.yaml --checkpoint outputs/burgers_baseline/checkpoints/final.pt
```

正式配置为 8×20 tanh、float64、100 个 IC/BC 观测点、10,000 个 LHS 配点、Adam 10,000 步及 L-BFGS 最多 50,000 迭代。`burgers_adam_only.yaml` 是一次只移除 L-BFGS 的轻量对照。

参考解使用二阶迎风对流、中心扩散和隐式 BDF 时间积分，轴序是 `u[t_index, x_index]`，只在训练后用于评估。运行保存配置、种子、环境版本、耗时、closure 次数、损失历史、最佳/最终模型、relative L2/MSE/max error、数组和六类 PNG。

2026-08-03 在 `Virtual_Metrology`（Python 3.13.3、PyTorch 2.13.0 CPU）实测：5 tests passed；smoke 训练 3.66 秒，L-BFGS closure 6 次，最终 loss 0.374748，relative L2 0.944669。smoke 只验证流程。正式 baseline 与三个随机种子重复耗时较长，尚未伪造结果；可用 `--seed` 和 `--output-dir` 分别运行。

已知差异是参考场并非作者 MAT 文件，存在空间离散误差。下一步可把 `nu` 设为可训练参数扩展逆问题，把工艺参数加入输入扩展参数化 PINN；迁移氧化镓晶体生长前需先明确多物理方程、量纲、几何边界与观测量。
