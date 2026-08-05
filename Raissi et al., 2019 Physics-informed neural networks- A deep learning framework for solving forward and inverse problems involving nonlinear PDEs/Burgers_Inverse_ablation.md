# Burgers 逆问题消融实验

本实验固定网络、物理参数、配点数、损失权重和评估网格，并统一使用 Adam 10000 步 + L-BFGS 1000 步。默认控制点为 `N_u=2000`、`noise_level=0`、`lambda2_init=0.01`。

## 实验设计

采用单因素控制：观测数实验只改变 `N_u`，噪声实验只改变 `noise_level`，初值实验只改变 `lambda2_init`。每个设计点使用随机种子 0、1、2。三个实验组共享完全相同的默认控制点，因此总数是 27 个唯一训练，而不是包含 6 次重复 baseline 的 33 个训练。

| 消融变量 | 取值 | 其余变量 |
|---|---|---|
| `N_u` | 100、500、1000、2000 | noise=0，init=0.01 |
| `noise_level` | 0、0.01、0.05、0.10 | N_u=2000，init=0.01 |
| `lambda2_init` | 0.001、0.01、0.05 | N_u=2000，noise=0 |

配置清单位于 `configs/inverse_ablation/manifest.csv`，对应的 27 份 YAML 位于同一目录。

## 运行

以下命令默认仅预览，不启动训练：

```powershell
C:\Users\Eric_J\anaconda3\envs\Virtual_Metrology\python.exe scripts\run_inverse_ablation.py
```

确认后使用 GPU 正式顺序执行：

```powershell
C:\Users\Eric_J\anaconda3\envs\Virtual_Metrology\python.exe scripts\run_inverse_ablation.py --run --device cuda
```

已存在 `metrics.json` 的实验会跳过。使用 `--rerun` 可明确要求重新运行。

## 汇总

全部完成后运行：

```powershell
C:\Users\Eric_J\anaconda3\envs\Virtual_Metrology\python.exe scripts\summarize_inverse_ablation.py --strict
```

输出目录 `outputs/inverse_ablation_summary/` 包含逐次结果 CSV、三份均值与标准差 CSV，以及参数误差和参数收敛图。`--strict` 会在缺少任一实验时拒绝生成正式汇总；不带此参数可检查阶段性结果。
