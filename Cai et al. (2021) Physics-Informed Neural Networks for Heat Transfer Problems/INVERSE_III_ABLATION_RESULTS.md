# Inverse Type III：40000 步消融实验

更新日期：2026-08-07

## 公平比较设置

四个实验均使用 CPU、随机种子 1234、40000 步、batch size 128、相同的 200 个温度数据点、相同网络结构与采样器。优化器均为 Adam，学习率均为作者代码中的指数衰减：初始值 1e-3，每 1000 个 global steps 乘 0.9（非 staircase）。

新 baseline 定义为 `M1/raw`。两个消融因素为：

- 动态权重：M1（固定 data 权重 1）或 M2（PDE/data 梯度统计与 beta=0.9 平滑）；
- 扩散率参数化：raw（作者公开代码）或 softplus（依据论文“保持为正”的补充实现）。

200000 步实验已按要求停止，不进入本表。

## 结果

精确参数为 alpha1=2、alpha2=1。

| 实验 | alpha1 | alpha2 | 温度相对 L2 | 界面相对 L2 | 最终 loss | 最终 data 权重 | 耗时/s | 物理可行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| M1/raw（新 baseline） | 1.738890 | 1.192060 | 1.04e-2 | 3.05e-3 | 5.975e-5 | 1.000 | 410.411 | 是 |
| M1/softplus | 1.592408 | 1.130548 | 1.47e-2 | 8.63e-3 | 1.153e-4 | 1.000 | 393.967 | 是 |
| M2/raw | -5.290614 | 0.660688 | 5.75e-2 | 3.73e-2 | 3.693e-2 | 29.945 | 458.166 | 否 |
| M2/softplus | 1.975582 | 1.000011 | 2.13e-3 | 6.56e-4 | 2.436e-5 | 18.283 | 425.908 | 是 |

机器可读汇总位于 `results/inverse_iii_ablation_40000_summary/summary.csv`，统一曲线位于同目录的 `ablation_curves.png`。

## 消融结论

1. 只加入 softplus 而不启用 M2，在 40000 步预算下没有改善 baseline：alpha1 的绝对误差从 0.2611 增至 0.4076，温度和界面误差也变大。softplus 的梯度缩放改变了早期优化速度。
2. 只启用 M2 而保持作者公开代码的 raw 参数会失败：alpha1 变为 -5.2906。低 loss 不能替代扩散率正值这一物理约束。
3. M2 与正值约束结合后表现最好：alpha1/alpha2 分别达到 1.9756/1.0000，温度误差相对新 baseline 下降约 79.5%，界面误差下降约 78.5%。
4. 因此，当前证据支持的不是“M2 单独有效”，而是“M2 需要与论文声明但公开代码缺失的正扩散率约束共同使用”。这两个因素存在明显交互效应。

## 复现入口

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\experiments\run_inverse_iii_ablation.ps1 `
  -Method M2 -AlphaConstraint softplus -Iterations 40000
```

重新生成汇总：

```powershell
D:\Anaconda\Scripts\conda.exe run -n Virtual_Metrology python .\experiments\analyze_inverse_iii_ablation.py
```
