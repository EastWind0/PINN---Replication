# M3：SoftAdapt 动态 loss 权重消融

更新日期：2026-08-07

## 实验定义

M3 使用原始 SoftAdapt，根据各 loss 分量的实时变化率动态分配权重。参与加权的三组分量为：

1. boundary/interface loss；
2. data loss；
3. PDE residual loss。

每 10 个训练步更新一次。令相邻记录的变化率为 `s_i=L_i(t)-L_i(t-10)`，则：

`w_i = 3 * exp(beta*s_i) / sum_j exp(beta*s_j)`

其中 `beta=0.1`，采用减去最大 logit 的数值稳定 softmax。三个权重之和固定为 3，因此初始化 `w=(1,1,1)` 与 M1 总 loss 的尺度一致。本实验使用原始变体，不使用 normalized 或 loss-weighted SoftAdapt。

除 loss 加权方法外，其余设置与 M2/softplus 一致：CPU、seed 1234、40000 步、batch size 128、200 个温度观测、相同双网络、softplus 正扩散率、Adam，以及 `lr=1e-3*0.9^(global_step/1000)` 连续指数衰减。

## 结果

| 方法 | alpha1 | alpha2 | 温度相对 L2 | 界面相对 L2 | 最终 loss | 耗时/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1/softplus | 1.592408 | 1.130548 | 1.47e-2 | 8.63e-3 | 1.153e-4 | 393.967 |
| M2/softplus | 1.975582 | 1.000011 | 2.13e-3 | 6.56e-4 | 2.436e-5 | 425.908 |
| M3/SoftAdapt/softplus | 1.592846 | 1.131197 | 1.46e-2 | 8.54e-3 | 1.147e-4 | 317.766 |

M3 最终权重为 boundary/interface `1.000002`、data `0.999998`、PDE `1.000000`。

## 结论

原始 SoftAdapt 在本算例和 `beta=0.1` 下只在早期产生较小的权重差异；当绝对 loss 变化率趋近零时，softmax 输入也趋近零，三个权重回到约 1。因此 M3 的最终结果几乎等同 M1/softplus：温度和界面误差只分别改善约 0.7% 和 1.0%，参数辨识没有实质改善。

M3 明显弱于 M2/softplus。M2 直接比较 PDE 与 data 对网络参数的梯度尺度，最终 data 权重约为 18.3；它能持续纠正梯度失衡，而本次原始 SoftAdapt 后期几乎退化为等权。

这个结论只适用于原始 SoftAdapt。normalized SoftAdapt、loss-weighted SoftAdapt或不同 beta 会构成新的消融，不能由本实验直接推断。

## 输出

- 正式结果：`results/inverse_iii_ablation_m3_softadapt_softplus_40000_cpu/`
- 对比表：`results/inverse_iii_m3_softadapt_40000_summary/summary.csv`
- M1/M2/M3 曲线：`results/inverse_iii_m3_softadapt_40000_summary/m1_m2_m3_comparison.png`
- M3 权重曲线：`results/inverse_iii_m3_softadapt_40000_summary/m3_softadapt_weights.png`
- 运行入口：`experiments/run_inverse_iii_ablation.ps1 -Method M3 -AlphaConstraint softplus -Iterations 40000`

SoftAdapt 公式与默认 `beta=0.1` 依据 Heydari、Thompson 与 Mehmood 的原始论文：<https://arxiv.org/abs/1912.12355>。
