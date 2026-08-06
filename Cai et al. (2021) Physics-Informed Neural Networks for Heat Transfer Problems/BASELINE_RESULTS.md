# 1D 两相 Stefan baseline 结果

所有实验均使用 seed 1234、float32、40000 个 Adam step 和 batch size 128。网络、PDE、loss 与公开实现一致；兼容副本只增加 TF2 compatibility、可配置运行参数和结果保存。

## 完整训练结果

| 问题 | 设备 | 耗时 | 最终记录 loss | `u` relative L2 | `s` relative L2 | checkpoint |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Direct | CPU | 206.531 s | 4.079e-6 | 6.12e-4 | 2.60e-4 | 43 variables，可读 |
| Inverse Type I | CPU | 196.377 s | 1.107e-6 | 2.59e-3 | 1.08e-3 | 43 variables，可读 |
| Inverse Type II | CPU | 181.350 s | 2.673e-6 | 2.33e-3 | 2.04e-4 | 43 variables，可读 |
| Inverse Type III | GPU | 2404 s | 5.974e-5 | 1.04e-2 | 3.05e-3 | 49 variables，可读 |

Type III 还恢复了 `alpha_1=1.73885`、`alpha_2=1.19193`。前三个模型固定使用真值 `alpha_1=2,alpha_2=1`，因此不应比较扩散率识别误差。

“最终记录 loss”是第 39990 步（原代码每 10 步记录一次）各已记录分量之和。全部预测 NPZ 均通过有限值检查。

## CPU/GPU 设备基准

在相同 seed、相同代码与相同 Adam 优化器下，各跑 200 步；去掉首次图构建记录后，以训练日志中每 10 步耗时的中位数计算：

| 问题 | CPU | RTX 3060 GPU | GPU/CPU 耗时 |
| --- | ---: | ---: | ---: |
| Direct | 4 ms/step | 55 ms/step | 13.75x |
| Inverse Type I | 4 ms/step | 53 ms/step | 13.25x |
| Inverse Type II | 4 ms/step | 50 ms/step | 12.50x |

这些 MLP 和 batch 很小，GPU kernel 调度开销超过并行收益。因此前三个完整 baseline 选择 CPU。Type III 的 GPU 结果已经完成且有效，没有为了设备统一而重复训练。

## 优化器

四个模型完全相同：`tf.train.AdamOptimizer`，初始学习率 `1e-3`，连续指数衰减 `0.9^(step/1000)`，无 L-BFGS。设备基准没有更换优化器。

## 结果目录

- `results/direct_baseline_40000_cpu/`
- `results/inverse_i_baseline_40000_cpu/`
- `results/inverse_ii_baseline_40000_cpu/`
- `results/original_baseline_40000_gpu/`（Inverse Type III）
- `results/device_benchmark/`（200 步 CPU/GPU 对照）

前三个结果目录均包含 `train.log`、`tensorflow_stderr.log`、`run_status.txt`、`loss_components.csv`、`predictions.npz`、`checkpoints/` 和 `figures/loss_curve.png`。

## 兼容层发现

原始 Direct 模型创建了 `loss_Scs_log`，但训练循环没有向其中追加值。兼容副本补充了该项的只读日志记录，以便输出完整 loss curve；optimizer、总 loss 和反向传播均未改变。`external/DeepStefan` 保持未修改。
