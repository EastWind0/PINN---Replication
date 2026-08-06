# Inverse two-phase Stefan Type III — 4,000-step result

## Status

- source：DeepStefan author code at `ddf7499c570d83c25a76eb20fce2b238840f4b6c`；
- compatibility API：TensorFlow 2.21 `compat.v1`；
- environment：`D:\Anaconda\envs\Virtual_Metrology`；
- device/dtype：CPU / float32；
- seed：1234；
- iterations：4,000（用户指定的缩短配置；论文/上游默认是 40,000）；
- exit code：0；
- wall time：74.965 s。

## Metrics

| Metric | Result | Reference/interpretation |
| --- | ---: | --- |
| Temperature relative L2 | 0.04404194 | 场已明显收敛 |
| Interface relative L2 | 0.01931026 | 移动界面已明显收敛 |
| Learned `alpha_1` | 1.096254 | truth 2.0；relative error 45.19% |
| Learned `alpha_2` | 1.266671 | truth 1.0；relative error 26.67% |
| Final logged loss | 0.0008966343 | iteration 3990 的随机 minibatch loss |

## Preliminary paper comparison

结果在定性上重现了 PINN 能从稀疏温度观测恢复温度场和移动界面的行为；但未知扩散率尚未恢复到真值。由于只运行了原始 40,000 steps 的 10%，该结果不能视为复现论文的最终 Type III 数值精度。参数轨迹在 4,000 steps 仍持续变化，也支持“提前停止”而非模型定义错误这一判断。

## Artifacts

- `train.log`：完整控制台日志；
- `loss.csv`：每 10 steps 的 total/boundary/data/residual loss；
- `parameters.csv`：两个扩散率的轨迹；
- `predictions.npz`：10,000 个测试点、精确/预测温度和界面、200 个训练点；
- `checkpoints/`：TensorFlow checkpoint；
- `figures/`：训练点、温度场、移动界面和参数轨迹；
- `config.yaml`、`environment.txt`、`run_status.txt`：配置、环境与退出状态。