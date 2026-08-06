# DeepStefan Type III porting log

上游基线：`external/DeepStefan/Stefan 1D2P/`，commit `ddf7499c570d83c25a76eb20fce2b238840f4b6c`。

适配副本：`src/deepstefan_tf2_compat/`。`external/` 未修改。

## 原样运行

在旧 C 盘环境中的首次原样运行于 4.329 s 后失败，完整错误保存在 `results/original_baseline/unmodified_attempt.log`：

```text
ModuleNotFoundError: No module named 'tensorflow'
```

Anaconda 移到 D 盘后，恢复的 `Virtual_Metrology` 使用 Python 3.13.3；TensorFlow 1.15 不支持该 Python，因此不能直接安装原始依赖。

## 兼容性修改

| 文件 | 原代码 | 修改后 | 原因 | 数值影响 |
| --- | --- | --- | --- | --- |
| 两个适配文件 | `import tensorflow as tf` | `import tensorflow.compat.v1 as tf; tf.disable_v2_behavior()` | 在 TensorFlow 2.21 中保留 Session、placeholder、TF1 Adam 等图模式 API | 方程和损失不变，但 TF/oneDNN 版本差异可能产生浮点舍入差异 |
| 入口 | 无 seed | 从 `DEEPSTEFAN_SEED` 读取，设置 NumPy 与 TF seed；默认 1234 | 原仓库未固定随机性，必须记录可重复基准 | 固定了原本随机的训练点、初始化和 minibatch 序列；会改变单次轨迹，但提高复现性 |
| 入口 | `nIter=40000` 硬编码 | 从 `DEEPSTEFAN_NITER` 读取，默认仍为 40000 | 同一副本支持 smoke test | 默认论文配置不变 |
| 入口 | `seaborn`、`pandas` import | 删除两个未使用 import | 恢复环境无需安装不参与计算的依赖 | 无 |
| 模型 | `log_device_placement=True` | `False` | 避免日志包含数千行静态设备放置信息 | 仅日志变化，无数值影响 |
| 模型 | 仅内存 loss/参数列表 | 增加 iteration 与 total-loss 列表 | 保存完整监控历史 | 仅读取已计算张量，无训练影响 |
| 入口 | 不调用已存在的 `Saver` | 训练后保存 checkpoint | 满足基准交付 | 训练结束后的只读保存，无训练影响 |
| 入口 | 只打印/显示 | 保存 NPZ、CSV 和 PNG | 保存预测、训练点、参数轨迹、loss 和图像 | 训练结束后的只读计算/输出，无训练影响 |
| 入口 | checkpoint 写入当前路径 | 可由 `DEEPSTEFAN_CHECKPOINTS` 指向 ASCII 临时路径 | TensorFlow Windows C++ I/O 无法写含中文的项目路径 | 文件路径变化，无数值影响 |
| 运行环境 | oneDNN 默认打开 | `TF_ENABLE_ONEDNN_OPTS=0` | 缩小不同算子执行顺序造成的舍入差异 | 可能有极小浮点差异；通常更接近传统 TF CPU 路径 |
| 绘图 | 交互式 `plt.show()` | 运行时使用 `MPLBACKEND=Agg`，原调用保留 | 无头运行和保存图像 | 无训练影响 |

## 明确未修改

- 两相热方程与 Stefan 条件；
- 所有 loss 项及其权重；
- 温度网络 `[2,100,100,100,2]`；
- 界面网络 `[1,100,100,100,1]`；
- `tanh` 激活与 Xavier 初始化公式；
- 200 个温度观测；
- minibatch 128；
- Adam、初始学习率 `1e-3`、指数衰减参数；
- Type III 的 `method='M1'`；
- 两个扩散率的初始值 0.1；
- 论文基准的 40,000 iterations。

## Smoke test

配置：seed 1234、10 iterations、CPU、float32、TensorFlow 2.21 compat.v1。

- exit code：0；
- wall time：38.869 s；
- `error_u=7.15e-01`，`error_s=9.20e-01`（仅验证执行链路，不代表收敛）；
- artifact：`results/original_baseline/smoke_d_drive/`；
- checkpoint 因 Unicode 路径限制先写 `E:\tmp\deepstefan_smoke_d_checkpoints`，完成后复制回结果目录。

## 4,000-step shortened baseline

用户因运行时长将完整 40,000-step 配置缩短为 4,000 steps。除此以外参数不变。结果保存在 `results/original_baseline_4000/`。

- exit code：0；wall time：74.965 s；
- final recorded loss（iteration 3990）：`8.966343e-4`；
- temperature relative L2：`4.404194e-2`；
- interface relative L2：`1.931026e-2`；
- `alpha_1=1.096254`，相对真值 2 的误差为 45.19%；
- `alpha_2=1.266671`，相对真值 1 的误差为 26.67%；
- NPZ 中所有数组均为 finite；TensorFlow checkpoint 包含 49 个变量并可被读取。

这不是论文的完整训练配置。温度场和界面已形成合理近似，但扩散率仍明显未收敛，因此不能声称复现论文 Type III 的最终参数识别精度。