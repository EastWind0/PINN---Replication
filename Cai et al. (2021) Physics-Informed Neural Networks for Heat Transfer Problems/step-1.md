
继续复现 Cai et al. 2021 的热传导与 Stefan PINN。

请先阅读项目中的：

- SOURCE_MANIFEST.md
- PAPER_CODE_MAPPING.md
- BASELINE_AUDIT.md
- external/ 下已经获取的公开代码

核心要求：
基于已经选定的 GitHub 公开实现完成原始基准复现。不要从零写一套新的 PINN。

任务目标：
在尽量不改变原始算法的情况下，让公开代码在当前环境中运行，并保存一份“尽可能忠于原实现”的基准结果。

工作顺序：

1. 确认原始入口文件、依赖和数据文件。
2. 创建隔离环境配置。
3. 先原样运行，完整记录：
   - 命令；
   - 环境；
   - seed；
   - 错误信息；
   - 运行时间；
   - CPU/GPU和dtype。
4. 如果原代码因为版本过旧不能运行，只允许做最小兼容性修复，例如：
   - TensorFlow 1.x API兼容；
   - DeepXDE API变更；
   - NumPy弃用接口；
   - 文件路径；
   - matplotlib后端；
   - CUDA不可用时的CPU fallback。
5. 每项修改必须记录在 PORTING_LOG.md 中：
   - 原代码；
   - 修改后代码；
   - 修改原因；
   - 是否可能改变数值结果。
6. 不得在此阶段改变：
   - 方程；
   - 损失定义；
   - 网络层数；
   - 激活函数；
   - 训练点数量；
   - 优化器；
     -论文给出的参数。
7. 运行最小 smoke test，再运行论文基准配置。
8. 保存：
   - loss history；
   - checkpoint；
     -预测结果；
     -训练点；
     -参数轨迹；
     -图像；
     -完整控制台日志。

输出目录建议：

results/original_baseline/
├── config.yaml
├── environment.txt
├── train.log
├── loss.csv
├── predictions.npz
├── checkpoints/
└── figures/

完成条件：

- 原始公开代码能够运行；
- 所有兼容性修改可追踪；
- 能区分“原仓库已有功能”和“本次补充内容”；
- 给出与论文结果是否一致的初步判断。

如果公开代码缺少必要文件，不要偷偷重写；先在报告中说明缺失内容，再做最小补充。
