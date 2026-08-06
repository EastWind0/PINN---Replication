# Baseline audit

## 候选仓库比较

| 仓库 | 文件路径 | 对应论文/算例 | 框架 | 是否作者代码 | 可否运行 | 许可证 |
| --- | --- | --- | --- | --- | --- | --- |
| PredictiveIntelligenceLab/DeepStefan | `Stefan 1D2P/Stefan1D_2P_{direct,inverse_I,inverse_II,inverse_III}.py`；`Stefan1D_2p_models_tf.py` | Wang & Perdikaris 全套 1D 两相 Stefan；亦与 Cai 的 Stefan 核心需求相符 | TensorFlow 1.x | 是（Wang/Perdikaris） | 当前环境不能运行；见下文 | 未声明 |
| lululxvi/deepxde | `examples/pinn_forward/heat.py` | 通用一维热方程 | DeepXDE，多后端 | 官方框架代码，但非 Cai 作者代码 | 理论可运行；未安装 Python | LGPL-2.1 |
| lululxvi/deepxde | `examples/pinn_inverse/diffusion_1d_inverse.py` | 单相逆扩散系数 | DeepXDE，多后端 | 官方框架代码，但非 Cai 作者代码 | 理论可运行；未安装 Python | LGPL-2.1 |
| nkusla/heat-transfer-pinn | notebook/仓库整体 | 引用 Cai 的一般热传播演示 | PyTorch/Jupyter（仓库说明） | 否 | 未下载、未执行；与 Stefan 不对应 | MIT |

检索还覆盖了 GitHub 关键词 “Stefan problem PINN”, “inverse Stefan PINN”, “free boundary PINN”, “two-phase Stefan PINN” 以及论文作者/课题组线索。未发现优先级高于 DeepStefan 的、具有相同 Type I/II/III 定义和精确解的第三方复现。仅标题含 Stefan、但方程或逆问题定义不同的项目未列为候选基准。

## 基准选择

**Primary baseline：** `external/DeepStefan`，commit `ddf7499c570d83c25a76eb20fce2b238840f4b6c`。

理由：这是 Wang & Perdikaris 论文明确指向的作者仓库；其 1D2P Type III 同时恢复温度、移动界面与两个未知热扩散率，和当前任务完全重合。缺点是无许可证、无依赖清单、使用 TensorFlow 1.x、文档几乎为空。

**Secondary reference：** `external/deepxde`，commit `91bda9aafb8b1c1ea7e932c232ad4880a088f7f3`。

理由：提供维护中的 1D heat 与 inverse diffusion 官方模板，适合作为未来重构的 API/训练参考，但不包含 Stefan 实现，不能冒充原论文复现。

## DeepStefan 运行审计

- 上游 URL：https://github.com/PredictiveIntelligenceLab/DeepStefan
- commit：`ddf7499c570d83c25a76eb20fce2b238840f4b6c`
- license：仓库未声明；再发布风险高。
- 入口：`Stefan 1D2P/Stefan1D_2P_inverse_III.py`（重点）；其余三个入口用于 direct/Type I/Type II。
- 数据：无外部数据文件。入口以解析解随机生成 40 或 200 个观测点。
- 训练：40,000 Adam iterations，batch size 128；温度网络 `[2,100,100,100,2]`，界面网络 `[1,100,100,100,1]`。
- 依赖：代码导入 TensorFlow、NumPy、SciPy、Matplotlib、Seaborn、Pandas；上游未固定版本。
- API 年代：`tf.Session`, `tf.placeholder`, `tf.train.AdamOptimizer` 表明需 TensorFlow 1.x，或经过显式 `tensorflow.compat.v1` 适配。

建议的原始运行命令（Windows PowerShell）：

```powershell
conda env create -f environment.yml
conda activate deepstefan-tf1
Set-Location 'external/DeepStefan/Stefan 1D2P'
python .\Stefan1D_2P_inverse_III.py
```

同等的 pip 环境可使用 `requirements-lock.txt`，但这些版本是兼容性建议，不是作者提供的锁文件。

## 当前运行结果和错误

本机没有可发现的 `python`、`py`、`conda`、`pip` 或 `git` 命令，因此没有启动训练。当前首个实际阻塞是：

```text
python : The term 'python' is not recognized ...
```

这不能证明代码数值上可复现；表格中的“可否运行”只区分静态可运行候选与已实机验证。安装环境后预计还需处理：

1. TensorFlow 1.15 只支持较老 Python/CUDA 组合；Windows 原生 GPU 环境尤其脆弱。
2. 入口脚本会调用 `plt.show()`，无头环境可能阻塞。
3. 未设置 NumPy/TensorFlow 随机种子，结果不可严格重复。
4. 模型配置启用 `log_device_placement=True`，输出会很嘈杂。
5. 无 checkpoint/CLI/config；运行参数硬编码。
6. Type III 的 `method='M1'` 默认不启用文件中存在的 adaptive learning-rate 变体。

## 与 Cai 论文复现目标的差异

- DeepStefan 是 Wang & Perdikaris 的作者仓库，不是以 Cai 论文标题发布的独立配套仓库；但 Cai 论文的 Stefan 部分作者和算例有直接重合。
- 仓库覆盖 Stefan benchmark，不覆盖 Cai 论文中所有工业热传递案例。
- 当前快照没有论文图表原始数据、预训练权重、运行日志和环境文件。
- 代码变量名把界面通量条件称为 `Nc`/“Neumann Condition”；映射应以实际残差公式为准，不能只依赖命名。
- 论文中的表格数值需重新训练统计；脚本只打印单次 relative L2，没有复现实验均值/方差的驱动器。

## 后续重构建议（尚未实施）

1. 先在隔离的 Python 3.7/TensorFlow 1.15 CPU 环境运行上游 Type III，并保存完整 stdout、耗时、硬件和误差。
2. 获得作者对 DeepStefan 的许可；在此之前不对外发布衍生代码。
3. 在 `src/` 复制最小必要逻辑，用 `tensorflow.compat.v1.disable_v2_behavior()` 做机械兼容适配；保留逐段来源注释。
4. 将区域、样本数、网络、迭代数、随机种子和 M1/M2 写入 `configs/`，入口放到 `experiments/`。
5. 加入固定种子、非交互式绘图、CSV/JSON 指标和 checkpoint，再核对论文表格。
6. 最后才考虑 DeepXDE 迁移；先写等价性测试，逐项比较 PDE、界面温度、Stefan 通量和 Type III 参数恢复。
