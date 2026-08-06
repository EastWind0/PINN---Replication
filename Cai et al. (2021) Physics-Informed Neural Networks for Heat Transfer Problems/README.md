
你正在协助我复现以下论文：

Cai et al., 2021
Physics-Informed Neural Networks for Heat Transfer Problems
Journal of Heat Transfer, 143(6), 060801
DOI: 10.1115/1.4050542

其中我最关心的是：

1. 一维热传导 PINN；
2. 两相 Stefan 自由边界问题；
3. inverse two-phase Stefan problem；
4. 同时恢复温度场、移动界面和未知热扩散率。

重要原则：
本任务不是从零编写 PINN，而是优先检索、验证并复用已有 GitHub 公开代码。只有公开实现确实缺失的部分，才允许补充实现。

请执行以下任务。

第一步：检索代码来源
检索 GitHub、论文作者主页、论文补充材料和相关框架示例，重点寻找：

- Cai et al. 2021 的直接代码；
- Wang & Perdikaris, Deep Learning of Free Boundary and Stefan Problems 的作者代码；
- DeepXDE 中与 heat equation、inverse problem、Stefan/free-boundary 有关的示例；
- 其他明确标注复现该论文或该 Stefan 算例的公开仓库。

至少检查：

- https://github.com/lululxvi/deepxde
- DeepXDE 官方 demos/examples
- 论文作者或课题组公开仓库
- GitHub 中包含 “Stefan problem PINN”“inverse Stefan PINN”
  “free boundary PINN”“two-phase Stefan PINN”的项目

第二步：建立代码—论文对应表
输出表格：

| 仓库 | 文件路径 | 对应论文/算例 | 框架 | 是否作者代码 | 可否运行 | 许可证 |
| ---- | -------- | ------------- | ---- | ------------ | -------- | ------ |

不能因为仓库标题出现 Stefan 就认定与论文相同。必须核对：

- 控制方程；
- 精确解；
- 初始和边界条件；
- 网络数量；
- 训练数据；
- Type I/Type II 定义；
- 论文图表或误差指标。

第三步：选定基准代码
按以下优先级选择：

1. 作者原始代码；
2. 作者使用的官方框架示例；
3. 与论文公式和实验完全对应的第三方复现；
4. 相近代码，经明确修改后才能复现。

选择一个 primary baseline，必要时选择一个 secondary reference。

第四步：审计基准仓库
记录：

- 仓库 URL；
- commit hash；
- license；
- Python及依赖版本；
- TensorFlow/PyTorch/DeepXDE版本；
- 数据文件；
- 入口文件；
- 运行命令；
- 当前运行错误；
- 与论文的差异。

第五步：建立项目
不要重写算法。将公开仓库以明确方式保存到：

external/<repo_name>/

不得直接修改 external 下的原始文件。

在：
src/
experiments/
configs/

中通过复制、提取、包装或适配的方式重构。

需要保留：

- SOURCE_MANIFEST.md：代码来源、commit和license；
- PAPER_CODE_MAPPING.md：公式、图表和代码位置映射；
- BASELINE_AUDIT.md：运行情况和差异；
- requirements-lock.txt或environment.yml。

最终交付：

1. 候选仓库比较；
2. 基准代码选择依据；
3. 原始代码运行命令；
4. 已发现的问题；
5. 后续重构建议。

最先完成的 40000 步 GPU baseline 是 **Inverse Type III**，不是 Direct 正问题；随后 Direct、Inverse Type I、Inverse Type II 也已完成 40000 步 CPU baseline。结果见 [BASELINE_RESULTS.md](BASELINE_RESULTS.md)，四种问题、网络结构、优化器及其归纳偏置见 [MODEL_INDUCTIVE_BIASES.md](MODEL_INDUCTIVE_BIASES.md)。

此任务先不要从零实现 PINN，也不要大规模修改代码。
