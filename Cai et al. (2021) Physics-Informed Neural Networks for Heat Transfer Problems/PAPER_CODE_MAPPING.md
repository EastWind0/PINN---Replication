# Paper–code mapping

## 核心结论

Cai et al. (2021) 的两相 Stefan 逆问题与 Wang & Perdikaris (2021) 的公开 `DeepStefan/Stefan 1D2P` 基准在精确解、区域、网络结构、训练点定义和 Type I/II/III 划分上相符。Cai 论文作者列表包含 Sifan Wang 和 Paris Perdikaris；目前未发现另一个由 Cai 论文作者发布、且包含该算例的独立仓库。因此用 DeepStefan 作为 Stefan 部分的 primary baseline，而不是把通用 heat demo 误认成论文代码。

## 方程和条件映射

两相区域为 `(x,t) in [0,2] x [0,1]`，界面 `s(t)=t+0.5`。温度网络一次输出两相温度，界面由独立网络输出：

- `u1(x,t) = 2(exp((t+0.5-x)/2)-1)`；
- `u2(x,t) = exp(t+0.5-x)-1`；
- `u1_t - 2 u1_xx = 0`，`u2_t - u2_xx = 0`；
- `u1(s(t),t)=u2(s(t),t)=0`；
- Stefan 通量条件在代码中由 `net_r_Nc` 实现；
- 真值热扩散率为 `alpha_1=2`、`alpha_2=1`。

| 论文问题/约束 | 代码位置 | 核对结果 |
| --- | --- | --- |
| 两相精确温度和移动界面 | `external/DeepStefan/Stefan 1D2P/Stefan1D_2P_*.py`, `u1`, `u2`, `s` | 四个入口使用同一组精确解 |
| 两个热方程 | `Stefan1D_2p_models_tf.py`, `net_r_u1u2` | direct/Type I/II 固定系数 2、1；Type III 学习系数 |
| 两相界面温度 | 同文件各模型的 `loss_bc1`, `loss_bc2`（direct 中名为 `loss_Sbc1/2`） | 两相界面温度均约束为 0 |
| Stefan 通量/界面速度条件 | 同文件 `net_r_Nc`, `loss_Nc`/`loss_SNc` | 用自动微分组合 `u1_x,u2_x,s_t` |
| 温度场网络 | 各入口 `layers_u=[2,100,100,100,2]` | 一个网络、两个输出，不是两个独立温度网络 |
| 界面网络 | 各入口 `layers_s=[1,100,100,100,1]` | 第二个独立网络，仅以 `t` 为输入 |
| 训练 | 各入口 `model.train(nIter=40000,batch_size=128)` | Adam + 指数衰减；没有 L-BFGS |
| Direct | `Stefan1D_2P_direct.py` | 初值、两端边值、PDE 和界面条件已知 |
| Inverse Type I | `Stefan1D_2P_inverse_I.py` | 给定初始与最终温度；恢复场和界面 |
| Inverse Type II | `Stefan1D_2P_inverse_II.py` | 40 个域内温度样本；恢复场和界面；扩散率固定 |
| Inverse Type III | `Stefan1D_2P_inverse_III.py` | 200 个域内温度样本；恢复场、界面及两个扩散率 |
| Type III 参数初始化 | `Stefan1D_2p_models_tf.py:843-844` | 两个扩散率均从 0.1 开始训练 |
| 误差指标 | 各入口预测段 | `u`、`s` 的 relative L2；Type III 另绘扩散率历史 |

## DeepXDE 对应关系

| DeepXDE 文件 | 能复用的内容 | 与目标算例的关键差异 |
| --- | --- | --- |
| `examples/pinn_forward/heat.py` | 1D heat PDE、Dirichlet/initial condition、Adam+L-BFGS 模板 | 单相、固定边界、单网络、无移动界面 |
| `examples/pinn_inverse/diffusion_1d_inverse.py` | 从观测恢复单个扩散系数的 `dde.Variable` 模板 | 单相、固定边界、无 Stefan 条件，只恢复一个系数 |

当前 DeepXDE `examples/` 中没有文件名或内容明确对应 Stefan/free-boundary 的官方 demo。若后续迁移到 DeepXDE，需要新增多输出温度、界面网络耦合、按预测界面分相采样和 Stefan 条件；这属于“明确修改后才能复现”，不是现成基准。

## 图表对应边界

DeepStefan 入口脚本包含温度场、界面曲线、训练点、relative L2 和（Type III）扩散率历史的绘图代码，与 Wang & Perdikaris 的相应图表/表格生成逻辑一致。Cai 论文 PDF 在本次环境中受出版站点访问校验阻挡，因此没有声称逐像素或逐图号复现 Cai 论文排版；图号对应需在取得论文 PDF 后补一次人工核对。
