# Source manifest

审计日期：2026-08-06。`external/` 中的内容均为只读上游快照，本项目不应直接修改。

| 本地目录 | 上游 | 固定 commit | 获取方式 | 许可证 | 用途 |
| --- | --- | --- | --- | --- | --- |
| `external/DeepStefan/` | https://github.com/PredictiveIntelligenceLab/DeepStefan | `ddf7499c570d83c25a76eb20fce2b238840f4b6c` | GitHub `master.zip`，commit 由 GitHub API 核对 | **未声明**（仓库无 LICENSE） | primary baseline；Wang & Perdikaris 作者代码 |
| `external/deepxde/` | https://github.com/lululxvi/deepxde | `91bda9aafb8b1c1ea7e932c232ad4880a088f7f3` | GitHub `master.zip`，commit 由 GitHub API 核对 | LGPL-2.1 | secondary reference；heat 与 inverse diffusion 示例 |

## 许可证含义

DeepStefan 虽然公开可读，但没有许可证。依法不能把“公开仓库”等同于授权复制、修改或再发布。这里保留快照仅用于研究审计；对外分发、派生发布或商业使用前，应向作者取得许可。这个限制也是不直接改动 `external/DeepStefan` 的主要原因。

DeepXDE 的许可证文件随快照保存在 `external/deepxde/LICENSE`。任何复制到 `src/` 的实质代码都必须重新检查 LGPL-2.1 的义务；当前没有复制其代码。

## 完整性说明

当前环境没有 `git`，因此下载的是 GitHub 归档，不含 `.git` 元数据。上表 commit 是归档下载当日通过 GitHub API 的分支头核对值。若要做长期可复现归档，建议在具备 Git 的环境重新以指定 commit clone，并保存文件哈希清单。
