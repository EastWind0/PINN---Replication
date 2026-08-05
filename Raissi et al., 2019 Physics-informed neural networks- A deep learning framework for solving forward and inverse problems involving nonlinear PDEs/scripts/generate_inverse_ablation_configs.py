from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import yaml


# 项目根目录用于稳定解析默认输入和输出路径。
ROOT = Path(__file__).resolve().parents[1]
BASE_N_U = 2000
BASE_NOISE = 0.0
BASE_LAMBDA2_INIT = 0.01
SEEDS = (0, 1, 2)
N_U_VALUES = (100, 500, 1000, 2000)
NOISE_VALUES = (0.0, 0.01, 0.05, 0.10)
LAMBDA2_INIT_VALUES = (0.001, 0.01, 0.05)


def experiment_points():
    """生成单因素设计点；共享基准点，避免三组消融重复计算。"""
    points = {(BASE_N_U, BASE_NOISE, BASE_LAMBDA2_INIT)}
    points.update((value, BASE_NOISE, BASE_LAMBDA2_INIT) for value in N_U_VALUES)
    points.update((BASE_N_U, value, BASE_LAMBDA2_INIT) for value in NOISE_VALUES)
    points.update((BASE_N_U, BASE_NOISE, value) for value in LAMBDA2_INIT_VALUES)
    return sorted(points)


def make_name(seed: int, n_u: int, noise: float, lambda2_init: float) -> str:
    """把参数编码进目录名，使训练产物可追溯且不相互覆盖。"""
    noise_tag = f"{noise:.2f}".replace(".", "p")
    init_tag = f"{lambda2_init:g}".replace(".", "p")
    return f"inverse_ablation_nu{n_u}_noise{noise_tag}_init{init_tag}_seed{seed}"


def main() -> None:
    # 解析路径参数，默认从正式逆问题 baseline 派生配置。
    parser = argparse.ArgumentParser(description="Generate controlled inverse-ablation configs")
    parser.add_argument("--base-config", default=ROOT / "configs" / "burgers_inverse_baseline.yaml", type=Path)
    parser.add_argument("--output-dir", default=ROOT / "configs" / "inverse_ablation", type=Path)
    args = parser.parse_args()

    # 读取一次模板，并显式锁定用户指定的 10000 Adam + 1000 L-BFGS。
    base = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    base["training"]["adam_steps"] = 10000
    base["training"]["lbfgs_max_iter"] = 1000
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 为每个唯一设计点和随机种子写出一份可独立运行的 YAML。
    manifest_rows = []
    for seed in SEEDS:
        for n_u, noise, lambda2_init in experiment_points():
            config = deepcopy(base)
            name = make_name(seed, n_u, noise, lambda2_init)
            config["name"] = name
            config["seed"] = seed
            config["training"]["n_u"] = n_u
            config["training"]["noise_level"] = noise
            config["physics"]["lambda2_init"] = lambda2_init
            config_path = args.output_dir / f"{name}.yaml"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            manifest_rows.append({
                "name": name, "config": config_path.relative_to(ROOT).as_posix(),
                "seed": seed, "observation_count": n_u,
                "noise_level": noise, "initial_lambda2": lambda2_init,
            })

    # manifest 是批量运行入口和汇总脚本之间的唯一实验清单。
    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Generated {len(manifest_rows)} unique configs: {manifest_path}")


if __name__ == "__main__":
    main()
