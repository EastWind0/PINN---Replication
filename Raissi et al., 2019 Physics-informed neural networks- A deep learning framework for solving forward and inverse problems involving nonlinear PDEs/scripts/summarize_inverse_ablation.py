from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE_N_U, BASE_NOISE, BASE_INIT = 2000, 0.0, 0.01


def read_rows(manifest: Path, outputs: Path):
    """合并配置元数据和训练 metrics，并记录尚未完成的实验。"""
    rows, missing = [], []
    with manifest.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    for entry in entries:
        metrics_path = outputs / entry["name"] / "metrics.json"
        if not metrics_path.exists():
            missing.append(entry["name"])
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append({
            **entry,
            "lambda2_estimated": metrics["lambda2_estimated"],
            "lambda2_relative_error": metrics["lambda2_relative_error"],
            "solution_relative_l2": metrics["solution_relative_l2"],
            "data_loss": metrics["final_data_loss"],
            "pde_loss": metrics["final_pde_loss"],
            "runtime_seconds": metrics["training_seconds"],
        })
    return rows, missing


def write_csv(path: Path, rows: list[dict]) -> None:
    # 使用统一列顺序写出机器可读的逐次实验表。
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def aggregate(rows: list[dict], factor: str, fixed) -> list[dict]:
    """仅筛选其他变量处于 baseline 的行，再按因子计算三种子的均值和样本标准差。"""
    groups = defaultdict(list)
    for row in rows:
        if fixed(row):
            groups[float(row[factor])].append(row)
    result = []
    metrics = ("lambda2_estimated", "lambda2_relative_error", "solution_relative_l2",
               "data_loss", "pde_loss", "runtime_seconds")
    for value, items in sorted(groups.items()):
        record = {factor: value, "seed_count": len(items)}
        for metric in metrics:
            values = np.asarray([float(item[metric]) for item in items])
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        result.append(record)
    return result


def error_plot(summary, factor, xlabel, path):
    # 误差条展示三个随机种子的均值和标准差。
    x = [row[factor] for row in summary]
    y = [row["lambda2_relative_error_mean"] for row in summary]
    std = [row["lambda2_relative_error_std"] for row in summary]
    plt.figure(figsize=(6.4, 4.2)); plt.errorbar(x, y, yerr=std, marker="o", capsize=4)
    plt.xlabel(xlabel); plt.ylabel(r"Relative error of $\lambda_2$")
    plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()


def convergence_plot(rows, outputs: Path, path: Path):
    """读取初值消融历史；用公共记录序号对齐三种子并绘制均值带。"""
    plt.figure(figsize=(7.2, 4.6))
    selected = [row for row in rows if int(row["observation_count"]) == BASE_N_U
                and float(row["noise_level"]) == BASE_NOISE]
    for init in sorted({float(row["initial_lambda2"]) for row in selected}):
        histories = []
        for row in selected:
            if float(row["initial_lambda2"]) != init:
                continue
            history_path = outputs / row["name"] / "lambda2_history.csv"
            with history_path.open(newline="", encoding="utf-8") as handle:
                values = [float(item["lambda2"]) for item in csv.DictReader(handle)]
            histories.append(values)
        length = min(map(len, histories)); matrix = np.asarray([values[:length] for values in histories])
        index = np.arange(length); mean = matrix.mean(axis=0); std = matrix.std(axis=0, ddof=1)
        plt.plot(index, mean, label=f"init={init:g}"); plt.fill_between(index, mean-std, mean+std, alpha=0.18)
    plt.axhline(0.01 / np.pi, color="black", linestyle="--", label="true")
    plt.xlabel("Logged optimization point"); plt.ylabel(r"$\lambda_2$")
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()


def main() -> None:
    # 汇总允许部分结果存在；--strict 用于正式收尾时要求 27 次全部完成。
    parser = argparse.ArgumentParser(description="Summarize inverse-ablation results")
    parser.add_argument("--manifest", default=ROOT / "configs" / "inverse_ablation" / "manifest.csv", type=Path)
    parser.add_argument("--outputs", default=ROOT / "outputs" / "inverse_ablation", type=Path)
    parser.add_argument("--summary-dir", default=ROOT / "outputs" / "inverse_ablation_summary", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(); args.summary_dir.mkdir(parents=True, exist_ok=True)
    rows, missing = read_rows(args.manifest, args.outputs)
    if args.strict and missing:
        raise SystemExit(f"Missing {len(missing)} experiments; first: {missing[0]}")
    if not rows:
        raise SystemExit("No completed experiments found")

    # 先保存完整逐次结果，再生成三个严格控制变量的统计表。
    write_csv(args.summary_dir / "all_results.csv", rows)
    nu = aggregate(rows, "observation_count", lambda r: float(r["noise_level"]) == BASE_NOISE and float(r["initial_lambda2"]) == BASE_INIT)
    noise = aggregate(rows, "noise_level", lambda r: int(r["observation_count"]) == BASE_N_U and float(r["initial_lambda2"]) == BASE_INIT)
    init = aggregate(rows, "initial_lambda2", lambda r: int(r["observation_count"]) == BASE_N_U and float(r["noise_level"]) == BASE_NOISE)
    write_csv(args.summary_dir / "by_observation_count.csv", nu)
    write_csv(args.summary_dir / "by_noise_level.csv", noise)
    write_csv(args.summary_dir / "by_initial_lambda2.csv", init)

    # 绘制任务要求的两张参数误差曲线和一张参数收敛曲线。
    if nu: error_plot(nu, "observation_count", "Observation count", args.summary_dir / "error_vs_observation_count.png")
    if noise: error_plot(noise, "noise_level", "Noise level", args.summary_dir / "error_vs_noise_level.png")
    if init: convergence_plot(rows, args.outputs, args.summary_dir / "lambda2_convergence_by_initial_value.png")
    (args.summary_dir / "missing_experiments.txt").write_text("\n".join(missing), encoding="utf-8")
    print(f"Summarized {len(rows)} runs; {len(missing)} missing: {args.summary_dir}")


if __name__ == "__main__":
    main()
