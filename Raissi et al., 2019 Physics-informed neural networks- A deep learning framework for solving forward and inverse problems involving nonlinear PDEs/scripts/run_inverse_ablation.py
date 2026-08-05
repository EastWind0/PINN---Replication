from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


# 使用当前解释器启动子训练，确保沿用 Virtual_Metrology 环境。
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # 默认只打印命令；必须传 --run 才会启动耗时的正式实验。
    parser = argparse.ArgumentParser(description="Run inverse-ablation experiments sequentially")
    parser.add_argument("--manifest", default=ROOT / "configs" / "inverse_ablation" / "manifest.csv", type=Path)
    parser.add_argument("--outputs", default=ROOT / "outputs" / "inverse_ablation", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run", action="store_true", help="Execute commands; otherwise perform a dry run")
    parser.add_argument("--rerun", action="store_true", help="Run experiments even when metrics.json exists")
    args = parser.parse_args()

    # 逐行读取 manifest，以固定顺序执行并支持按结果文件断点续跑。
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    pending = 0
    for row in rows:
        config_path = ROOT / row["config"]
        output_dir = args.outputs / row["name"]
        metrics_path = output_dir / "metrics.json"
        if metrics_path.exists() and not args.rerun:
            print(f"SKIP completed: {row['name']}")
            continue
        command = [sys.executable, str(ROOT / "scripts" / "train_burgers_inverse.py"),
                   "--config", str(config_path), "--output-dir", str(output_dir),
                   "--device", args.device]
        # 若上次在单个实验中途退出，则从训练器定期保存的进度继续。
        progress_path = output_dir / "checkpoints" / "progress.pt"
        if progress_path.exists() and not args.rerun:
            command.extend(["--resume", str(progress_path)])
        pending += 1
        print("RUN " + subprocess.list2cmdline(command), flush=True)
        if args.run:
            # check=True 在单次失败时立即停止，防止静默产生不完整汇总。
            subprocess.run(command, cwd=ROOT, check=True)
    print(f"{'Executed' if args.run else 'Dry run:'} {pending} pending experiment(s)")


if __name__ == "__main__":
    main()
