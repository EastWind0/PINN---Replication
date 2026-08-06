"""Plot logged DeepStefan loss components from a baseline run."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("loss_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    data = np.genfromtxt(args.loss_csv, delimiter=",", names=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    curves = (
        ("loss_total", "Total", "#111111", 2.0),
        ("loss_bcs", "Interface / boundary", "#d62728", 1.3),
        ("loss_data", "Temperature data", "#1f77b4", 1.3),
        ("loss_res", "PDE residual", "#2ca02c", 1.3),
    )
    for field, label, color, width in curves:
        ax.semilogy(data["iteration"], data[field], label=label, color=color,
                    linewidth=width, alpha=0.9)
    ax.set_xlabel("Adam iteration")
    ax.set_ylabel("Mean-squared loss")
    ax.set_title("Inverse Type III baseline loss (40,000 steps, seed 1234)")
    ax.grid(True, which="both", linewidth=0.5, alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(args.output, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
