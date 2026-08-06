"""Plot any DeepStefan loss_components.csv file."""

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
    parser.add_argument("--title", required=True)
    args = parser.parse_args()

    data = np.genfromtxt(args.loss_csv, delimiter=",", names=True)
    fields = list(data.dtype.names[1:])
    total = sum(np.asarray(data[field]) for field in fields)
    labels = {
        "loss_boundary": "Spatial boundary",
        "loss_initial": "Initial condition",
        "loss_interface": "Interface conditions",
        "loss_temperature": "Initial + final temperature",
        "loss_data": "Temperature data",
        "loss_res": "PDE residual",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    ax.semilogy(data["iteration"], total, color="#111111", linewidth=2.0,
                label="Total")
    colors = plt.cm.tab10.colors
    for index, field in enumerate(fields):
        ax.semilogy(data["iteration"], data[field], linewidth=1.2,
                    color=colors[index % len(colors)], label=labels.get(field, field))
    ax.set_xlabel("Adam iteration")
    ax.set_ylabel("Mean-squared loss")
    ax.set_title(args.title)
    ax.grid(True, which="both", linewidth=0.5, alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(args.output, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
