from pathlib import Path
import csv
import re

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "inverse_iii_ablation_40000_summary"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("M1/raw (baseline)", "inverse_iii_ablation_m1_raw_40000_cpu"),
    ("M1/softplus", "inverse_iii_ablation_m1_softplus_40000_cpu"),
    ("M2/raw", "inverse_iii_ablation_m2_raw_40000_cpu"),
    ("M2/softplus", "inverse_iii_ablation_m2_softplus_40000_cpu"),
]


def last_number(pattern, text):
    matches = re.findall(pattern, text)
    return float(matches[-1]) if matches else np.nan


rows = []
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for label, dirname in ARMS:
    folder = RESULTS / dirname
    loss = np.genfromtxt(folder / "loss.csv", delimiter=",", names=True)
    params = np.genfromtxt(folder / "parameters.csv", delimiter=",", names=True)
    weights = np.genfromtxt(folder / "adaptive_weight.csv", delimiter=",", names=True)
    log = (folder / "train.log").read_text(encoding="utf-16", errors="replace")
    status = (folder / "run_status.txt").read_text(encoding="utf-8-sig", errors="replace")

    axes[0].semilogy(loss["iteration"], loss["loss_total"], label=label)
    axes[1].plot(params["iteration"], params["alpha_1"], label=f"{label}: alpha1")
    axes[1].plot(params["iteration"], params["alpha_2"], linestyle="--", label=f"{label}: alpha2")
    if label.startswith("M2"):
        axes[2].plot(weights["iteration"], weights["lambda_data"], label=label)

    a1 = float(params["alpha_1"][-1])
    a2 = float(params["alpha_2"][-1])
    rows.append({
        "arm": label,
        "iterations": 40000,
        "alpha_1": a1,
        "alpha_2": a2,
        "alpha_1_abs_error": abs(a1 - 2.0),
        "alpha_2_abs_error": abs(a2 - 1.0),
        "temperature_relative_l2": last_number(r"Relative L2 error_u:\s*([0-9.eE+-]+)", log),
        "interface_relative_l2": last_number(r"Relative L2 error_s:\s*([0-9.eE+-]+)", log),
        "final_loss": float(loss["loss_total"][-1]),
        "final_lambda_data": float(weights["lambda_data"][-1]),
        "elapsed_seconds": last_number(r"elapsed_seconds=([0-9.]+)", status),
        "physically_valid": a1 > 0 and a2 > 0,
    })

axes[0].set(title="Total loss", xlabel="Iteration", ylabel="Loss")
axes[1].axhline(2.0, color="black", linewidth=1, alpha=0.5)
axes[1].axhline(1.0, color="black", linewidth=1, alpha=0.5)
axes[1].set(title="Identified diffusivities", xlabel="Iteration", ylabel="Diffusivity")
axes[2].set(title="M2 data-loss weight", xlabel="Iteration", ylabel="lambda_data")
for ax in axes:
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "ablation_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)

with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

for row in rows:
    print(row)
