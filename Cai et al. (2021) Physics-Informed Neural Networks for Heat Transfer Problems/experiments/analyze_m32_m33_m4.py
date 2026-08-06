from pathlib import Path
import csv
import re

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "inverse_iii_m32_m33_m4_summary"
OUT.mkdir(parents=True, exist_ok=True)

ARMS_40K = [
    ("M1", "inverse_iii_ablation_m1_softplus_40000_cpu"),
    ("M2", "inverse_iii_ablation_m2_softplus_40000_cpu"),
    ("M3", "inverse_iii_ablation_m3_softadapt_softplus_40000_cpu"),
    ("M3.2", "inverse_iii_ablation_m32_normalized_softadapt_softplus_40000_cpu"),
    ("M3.3", "inverse_iii_ablation_m33_lossweighted_softadapt_softplus_40000_cpu"),
    ("M4", "inverse_iii_ablation_m4_config_softplus_40000_cpu"),
]
ARMS_4K = [
    ("M1", "inverse_iii_config_ablation_m1_softplus_4000_cpu"),
    ("M2", "inverse_iii_config_ablation_m2_softplus_4000_cpu"),
    ("M4", "inverse_iii_config_ablation_m4_softplus_4000_cpu"),
]


def last_number(pattern, text):
    values = re.findall(pattern, text)
    return float(values[-1])


def read_arm(label, dirname, iterations):
    folder = RESULTS / dirname
    loss = np.genfromtxt(folder / "loss.csv", delimiter=",", names=True)
    params = np.genfromtxt(folder / "parameters.csv", delimiter=",", names=True)
    log = (folder / "train.log").read_text(encoding="utf-16", errors="replace")
    status = (folder / "run_status.txt").read_text(encoding="utf-8-sig", errors="replace")
    return {
        "method": label,
        "iterations": iterations,
        "alpha_1": float(params["alpha_1"][-1]),
        "alpha_2": float(params["alpha_2"][-1]),
        "temperature_relative_l2": last_number(r"Relative L2 error_u:\s*([0-9.eE+-]+)", log),
        "interface_relative_l2": last_number(r"Relative L2 error_s:\s*([0-9.eE+-]+)", log),
        "final_loss": float(loss["loss_total"][-1]),
        "elapsed_seconds": last_number(r"elapsed_seconds=([0-9.]+)", status),
    }, loss, params


rows_40k = []
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for label, dirname in ARMS_40K:
    row, loss, params = read_arm(label, dirname, 40000)
    rows_40k.append(row)
    axes[0].semilogy(loss["iteration"], loss["loss_total"], label=label)
    axes[1].plot(params["iteration"], params["alpha_1"], label=label)
    axes[2].plot(params["iteration"], params["alpha_2"], label=label)
axes[0].set(title="40k total loss", xlabel="Iteration", ylabel="Loss")
axes[1].axhline(2.0, color="black", linewidth=1, alpha=0.5)
axes[1].set(title="40k alpha1", xlabel="Iteration", ylabel="Diffusivity")
axes[2].axhline(1.0, color="black", linewidth=1, alpha=0.5)
axes[2].set(title="40k alpha2", xlabel="Iteration", ylabel="Diffusivity")
for ax in axes:
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "all_methods_40000.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for label, dirname in ARMS_40K[2:5]:
    weights = np.genfromtxt(RESULTS / dirname / "softadapt_weights.csv", delimiter=",", names=True)
    for field, short in (("weight_bcs", "bcs"), ("weight_data", "data"), ("weight_pde", "pde")):
        axes[0].plot(weights["iteration"], weights[field], label=f"{label}/{short}")
dots = np.genfromtxt(
    RESULTS / "inverse_iii_ablation_m4_config_softplus_40000_cpu" / "config_dots.csv",
    delimiter=",", names=True)
for field, short in (("dot_bcs", "bcs"), ("dot_data", "data"), ("dot_pde", "pde")):
    axes[1].semilogy(dots["iteration"], np.maximum(dots[field], 1e-30), label=short)
axes[0].set(title="SoftAdapt weights", xlabel="Iteration", ylabel="Weight")
axes[1].set(title="ConFIG objective dot products", xlabel="Iteration", ylabel="Dot product")
for ax in axes:
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "dynamic_weights_and_config_dots.png", dpi=200, bbox_inches="tight")
plt.close(fig)

rows_4k = [read_arm(label, dirname, 4000)[0] for label, dirname in ARMS_4K]
for filename, rows in (("summary_40000.csv", rows_40k), ("summary_config_4000.csv", rows_4k)):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

dot_matrix = np.column_stack([dots["dot_bcs"], dots["dot_data"], dots["dot_pde"]])
diagnostics = {
    "minimum_recorded_dot": float(np.min(dot_matrix)),
    "nonpositive_recorded_dots": int(np.sum(dot_matrix <= 0)),
    "recorded_dot_count": int(dot_matrix.size),
}
with (OUT / "config_diagnostics.txt").open("w", encoding="utf-8") as f:
    for key, value in diagnostics.items():
        f.write(f"{key}={value}\n")

for row in rows_40k + rows_4k:
    print(row)
print(diagnostics)
