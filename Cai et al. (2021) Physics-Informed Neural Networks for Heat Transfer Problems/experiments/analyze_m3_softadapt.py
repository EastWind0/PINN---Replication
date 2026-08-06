from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "inverse_iii_m3_softadapt_40000_summary"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("M1/softplus", "inverse_iii_ablation_m1_softplus_40000_cpu", 0.0147, 0.00863, 393.967),
    ("M2/softplus", "inverse_iii_ablation_m2_softplus_40000_cpu", 0.00213, 0.000656, 425.908),
    ("M3/SoftAdapt/softplus", "inverse_iii_ablation_m3_softadapt_softplus_40000_cpu", 0.0146, 0.00854, 317.766),
]

rows = []
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for label, dirname, error_u, error_s, elapsed in ARMS:
    folder = RESULTS / dirname
    loss = np.genfromtxt(folder / "loss.csv", delimiter=",", names=True)
    params = np.genfromtxt(folder / "parameters.csv", delimiter=",", names=True)
    axes[0].semilogy(loss["iteration"], loss["loss_total"], label=label)
    axes[1].plot(params["iteration"], params["alpha_1"], label=label)
    axes[2].plot(params["iteration"], params["alpha_2"], label=label)
    rows.append({
        "arm": label,
        "alpha_1": float(params["alpha_1"][-1]),
        "alpha_2": float(params["alpha_2"][-1]),
        "temperature_relative_l2": error_u,
        "interface_relative_l2": error_s,
        "final_loss": float(loss["loss_total"][-1]),
        "elapsed_seconds": elapsed,
    })

axes[0].set(title="Total loss", xlabel="Iteration", ylabel="Loss")
axes[1].axhline(2.0, color="black", linewidth=1, alpha=0.5)
axes[1].set(title="alpha1", xlabel="Iteration", ylabel="Diffusivity")
axes[2].axhline(1.0, color="black", linewidth=1, alpha=0.5)
axes[2].set(title="alpha2", xlabel="Iteration", ylabel="Diffusivity")
for ax in axes:
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "m1_m2_m3_comparison.png", dpi=200, bbox_inches="tight")
plt.close(fig)

weights = np.genfromtxt(
    RESULTS / ARMS[-1][1] / "softadapt_weights.csv", delimiter=",", names=True)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(weights["iteration"], weights["weight_bcs"], label="boundary/interface")
ax.plot(weights["iteration"], weights["weight_data"], label="data")
ax.plot(weights["iteration"], weights["weight_pde"], label="PDE")
ax.set(title="M3 SoftAdapt weights", xlabel="Iteration", ylabel="Weight")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "m3_softadapt_weights.png", dpi=200, bbox_inches="tight")
plt.close(fig)

with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

for row in rows:
    print(row)
