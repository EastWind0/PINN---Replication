from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _field(t, x, values, title, label, path):
    # Use x horizontally and t vertically for every field plot.
    fig, ax = plt.subplots(figsize=(7, 4)); image = ax.pcolormesh(x, t, values, shading="auto")
    ax.set(xlabel="x", ylabel="t", title=title); fig.colorbar(image, ax=ax, label=label)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def save_figures(t, x, pred, ref, history, points_np, output_dir):
    # Create all acceptance figures from the same evaluation grid and history.
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    _field(t, x, pred, "PINN prediction", "u", out / "prediction.png")
    _field(t, x, ref, "Numerical reference", "u", out / "reference.png")
    _field(t, x, np.abs(pred-ref), "Absolute error", "|error|", out / "absolute_error.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    # Select the grid row nearest to each requested physical time.
    for target in (0.25, 0.5, 0.75):
        i = int(np.argmin(np.abs(t-target))); ax.plot(x, ref[i], label=f"ref t={t[i]:.2f}")
        ax.plot(x, pred[i], "--", label=f"PINN t={t[i]:.2f}")
    ax.set(xlabel="x", ylabel="u", title="Time slices"); ax.legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "time_slices.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ("total", "ic", "bc", "pde"): ax.semilogy([r["step"] for r in history], [r[key] for r in history], label=key)
    ax.set(xlabel="optimizer step / closure call", ylabel="MSE loss", title="Training losses"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "losses.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, marker, size in (("interior", ".", 2), ("ic", "o", 12), ("left", "s", 12), ("right", "s", 12)):
        p = points_np[key]; ax.scatter(p[:, 1], p[:, 0], s=size, marker=marker, label=key, alpha=.65)
    ax.set(xlabel="x", ylabel="t", title="Training points"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "training_points.png", dpi=200); plt.close(fig)
