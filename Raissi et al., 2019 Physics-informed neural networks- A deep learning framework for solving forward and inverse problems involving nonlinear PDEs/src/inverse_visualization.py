from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .visualization import _field


def save_inverse_figures(t, x, prediction, reference, history, observations_tx,
                         lambda2_true: float, output_dir):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    _field(t, x, prediction, "Inverse PINN prediction", "u", out/"prediction.png")
    _field(t, x, reference, "Numerical reference", "u", out/"reference.png")
    _field(t, x, np.abs(prediction-reference), "Absolute error", "|error|", out/"absolute_error.png")
    fig, ax = plt.subplots(figsize=(7,4))
    for target in (0.25, 0.5, 0.75):
        i = int(np.argmin(np.abs(t-target)))
        ax.plot(x, reference[i], label=f"ref t={t[i]:.2f}")
        ax.plot(x, prediction[i], "--", label=f"PINN t={t[i]:.2f}")
    ax.set(xlabel="x", ylabel="u", title="Inverse PINN time slices"); ax.legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(out/"time_slices.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    for key in ("total", "data", "pde"):
        ax.semilogy([r["step"] for r in history], [r[key] for r in history], label=key)
    ax.set(xlabel="optimizer step / closure", ylabel="loss", title="Inverse training losses"); ax.legend()
    fig.tight_layout(); fig.savefig(out/"losses.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot([r["step"] for r in history], [r["lambda2"] for r in history], label="estimate")
    ax.axhline(lambda2_true, color="black", linestyle="--", label="true")
    ax.set(xlabel="optimizer step / closure", ylabel="lambda2", title="Viscosity identification"); ax.legend()
    fig.tight_layout(); fig.savefig(out/"lambda2_history.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    ax.scatter(observations_tx[:,1], observations_tx[:,0], s=5, alpha=.6)
    ax.set(xlabel="x", ylabel="t", title="Labeled interior observations")
    fig.tight_layout(); fig.savefig(out/"observations.png", dpi=200); plt.close(fig)
