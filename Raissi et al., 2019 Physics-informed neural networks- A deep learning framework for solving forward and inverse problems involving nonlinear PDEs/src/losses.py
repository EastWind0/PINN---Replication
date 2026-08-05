from __future__ import annotations

import torch
from .physics import burgers_residual


# Compute IC, BC, and PDE objectives separately so they remain diagnosable.
def loss_terms(model, points, nu: float):
    """Return distinct IC, combined two-sided BC, and PDE mean squared losses."""
    x_col = 1 if model.input_order == "tx" else 0
    target_ic = -torch.sin(torch.pi * points["ic"][:, x_col:x_col + 1])
    ic = torch.mean((model(points["ic"]) - target_ic) ** 2)
    bc = torch.mean(model(points["left"]) ** 2 + model(points["right"]) ** 2)
    pde = torch.mean(burgers_residual(model, points["interior"], nu) ** 2)
    return ic, bc, pde


# Combine the three objectives using configurable experiment weights.
def weighted_loss(model, points, cfg, nu: float):
    ic, bc, pde = loss_terms(model, points, nu)
    total = cfg.lambda_ic * ic + cfg.lambda_bc * bc + cfg.lambda_f * pde
    return total, ic, bc, pde
