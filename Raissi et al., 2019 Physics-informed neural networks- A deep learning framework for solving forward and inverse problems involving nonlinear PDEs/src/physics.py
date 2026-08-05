from __future__ import annotations

import torch


def derivatives(u: torch.Tensor, points: torch.Tensor, input_order: str = "tx"):
    """Return (u_t, u_x, u_xx), each shaped (N, 1), using autograd."""
    # Keep the graph: u_xx and loss backpropagation both need these derivatives.
    # Keep the graph: u_xx and loss backpropagation both need these derivatives.
    grad = torch.autograd.grad(u, points, torch.ones_like(u), create_graph=True)[0]
    t_col, x_col = (0, 1) if input_order == "tx" else (1, 0)
    # Select time and space derivatives using the configured input columns.
    # Select time and space derivatives using the configured input columns.
    u_t, u_x = grad[:, t_col:t_col + 1], grad[:, x_col:x_col + 1]
    # Differentiate u_x once more and select only the spatial column as u_xx.
    # Differentiate u_x once more and select only the spatial column as u_xx.
    grad_x = torch.autograd.grad(u_x, points, torch.ones_like(u_x), create_graph=True)[0]
    return u_t, u_x, grad_x[:, x_col:x_col + 1]


def burgers_residual(model, points: torch.Tensor, nu: float, return_terms: bool = False):
    """Compute f = u_t + u*u_x - nu*u_xx at interior points (N, 2)."""
    # Make a differentiable copy when a caller supplies ordinary coordinates.
    # Make a differentiable copy when a caller supplies ordinary coordinates.
    if not points.requires_grad:
        points = points.detach().clone().requires_grad_(True)
    u = model(points)
    u_t, u_x, u_xx = derivatives(u, points, model.input_order)
    # Apply the exact paper sign convention: f = u_t + u*u_x - nu*u_xx.
    # Apply the exact paper sign convention: f = u_t + u*u_x - nu*u_xx.
    residual = u_t + u * u_x - nu * u_xx
    return (residual, u, u_t, u_x, u_xx) if return_terms else residual
