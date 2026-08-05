from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .physics import derivatives
from .sampling import latin_hypercube


class InverseBurgersModel(nn.Module):
    """Wrap a solution network with a positive, optionally trainable viscosity."""

    def __init__(self, solution: nn.Module, lambda1: float, lambda2_init: float,
                 trainable: bool = True, parameterization: str = "softplus",
                 epsilon: float = 1e-8):
        super().__init__()
        self.solution = solution
        self.input_order = solution.input_order
        self.parameterization = parameterization
        self.epsilon = epsilon
        self.register_buffer("lambda1", torch.tensor(float(lambda1)))
        target = float(lambda2_init) - epsilon
        if parameterization == "softplus":
            raw = math.log(math.expm1(target))
        elif parameterization == "exp":
            raw = math.log(target)
        else:
            raise ValueError("parameterization must be softplus or exp")
        self.raw_lambda2 = nn.Parameter(torch.tensor(raw), requires_grad=trainable)

    @property
    def lambda2(self) -> torch.Tensor:
        """Return viscosity constrained to be strictly positive."""
        value = F.softplus(self.raw_lambda2) if self.parameterization == "softplus" else torch.exp(self.raw_lambda2)
        return value + self.epsilon

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.solution(points)


def inverse_burgers_residual(model: InverseBurgersModel, points: torch.Tensor,
                             return_terms: bool = False):
    """Compute u_t + lambda1*u*u_x - lambda2*u_xx at (N,2) points."""
    if not points.requires_grad:
        points = points.detach().clone().requires_grad_(True)
    u = model(points)
    u_t, u_x, u_xx = derivatives(u, points, model.input_order)
    residual = u_t + model.lambda1 * u * u_x - model.lambda2 * u_xx
    return (residual, u, u_t, u_x, u_xx) if return_terms else residual


def sample_inverse_data(t: np.ndarray, x: np.ndarray, reference: np.ndarray,
                        n_u: int, n_f: int, noise_level: float, seed: int,
                        dtype: torch.dtype, device: torch.device,
                        input_order: str = "tx") -> dict[str, torch.Tensor]:
    """Sample labeled interior observations and separate unlabeled LHS points."""
    rng = np.random.default_rng(seed)
    # Exclude t=0 and both x boundaries so viscosity is identified from evolution.
    tt, xx = np.meshgrid(t[1:], x[1:-1], indexing="ij")
    values = reference[1:, 1:-1]
    candidates = np.column_stack([tt.ravel(), xx.ravel()])
    labels = values.ravel()[:, None]
    if n_u > len(candidates):
        raise ValueError("n_u exceeds available interior reference points")
    chosen = rng.choice(len(candidates), size=n_u, replace=False)
    observed = labels[chosen].copy()
    if noise_level:
        observed += noise_level * observed.std() * rng.standard_normal(observed.shape)

    unit = latin_hypercube(n_f, 2, rng)
    t_f = t[0] + (t[-1] - t[0]) * unit[:, 0:1]
    x_f = x[0] + (x[-1] - x[0]) * unit[:, 1:2]
    collocation = np.hstack([t_f, x_f])
    observation_points = candidates[chosen]
    if input_order == "xt":
        collocation = collocation[:, ::-1]
        observation_points = observation_points[:, ::-1]
    convert = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    return {"observation_points": convert(observation_points),
            "observed_u": convert(observed), "clean_u": convert(labels[chosen]),
            "collocation_points": convert(collocation)}


def inverse_loss_terms(model: InverseBurgersModel, batch: dict[str, torch.Tensor]):
    prediction = model(batch["observation_points"])
    data_loss = torch.mean((prediction - batch["observed_u"]) ** 2)
    pde_loss = torch.mean(inverse_burgers_residual(model, batch["collocation_points"]) ** 2)
    return data_loss, pde_loss


def inverse_weighted_loss(model, batch, config):
    data_loss, pde_loss = inverse_loss_terms(model, batch)
    total = config.weight_data * data_loss + config.weight_pde * pde_loss
    return total, data_loss, pde_loss
