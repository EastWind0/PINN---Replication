from __future__ import annotations

import numpy as np
import torch

from .config import DomainConfig


def latin_hypercube(n: int, dimensions: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a dependency-free randomized Latin hypercube in [0, 1]^d."""
    # Draw exactly one sample from every stratum in every dimension.
    result = np.empty((n, dimensions))
    for j in range(dimensions):
        result[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return result


def sample_training_points(domain: DomainConfig, n_ic: int, n_bc_each: int, n_f: int,
                           seed: int, dtype: torch.dtype, device: torch.device,
                           input_order: str = "tx") -> dict[str, torch.Tensor]:
    """Sample separate IC, left/right BC, and LHS interior tensors."""
    # A local generator makes sampling reproducible without changing global state.
    rng = np.random.default_rng(seed)
    # Initial-condition samples vary in x while t is fixed at the initial time.
    x_ic = rng.uniform(domain.x_min, domain.x_max, (n_ic, 1))
    t_ic = np.full_like(x_ic, domain.t_min)
    # Boundary samples vary in t while x is fixed at the two endpoints.
    t_bc = rng.uniform(domain.t_min, domain.t_max, (n_bc_each, 1))
    x_left = np.full_like(t_bc, domain.x_min)
    x_right = np.full_like(t_bc, domain.x_max)
    # Map a unit-square LHS into the physical time-space domain.
    unit = latin_hypercube(n_f, 2, rng)
    t_f = domain.t_min + (domain.t_max - domain.t_min) * unit[:, 0:1]
    x_f = domain.x_min + (domain.x_max - domain.x_min) * unit[:, 1:2]

    def join(t, x):
        # Assemble columns once, then move directly to the training dtype/device.
        values = np.hstack([t, x] if input_order == "tx" else [x, t])
        return torch.as_tensor(values, dtype=dtype, device=device)

    return {"ic": join(t_ic, x_ic), "left": join(t_bc, x_left),
            "right": join(t_bc, x_right), "interior": join(t_f, x_f)}
