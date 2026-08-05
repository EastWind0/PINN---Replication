from __future__ import annotations

import torch
from torch import nn

from .config import DomainConfig, ModelConfig


class PINN(nn.Module):
    """Fully connected PINN. Input columns follow ``input_order``; output is (N, 1)."""

    def __init__(self, config: ModelConfig, domain: DomainConfig):
        super().__init__()
        # Input order controls both normalization bounds and derivative columns.
        self.input_order = config.input_order
        if self.input_order == "tx":
            lower, upper = [domain.t_min, domain.x_min], [domain.t_max, domain.x_max]
        elif self.input_order == "xt":
            lower, upper = [domain.x_min, domain.t_min], [domain.x_max, domain.t_max]
        else:
            raise ValueError("input_order must be 'tx' or 'xt'")
        self.register_buffer("lower", torch.tensor(lower))
        self.register_buffer("upper", torch.tensor(upper))
        # Build a two-input, scalar-output fully connected network.
        sizes = [2] + [config.width] * config.hidden_layers + [1]
        modules: list[nn.Module] = []
        for left, right in zip(sizes[:-2], sizes[1:-1]):
            modules.extend([nn.Linear(left, right), nn.Tanh()])
        modules.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*modules)
        # Apply the same Xavier initialization to every Linear layer.
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Evaluate points shaped (N, 2) and return u shaped (N, 1)."""
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (N, 2)")
        # Map physical coordinates to [-1, 1] before the tanh layers.
        normalized = 2.0 * (points - self.lower) / (self.upper - self.lower) - 1.0
        return self.net(normalized)
