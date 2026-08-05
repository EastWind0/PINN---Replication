from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import math
import yaml


@dataclass
class DomainConfig:
    # Physical bounds of the time-space domain.
    t_min: float = 0.0
    t_max: float = 1.0
    x_min: float = -1.0
    x_max: float = 1.0


@dataclass
class ModelConfig:
    # MLP architecture and input-column convention.
    hidden_layers: int = 8
    width: int = 20
    input_order: str = "tx"


@dataclass
class TrainingConfig:
    # Sampling sizes, optimizer settings, and loss weights.
    n_ic: int = 34
    n_bc_each: int = 33
    n_f: int = 10_000
    adam_steps: int = 10_000
    adam_lr: float = 1e-3
    lbfgs_max_iter: int = 50_000
    lbfgs_history_size: int = 50
    log_every: int = 100
    checkpoint_every: int = 1000
    lambda_ic: float = 1.0
    lambda_bc: float = 1.0
    lambda_f: float = 1.0


@dataclass
class ExperimentConfig:
    # Complete reproducible experiment configuration.
    name: str = "burgers_baseline"
    seed: int = 1234
    dtype: str = "float64"
    device: str = "auto"
    nu: float = 0.01 / math.pi
    domain: DomainConfig = field(default_factory=DomainConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation_nx: int = 256
    evaluation_nt: int = 101

    def validate(self) -> None:
        # Reject ambiguous settings before an expensive training run starts.
        if self.model.input_order not in {"tx", "xt"}:
            raise ValueError("model.input_order must be 'tx' or 'xt'")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")
        if not (self.domain.t_min < self.domain.t_max and self.domain.x_min < self.domain.x_max):
            raise ValueError("invalid domain bounds")
        if self.nu <= 0:
            raise ValueError("nu must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment configuration."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = ExperimentConfig(
        **{k: v for k, v in raw.items() if k not in {"domain", "model", "training"}},
        domain=DomainConfig(**raw.get("domain", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
    )
    # Every entry script receives the same validated configuration object.
    cfg.validate()
    return cfg


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
