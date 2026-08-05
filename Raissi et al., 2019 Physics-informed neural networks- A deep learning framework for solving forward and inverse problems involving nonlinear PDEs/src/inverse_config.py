from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import yaml

from .config import DomainConfig, ModelConfig


@dataclass
class InversePhysicsConfig:
    inverse: bool = True
    lambda1: float = 1.0
    lambda2_true: float = 0.01 / math.pi
    lambda2_init: float = 0.01
    lambda2_trainable: bool = True
    parameterization: str = "softplus"
    positivity_epsilon: float = 1e-8


@dataclass
class InverseTrainingConfig:
    n_u: int = 2000
    n_f: int = 10000
    noise_level: float = 0.0
    weight_data: float = 1.0
    weight_pde: float = 1.0
    adam_steps: int = 10000
    adam_lr: float = 1e-3
    lbfgs_max_iter: int = 1000
    lbfgs_history_size: int = 50
    log_every: int = 100
    checkpoint_every: int = 500


@dataclass
class InverseExperimentConfig:
    name: str = "burgers_inverse_baseline"
    task: str = "inverse"
    seed: int = 1234
    dtype: str = "float64"
    device: str = "auto"
    domain: DomainConfig = field(default_factory=DomainConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    physics: InversePhysicsConfig = field(default_factory=InversePhysicsConfig)
    training: InverseTrainingConfig = field(default_factory=InverseTrainingConfig)
    reference_nx: int = 256
    reference_nt: int = 101

    def validate(self) -> None:
        if self.task != "inverse":
            raise ValueError("inverse config requires task: inverse")
        if self.model.input_order not in {"tx", "xt"}:
            raise ValueError("input_order must be tx or xt")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")
        if self.physics.parameterization not in {"softplus", "exp"}:
            raise ValueError("parameterization must be softplus or exp")
        if self.physics.lambda2_init <= self.physics.positivity_epsilon:
            raise ValueError("lambda2_init must exceed positivity_epsilon")
        if self.training.n_u <= 0 or self.training.n_f <= 0:
            raise ValueError("n_u and n_f must be positive")
        if self.training.noise_level < 0:
            raise ValueError("noise_level must be nonnegative")

    def to_dict(self):
        return asdict(self)


def load_inverse_config(path: str | Path) -> InverseExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = InverseExperimentConfig(
        **{k: v for k, v in raw.items() if k not in {"domain", "model", "physics", "training"}},
        domain=DomainConfig(**raw.get("domain", {})),
        model=ModelConfig(**raw.get("model", {})),
        physics=InversePhysicsConfig(**raw.get("physics", {})),
        training=InverseTrainingConfig(**raw.get("training", {})),
    )
    cfg.validate()
    return cfg


def save_inverse_config(cfg: InverseExperimentConfig, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

