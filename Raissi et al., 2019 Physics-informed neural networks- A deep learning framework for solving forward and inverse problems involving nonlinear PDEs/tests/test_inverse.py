import math
import numpy as np
import torch

from src.config import DomainConfig, ModelConfig
from src.inverse import (InverseBurgersModel, inverse_burgers_residual,
                         inverse_weighted_loss, sample_inverse_data)
from src.inverse_config import InverseTrainingConfig
from src.inverse_trainer import InverseTrainer, load_inverse_checkpoint
from src.model import PINN
from src.reference import generate_reference
from src.trainer import set_seed


def make_model():
    solution = PINN(ModelConfig(hidden_layers=2, width=8, input_order="tx"), DomainConfig()).double()
    return InverseBurgersModel(solution, 1.0, 0.01, True, "softplus", 1e-8).double()


def make_batch(seed=7, noise=0.0):
    t, x, u = generate_reference(32, 15)
    return sample_inverse_data(t, x, u, 24, 30, noise, seed,
                               torch.float64, torch.device("cpu"), "tx")


def test_inverse_residual_shape_and_gradients():
    set_seed(2); model = make_model(); batch = make_batch()
    residual = inverse_burgers_residual(model, batch["collocation_points"])
    assert residual.shape == (30, 1)
    loss = torch.mean(residual**2); loss.backward()
    assert model.raw_lambda2.grad is not None
    assert torch.isfinite(model.raw_lambda2.grad)
    assert any(p.grad is not None for p in model.solution.parameters())


def test_lambda2_positive_and_updates():
    set_seed(3); model = make_model(); batch = make_batch()
    cfg = InverseTrainingConfig(n_u=24, n_f=30, adam_steps=1, lbfgs_max_iter=0)
    before = model.lambda2.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    optimizer.zero_grad(); total, _, _ = inverse_weighted_loss(model, batch, cfg)
    total.backward(); optimizer.step()
    assert model.lambda2.item() > 0
    assert torch.isfinite(model.lambda2)
    assert not torch.equal(before, model.lambda2.detach())


def test_observations_reproducible_and_zero_noise_unchanged():
    a = make_batch(seed=11, noise=0.0); b = make_batch(seed=11, noise=0.0)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert torch.equal(a["observed_u"], a["clean_u"])
    # Observations exclude the initial line and both spatial boundaries.
    assert torch.all(a["observation_points"][:, 0] > 0)
    assert torch.all(torch.abs(a["observation_points"][:, 1]) < 1)


def test_inverse_smoke_checkpoint_roundtrip(tmp_path):
    set_seed(4); model = make_model(); batch = make_batch()
    cfg = InverseTrainingConfig(n_u=24, n_f=30, adam_steps=2,
        lbfgs_max_iter=1, log_every=1, checkpoint_every=1)
    initial = model.lambda2.item()
    trainer = InverseTrainer(model, batch, cfg, 0.01/math.pi,
                             tmp_path/"checkpoints")
    stats = trainer.train(tmp_path)
    assert stats["lbfgs_iterations"] == 1
    assert all(math.isfinite(row["total"]) for row in trainer.history)
    assert model.lambda2.item() > 0 and model.lambda2.item() != initial
    clone = make_model()
    payload = load_inverse_checkpoint(clone, tmp_path/"checkpoints"/"final.pt")
    assert payload["stage"] == "complete"
    assert torch.allclose(clone.lambda2, model.lambda2)
    probe = torch.tensor([[0.2, 0.1]], dtype=torch.float64)
    assert torch.allclose(clone(probe), model(probe))


def test_inverse_resume_skips_completed_adam(tmp_path):
    set_seed(5); model = make_model(); batch = make_batch()
    first_cfg = InverseTrainingConfig(n_u=24, n_f=30, adam_steps=1,
        lbfgs_max_iter=1, log_every=1, checkpoint_every=1)
    first = InverseTrainer(model, batch, first_cfg, 0.01/math.pi,
                           tmp_path/"first"/"checkpoints")
    first.train(tmp_path/"first")
    resumed_model = make_model()
    second_cfg = InverseTrainingConfig(n_u=24, n_f=30, adam_steps=1,
        lbfgs_max_iter=2, log_every=1, checkpoint_every=1)
    second = InverseTrainer(resumed_model, batch, second_cfg, 0.01/math.pi,
                            tmp_path/"second"/"checkpoints")
    second.resume(tmp_path/"first"/"checkpoints"/"final.pt")
    stats = second.train(tmp_path/"second")
    assert second.adam_completed == 1
    assert second.lbfgs_iterations == 2
    assert stats["adam_steps"] == 1
