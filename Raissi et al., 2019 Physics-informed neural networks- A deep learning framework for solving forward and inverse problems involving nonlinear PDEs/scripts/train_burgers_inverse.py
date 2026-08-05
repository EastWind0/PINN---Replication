from __future__ import annotations

import argparse, json, platform, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.inverse import InverseBurgersModel, inverse_loss_terms, sample_inverse_data
from src.inverse_config import load_inverse_config, save_inverse_config
from src.inverse_trainer import InverseTrainer
from src.inverse_visualization import save_inverse_figures
from src.model import PINN
from src.reference import generate_reference
from src.trainer import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True); parser.add_argument("--output-dir")
    parser.add_argument("--device"); parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", help="Resume from an inverse checkpoint")
    args = parser.parse_args(); cfg = load_inverse_config(args.config)
    if args.seed is not None: cfg.seed = args.seed
    requested = args.device or cfg.device
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available()
                          else "cpu" if requested == "auto" else requested)
    dtype = getattr(torch, cfg.dtype); torch.set_default_dtype(dtype); set_seed(cfg.seed)
    output = Path(args.output_dir or ROOT/"outputs"/cfg.name); output.mkdir(parents=True, exist_ok=True)
    save_inverse_config(cfg, output/"config.yaml")

    # The independent reference supplies sparse observations and final evaluation only.
    t, x, reference = generate_reference(cfg.reference_nx, cfg.reference_nt,
                                         cfg.physics.lambda2_true)
    batch = sample_inverse_data(t, x, reference, cfg.training.n_u, cfg.training.n_f,
        cfg.training.noise_level, cfg.seed, dtype, device, cfg.model.input_order)
    solution = PINN(cfg.model, cfg.domain).to(device=device, dtype=dtype)
    model = InverseBurgersModel(solution, cfg.physics.lambda1, cfg.physics.lambda2_init,
        cfg.physics.lambda2_trainable, cfg.physics.parameterization,
        cfg.physics.positivity_epsilon).to(device=device, dtype=dtype)
    metadata = {"seed": cfg.seed, "device": str(device), "dtype": cfg.dtype,
                "task": cfg.task}
    trainer = InverseTrainer(model, batch, cfg.training, cfg.physics.lambda2_true,
                             output/"checkpoints", metadata)
    if args.resume:
        trainer.resume(args.resume, map_location=device)
    train_metrics = trainer.train(output)

    data_loss, pde_loss = inverse_loss_terms(model, batch)
    estimate = float(model.lambda2.detach())
    tt, xx = np.meshgrid(t, x, indexing="ij")
    grid = np.column_stack([tt.ravel(), xx.ravel()])
    if cfg.model.input_order == "xt": grid = grid[:, ::-1]
    with torch.no_grad():
        prediction = model(torch.as_tensor(grid, dtype=dtype, device=device)).cpu().numpy().reshape(reference.shape)
    error = prediction-reference
    metrics = {**metadata, **train_metrics, "lambda2_true": cfg.physics.lambda2_true,
        "lambda2_estimated": estimate, "lambda2_absolute_error": abs(estimate-cfg.physics.lambda2_true),
        "lambda2_relative_error": abs(estimate-cfg.physics.lambda2_true)/abs(cfg.physics.lambda2_true),
        "solution_relative_l2": float(np.linalg.norm(error)/np.linalg.norm(reference)),
        "solution_mse": float(np.mean(error**2)),
        "solution_max_absolute_error": float(np.max(np.abs(error))),
        "final_data_loss": float(data_loss.detach()), "final_pde_loss": float(pde_loss.detach()),
        "python": platform.python_version(), "torch": torch.__version__}
    (output/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    obs = batch["observation_points"].detach().cpu().numpy()
    if cfg.model.input_order == "xt": obs = obs[:, ::-1]
    save_inverse_figures(t, x, prediction, reference, trainer.history, obs,
                         cfg.physics.lambda2_true, output/"figures")
    np.savez_compressed(output/"evaluation.npz", t=t, x=x, prediction=prediction,
                        reference=reference, observation_points=obs,
                        observed_u=batch["observed_u"].detach().cpu().numpy())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__": main()
