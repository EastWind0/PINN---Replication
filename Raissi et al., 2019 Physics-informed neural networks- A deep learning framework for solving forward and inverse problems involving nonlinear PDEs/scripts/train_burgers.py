from __future__ import annotations

import argparse, json, platform, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, save_config
from src.model import PINN
from src.reference import generate_reference
from src.sampling import sample_training_points
from src.trainer import Trainer, set_seed
from src.visualization import save_figures


def main():
    # 1. Parse the experiment file and optional runtime overrides.
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True); parser.add_argument("--output-dir")
    parser.add_argument("--device"); parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", help="Resume from a progress.pt checkpoint")
    args = parser.parse_args(); cfg = load_config(args.config)
    if args.seed is not None: cfg.seed = args.seed
    # 2. Resolve device/dtype once so model parameters and samples always match.
    requested = args.device or cfg.device
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else "cpu" if requested == "auto" else requested)
    dtype = getattr(torch, cfg.dtype); torch.set_default_dtype(dtype); set_seed(cfg.seed)
    output = Path(args.output_dir or ROOT / "outputs" / cfg.name); output.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output / "config.yaml")
    # 3. Sample IC, two BC sets, and unlabeled interior collocation points.
    points = sample_training_points(cfg.domain, cfg.training.n_ic, cfg.training.n_bc_each,
        cfg.training.n_f, cfg.seed, dtype, device, cfg.model.input_order)
    # 4. Build the normalized MLP and run Adam followed by L-BFGS.
    metadata = {"seed": cfg.seed, "device": str(device), "dtype": cfg.dtype}
    model = PINN(cfg.model, cfg.domain).to(device=device, dtype=dtype)
    trainer = Trainer(model, points, cfg.training, cfg.nu,
                      output / "checkpoints", metadata)
    if args.resume:
        trainer.resume(args.resume, map_location=device)
    train_metrics = trainer.train()
    # 5. Save weights/history before evaluation, so training is recoverable.
    trainer.save(output, metadata)
    t, x, ref = generate_reference(cfg.evaluation_nx, cfg.evaluation_nt, cfg.nu)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    raw = np.column_stack([tt.ravel(), xx.ravel()]) if cfg.model.input_order == "tx" else np.column_stack([xx.ravel(), tt.ravel()])
    with torch.no_grad(): pred = model(torch.as_tensor(raw, dtype=dtype, device=device)).cpu().numpy().reshape(ref.shape)
    # 6. Compare prediction and reference on one identical regular grid.
    error = pred - ref
    metrics = {**metadata, **train_metrics, "relative_l2": float(np.linalg.norm(error)/np.linalg.norm(ref)),
        "mse": float(np.mean(error**2)), "max_absolute_error": float(np.max(np.abs(error))),
        "python": platform.python_version(), "torch": torch.__version__}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # 7. Convert plotting coordinates back to canonical (t,x) order.
    points_tx = {}
    for k, value in points.items():
        a = value.detach().cpu().numpy(); points_tx[k] = a if cfg.model.input_order == "tx" else a[:, ::-1]
    save_figures(t, x, pred, ref, trainer.history, points_tx, output / "figures")
    np.savez_compressed(output / "evaluation.npz", t=t, x=x, prediction=pred, reference=ref)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__": main()
