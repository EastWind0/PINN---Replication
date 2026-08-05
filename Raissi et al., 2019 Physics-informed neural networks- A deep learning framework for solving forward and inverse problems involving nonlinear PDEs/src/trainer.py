from __future__ import annotations

import csv
import random
import time
from pathlib import Path
import numpy as np
import torch

from .losses import weighted_loss


def set_seed(seed: int) -> None:
    # Seed every random source used by sampling or parameter initialization.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class Trainer:
    """Two-stage full-batch Adam then L-BFGS PINN trainer."""
    def __init__(self, model, points, config, nu: float, checkpoint_dir=None, metadata=None):
        self.model, self.points, self.config, self.nu = model, points, config, nu
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.metadata = metadata or {}
        self.history: list[dict] = []
        self.best_loss = float("inf")
        self.best_state = None
        self._step = 0
        self.adam_completed = 0
        self.lbfgs_iterations = 0
        self._resume_optimizer_state = None

    def _save_progress(self, stage: str, optimizer=None) -> None:
        """Atomically save enough state to resume after an interruption."""
        if self.checkpoint_dir is None:
            return
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state": self.model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer else None,
            "stage": stage,
            "adam_completed": self.adam_completed,
            "lbfgs_iterations": self.lbfgs_iterations,
            "global_step": self._step,
            "history": self.history,
            "best_loss": self.best_loss,
            "best_state": self.best_state,
            "metadata": self.metadata,
        }
        temporary = self.checkpoint_dir / "progress.tmp"
        torch.save(payload, temporary)
        temporary.replace(self.checkpoint_dir / "progress.pt")

    def resume(self, path, map_location=None) -> dict:
        """Restore model, counters, history, and the current optimizer state."""
        payload = torch.load(path, map_location=map_location, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        self.history = payload.get("history", [])
        self.best_loss = payload.get("best_loss", float("inf"))
        self.best_state = payload.get("best_state")
        self._step = payload.get("global_step", 0)
        self.adam_completed = payload.get("adam_completed", 0)
        self.lbfgs_iterations = payload.get("lbfgs_iterations", 0)
        self._resume_optimizer_state = payload.get("optimizer_state")
        return payload

    def _record(self, stage: str, force: bool = False):
        # Record periodically, while forcing snapshots at optimizer boundaries.
        if not force and self._step % self.config.log_every != 0: return
        total, ic, bc, pde = weighted_loss(self.model, self.points, self.config, self.nu)
        row = {"step": self._step, "stage": stage, "total": float(total.detach()),
               "ic": float(ic.detach()), "bc": float(bc.detach()), "pde": float(pde.detach())}
        self.history.append(row)
        if row["total"] < self.best_loss:
            self.best_loss = row["total"]
            # Keep a detached CPU copy that later optimizer updates cannot mutate.
            self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def train(self):
        # Stage 1: Adam supplies a robust initialization for quasi-Newton tuning.
        started = time.perf_counter()
        adam = torch.optim.Adam(self.model.parameters(), lr=self.config.adam_lr)
        if self.adam_completed == 0:
            self._record("initial", True)
        if self.adam_completed < self.config.adam_steps and self._resume_optimizer_state:
            adam.load_state_dict(self._resume_optimizer_state)
        for _ in range(self.adam_completed, self.config.adam_steps):
            # Standard optimizer order: clear gradients, evaluate, backprop, update.
            adam.zero_grad(set_to_none=True)
            total, *_ = weighted_loss(self.model, self.points, self.config, self.nu)
            total.backward(); adam.step(); self._step += 1
            self.adam_completed += 1
            self._record("adam")
            if self.adam_completed % self.config.checkpoint_every == 0:
                self._save_progress("adam", adam)
        self._record("adam", True)
        next_stage = "lbfgs" if self.config.lbfgs_max_iter > 0 else "complete"
        self._save_progress(next_stage, None)
        self._resume_optimizer_state = None

        calls = 0
        # Run L-BFGS in bounded chunks so an accepted state is checkpointed often.
        while self.lbfgs_iterations < self.config.lbfgs_max_iter:
            chunk = min(self.config.checkpoint_every,
                        self.config.lbfgs_max_iter - self.lbfgs_iterations)
            lbfgs = torch.optim.LBFGS(
                self.model.parameters(), max_iter=chunk, max_eval=chunk * 10,
                history_size=self.config.lbfgs_history_size,
                line_search_fn="strong_wolfe", tolerance_grad=1e-9,
                tolerance_change=1e-12)

            def closure():
                # Line search may call this repeatedly, so gradients must be rebuilt.
                nonlocal calls
                lbfgs.zero_grad(set_to_none=True)
                total, *_ = weighted_loss(self.model, self.points, self.config, self.nu)
                total.backward(); calls += 1; self._step += 1
                self._record("lbfgs")
                return total

            lbfgs.step(closure)
            state = next(iter(lbfgs.state.values()), {})
            completed = int(state.get("n_iter", chunk))
            self.lbfgs_iterations += completed
            self._record("lbfgs", True)
            self._save_progress("lbfgs", lbfgs)
            # Fewer iterations than requested means PyTorch met a stop tolerance.
            if completed < chunk:
                break
        if self.config.lbfgs_max_iter > 0:
            self._record("lbfgs", True)
        self._save_progress("complete", None)
        return {"training_seconds": time.perf_counter() - started, "lbfgs_closure_calls": calls,
                "lbfgs_iterations": self.lbfgs_iterations,
                "best_loss": self.best_loss, "final_loss": self.history[-1]["total"]}

    def save(self, output_dir: str | Path, metadata: dict | None = None):
        # Store weights and tabular history separately for reuse and inspection.
        output = Path(output_dir); (output / "checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": self.model.state_dict(), "metadata": metadata or {}},
                   output / "checkpoints" / "final.pt")
        if self.best_state is not None:
            torch.save({"model_state": self.best_state, "metadata": metadata or {}},
                       output / "checkpoints" / "best.pt")
        with (output / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["step", "stage", "total", "ic", "bc", "pde"])
            writer.writeheader(); writer.writerows(self.history)


def load_checkpoint(model, path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(payload["model_state"])
    return payload.get("metadata", {})
