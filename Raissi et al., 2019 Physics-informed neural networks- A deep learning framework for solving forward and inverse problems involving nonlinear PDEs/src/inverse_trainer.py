from __future__ import annotations

import csv
import time
from pathlib import Path
import torch

from .inverse import inverse_weighted_loss


class InverseTrainer:
    """Jointly optimize solution-network weights and positive viscosity."""

    fields = ["step", "stage", "total", "data", "pde", "lambda2", "lambda2_relative_error"]

    def __init__(self, model, batch, training, lambda2_true: float,
                 checkpoint_dir: str | Path, metadata=None):
        self.model, self.batch, self.training = model, batch, training
        self.lambda2_true = float(lambda2_true)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.metadata = metadata or {}
        self.history: list[dict] = []
        self.best_loss = float("inf")
        self.best_state = None
        self.global_step = 0
        self.adam_completed = 0
        self.lbfgs_iterations = 0
        self._resume_optimizer_state = None

    def resume(self, path, map_location=None) -> dict:
        """Restore model, parameter estimate, counters, history, and optimizer state."""
        payload = torch.load(path, map_location=map_location, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        self.history = payload.get("history", [])
        self.best_loss = payload.get("best_loss", float("inf"))
        self.best_state = payload.get("best_state")
        self.global_step = payload.get("global_step", 0)
        self.adam_completed = payload.get("adam_completed", 0)
        self.lbfgs_iterations = payload.get("lbfgs_iterations", 0)
        self._resume_optimizer_state = payload.get("optimizer_state")
        return payload

    def _record(self, stage: str, force: bool = False) -> None:
        if not force and self.global_step % self.training.log_every:
            return
        total, data, pde = inverse_weighted_loss(self.model, self.batch, self.training)
        estimate = float(self.model.lambda2.detach())
        row = {"step": self.global_step, "stage": stage,
               "total": float(total.detach()), "data": float(data.detach()),
               "pde": float(pde.detach()), "lambda2": estimate,
               "lambda2_relative_error": abs(estimate-self.lambda2_true)/abs(self.lambda2_true)}
        self.history.append(row)
        if row["total"] < self.best_loss:
            self.best_loss = row["total"]
            self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def _save(self, name: str, stage: str, optimizer=None) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": self.model.state_dict(),
                    "optimizer_state": optimizer.state_dict() if optimizer else None,
                    "stage": stage, "adam_completed": self.adam_completed,
                    "lbfgs_iterations": self.lbfgs_iterations,
                    "global_step": self.global_step, "history": self.history,
                    "best_loss": self.best_loss, "best_state": self.best_state,
                    "metadata": self.metadata}, self.checkpoint_dir / name)

    def _write_history(self, output_dir: Path) -> None:
        with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fields)
            writer.writeheader(); writer.writerows(self.history)
        parameter_fields = ["step", "stage", "lambda2", "lambda2_relative_error"]
        with (output_dir / "lambda2_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=parameter_fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in parameter_fields} for row in self.history)

    def train(self, output_dir: str | Path):
        output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        total_started = time.perf_counter()
        adam_started = time.perf_counter()
        adam = torch.optim.Adam(self.model.parameters(), lr=self.training.adam_lr)
        if self.adam_completed == 0:
            self._record("initial", True)
        if self.adam_completed < self.training.adam_steps and self._resume_optimizer_state:
            adam.load_state_dict(self._resume_optimizer_state)
        for _ in range(self.adam_completed, self.training.adam_steps):
            adam.zero_grad(set_to_none=True)
            total, _, _ = inverse_weighted_loss(self.model, self.batch, self.training)
            total.backward(); adam.step()
            self.adam_completed += 1; self.global_step += 1
            self._record("adam")
            if self.adam_completed % self.training.checkpoint_every == 0:
                self._save("progress.pt", "adam", adam); self._write_history(output)
        self._record("adam", True)
        adam_seconds = time.perf_counter() - adam_started
        self._save("adam_final.pt", "adam", adam)
        self._write_history(output)
        self._resume_optimizer_state = None

        lbfgs_started = time.perf_counter(); closure_calls = 0
        while self.lbfgs_iterations < self.training.lbfgs_max_iter:
            chunk = min(self.training.checkpoint_every,
                        self.training.lbfgs_max_iter-self.lbfgs_iterations)
            optimizer = torch.optim.LBFGS(
                self.model.parameters(), max_iter=chunk, max_eval=chunk*10,
                history_size=self.training.lbfgs_history_size,
                line_search_fn="strong_wolfe", tolerance_grad=1e-9,
                tolerance_change=1e-12)

            def closure():
                nonlocal closure_calls
                optimizer.zero_grad(set_to_none=True)
                total, _, _ = inverse_weighted_loss(self.model, self.batch, self.training)
                total.backward(); closure_calls += 1; self.global_step += 1
                self._record("lbfgs")
                return total

            optimizer.step(closure)
            state = next(iter(optimizer.state.values()), {})
            completed = int(state.get("n_iter", chunk))
            self.lbfgs_iterations += completed
            self._record("lbfgs", True)
            self._save("progress.pt", "lbfgs", optimizer); self._write_history(output)
            if completed < chunk:
                break
        lbfgs_seconds = time.perf_counter() - lbfgs_started
        if self.training.lbfgs_max_iter == 0:
            lbfgs_seconds = 0.0
        self._save("final.pt", "complete")
        if self.best_state is not None:
            torch.save({"model_state": self.best_state, "metadata": self.metadata},
                       self.checkpoint_dir / "best.pt")
        self._write_history(output)
        return {"training_seconds": time.perf_counter()-total_started,
                "adam_seconds": adam_seconds, "adam_steps": self.adam_completed,
                "lbfgs_seconds": lbfgs_seconds,
                "lbfgs_iterations": self.lbfgs_iterations,
                "lbfgs_closure_calls": closure_calls,
                "stop_reason": "tolerance" if self.lbfgs_iterations < self.training.lbfgs_max_iter else "max_iter",
                "best_loss": self.best_loss}


def load_inverse_checkpoint(model, path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state"])
    return payload
