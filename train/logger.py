"""
logger.py
---------
Abstract logging interface with TensorBoard / WandB backends.
Backend is selected via train_config.yaml — no code changes needed to switch.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseLogger(ABC):
    """Minimal abstract interface for training loggers."""

    @abstractmethod
    def log(self, metrics: dict[str, float], step: int) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# TensorBoard backend
# ---------------------------------------------------------------------------

class TensorBoardLogger(BaseLogger):
    """Thin wrapper around torch.utils.tensorboard.SummaryWriter."""

    def __init__(self, log_dir: str, run_id: str) -> None:
        from torch.utils.tensorboard import SummaryWriter
        self._writer = SummaryWriter(log_dir=f"{log_dir}/{run_id}")
        print(f"[logger] TensorBoard → {log_dir}/{run_id}")

    def log(self, metrics: dict[str, float], step: int) -> None:
        for key, value in metrics.items():
            self._writer.add_scalar(key, value, global_step=step)

    def close(self) -> None:
        self._writer.close()


# ---------------------------------------------------------------------------
# WandB backend
# ---------------------------------------------------------------------------

class WandBLogger(BaseLogger):
    """Thin wrapper around wandb."""

    def __init__(self, project: str, run_id: str, entity: Optional[str] = None) -> None:
        import wandb
        self._run = wandb.init(
            project=project,
            name=run_id,
            entity=entity,
            resume="allow",
            id=run_id,
        )
        print(f"[logger] WandB → project={project}, run={run_id}")

    def log(self, metrics: dict[str, float], step: int) -> None:
        import wandb
        wandb.log(metrics, step=step)

    def close(self) -> None:
        import wandb
        wandb.finish()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_logger(config: dict) -> BaseLogger:
    """
    Build a logger from train_config.yaml `logging` section.

    Parameters
    ----------
    config : the dict under train_config["logging"]
    """
    backend: str = config.get("backend", "tensorboard")
    log_dir: str = config.get("log_dir", "runs/train")
    run_id: str = config.get("run_id", "default")

    if backend == "wandb":
        return WandBLogger(
            project=config.get("wandb_project", "crypto-drl-trading"),
            run_id=run_id,
            entity=config.get("wandb_entity"),
        )

    return TensorBoardLogger(log_dir=log_dir, run_id=run_id)
