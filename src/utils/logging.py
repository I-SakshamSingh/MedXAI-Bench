"""Logging, YAML loading, and optional experiment tracking utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load and parse a YAML configuration file.

    Args:
        path: Path to YAML file (absolute or relative to project root).

    Returns:
        Parsed dictionary.
    """
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {resolved}")
    return data


def get_logger(name: str = "xai_medimg", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class ExperimentTracker:
    """Optional MLflow / Weights & Biases tracker wrapper.

    Disabled by default unless explicitly requested via config or CLI.
    """

    def __init__(self, backend: str | None = None, run_name: str | None = None) -> None:
        self.backend = (backend or "none").lower()
        self.run_name = run_name
        self._mlflow = None
        self._wandb = None

        if self.backend == "mlflow":
            try:
                import mlflow  # type: ignore[import-not-found]

                self._mlflow = mlflow
                mlflow.set_experiment("xai-medimg")
                mlflow.start_run(run_name=run_name)
            except ImportError:
                get_logger().warning("MLflow requested but not installed; tracking disabled.")
                self.backend = "none"
        elif self.backend == "wandb":
            try:
                import wandb  # type: ignore[import-not-found]

                self._wandb = wandb
                wandb.init(project="xai-medimg", name=run_name)
            except ImportError:
                get_logger().warning("W&B requested but not installed; tracking disabled.")
                self.backend = "none"

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters if a tracking backend is active."""
        if self._mlflow is not None:
            self._mlflow.log_params(params)
        elif self._wandb is not None:
            self._wandb.config.update(params, allow_val_change=True)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics if a tracking backend is active."""
        if self._mlflow is not None:
            self._mlflow.log_metrics(metrics, step=step)
        elif self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def finish(self) -> None:
        """Close the active tracking run cleanly."""
        if self._mlflow is not None:
            self._mlflow.end_run()
        elif self._wandb is not None:
            self._wandb.finish()
