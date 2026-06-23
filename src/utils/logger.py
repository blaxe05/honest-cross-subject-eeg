"""
Experiment logger for FBCGT-Net training runs.

Manages experiment directories, config persistence, per-fold result
tracking, training curve recording, and summary report generation.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any

import yaml


class ExperimentLogger:
    """Comprehensive experiment logger with file and console output.

    Parameters
    ----------
    experiment_name : str
        Name for the experiment (used in directory naming).
    base_dir : str
        Root directory under which experiment folders are created.
    config : dict[str, Any] | None, optional
        Full experiment configuration to persist as YAML.

    Attributes
    ----------
    experiment_dir : str
        Absolute path to the timestamped experiment directory.
    logger : logging.Logger
        Configured Python logger instance.
    fold_results : dict[int, dict[str, Any]]
        Per-fold result storage.
    training_curves : dict[int, dict[str, list[float]]]
        Per-fold training history (loss/accuracy per epoch).
    """

    def __init__(
        self,
        experiment_name: str,
        base_dir: str = "results",
        config: dict[str, Any] | None = None,
    ) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = experiment_name
        self.experiment_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, "figures"), exist_ok=True)

        # ---- Python logger ----
        self.logger = logging.getLogger(f"FBCGT_{experiment_name}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()

        # File handler (DEBUG level – captures everything)
        fh = logging.FileHandler(
            os.path.join(self.experiment_dir, "experiment.log"),
            encoding="utf-8",
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        self.logger.addHandler(fh)

        # Console handler (INFO level)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S")
        )
        self.logger.addHandler(ch)

        # ---- Config persistence ----
        self.config = config or {}
        if self.config:
            self.save_config(self.config)

        # ---- Result tracking ----
        self.fold_results: dict[int, dict[str, Any]] = {}
        self.training_curves: dict[int, dict[str, list[float]]] = {}

        self.logger.info("=" * 60)
        self.logger.info(f"Experiment: {experiment_name}")
        self.logger.info(f"Directory : {self.experiment_dir}")
        self.logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Config I/O
    # ------------------------------------------------------------------

    def save_config(self, config: dict[str, Any]) -> None:
        """Persist the experiment configuration as a YAML file.

        Parameters
        ----------
        config : dict[str, Any]
            Configuration dictionary.
        """
        path = os.path.join(self.experiment_dir, "config.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        self.logger.debug(f"Config saved to {path}")

    # ------------------------------------------------------------------
    # Fold results
    # ------------------------------------------------------------------

    def log_fold_start(self, fold_id: int, test_subject: int | str) -> None:
        """Log the beginning of a LOSO fold.

        Parameters
        ----------
        fold_id : int
            Fold index.
        test_subject : int or str
            Identifier of the held-out test subject.
        """
        self.logger.info("-" * 50)
        self.logger.info(f"Fold {fold_id} | Test subject: {test_subject}")
        self.logger.info("-" * 50)
        self.training_curves[fold_id] = {
            "train_loss": [],
            "test_loss": [],
            "train_acc": [],
            "test_acc": [],
            "cls_loss": [],
            "proto_loss": [],
            "consist_loss": [],
            "adv_loss": [],
        }

    def log_epoch(
        self,
        fold_id: int,
        epoch: int,
        train_loss: float,
        test_loss: float,
        train_acc: float,
        test_acc: float,
        loss_components: dict[str, float] | None = None,
        lr: float | None = None,
    ) -> None:
        """Log metrics for one training epoch.

        Parameters
        ----------
        fold_id : int
            Current fold index.
        epoch : int
            Current epoch number.
        train_loss : float
            Training loss.
        test_loss : float
            Test/validation loss.
        train_acc : float
            Training accuracy (0-100).
        test_acc : float
            Test accuracy (0-100).
        loss_components : dict[str, float] | None, optional
            Individual loss values (cls, proto, consist, adv).
        lr : float | None, optional
            Current learning rate.
        """
        curves = self.training_curves[fold_id]
        curves["train_loss"].append(train_loss)
        curves["test_loss"].append(test_loss)
        curves["train_acc"].append(train_acc)
        curves["test_acc"].append(test_acc)

        if loss_components:
            for key in ("cls_loss", "proto_loss", "consist_loss", "adv_loss"):
                if key in loss_components:
                    curves[key].append(loss_components[key])

        lr_str = f" | lr={lr:.6f}" if lr is not None else ""
        comp_str = ""
        if loss_components:
            parts = [f"{k}={v:.4f}" for k, v in loss_components.items()]
            comp_str = " | " + ", ".join(parts)

        self.logger.info(
            f"  Epoch {epoch:03d} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.2f}% | "
            f"Test Loss={test_loss:.4f} Acc={test_acc:.2f}%"
            f"{comp_str}{lr_str}"
        )

    def log_fold_result(
        self,
        fold_id: int,
        test_subject: int | str,
        best_acc: float,
        best_f1: float = 0.0,
        best_epoch: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Record the final result for a fold.

        Parameters
        ----------
        fold_id : int
            Fold index.
        test_subject : int or str
            Held-out test subject identifier.
        best_acc : float
            Best test accuracy achieved (0-100).
        best_f1 : float, optional
            Best macro-F1 achieved (0-100).
        best_epoch : int, optional
            Epoch at which best accuracy was obtained.
        extra : dict[str, Any] | None, optional
            Any additional data to store.
        """
        result: dict[str, Any] = {
            "test_subject": test_subject,
            "best_acc": best_acc,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
        }
        if extra:
            result.update(extra)
        self.fold_results[fold_id] = result

        self.logger.info(
            f"  ▸ Fold {fold_id} DONE | Subject {test_subject} | "
            f"Best Acc={best_acc:.2f}% | F1={best_f1:.2f}% | Epoch {best_epoch}"
        )

    # ------------------------------------------------------------------
    # Training curves
    # ------------------------------------------------------------------

    def save_training_curves(self) -> None:
        """Persist all training curves to a JSON file."""
        path = os.path.join(self.experiment_dir, "training_curves.json")
        # Convert int keys to strings for JSON serialization
        serializable = {str(k): v for k, v in self.training_curves.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)
        self.logger.debug(f"Training curves saved to {path}")

    # ------------------------------------------------------------------
    # Summary report
    # ------------------------------------------------------------------

    def generate_summary(self) -> dict[str, Any]:
        """Generate and save a comprehensive results summary.

        Returns
        -------
        dict[str, Any]
            Summary dictionary containing per-fold and aggregate metrics.
        """
        if not self.fold_results:
            self.logger.warning("No fold results to summarise.")
            return {}

        accuracies = [r["best_acc"] for r in self.fold_results.values()]
        f1_scores = [r["best_f1"] for r in self.fold_results.values()]

        import numpy as np

        summary: dict[str, Any] = {
            "experiment_name": self.experiment_name,
            "num_folds": len(self.fold_results),
            "per_fold": {str(k): v for k, v in self.fold_results.items()},
            "mean_accuracy": float(np.mean(accuracies)),
            "std_accuracy": float(np.std(accuracies)),
            "max_accuracy": float(np.max(accuracies)),
            "min_accuracy": float(np.min(accuracies)),
            "mean_f1": float(np.mean(f1_scores)),
            "std_f1": float(np.std(f1_scores)),
        }

        # Save as JSON
        path = os.path.join(self.experiment_dir, "summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Save training curves alongside
        self.save_training_curves()

        # Print to log
        self.logger.info("=" * 60)
        self.logger.info("EXPERIMENT SUMMARY")
        self.logger.info("=" * 60)
        self.logger.info(f"  Folds completed : {summary['num_folds']}")
        self.logger.info(
            f"  Accuracy        : {summary['mean_accuracy']:.2f} ± {summary['std_accuracy']:.2f}%"
        )
        self.logger.info(
            f"  F1 (macro)      : {summary['mean_f1']:.2f} ± {summary['std_f1']:.2f}%"
        )
        self.logger.info(f"  Best single fold: {summary['max_accuracy']:.2f}%")
        self.logger.info(f"  Worst single fold: {summary['min_accuracy']:.2f}%")
        self.logger.info("-" * 60)
        for fold_id, res in self.fold_results.items():
            self.logger.info(
                f"  Fold {fold_id:>2d} | Subject {res['test_subject']:>3} | "
                f"Acc={res['best_acc']:.2f}% | F1={res['best_f1']:.2f}%"
            )
        self.logger.info("=" * 60)

        return summary

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def info(self, msg: str) -> None:
        """Log an INFO-level message."""
        self.logger.info(msg)

    def debug(self, msg: str) -> None:
        """Log a DEBUG-level message."""
        self.logger.debug(msg)

    def warning(self, msg: str) -> None:
        """Log a WARNING-level message."""
        self.logger.warning(msg)

    def get_checkpoint_dir(self) -> str:
        """Return the path to the checkpoints subdirectory."""
        return os.path.join(self.experiment_dir, "checkpoints")

    def get_figure_dir(self) -> str:
        """Return the path to the figures subdirectory."""
        return os.path.join(self.experiment_dir, "figures")
