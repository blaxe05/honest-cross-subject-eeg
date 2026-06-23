"""
Metrics computation and tracking for FBCGT-Net training.

Provides functions for accuracy, F1-score, and confusion matrix computation,
along with an epoch-level MetricTracker for running averages.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute top-1 classification accuracy.

    Parameters
    ----------
    logits : torch.Tensor
        Raw model predictions of shape ``(batch, num_classes)``.
    labels : torch.Tensor
        Ground-truth class indices of shape ``(batch,)``.

    Returns
    -------
    float
        Accuracy as a percentage (0-100).
    """
    preds = logits.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


def compute_f1(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average: str = "macro",
) -> float:
    """Compute F1-score.

    Parameters
    ----------
    logits : torch.Tensor
        Raw model predictions of shape ``(batch, num_classes)``.
    labels : torch.Tensor
        Ground-truth class indices of shape ``(batch,)``.
    average : str
        Averaging method for ``sklearn.metrics.f1_score``.
        One of ``'macro'``, ``'micro'``, ``'weighted'``.

    Returns
    -------
    float
        F1-score as a percentage (0-100).
    """
    preds = logits.argmax(dim=-1).cpu().numpy()
    targets = labels.cpu().numpy()
    score = f1_score(targets, preds, average=average, zero_division=0)
    return 100.0 * score


def compute_confusion_matrix(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    """Compute a normalised confusion matrix.

    Parameters
    ----------
    logits : torch.Tensor
        Raw model predictions of shape ``(batch, num_classes)``.
    labels : torch.Tensor
        Ground-truth class indices of shape ``(batch,)``.
    num_classes : int
        Number of emotion classes.

    Returns
    -------
    np.ndarray
        Row-normalised confusion matrix of shape ``(num_classes, num_classes)``.
        Entry ``[i, j]`` is the fraction of class-i samples predicted as class j.
    """
    preds = logits.argmax(dim=-1).cpu().numpy()
    targets = labels.cpu().numpy()

    cm = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    # Row normalisation (avoid division by zero)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    cm = cm / row_sums

    return cm


class MetricTracker:
    """Tracks epoch-level metrics with running averages.

    Supports accumulating batched results within an epoch and computing
    the epoch-level mean. Provides ``reset()`` between epochs.

    Parameters
    ----------
    metrics : list[str]
        Names of metrics to track (e.g., ``['loss', 'accuracy', 'f1']``).

    Examples
    --------
    >>> tracker = MetricTracker(['loss', 'accuracy'])
    >>> tracker.update({'loss': 0.5, 'accuracy': 80.0}, n=32)
    >>> tracker.update({'loss': 0.4, 'accuracy': 85.0}, n=64)
    >>> tracker.result()
    {'loss': 0.4333..., 'accuracy': 83.333...}
    """

    def __init__(self, metrics: list[str]) -> None:
        self.metrics = metrics
        self._totals: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        """Reset all accumulators to zero."""
        for m in self.metrics:
            self._totals[m] = 0.0
            self._counts[m] = 0

    def update(self, values: dict[str, float], n: int = 1) -> None:
        """Accumulate batch results.

        Parameters
        ----------
        values : dict[str, float]
            Metric name → batch-level value mapping.
        n : int
            Number of samples in this batch (for weighted averaging).
        """
        for m, v in values.items():
            if m in self._totals:
                self._totals[m] += v * n
                self._counts[m] += n

    def result(self) -> dict[str, float]:
        """Compute epoch-level weighted averages.

        Returns
        -------
        dict[str, float]
            Metric name → averaged value mapping.
        """
        results: dict[str, float] = {}
        for m in self.metrics:
            if self._counts[m] > 0:
                results[m] = self._totals[m] / self._counts[m]
            else:
                results[m] = 0.0
        return results

    def __repr__(self) -> str:
        res = self.result()
        parts = [f"{k}={v:.4f}" for k, v in res.items()]
        return f"MetricTracker({', '.join(parts)})"
