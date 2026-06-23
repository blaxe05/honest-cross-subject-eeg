"""
Training module for FBCGT-Net EEG emotion recognition.

Provides loss functions, metrics tracking, and the LOSO training loop.
"""

from src.training.losses import (
    LabelSmoothedCrossEntropy,
    PrototypicalContrastiveLoss,
    PrototypeConsistencyLoss,
    SubjectAdversarialLoss,
    CombinedLoss,
)
from src.training.metrics import (
    compute_accuracy,
    compute_f1,
    compute_confusion_matrix,
    MetricTracker,
)
from src.training.trainer import LOSOTrainer

__all__ = [
    "LabelSmoothedCrossEntropy",
    "PrototypicalContrastiveLoss",
    "PrototypeConsistencyLoss",
    "SubjectAdversarialLoss",
    "CombinedLoss",
    "compute_accuracy",
    "compute_f1",
    "compute_confusion_matrix",
    "MetricTracker",
    "LOSOTrainer",
]
