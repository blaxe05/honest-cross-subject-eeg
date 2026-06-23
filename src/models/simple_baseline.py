"""Simple MLP baseline for SEED/SEED-IV DE features.

A deliberately minimal model used as a *diagnostic*: if a plain MLP on the
flattened 62×5 DE vector matches or beats the much more complex FBCGT-Net on
cross-subject LOSO, then the elaborate graph/transformer architecture is
hurting (over-parameterised / wrong inductive bias) rather than helping.

It conforms to the same interface the :class:`~src.training.trainer.LOSOTrainer`
expects: the constructor accepts (and ignores) FBCGT-Net's extra kwargs, it
exposes ``set_grl_lambda``, and ``forward`` returns the same output-dict keys
(``logits``, ``projected``, ``subject_logits``, ``features``, ``band_weights``)
so :class:`~src.training.losses.CombinedLoss` works unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_reversal import GradientReversalLayer


class SimpleMLP(nn.Module):
    """Flatten → BatchNorm MLP → linear classifier, with SI-PCL-compatible heads.

    Parameters
    ----------
    num_channels, num_bands : int
        Input shape is ``(B, num_channels, num_bands)``; flattened to
        ``num_channels * num_bands``.
    num_classes, num_subjects : int
        Emotion classes and training subjects.
    d_model, d_proj : int
        Embedding and projection dimensionalities.
    hidden : int
        Hidden width of the MLP.
    dropout : float
        Dropout probability.
    **kwargs : Any
        Swallows FBCGT-Net-specific arguments (``use_hypergraph``, ``fusion``,
        ``n_gat_layers``, …) so the same trainer call site can build either model.
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 5,
        num_classes: int = 3,
        num_subjects: int = 15,
        d_model: int = 64,
        d_proj: int = 128,
        hidden: int = 256,
        dropout: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        in_dim = num_channels * num_bands

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(d_model, num_classes)
        self.projection = nn.Linear(d_model, d_proj)

        self.grl = GradientReversalLayer(max_lambda=1.0, progressive=True)
        self.subject_classifier = nn.Linear(d_model, num_subjects)

        total = sum(p.numel() for p in self.parameters())
        print(f"[SimpleMLP] Total parameters: {total:,}")

    def set_grl_lambda(self, value: float) -> None:
        """Set the gradient-reversal coefficient (trainer compatibility)."""
        self.grl.set_lambda(value)

    def get_grl_lambda(self) -> float:
        return self.grl.current_lambda

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        B = x.size(0)
        h = self.encoder(x.reshape(B, -1))           # (B, d_model)
        logits = self.classifier(h)                  # (B, num_classes)
        projected = F.normalize(self.projection(h), dim=-1)
        subject_logits = self.subject_classifier(self.grl(h))
        band_weights = torch.zeros(B, self.num_bands, device=x.device)
        return {
            "logits": logits,
            "projected": projected,
            "subject_logits": subject_logits,
            "features": h,
            "band_weights": band_weights,
        }
