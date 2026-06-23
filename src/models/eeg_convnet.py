"""Learned temporal-spectral frontend for raw SEED EEG — Phase 3b.

Every feature audited so far (DE, PSD, PLV, tangent-space covariance) is a *fixed*
per-window summary. This model is the one untouched input-side lever: an end-to-end
convolutional frontend that learns its own temporal-spectral filters from the raw
``(62, 800)`` broadband waveform, under the **same** leak-free LOSO harness as every
other method (honest source-only selection). It answers: does a *learned*
representation transfer cross-subject any better than the flat-DE MLP (~73 honest)?

Architecture = EEGNet (Lawhern et al. 2018), the standard compact EEG conv net:
  1. temporal conv (learns band-pass-like filters) → BN
  2. depthwise spatial conv across all 62 channels (learns spatial filters) → BN →
     ELU → temporal avg-pool → dropout
  3. separable conv (depthwise temporal + pointwise mixing) → BN → ELU → pool → dropout
  4. flatten → embedding ``h`` → the SimpleMLP-compatible heads.

Interface mirrors :class:`~src.models.simple_baseline.SimpleMLP` exactly (same output
dict, ``set_grl_lambda``, swallows FBCGT kwargs) so it drops into the trainer / honest
harness with no changes. Input arrives as ``(B, 62, 800)`` from the raw dataset and is
reshaped to ``(B, 1, 62, 800)`` for the 2-D EEGNet convs.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_reversal import GradientReversalLayer


class EEGConvNet(nn.Module):
    """EEGNet-style learned frontend with SI-PCL-compatible heads.

    Parameters
    ----------
    num_channels : int
        EEG channels (62). The depthwise spatial conv spans all of them.
    num_bands : int
        Carries the *time* dimension here (800 samples) — the dataset packs the raw
        window as ``(num_channels, num_bands)``. Only used to know the input width.
    num_classes, num_subjects : int
        Emotion classes and training subjects (subject head is GRL-adversarial).
    d_model, d_proj : int
        Embedding and projection dimensionalities (match SimpleMLP defaults).
    dropout : float
        Dropout probability in both conv blocks.
    f1 : int
        Number of temporal filters in block 1.
    d_mult : int
        Depth multiplier of the depthwise spatial conv (block-2 channels = f1*d_mult).
    kernel_t : int
        Temporal-conv kernel length (64 ≈ 320 ms at 200 Hz → ~3 Hz resolution).
    **kwargs : Any
        Swallows FBCGT-Net-specific arguments so the trainer call site is unchanged.
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 800,
        num_classes: int = 3,
        num_subjects: int = 15,
        d_model: int = 64,
        d_proj: int = 128,
        dropout: float = 0.5,
        f1: int = 8,
        d_mult: int = 2,
        kernel_t: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands          # = time samples (for band_weights shape)
        f2 = f1 * d_mult

        # Block 1 — temporal conv (band-pass-like) then depthwise spatial conv.
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel_t), padding=(0, kernel_t // 2), bias=False),
            nn.BatchNorm2d(f1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(f1, f2, (num_channels, 1), groups=f1, bias=False),  # depthwise over channels
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        # Block 2 — separable conv (depthwise temporal + pointwise channel mix).
        self.separable = nn.Sequential(
            nn.Conv2d(f2, f2, (1, 16), padding=(0, 8), groups=f2, bias=False),
            nn.Conv2d(f2, f2, (1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        # Infer the flattened conv-output dim from a dummy pass (avoids hand-arithmetic
        # over padding/pooling). num_bands carries the time length.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, num_channels, num_bands)
            flat_dim = self.separable(self.spatial(self.temporal(dummy))).flatten(1).shape[1]

        self.embed = nn.Sequential(
            nn.Linear(flat_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(d_model, num_classes)
        self.projection = nn.Linear(d_model, d_proj)

        self.grl = GradientReversalLayer(max_lambda=1.0, progressive=True)
        self.subject_classifier = nn.Linear(d_model, num_subjects)

        total = sum(p.numel() for p in self.parameters())
        print(f"[EEGConvNet] Total parameters: {total:,} (flat_dim={flat_dim})")

    def set_grl_lambda(self, value: float) -> None:
        self.grl.set_lambda(value)

    def get_grl_lambda(self) -> float:
        return self.grl.current_lambda

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        B = x.size(0)
        z = x.unsqueeze(1)                       # (B, 1, 62, T)
        z = self.temporal(z)
        z = self.spatial(z)
        z = self.separable(z)
        h = self.embed(z.flatten(1))             # (B, d_model)
        logits = self.classifier(h)
        projected = F.normalize(self.projection(h), dim=-1)
        subject_logits = self.subject_classifier(self.grl(h))
        band_weights = torch.zeros(B, 1, device=x.device)
        return {
            "logits": logits,
            "projected": projected,
            "subject_logits": subject_logits,
            "features": h,
            "band_weights": band_weights,
        }
