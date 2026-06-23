"""CausalMLP — SimpleMLP backbone + causal feature disentanglement (C3).

**Contribution C3.** Domain-adversarial training (GRL) pushes subject
information out of a *single* feature space, but the emotion classifier still
reads that same entangled space — there is no structural guarantee the
subject-confounding factors are actually absent. We instead **explicitly
disentangle** the representation into two sub-spaces:

- ``z_e`` — *emotion-causal*: trained to predict emotion and, via a gradient-
  reversal head, to be *uninformative* about the subject.
- ``z_s`` — *subject-style*: trained to predict the subject (the nuisance).

A decoder reconstructs the backbone features from ``[z_e ; z_s]`` so the split
is information-preserving (z_s captures subject style rather than discarding
it), and the emotion head + downstream contrastive/IRM losses operate on the
clean ``z_e`` only. This separates *what* the emotion is from *who* the subject
is — the causal factor from the confounder.

The model conforms to the trainer interface (``set_grl_lambda``; output dict
with ``logits``/``projected``/``subject_logits``/``features``) and adds the
disentanglement tensors (``z_e``, ``z_s``, ``subject_logits_s``, ``recon``,
``feat_target``) consumed by :class:`~src.training.losses.CombinedLoss`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_reversal import GradientReversalLayer


class CausalMLP(nn.Module):
    """MLP backbone with z_e / z_s causal disentanglement.

    Parameters
    ----------
    num_channels, num_bands : int
        Input ``(B, num_channels, num_bands)`` flattened to their product.
    num_classes, num_subjects : int
        Emotion classes and training subjects.
    d_model : int
        Backbone feature width (shared encoder output).
    d_e, d_s : int
        Emotion-causal and subject-style sub-space dimensions.
    d_proj : int
        Projection dim for the prototypical contrastive loss (on ``z_e``).
    hidden : int
        Backbone hidden width.
    dropout : float
        Dropout probability.
    **kwargs : Any
        Swallows FBCGT-Net-specific arguments for a uniform call site.
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 5,
        num_classes: int = 3,
        num_subjects: int = 15,
        d_model: int = 64,
        d_e: int = 48,
        d_s: int = 16,
        d_proj: int = 128,
        hidden: int = 256,
        dropout: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        in_dim = num_channels * num_bands

        # Shared backbone encoder → h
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

        # Disentangling encoders
        self.enc_e = nn.Linear(d_model, d_e)
        self.enc_s = nn.Linear(d_model, d_s)

        # Heads
        self.classifier = nn.Linear(d_e, num_classes)            # emotion from z_e
        self.projection = nn.Linear(d_e, d_proj)                 # proto loss on z_e
        self.grl = GradientReversalLayer(max_lambda=1.0, progressive=True)
        self.subject_clf_e = nn.Linear(d_e, num_subjects)        # adversarial (z_e ⊥ subject)
        self.subject_clf_s = nn.Linear(d_s, num_subjects)        # z_s → subject (direct)
        self.decoder = nn.Sequential(                            # reconstruct h from [z_e;z_s]
            nn.Linear(d_e + d_s, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        total = sum(p.numel() for p in self.parameters())
        print(f"[CausalMLP] Total parameters: {total:,} (d_e={d_e}, d_s={d_s})")

    def set_grl_lambda(self, value: float) -> None:
        self.grl.set_lambda(value)

    def get_grl_lambda(self) -> float:
        return self.grl.current_lambda

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        B = x.size(0)
        h = self.encoder(x.reshape(B, -1))           # (B, d_model)
        z_e = self.enc_e(h)                           # emotion-causal
        z_s = self.enc_s(h)                           # subject-style

        logits = self.classifier(z_e)
        projected = F.normalize(self.projection(z_e), dim=-1)
        subject_logits = self.subject_clf_e(self.grl(z_e))   # adversarial on z_e
        subject_logits_s = self.subject_clf_s(z_s)           # direct on z_s
        recon = self.decoder(torch.cat([z_e, z_s], dim=-1))  # reconstruct h

        band_weights = torch.zeros(B, self.num_bands, device=x.device)
        return {
            "logits": logits,
            "projected": projected,
            "subject_logits": subject_logits,
            "subject_logits_s": subject_logits_s,
            "features": z_e,            # downstream contrastive/IRM use clean z_e
            "recon": recon,
            "feat_target": h.detach(),  # reconstruction target (stop-grad)
            "z_e": z_e,
            "z_s": z_s,
            "band_weights": band_weights,
        }
