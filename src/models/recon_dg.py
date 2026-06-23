"""ReconDG — cross-subject denoising reconstruction for source-only DG (Workstream B).

**The one untested lever that can move the MEAN.** Every objective tried so far
(IRM, VREx, CORAL, pseudo-label) only reshaped *consistency* — they lower variance
or lift the worst subject but do not raise the cross-subject *mean* above the ~73%
honest ceiling. DMMR (AAAI 2024, the source-only DG SOTA at ~88%) instead uses a
self-supervised **cross-subject mutual reconstruction**: reconstruct one subject's
representation into *another* subject's representation of the **same emotion class**.
This forces the encoder to keep what is shared across subjects for a given emotion
(emotion-causal, transferable) and discard subject-idiosyncratic style — a generative
pressure no distribution-matching term applies.

This model implements that mechanism on the strong SimpleMLP backbone:

1. Encode the (optionally noised) input to ``h`` — a **denoising** autoencoder pressure.
2. For each sample ``i``, find a partner ``j`` with the **same emotion label** but a
   **different subject**, and ask the decoder to reconstruct ``h_j`` (clean, detached)
   from ``i``'s noised representation — the **cross-subject** pressure.
3. The emotion classifier reads the clean ``h`` (the transferable representation).

The reconstruction is exposed through the existing ``recon`` / ``feat_target`` output
keys, so :class:`~src.training.losses.CombinedLoss` scores it with its existing
``epsilon`` MSE term — **no new loss code**. ``epsilon`` is therefore the cross-subject
denoising-reconstruction weight for this model.

Conforms to the trainer interface (``set_grl_lambda``; output dict with
``logits``/``projected``/``subject_logits``/``features``/``band_weights``). The trainer
passes ``labels`` and ``subject_ids`` into ``forward`` (all models accept ``**kwargs``);
this model is the only one that uses them, to build the cross-subject target.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_reversal import GradientReversalLayer


class ReconDG(nn.Module):
    """SimpleMLP backbone + cross-subject denoising reconstruction head.

    Parameters
    ----------
    num_channels, num_bands : int
        Input ``(B, num_channels, num_bands)`` flattened to their product.
    num_classes, num_subjects : int
        Emotion classes and training subjects.
    d_model, d_proj, hidden : int
        Backbone feature / projection / hidden widths (match SimpleMLP).
    dropout : float
        Dropout probability.
    recon_noise : float
        Std of Gaussian noise injected on ``h`` before reconstruction (the
        denoising pressure). 0 disables denoising (pure cross-subject recon).
    **kwargs : Any
        Swallows other models' constructor args for a uniform call site.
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
        recon_noise: float = 0.3,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.recon_noise = recon_noise
        in_dim = num_channels * num_bands

        # Shared backbone encoder → h (identical topology to SimpleMLP)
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
        self.classifier = nn.Linear(d_model, num_classes)     # emotion from clean h
        self.projection = nn.Linear(d_model, d_proj)          # proto loss head

        self.grl = GradientReversalLayer(max_lambda=1.0, progressive=True)
        self.subject_classifier = nn.Linear(d_model, num_subjects)

        # Decoder reconstructs a (cross-subject, same-class) clean h from the
        # noised representation.
        self.decoder = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

        # Signals the trainer to feed labels/subject_ids into forward.
        self.wants_supervision = True

        total = sum(p.numel() for p in self.parameters())
        print(f"[ReconDG] Total parameters: {total:,} (recon_noise={recon_noise})")

    def set_grl_lambda(self, value: float) -> None:
        self.grl.set_lambda(value)

    def get_grl_lambda(self) -> float:
        return self.grl.current_lambda

    @staticmethod
    def _cross_subject_target(
        h: torch.Tensor, labels: torch.Tensor, subject_ids: torch.Tensor
    ) -> torch.Tensor:
        """For each row pick a same-label, different-subject partner's ``h``.

        Falls back to the row's own ``h`` when no cross-subject same-class
        partner is present in the batch. Returns a **detached** target.
        """
        B = h.size(0)
        same_label = labels.unsqueeze(0) == labels.unsqueeze(1)      # (B, B)
        diff_subj = subject_ids.unsqueeze(0) != subject_ids.unsqueeze(1)
        cand = same_label & diff_subj
        cand.fill_diagonal_(False)

        has_partner = cand.any(dim=1)
        # Random partner among candidates: mask uniform noise by candidacy, argmax.
        scores = torch.rand(B, B, device=h.device) * cand.float()
        partner = scores.argmax(dim=1)                               # (B,)

        target = h[partner]
        # Rows with no partner reconstruct themselves (harmless identity term).
        target = torch.where(has_partner.unsqueeze(1), target, h)
        return target.detach()

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor | None = None,
        subject_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        B = x.size(0)
        h = self.encoder(x.reshape(B, -1))                # clean representation
        logits = self.classifier(h)
        projected = F.normalize(self.projection(h), dim=-1)
        subject_logits = self.subject_classifier(self.grl(h))
        band_weights = torch.zeros(B, self.num_bands, device=x.device)

        out: dict[str, Any] = {
            "logits": logits,
            "projected": projected,
            "subject_logits": subject_logits,
            "features": h,
            "band_weights": band_weights,
        }

        # Cross-subject denoising reconstruction — train only, needs supervision.
        if self.training and labels is not None and subject_ids is not None:
            h_noised = h + torch.randn_like(h) * self.recon_noise
            out["recon"] = self.decoder(h_noised)
            out["feat_target"] = self._cross_subject_target(h, labels, subject_ids)

        return out
