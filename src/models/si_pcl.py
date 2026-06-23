"""Subject-Invariant Prototypical Contrastive Learning (SI-PCL).

This module implements three complementary loss mechanisms designed to
learn **subject-invariant** emotion representations:

1. **Prototype contrastive loss** — aligns sample embeddings with
   learnable emotion prototypes via a temperature-scaled softmax.
2. **Inter-subject consistency loss** — penalises divergence between
   per-subject centroids of the same emotion class, encouraging the
   model to collapse subject-specific clusters.
3. **Adversarial subject loss** — trains a subject classifier behind
   a gradient reversal layer so the feature extractor learns to
   *confuse* the subject discriminator.

Together, these losses push the representation toward a subject-agnostic
embedding space where samples cluster by emotion rather than by
individual identity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_reversal import GradientReversalLayer


class SubjectInvariantPrototypicalContrastiveLearning(nn.Module):
    """SI-PCL module for subject-invariant emotion recognition.

    Parameters
    ----------
    d_model : int
        Input feature dimensionality (default: ``64``).
    d_proj : int
        Projection / prototype dimensionality (default: ``128``).
    num_classes : int
        Number of emotion classes.
    num_subjects : int
        Number of training subjects.
    temperature : float
        Temperature for prototype contrastive softmax (default: ``0.07``).
    grl_max_lambda : float
        Maximum lambda for the gradient reversal layer (default: ``1.0``).
    dropout : float
        Dropout probability (default: ``0.3``).

    Examples
    --------
    >>> si_pcl = SubjectInvariantPrototypicalContrastiveLearning(
    ...     d_model=64, d_proj=128, num_classes=3, num_subjects=15
    ... )
    >>> feats = torch.randn(32, 64)
    >>> z = si_pcl.project(feats)
    >>> z.shape
    torch.Size([32, 128])
    """

    def __init__(
        self,
        d_model: int = 64,
        d_proj: int = 128,
        num_classes: int = 3,
        num_subjects: int = 15,
        temperature: float = 0.07,
        grl_max_lambda: float = 1.0,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_proj = d_proj
        self.num_classes = num_classes
        self.num_subjects = num_subjects
        self.temperature = temperature

        # ---------------------------------------------------------------
        # Projection MLP: d_model → d_model → d_proj
        # ---------------------------------------------------------------
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_proj),
        )

        # ---------------------------------------------------------------
        # Learnable emotion prototypes: (num_classes, d_proj)
        # ---------------------------------------------------------------
        self.prototypes = nn.Parameter(torch.empty(num_classes, d_proj))
        nn.init.xavier_uniform_(self.prototypes)

        # ---------------------------------------------------------------
        # Subject classifier with gradient reversal
        # ---------------------------------------------------------------
        self.grl = GradientReversalLayer(
            max_lambda=grl_max_lambda, progressive=True
        )
        self.subject_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.LayerNorm(d_model // 2),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_subjects),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming / Xavier init for linear layers."""
        for module in (self.projection, self.subject_classifier):
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Projection
    # ------------------------------------------------------------------

    def project(self, features: torch.Tensor) -> torch.Tensor:
        """Project features and L2-normalise.

        Parameters
        ----------
        features : torch.Tensor
            Raw features ``(B, d_model)``.

        Returns
        -------
        torch.Tensor
            L2-normalised projections ``(B, d_proj)``.
        """
        z = self.projection(features)
        return F.normalize(z, p=2, dim=-1)

    # ------------------------------------------------------------------
    # Prototype contrastive loss
    # ------------------------------------------------------------------

    def compute_prototype_loss(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        temperature: float | None = None,
    ) -> torch.Tensor:
        """Prototype contrastive loss (InfoNCE-style).

        Parameters
        ----------
        z : torch.Tensor
            L2-normalised projected features ``(B, d_proj)``.
        labels : torch.Tensor
            Ground-truth emotion class indices ``(B,)`` as long.
        temperature : float or None, optional
            Override default temperature.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        tau = temperature if temperature is not None else self.temperature

        # Normalise prototypes for cosine similarity
        protos = F.normalize(self.prototypes, p=2, dim=-1)  # (C, d_proj)

        # Cosine similarity: (B, C)
        logits = z @ protos.T / tau

        # Cross-entropy with ground-truth class
        loss = F.cross_entropy(logits, labels)
        return loss

    # ------------------------------------------------------------------
    # Inter-subject consistency loss
    # ------------------------------------------------------------------

    def compute_consistency_loss(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        subject_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Inter-subject consistency loss.

        For each emotion class, compute per-subject centroids and then
        penalise the mean squared distance between all pairs of centroids
        within the same class.

        Parameters
        ----------
        z : torch.Tensor
            L2-normalised projected features ``(B, d_proj)``.
        labels : torch.Tensor
            Emotion class labels ``(B,)``.
        subject_ids : torch.Tensor
            Subject identifier per sample ``(B,)``.

        Returns
        -------
        torch.Tensor
            Scalar consistency loss. Returns ``0`` if fewer than 2 subjects
            have data for every class.
        """
        device = z.device
        unique_classes = labels.unique()
        total_loss = torch.tensor(0.0, device=device)
        n_pairs = 0

        for c in unique_classes:
            class_mask = labels == c
            class_z = z[class_mask]                  # (n_c, d_proj)
            class_subjects = subject_ids[class_mask]  # (n_c,)

            unique_subjects = class_subjects.unique()
            if unique_subjects.numel() < 2:
                continue

            # Compute per-subject centroids
            centroids: list[torch.Tensor] = []
            for s in unique_subjects:
                subj_mask = class_subjects == s
                centroid = class_z[subj_mask].mean(dim=0)  # (d_proj,)
                centroids.append(centroid)

            # Pairwise MSE between centroids
            centroids_t = torch.stack(centroids, dim=0)  # (S, d_proj)
            S = centroids_t.size(0)
            for i in range(S):
                for j in range(i + 1, S):
                    total_loss = total_loss + F.mse_loss(
                        centroids_t[i], centroids_t[j]
                    )
                    n_pairs += 1

        if n_pairs > 0:
            total_loss = total_loss / n_pairs

        return total_loss

    # ------------------------------------------------------------------
    # Adversarial subject classification loss
    # ------------------------------------------------------------------

    def compute_adversarial_loss(
        self,
        features: torch.Tensor,
        subject_ids: torch.Tensor,
        grl_lambda: float | None = None,
        progress: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Adversarial subject classification loss with gradient reversal.

        Parameters
        ----------
        features : torch.Tensor
            Raw features ``(B, d_model)`` — **before** projection.
        subject_ids : torch.Tensor
            Subject labels ``(B,)`` as long.
        grl_lambda : float or None, optional
            Override GRL lambda directly.
        progress : float or None, optional
            Training progress ``[0, 1]`` for progressive scheduling.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - ``loss``: Cross-entropy loss for subject classification.
            - ``subject_logits``: Raw logits ``(B, num_subjects)``.
        """
        reversed_feats = self.grl(
            features,
            progress=progress,
            lambda_override=grl_lambda,
        )
        subject_logits = self.subject_classifier(reversed_feats)
        loss = F.cross_entropy(subject_logits, subject_ids)
        return loss, subject_logits

    # ------------------------------------------------------------------
    # Forward (convenience — runs projection only)
    # ------------------------------------------------------------------

    def forward(
        self,
        features: torch.Tensor,
        progress: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project features and produce subject logits.

        Parameters
        ----------
        features : torch.Tensor
            Raw features ``(B, d_model)``.
        progress : float or None, optional
            Training progress for GRL scheduling.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - ``projected``: L2-normalised projections ``(B, d_proj)``.
            - ``subject_logits``: Subject classification logits
              ``(B, num_subjects)``.
        """
        projected = self.project(features)

        reversed_feats = self.grl(features, progress=progress)
        subject_logits = self.subject_classifier(reversed_feats)

        return projected, subject_logits

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, d_proj={self.d_proj}, "
                f"num_classes={self.num_classes}, "
                f"num_subjects={self.num_subjects}, "
                f"temperature={self.temperature}")
