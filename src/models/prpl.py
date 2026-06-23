"""PR-PL reproduction — Prototypical Representation based Pairwise Learning.

Zhou et al., "PR-PL: A Novel Prototypical Representation Based Pairwise Learning
Framework for Emotion Recognition Using EEG Signals", IEEE TAC 2023 (arXiv:2202.06509).

PR-PL is the single highest-reported cross-subject SEED method in our verified
literature table (93.06±5.12 single-session / 85.56±4.78 cross-session LOSO). It is
**transductive**: it uses unlabeled target data via (a) DANN-style domain-adversarial
alignment and (b) pseudo-labeled pairwise learning on the target. We reproduce it to
audit whether that headline survives leak-free model selection — the core
honest-benchmark question (oracle best-target-epoch vs honest source-val selection).

Architecture (paper §IV-B, verbatim dims):
  * feature extractor f : 310 → 64 → ReLU → 64 → ReLU → 64
  * discriminator d (GRL): 64 → 64 → ReLU → dropout → 1   (domain adversarial)
  * bilinear interaction S (64×64): h(f(x), µc) = f(x)ᵀ S µc ;  l = softmax_c h   (Eq. 5–6)
  * prototypes µc : source class-mean of f(x)                                     (Eq. 4)
  * pairwise similarity g(i,j) = cos(l_i, l_j) ∈ [0,1]                            (Eq. 10)

The loss terms (source/target pairwise BCE over the similarity matrix, prototype
orthogonality reg, domain-adversarial BCE) live in `experiments/run_prpl.py`, which
owns the transductive training loop; this module is the differentiable core.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_reversal import GradientReversalFunction


class PRPL(nn.Module):
    """PR-PL differentiable core (feature extractor + discriminator + bilinear S)."""

    def __init__(
        self,
        in_dim: int = 310,
        hidden: int = 64,
        feat_dim: int = 64,
        num_classes: int = 3,
        dropout: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim

        # f(·): 310-64-ReLU-64-ReLU-64 (paper §IV-B)
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, feat_dim),
        )
        # d(·): 64-64-ReLU-dropout-1 (sigmoid applied in the BCE-with-logits loss)
        self.discriminator = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # Bilinear interaction matrix S (Eq. 5) — unrestricted, randomly initialised.
        self.S = nn.Parameter(torch.empty(feat_dim, feat_dim))
        nn.init.xavier_uniform_(self.S)

        total = sum(p.numel() for p in self.parameters())
        print(f"[PR-PL] Total parameters: {total:,} "
              f"(f:310-{hidden}-{hidden}-{feat_dim}, S:{feat_dim}×{feat_dim})")

    # ------------------------------------------------------------------
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Sample features f(x). x: (B, 62, 5) or (B, 310) → (B, feat_dim)."""
        return self.feature_extractor(x.reshape(x.size(0), -1))

    def class_prototypes(self, f_src: torch.Tensor, y_src: torch.Tensor) -> torch.Tensor:
        """µc = mean source feature per class (Eq. 4). Returns (num_classes, feat_dim).

        Empty classes (absent from this batch) fall back to a zero prototype.
        """
        protos = []
        for c in range(self.num_classes):
            mask = y_src == c
            if mask.any():
                protos.append(f_src[mask].mean(dim=0))
            else:
                protos.append(torch.zeros(self.feat_dim, device=f_src.device))
        return torch.stack(protos, dim=0)

    def interaction(self, f: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
        """Interaction feature l = softmax_c( f S µcᵀ ) (Eq. 5–6). → (B, num_classes)."""
        h = (f @ self.S) @ protos.t()          # (B, num_classes)
        return F.softmax(h, dim=1)

    def domain_logits(self, f: torch.Tensor, lambda_: float) -> torch.Tensor:
        """Discriminator logits over GRL-reversed features (domain-adversarial)."""
        rev = GradientReversalFunction.apply(f, lambda_)
        return self.discriminator(rev).squeeze(1)

    # ------------------------------------------------------------------
    @staticmethod
    def similarity_matrix(l: torch.Tensor) -> torch.Tensor:
        """Pairwise cosine similarity of interaction features (Eq. 10). → (B, B) ∈ [0,1]."""
        ln = F.normalize(l, dim=1)
        return ln @ ln.t()

    def proto_orthogonality_reg(self, protos: torch.Tensor) -> torch.Tensor:
        """Soft regulariser R = ‖P̂ P̂ᵀ − I‖_F over unit-normed prototypes (Eq. 12).

        Encourages distinct (decorrelated) class prototypes; weighted by β in the loss.
        """
        p = F.normalize(protos, dim=1)
        gram = p @ p.t()
        eye = torch.eye(self.num_classes, device=protos.device)
        return torch.linalg.norm(gram - eye)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Inference convenience: returns interaction-feature class scores.

        Requires `prototypes` in kwargs (computed from source). Used at eval time.
        """
        protos = kwargs["prototypes"]
        f = self.features(x)
        l = self.interaction(f, protos)
        return {"logits": l, "features": f}
