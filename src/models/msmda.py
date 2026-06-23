"""MS-MDA + SHOT for transductive cross-subject EEG emotion recognition.

This is the *transductive headline* path. Light domain adaptation (CORAL/AdaBN/
naive pseudo-labelling) capped at ~77% on SEED because the per-subject z-score
normalisation already aligns the input *marginals* — there is nothing left for
input-level DA to do. The 12-point gap to MS-MDA-style SOTA (~89%) lives in the
**deep feature** distribution, which requires:

1. **MS-MDA** (Chen et al., 2021) — a shared *common feature extractor* (CFE)
   feeding K per-source-domain branches (a *domain-specific feature extractor*
   DSFE_k + classifier DSC_k). Each branch aligns its own source subject to the
   target with a multi-kernel MMD on the *deep* DSFE features, and the K source
   classifiers are pushed to agree on the target (classifier discrepancy). The
   target prediction is the average over branches.

2. **SHOT** (Liang et al., ICML 2020) — after source training, *freeze the
   classifiers* (the source hypothesis) and adapt only the feature extractor on
   the unlabelled target by **information maximisation** (entropy minimisation +
   a diversity term that forbids the collapse-to-one-class failure that sank our
   naive pseudo-labelling) plus **centroid-based pseudo-labels** computed in
   feature space (robust to the model being confidently wrong on hard subjects).

Only the *model* lives here; the source-training and SHOT-adaptation procedures
live in ``experiments/run_msmda.py`` so this file stays import-light and unit
testable. Honest transductive protocol (fixed epochs, no target-label model
selection) is enforced by the runner.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Multi-kernel MMD (Gaussian), the MS-MDA deep-feature aligner
# ======================================================================

def gaussian_mmd(
    source: torch.Tensor,
    target: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
    fix_sigma: float | None = None,
) -> torch.Tensor:
    """Squared multi-kernel Gaussian MMD between two feature batches.

    Standard MS-MDA / DAN implementation: a sum of ``kernel_num`` RBF kernels
    whose bandwidths are geometrically spaced around the median pairwise
    distance of the pooled batch. Returns a non-negative scalar (0 = identical
    distributions in the RKHS).

    Parameters
    ----------
    source, target : torch.Tensor
        ``(n, d)`` and ``(m, d)`` deep-feature batches.
    """
    n = int(source.size(0))
    m = int(target.size(0))
    total = torch.cat([source, target], dim=0)            # (n+m, d)

    # Pairwise squared L2 distances over the pooled batch.
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    l2 = ((total0 - total1) ** 2).sum(2)                  # (n+m, n+m)

    if fix_sigma is not None:
        bandwidth = fix_sigma
    else:
        bandwidth = l2.detach().sum() / (total.size(0) ** 2 - total.size(0) + 1e-8)
    bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
    bandwidths = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernels = sum(torch.exp(-l2 / (bw + 1e-8)) for bw in bandwidths)  # (n+m, n+m)

    xx = kernels[:n, :n].mean()
    yy = kernels[n:, n:].mean()
    xy = kernels[:n, n:].mean()
    return xx + yy - 2.0 * xy


# ======================================================================
# MS-MDA model
# ======================================================================

class _MLP(nn.Module):
    """Small BatchNorm-GELU MLP block."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MSMDA(nn.Module):
    """Multi-source marginal distribution adaptation network (+ SHOT-ready heads).

    Parameters
    ----------
    num_channels, num_bands : int
        Input ``(B, num_channels, num_bands)``; flattened to their product.
    num_classes : int
        Emotion classes (SEED=3, SEED-IV=4).
    num_sources : int
        Number of source domains (LOSO: ``num_subjects - 1``).
    common_dim : int
        Width of the shared common feature.
    specific_dim : int
        Width of each per-source domain-specific feature (the SHOT feature space
        and the MMD alignment space).
    hidden : int
        Hidden width of the common extractor.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 5,
        num_classes: int = 3,
        num_sources: int = 14,
        common_dim: int = 64,
        specific_dim: int = 64,
        hidden: int = 256,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_sources = num_sources
        self.num_classes = num_classes
        self.specific_dim = specific_dim
        in_dim = num_channels * num_bands

        # Shared common feature extractor.
        self.cfe = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, common_dim),
            nn.BatchNorm1d(common_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Per-source domain-specific feature extractors + classifiers.
        self.dsfe = nn.ModuleList(
            _MLP(common_dim, specific_dim, dropout) for _ in range(num_sources)
        )
        self.dsc = nn.ModuleList(
            nn.Linear(specific_dim, num_classes) for _ in range(num_sources)
        )

        total = sum(p.numel() for p in self.parameters())
        print(f"[MSMDA] sources={num_sources} | Total parameters: {total:,}")

    # -- common feature ------------------------------------------------
    def common(self, x: torch.Tensor) -> torch.Tensor:
        """Shared common feature ``(B, common_dim)`` from raw ``(B, C, bands)``."""
        return self.cfe(x.reshape(x.size(0), -1))

    # -- single source branch -----------------------------------------
    def branch(self, common_feat: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(specific_feat, logits)`` for source branch ``k``."""
        feat = self.dsfe[k](common_feat)
        return feat, self.dsc[k](feat)

    # -- all branches on the target ------------------------------------
    def all_branches(self, common_feat: torch.Tensor) -> tuple[list, list]:
        """Run every branch on a (target) common feature.

        Returns ``(feats, logits_list)`` with one entry per source branch.
        """
        feats, logits = [], []
        for k in range(self.num_sources):
            f = self.dsfe[k](common_feat)
            feats.append(f)
            logits.append(self.dsc[k](f))
        return feats, logits

    # -- ensemble inference --------------------------------------------
    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Averaged-branch softmax probabilities ``(B, num_classes)`` on target."""
        common_feat = self.common(x)
        _, logits = self.all_branches(common_feat)
        probs = torch.stack([F.softmax(lg, dim=1) for lg in logits], dim=0)
        return probs.mean(0)

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Inference-style forward (ensemble logits), for eval convenience."""
        common_feat = self.common(x)
        feats, logits = self.all_branches(common_feat)
        probs = torch.stack([F.softmax(lg, dim=1) for lg in logits], dim=0).mean(0)
        return {
            "logits": torch.log(probs + 1e-8),   # log-prob ensemble (argmax-equivalent)
            "probs": probs,
            "common": common_feat,
        }


# ======================================================================
# Loss helpers
# ======================================================================

def classifier_discrepancy(logits_list: list[torch.Tensor]) -> torch.Tensor:
    """Mean pairwise L1 distance between branch softmax predictions on target.

    Encourages the K source classifiers to *agree* on the target — the
    MS-MDA discrepancy regulariser. ``logits_list`` are the per-branch target
    logits.
    """
    probs = [F.softmax(lg, dim=1) for lg in logits_list]
    n = len(probs)
    if n < 2:
        return probs[0].sum() * 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total = total + (probs[i] - probs[j]).abs().mean()
            pairs += 1
    return total / pairs


def information_maximization(probs: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """SHOT information-maximisation loss on target ensemble probabilities.

    ``L_IM = H(p | x)  -  H( E_x[p] )`` minimised:
    - **entropy term** ``mean_x H(p)`` → sharpen individual predictions;
    - **diversity term** ``- H(mean_x p)`` → keep the *batch-average* prediction
      near-uniform, forbidding the collapse-to-one-class that ruined naive PL.

    Parameters
    ----------
    probs : torch.Tensor
        ``(B, num_classes)`` target softmax probabilities (ensemble).
    """
    ent = -(probs * torch.log(probs + eps)).sum(1).mean()           # mean entropy
    mean_p = probs.mean(0)                                           # (num_classes,)
    div = -(mean_p * torch.log(mean_p + eps)).sum()                 # entropy of mean
    return ent - div


class SHOTModel(nn.Module):
    """Shared-backbone source model for SHOT + multi-source marginal alignment.

    A faithful-but-stronger reading of "SHOT + MS-MDA" than the per-source-branch
    :class:`MSMDA`: the classifier is **shared** and trained on *all* sources
    jointly (so it inherits the full ~73% source-only strength instead of
    fragmenting into K weak single-subject heads), while the *MS-MDA* idea is
    kept as **multi-source marginal alignment** — each source's marginal is
    pulled to the target in the shared feature space by a multi-kernel MMD.

    SHOT then freezes the classifier ``C`` (and the source-fit bottleneck BN in
    eval) and adapts the feature extractor ``F`` on the unlabelled target.

    Layout (mirrors the SimpleMLP backbone that scores ~73% so the source model
    starts from the same strength):
        F : Linear(in)->BN->GELU->Drop -> Linear->BN  (feature, feat_dim)
        C : weight-normalised Linear(feat_dim -> num_classes)
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 5,
        num_classes: int = 3,
        feat_dim: int = 64,
        hidden: int = 256,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        in_dim = num_channels * num_bands
        self.feature = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, feat_dim),
            nn.BatchNorm1d(feat_dim),
        )
        # weight-normalised classifier (SHOT convention)
        self.classifier = nn.utils.weight_norm(nn.Linear(feat_dim, num_classes))
        self.num_classes = num_classes
        total = sum(p.numel() for p in self.parameters())
        print(f"[SHOTModel] feat_dim={feat_dim} | Total parameters: {total:,}")

    def feat(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature(x.reshape(x.size(0), -1))

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        f = self.feat(x)
        logits = self.classifier(f)
        return {"logits": logits, "features": f}

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.classifier(self.feat(x)), dim=1)


class DANNModel(nn.Module):
    """Domain-adversarial network (Ganin et al., 2016) for transductive DG.

    The one standard transductive lever that can *restructure* features and flip
    target predictions (vs MMD/SHOT which only align/sharpen): a domain
    discriminator ``D`` is trained to tell source from target through a gradient
    reversal layer, forcing the feature extractor ``F`` to produce
    domain-invariant features. Optionally multi-source (``num_domains>2``): the
    discriminator predicts which subject (or target) a sample came from, a
    stronger alignment than binary source-vs-target.

    Backbone mirrors :class:`SHOTModel` so it starts from the same ~73% strength.
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 5,
        num_classes: int = 3,
        num_domains: int = 2,
        feat_dim: int = 64,
        hidden: int = 256,
        disc_hidden: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        in_dim = num_channels * num_bands
        self.feature = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, feat_dim),
            nn.BatchNorm1d(feat_dim),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)
        self.discriminator = nn.Sequential(
            nn.Linear(feat_dim, disc_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(disc_hidden, num_domains),
        )
        self.num_classes = num_classes
        total = sum(p.numel() for p in self.parameters())
        print(f"[DANNModel] domains={num_domains} feat_dim={feat_dim} | "
              f"Total parameters: {total:,}")

    def feat(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature(x.reshape(x.size(0), -1))

    def domain_logits(self, f: torch.Tensor, grl_lambda: float) -> torch.Tensor:
        from .gradient_reversal import GradientReversalFunction
        return self.discriminator(GradientReversalFunction.apply(f, grl_lambda))

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        f = self.feat(x)
        return {"logits": self.classifier(f), "features": f}

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.classifier(self.feat(x)), dim=1)


@torch.no_grad()
def shot_pseudo_labels(
    feats: torch.Tensor,
    probs: torch.Tensor,
    num_classes: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """SHOT self-supervised centroid pseudo-labels.

    Two-step deep-clustering assignment (Liang et al., 2020):
    1. Soft class centroids = prediction-weighted mean of L2-normalised feats;
       assign each sample to the nearest centroid (cosine).
    2. Recompute centroids from the hard assignment; reassign.

    Robust to a confidently-wrong classifier because it ignores the classifier
    boundary entirely and clusters in feature space.

    Parameters
    ----------
    feats : torch.Tensor
        ``(N, d)`` target features (the common feature).
    probs : torch.Tensor
        ``(N, num_classes)`` current target predictions.
    """
    f = F.normalize(feats, dim=1)                                   # (N, d)
    p = probs                                                       # (N, K)
    for _ in range(2):
        # centroids: (K, d) weighted by predictions
        centroids = p.t() @ f                                       # (K, d)
        centroids = centroids / (p.sum(0).unsqueeze(1) + eps)
        centroids = F.normalize(centroids, dim=1)
        dist = f @ centroids.t()                                    # cosine sim (N, K)
        pseudo = dist.argmax(1)                                     # (N,)
        p = F.one_hot(pseudo, num_classes).float()
    return pseudo
