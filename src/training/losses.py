"""
Loss functions for FBCGT-Net EEG emotion recognition.

Implements label-smoothed cross-entropy, prototypical contrastive loss,
prototype consistency loss, subject adversarial loss, and a combined loss
that aggregates all components with configurable weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothedCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing.

    Parameters
    ----------
    smoothing : float
        Label smoothing factor in [0, 1). A value of 0.0 is equivalent
        to standard cross-entropy.
    reduction : str
        Reduction mode: ``'mean'`` or ``'sum'``.
    """

    def __init__(self, smoothing: float = 0.1, reduction: str = "mean") -> None:
        super().__init__()
        assert 0.0 <= smoothing < 1.0, "smoothing must be in [0, 1)"
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute label-smoothed cross-entropy.

        Parameters
        ----------
        logits : torch.Tensor
            Raw predictions of shape ``(batch, num_classes)``.
        targets : torch.Tensor
            Ground-truth class indices of shape ``(batch,)``.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)

        # One-hot with smoothing
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        loss = -(smooth_targets * log_probs).sum(dim=-1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class PrototypicalContrastiveLoss(nn.Module):
    """Subject-Invariant Prototypical Contrastive Learning (SI-PCL) loss.

    For each sample, pulls its projected feature toward the prototype of
    its emotion class and pushes it away from prototypes of other classes
    using an InfoNCE-style formulation.

    Parameters
    ----------
    temperature : float
        Temperature scaling parameter τ.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        projected: torch.Tensor,
        labels: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute prototypical contrastive loss.

        Parameters
        ----------
        projected : torch.Tensor
            L2-normalised projected features of shape ``(batch, d_proj)``.
        labels : torch.Tensor
            Emotion class indices of shape ``(batch,)``.
        prototypes : torch.Tensor
            Learnable class prototypes of shape ``(num_classes, d_proj)``.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        # Normalise both projected features and prototypes
        z = F.normalize(projected, dim=-1)
        p = F.normalize(prototypes, dim=-1)

        # Similarity to all prototypes: (batch, num_classes)
        sim = torch.mm(z, p.t()) / self.temperature

        # Cross-entropy against the correct prototype
        loss = F.cross_entropy(sim, labels)
        return loss


class PrototypeConsistencyLoss(nn.Module):
    """Prototype consistency regularisation loss.

    Encourages per-subject centroids of the same emotion class to be
    close to each other, reducing subject-specific representation drift.
    """

    def forward(
        self,
        projected: torch.Tensor,
        labels: torch.Tensor,
        subject_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute prototype consistency loss.

        For each emotion class, computes the per-subject centroid and then
        minimises the mean pairwise MSE among centroids of the same class.

        Parameters
        ----------
        projected : torch.Tensor
            Projected features of shape ``(batch, d_proj)``.
        labels : torch.Tensor
            Emotion class indices of shape ``(batch,)``.
        subject_ids : torch.Tensor
            Subject identifiers of shape ``(batch,)``.

        Returns
        -------
        torch.Tensor
            Scalar loss. Returns 0 if no class has centroids from ≥ 2 subjects.
        """
        device = projected.device
        unique_classes = labels.unique()
        unique_subjects = subject_ids.unique()

        total_loss = torch.tensor(0.0, device=device)
        num_pairs = 0

        for cls in unique_classes:
            cls_mask = labels == cls
            centroids: list[torch.Tensor] = []

            for subj in unique_subjects:
                subj_cls_mask = cls_mask & (subject_ids == subj)
                if subj_cls_mask.sum() == 0:
                    continue
                centroid = projected[subj_cls_mask].mean(dim=0)
                centroids.append(centroid)

            # Pairwise MSE among centroids of this class
            n = len(centroids)
            if n < 2:
                continue

            for i in range(n):
                for j in range(i + 1, n):
                    total_loss = total_loss + F.mse_loss(centroids[i], centroids[j])
                    num_pairs += 1

        if num_pairs > 0:
            total_loss = total_loss / num_pairs

        return total_loss


class SubjectAdversarialLoss(nn.Module):
    """Subject adversarial loss for domain-invariant learning.

    Standard cross-entropy applied to subject classification logits
    produced after gradient reversal. The gradient reversal layer
    is expected to be inside the model itself.
    """

    def forward(
        self,
        subject_logits: torch.Tensor,
        subject_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute subject adversarial loss.

        Parameters
        ----------
        subject_logits : torch.Tensor
            Subject classification logits of shape ``(batch, num_subjects)``.
        subject_ids : torch.Tensor
            True subject indices of shape ``(batch,)``.

        Returns
        -------
        torch.Tensor
            Scalar cross-entropy loss.
        """
        return F.cross_entropy(subject_logits, subject_ids)


class IRMPenalty(nn.Module):
    """Invariant Risk Minimization penalty (IRMv1, Arjovsky et al. 2019).

    **Contribution C1.** Each *subject* is treated as a distinct training
    *environment* drawn from its own structural causal model. Distribution-
    matching domain adaptation (DANN/GRL) only makes features statistically
    indistinguishable across subjects — a *sufficient but not necessary*
    condition that admits degenerate solutions. IRM instead requires that the
    **optimal classifier be simultaneously optimal across all environments**,
    i.e. the predictor built on top of the representation is *causally
    invariant* to the subject.

    The IRMv1 surrogate measures, per environment ``e``, the squared gradient
    of that environment's risk with respect to a dummy scalar classifier
    ``w`` held fixed at ``1.0``::

        penalty_e = || ∇_w  R_e(w · logits) ||²   evaluated at w = 1

    If the representation is invariant, every environment agrees on the
    optimal ``w`` (so each gradient is ~0). Averaging over environments gives
    the penalty; ``create_graph=True`` keeps it differentiable so the feature
    extractor is pushed toward invariance.

    Notes
    -----
    The penalty is only meaningful when a batch contains several environments
    each with enough samples — use a subject-stratified sampler
    (:class:`~src.data.samplers.SubjectStratifiedBatchSampler`).

    Parameters
    ----------
    min_env_samples : int
        Minimum samples an environment must contribute to be included in the
        penalty (default: ``2``).
    """

    def __init__(self, min_env_samples: int = 2) -> None:
        super().__init__()
        self.min_env_samples = min_env_samples

    @staticmethod
    def _env_penalty(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Squared gradient of a single environment's risk w.r.t. dummy scale."""
        scale = torch.ones((), device=logits.device, requires_grad=True)
        loss = F.cross_entropy(logits * scale, labels)
        grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
        return grad.pow(2).sum()

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        subject_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the mean IRMv1 penalty across subject-environments.

        Parameters
        ----------
        logits : torch.Tensor
            Emotion class logits ``(batch, num_classes)``.
        labels : torch.Tensor
            Emotion class indices ``(batch,)``.
        subject_ids : torch.Tensor
            Subject (environment) indices ``(batch,)``.

        Returns
        -------
        torch.Tensor
            Scalar penalty. Returns ``0`` if no environment has at least
            ``min_env_samples`` samples.
        """
        # The penalty needs autograd (it differentiates a per-environment risk
        # w.r.t. a dummy scale). During evaluation the criterion runs under
        # ``torch.no_grad()`` with detached logits, where this is both
        # impossible and pointless — return 0 so eval-time logging still works.
        if not torch.is_grad_enabled() or not logits.requires_grad:
            return torch.zeros((), device=logits.device)

        # IRM's per-environment double-backward (create_graph) is numerically
        # unstable under fp16 AMP, so force fp32 for the whole penalty.
        penalties: list[torch.Tensor] = []
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            for e in subject_ids.unique():
                mask = subject_ids == e
                if int(mask.sum()) < self.min_env_samples:
                    continue
                penalties.append(self._env_penalty(logits[mask], labels[mask]))

        if not penalties:
            return torch.zeros((), device=logits.device)
        return torch.stack(penalties).mean()


class GroupDRO:
    """Group Distributionally Robust Optimization (Sagawa et al., ICLR 2020).

    **Worst-group objective for cross-subject EEG.** Standard ERM minimises the
    *average* per-sample risk. Our per-subject audit shows the cross-subject
    mean is capped by a few hard-to-transfer subjects (e.g. SEED subject 13)
    while emotion is 100% decodable *within* every subject — a pure
    distribution-shift / worst-group regime. GroupDRO directly minimises the
    **worst training-subject risk** instead of the mean.

    It keeps an online weight ``q`` over all training groups (subjects) updated
    by exponentiated gradient: each step up-weights groups with higher loss,
    ``q_g ← q_g · exp(η · L_g)`` (renormalised). The objective is the
    ``q``-weighted group loss, so optimisation focuses on whichever subjects
    currently transfer worst. Needs several groups per batch — pair with
    :class:`~src.data.samplers.SubjectStratifiedBatchSampler` (as IRM does).

    This is **source-only**: groups are *training* subjects; no target data is
    used. Composes with IRM (invariance) — GroupDRO reweights, IRM constrains.

    Parameters
    ----------
    num_groups : int
        Number of training groups (subjects).
    eta : float
        Exponentiated-gradient step size η for the group-weight update.
    device : torch.device | None
        Device for the weight vector.
    """

    def __init__(self, num_groups: int, eta: float = 0.01, device=None) -> None:
        self.eta = eta
        self.num_groups = num_groups
        self.q = torch.ones(num_groups, device=device) / max(num_groups, 1)

    def __call__(
        self,
        per_sample_loss: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return the group-robust loss for one batch.

        Parameters
        ----------
        per_sample_loss : torch.Tensor
            Unreduced per-sample loss ``(batch,)`` (e.g. label-smoothed CE).
        group_ids : torch.Tensor
            Contiguous training-group (subject) index per sample ``(batch,)``.

        Returns
        -------
        torch.Tensor
            Scalar group-weighted loss (differentiable w.r.t. the model).
        """
        present = group_ids.unique()
        group_losses = torch.stack([
            per_sample_loss[group_ids == g].mean() for g in present
        ])
        idx = present.long()

        # Exponentiated-gradient update on the *global* q (detached): hard
        # groups accumulate weight across batches.
        with torch.no_grad():
            self.q[idx] = self.q[idx] * torch.exp(self.eta * group_losses.detach())
            self.q.clamp_min_(1e-12)
            self.q /= self.q.sum()

        # Weight this batch's groups by their (renormalised) global weight so
        # the loss magnitude stays comparable to a mean — stable when only a
        # subset of groups appears per batch (P×K sampling).
        w = self.q[idx]
        w = w / w.sum()
        return (w * group_losses).sum()


def coral_loss(source: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """CORAL — second-order (covariance) feature alignment (Sun & Saenko 2016).

    Aligns the feature covariances of the (labelled) source batch and the
    (unlabelled) target batch — a **transductive** domain-adaptation term.

    Parameters
    ----------
    source, target : torch.Tensor
        Feature batches ``(N_s, d)`` and ``(N_t, d)``.

    Returns
    -------
    torch.Tensor
        Scalar Frobenius distance between covariances, normalised by ``4 d²``.
    """
    d = source.size(1)
    s_c = source - source.mean(dim=0, keepdim=True)
    t_c = target - target.mean(dim=0, keepdim=True)
    cs = (s_c.t() @ s_c) / (source.size(0) - 1 + eps)
    ct = (t_c.t() @ t_c) / (target.size(0) - 1 + eps)
    return ((cs - ct) ** 2).sum() / (4 * d * d)


def mmd_rbf_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    sigmas: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
) -> torch.Tensor:
    """Multi-kernel RBF Maximum Mean Discrepancy (MMD²).

    A **transductive** distribution-alignment term: pulls the source and
    target feature *distributions* together via a sum of Gaussian kernels.

    Parameters
    ----------
    source, target : torch.Tensor
        Feature batches ``(N_s, d)`` and ``(N_t, d)``.
    sigmas : tuple[float, ...]
        Bandwidths of the RBF kernel mixture.

    Returns
    -------
    torch.Tensor
        Scalar MMD² estimate (≥ 0).
    """
    def _gram(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a2 = (a * a).sum(dim=1, keepdim=True)
        b2 = (b * b).sum(dim=1, keepdim=True)
        dist = a2 + b2.t() - 2.0 * (a @ b.t())
        dist = dist.clamp_min(0.0)
        k = torch.zeros_like(dist)
        for s in sigmas:
            k = k + torch.exp(-dist / (2.0 * s * s))
        return k

    return (
        _gram(source, source).mean()
        + _gram(target, target).mean()
        - 2.0 * _gram(source, target).mean()
    )


class CombinedLoss(nn.Module):
    """Combined multi-task loss for FBCGT-Net.

    Aggregates classification, prototypical contrastive, prototype
    consistency, subject adversarial, and IRM-invariance losses:

        L = L_cls + α · L_proto + β · L_consist + γ · L_adv + δ · L_IRM

    Parameters
    ----------
    alpha : float
        Weight for prototypical contrastive loss.
    beta : float
        Weight for prototype consistency loss.
    gamma : float
        Weight for subject adversarial loss.
    delta : float
        Weight for the IRM penalty (Contribution C1). Typically annealed
        from a small value to its target over training for stability.
    label_smoothing : float
        Smoothing factor for the classification loss.
    temperature : float
        Temperature for prototypical contrastive loss.
    irm_rescale : bool
        If ``True`` and ``delta > 1``, divide the whole loss by ``delta``
        after adding the penalty — the standard IRM trick that keeps the
        ERM-term gradient magnitude stable when the penalty weight is large.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.1,
        gamma: float = 0.3,
        delta: float = 0.0,
        epsilon: float = 0.0,
        zeta: float = 0.0,
        label_smoothing: float = 0.1,
        temperature: float = 0.07,
        irm_rescale: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon   # reconstruction (C3 disentanglement)
        self.zeta = zeta         # z_s → subject classification (C3)
        self.irm_rescale = irm_rescale

        self.cls_loss_fn = LabelSmoothedCrossEntropy(smoothing=label_smoothing)
        self.proto_loss_fn = PrototypicalContrastiveLoss(temperature=temperature)
        self.consist_loss_fn = PrototypeConsistencyLoss()
        self.adv_loss_fn = SubjectAdversarialLoss()
        self.irm_loss_fn = IRMPenalty()

    def forward(
        self,
        model_outputs: dict[str, torch.Tensor],
        labels: torch.Tensor,
        subject_ids: torch.Tensor,
        prototypes: torch.Tensor,
        external_cls: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the combined loss.

        Parameters
        ----------
        model_outputs : dict[str, torch.Tensor]
            Dictionary from the model forward pass. Expected keys:
            ``'logits'``, ``'projected'``, ``'subject_logits'``.
        labels : torch.Tensor
            Emotion class indices of shape ``(batch,)``.
        subject_ids : torch.Tensor
            Subject indices of shape ``(batch,)``.
        prototypes : torch.Tensor
            Learnable class prototypes of shape ``(num_classes, d_proj)``.
        external_cls : torch.Tensor | None
            If given, this scalar *replaces* the internal mean classification
            loss (used by GroupDRO, which supplies a worst-group-weighted CE).
            It then shares the same IRM rescaling as every other term.

        Returns
        -------
        total_loss : torch.Tensor
            Weighted sum of all losses.
        loss_dict : dict[str, float]
            Individual (detached) loss values for logging.
        """
        logits = model_outputs["logits"]
        projected = model_outputs["projected"]
        subject_logits = model_outputs["subject_logits"]

        # Classification loss (or the externally-supplied group-robust CE)
        cls_loss = external_cls if external_cls is not None else self.cls_loss_fn(logits, labels)

        # Prototypical contrastive loss
        if self.alpha > 0:
            proto_loss = self.proto_loss_fn(projected, labels, prototypes)
        else:
            proto_loss = torch.tensor(0.0, device=logits.device)

        # Prototype consistency loss
        if self.beta > 0:
            consist_loss = self.consist_loss_fn(projected, labels, subject_ids)
        else:
            consist_loss = torch.tensor(0.0, device=logits.device)

        # Subject adversarial loss
        if self.gamma > 0:
            adv_loss = self.adv_loss_fn(subject_logits, subject_ids)
        else:
            adv_loss = torch.tensor(0.0, device=logits.device)

        # IRM invariance penalty (Contribution C1)
        if self.delta > 0:
            irm_loss = self.irm_loss_fn(logits, labels, subject_ids)
        else:
            irm_loss = torch.tensor(0.0, device=logits.device)

        # Causal disentanglement (Contribution C3) — only when the model
        # provides the relevant tensors and the weights are active.
        recon_loss = torch.tensor(0.0, device=logits.device)
        subj_s_loss = torch.tensor(0.0, device=logits.device)
        if self.epsilon > 0 and "recon" in model_outputs and "feat_target" in model_outputs:
            recon_loss = F.mse_loss(model_outputs["recon"], model_outputs["feat_target"])
        if self.zeta > 0 and "subject_logits_s" in model_outputs:
            subj_s_loss = F.cross_entropy(model_outputs["subject_logits_s"], subject_ids)

        total_loss = (
            cls_loss
            + self.alpha * proto_loss
            + self.beta * consist_loss
            + self.gamma * adv_loss
            + self.delta * irm_loss
            + self.epsilon * recon_loss
            + self.zeta * subj_s_loss
        )

        # Standard IRM rescaling: when the penalty weight is large, divide the
        # whole objective by it so the ERM term's gradient magnitude stays
        # stable (keeps the optimiser well-conditioned). See Arjovsky et al.
        if self.irm_rescale and self.delta > 1.0:
            total_loss = total_loss / self.delta

        loss_dict = {
            "cls_loss": cls_loss.item(),
            "proto_loss": proto_loss.item(),
            "consist_loss": consist_loss.item(),
            "adv_loss": adv_loss.item(),
            "irm_loss": irm_loss.item(),
            "recon_loss": recon_loss.item(),
            "subj_s_loss": subj_s_loss.item(),
            "total_loss": total_loss.item(),
        }

        return total_loss, loss_dict

    def update_weights(
        self,
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
        delta: float | None = None,
        epsilon: float | None = None,
        zeta: float | None = None,
    ) -> None:
        """Dynamically update loss weights (for scheduling).

        Parameters
        ----------
        alpha, beta, gamma, delta, epsilon, zeta : float | None
            New weights for prototypical contrastive, prototype consistency,
            subject adversarial, IRM penalty, reconstruction, and z_s→subject
            losses respectively. ``None`` leaves the weight unchanged.
        """
        if alpha is not None:
            self.alpha = alpha
        if beta is not None:
            self.beta = beta
        if gamma is not None:
            self.gamma = gamma
        if delta is not None:
            self.delta = delta
        if epsilon is not None:
            self.epsilon = epsilon
        if zeta is not None:
            self.zeta = zeta
