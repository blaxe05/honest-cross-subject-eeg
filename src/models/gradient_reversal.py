"""Gradient Reversal Layer for domain-adversarial subject-invariant training.

This module implements the Gradient Reversal Layer (GRL) from:
    Ganin et al., "Domain-Adversarial Training of Neural Networks", JMLR 2016.

The GRL acts as an identity transform during the forward pass and negates
(and scales by lambda) the gradients flowing through it during the backward pass.
This enables adversarial training where the feature extractor is trained to
*confuse* a domain/subject classifier while the classifier tries to discriminate.

Lambda scheduling progressively increases the reversal strength from 0 to
``max_lambda`` over training, stabilising early-stage optimisation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    """Autograd function that reverses and scales gradients in the backward pass.

    During the forward pass, the input tensor is returned unchanged.
    During the backward pass, the gradient is multiplied by ``-lambda_``.

    Notes
    -----
    We use ``@staticmethod`` and the ``ctx`` mechanism to store ``lambda_``
    so that this function is compatible with ``torch.autograd``.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx,
                x: torch.Tensor,
                lambda_: float) -> torch.Tensor:
        """Forward pass — identity transform.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context for saving information needed in backward.
        x : torch.Tensor
            Input tensor of arbitrary shape.
        lambda_ : float
            Gradient reversal scaling factor.

        Returns
        -------
        torch.Tensor
            The input tensor, unchanged.
        """
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx,
                 grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Backward pass — negate and scale gradients.

        Parameters
        ----------
        ctx : FunctionCtx
            Autograd context containing saved ``lambda_``.
        grad_output : torch.Tensor
            Upstream gradient.

        Returns
        -------
        tuple[torch.Tensor, None]
            Negated/scaled gradient for ``x`` and ``None`` for ``lambda_``
            (not differentiable).
        """
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """Module wrapper around :class:`GradientReversalFunction`.

    Provides a convenient ``nn.Module`` interface with support for progressive
    lambda scheduling that ramps ``lambda`` from 0 to ``max_lambda`` over
    training.

    Parameters
    ----------
    max_lambda : float, optional
        Maximum gradient reversal coefficient (default: ``1.0``).
    progressive : bool, optional
        If ``True``, ``lambda`` is computed from a ``progress`` argument
        via the formula ``lambda = max_lambda * (2 / (1 + exp(-10 * p)) - 1)``
        where ``p ∈ [0, 1]``. If ``False``, ``lambda`` is fixed at
        ``max_lambda`` (default: ``True``).

    Examples
    --------
    >>> grl = GradientReversalLayer(max_lambda=1.0, progressive=True)
    >>> out = grl(features, progress=0.5)  # lambda ≈ 0.99
    """

    def __init__(self, max_lambda: float = 1.0, progressive: bool = True) -> None:
        super().__init__()
        self.max_lambda = max_lambda
        self.progressive = progressive
        self._current_lambda: float = 0.0

    # ------------------------------------------------------------------
    # Lambda scheduling
    # ------------------------------------------------------------------

    def _compute_lambda(self, progress: float) -> float:
        """Compute current lambda via a sigmoid schedule.

        Parameters
        ----------
        progress : float
            Training progress in ``[0, 1]`` (0 = start, 1 = end).

        Returns
        -------
        float
            Scheduled lambda value.
        """
        import math
        return float(self.max_lambda * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0))

    @property
    def current_lambda(self) -> float:
        """Return the most recently used lambda value."""
        return self._current_lambda

    def set_lambda(self, value: float) -> None:
        """Manually override the current lambda value.

        Parameters
        ----------
        value : float
            Desired lambda value.
        """
        self._current_lambda = value

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, progress: float | None = None,
                lambda_override: float | None = None) -> torch.Tensor:
        """Apply gradient reversal.

        Parameters
        ----------
        x : torch.Tensor
            Input features of arbitrary shape.
        progress : float or None, optional
            Training progress in ``[0, 1]`` used for progressive scheduling.
            Ignored when ``progressive=False`` or ``lambda_override`` is set.
        lambda_override : float or None, optional
            If provided, use this value directly instead of computing from
            the schedule.

        Returns
        -------
        torch.Tensor
            Same as input (forward identity); gradients are reversed in
            the backward pass.
        """
        if lambda_override is not None:
            self._current_lambda = lambda_override
        elif self.progressive and progress is not None:
            self._current_lambda = self._compute_lambda(progress)
        else:
            # Use max_lambda directly when not progressive
            if not self.progressive:
                self._current_lambda = self.max_lambda

        return GradientReversalFunction.apply(x, self._current_lambda)

    def extra_repr(self) -> str:
        return (f"max_lambda={self.max_lambda}, progressive={self.progressive}, "
                f"current_lambda={self._current_lambda:.4f}")
