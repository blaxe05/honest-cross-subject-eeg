"""RGNN-style reproduction (Workstream A2a) — learnable-adjacency graph network.

A faithful-enough reproduction of the RGNN backbone (Zhong et al., IEEE TAC 2020) for
the honest-benchmark audit. RGNN's published SEED cross-subject number is 85.30, and the
open question (RESULTS.md "Open hypotheses for the SOTA gap") is whether a *graph*
architecture genuinely transfers better than our flattened-DE MLP, or whether 85.30 is
inflated by oracle checkpoint selection + NodeDAT target adaptation.

This module reproduces RGNN's core inductive bias:
  * 62 EEG channels are graph nodes, each carrying its 5-band DE vector.
  * A **learnable, non-negative, symmetric, degree-normalised adjacency** (62×62) — the
    learned brain connectivity, the heart of RGNN.
  * Simple graph convolution: a few message-passing layers over that adjacency, then
    node pooling to a graph embedding.
  * A subject-adversarial head via GRL (the source-only analogue of RGNN's NodeDAT;
    NodeDAT proper also uses target data — that transductive variant is a later axis).

Run it through `experiments/run_audit.py`-style oracle-vs-honest selection to measure the
inflation, and compare its honest source-only accuracy against the SimpleMLP baseline
(~73). If they are close, the graph buys little and 85.30 is selection/target-driven.

Conforms to the trainer interface (`set_grl_lambda`; output dict with the standard keys).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient_reversal import GradientReversalLayer


class LearnableAdjacency(nn.Module):
    """Non-negative, symmetric, self-looped, degree-normalised 62×62 adjacency.

    Returns ``Â = D^{-1/2} (A + I) D^{-1/2}`` with ``A = relu((W + Wᵀ)/2)`` — the
    standard GCN renormalisation over a learned non-negative connectivity matrix.
    """

    def __init__(self, num_nodes: int = 62) -> None:
        super().__init__()
        # Small positive init so early propagation is near-uniform mixing.
        self.raw = nn.Parameter(torch.randn(num_nodes, num_nodes) * 0.01)
        self.register_buffer("eye", torch.eye(num_nodes))

    def forward(self) -> torch.Tensor:
        a = F.relu((self.raw + self.raw.t()) * 0.5)        # symmetric, non-negative
        a = a + self.eye                                   # self-loops
        deg = a.sum(dim=1)                                 # (N,)
        dinv = torch.rsqrt(deg.clamp_min(1e-6))
        return dinv.unsqueeze(1) * a * dinv.unsqueeze(0)   # D^-1/2 A D^-1/2


class GraphConv(nn.Module):
    """One graph-convolution layer: ``Â X W`` then GELU + dropout."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, N, in_dim); adj: (N, N)
        x = torch.einsum("ij,bjd->bid", adj, x)            # neighbourhood aggregation
        return self.drop(F.gelu(self.lin(x)))


class RGNN(nn.Module):
    """Learnable-adjacency graph network with subject-adversarial head.

    Parameters
    ----------
    num_channels : int
        Number of EEG channels = graph nodes (62).
    num_bands : int
        Per-node input feature dim (5 DE bands).
    num_classes, num_subjects : int
        Emotion classes and training subjects.
    d_model, d_proj, hidden : int
        Graph-embedding / projection / hidden widths.
    n_layers : int
        Number of graph-convolution layers.
    dropout : float
        Dropout probability.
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
        hidden: int = 64,
        n_layers: int = 2,
        dropout: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.adj = LearnableAdjacency(num_channels)

        dims = [num_bands] + [hidden] * (n_layers - 1) + [d_model]
        self.layers = nn.ModuleList(
            GraphConv(dims[i], dims[i + 1], dropout) for i in range(n_layers)
        )
        # Readout: concatenate ALL node embeddings (preserves channel identity) and
        # project to the graph embedding. Node-mean pooling collapsed the 62 channels
        # into one averaged vector — discarding which electrode each value came from,
        # the very structure SimpleMLP sees in its flat 310-d input — and starved the
        # classifier (train acc ~61%, test ~56%). Concat-readout restores it.
        self.readout = nn.Linear(num_channels * d_model, d_model)
        self.norm = nn.BatchNorm1d(d_model)

        self.classifier = nn.Linear(d_model, num_classes)
        self.projection = nn.Linear(d_model, d_proj)
        self.grl = GradientReversalLayer(max_lambda=1.0, progressive=True)
        self.subject_classifier = nn.Linear(d_model, num_subjects)

        total = sum(p.numel() for p in self.parameters())
        print(f"[RGNN] Total parameters: {total:,} (n_layers={n_layers})")

    def set_grl_lambda(self, value: float) -> None:
        self.grl.set_lambda(value)

    def get_grl_lambda(self) -> float:
        return self.grl.current_lambda

    def forward(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        # x: (B, num_channels, num_bands) — nodes carry their band-DE vector.
        B = x.size(0)
        adj = self.adj()
        h = x
        for layer in self.layers:
            h = layer(h, adj)                              # (B, N, d)
        g = self.norm(self.readout(h.reshape(B, -1)))      # concat-readout → (B, d_model)

        logits = self.classifier(g)
        projected = F.normalize(self.projection(g), dim=-1)
        subject_logits = self.subject_classifier(self.grl(g))
        band_weights = torch.zeros(B, self.num_bands, device=x.device)
        return {
            "logits": logits,
            "projected": projected,
            "subject_logits": subject_logits,
            "features": g,
            "band_weights": band_weights,
        }
