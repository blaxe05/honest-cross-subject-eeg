"""Frequency Band Adaptive Graph Learning (FBAGL) module.

This module learns **band-specific** graph structures and performs graph
attention message passing independently for each of the 5 standard EEG
frequency bands (delta, theta, alpha, beta, gamma).

Each band pathway contains:
1. **Static adjacency** — learnable node embeddings whose outer product
   (with scaled-dot-product softmax) yields a fixed graph structure.
2. **Dynamic adjacency** — data-driven query/key projections that create
   sample-dependent graphs.
3. **Gated fusion** — a learnable sigmoid gate blends static and dynamic
   adjacencies.
4. **Multi-layer GAT** — two stacked multi-head GAT layers with residual
   connections process node features on the fused graph.

The module accepts raw differential entropy (DE) features of shape
``(B, 62, 5)`` and outputs per-band node representations of shape
``(B, 62, d_model)`` along with the learned adjacency matrices.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gat_layer import MultiHeadGAT
from .hgnn import HypergraphLearner


class _BandGraphPathway(nn.Module):
    """Single frequency-band graph learning and processing pathway.

    Parameters
    ----------
    num_channels : int
        Number of EEG channels (graph nodes).
    d_model : int
        Feature dimensionality after initial projection.
    d_node : int
        Dimensionality of static node embeddings for adjacency learning.
    n_heads : int
        Number of GAT attention heads.
    n_layers : int
        Number of stacked GAT layers.
    dropout : float
        Dropout probability.
    use_hypergraph : bool
        If ``True``, run a parallel hypergraph-convolution pathway and
        gate-fuse it with the GAT output to capture higher-order
        (functional-network) interactions (default: ``True``).
    n_hgnn_layers : int
        Number of hypergraph convolution layers (default: ``2``).
    num_learnable_hyperedges : int
        Extra fully-learnable hyperedges beyond the neurophysiology prior
        (default: ``5``).
    channel_order : list[str] or None
        Electrode ordering for the neurophysiology hyperedge prior.
    fusion : str
        How to fuse the GAT (pairwise) and hypergraph (higher-order)
        pathways (default: ``'residual'``):

        - ``'residual'`` — ReZero-style additive: ``h_gat + g * h_hyper``
          with scalar ``g`` initialised to ``0``. At init the output is
          *identical* to the GAT-only path, so the hypergraph can only
          help — it must earn a non-zero ``g`` through training.
        - ``'gat_convex'`` — convex blend ``p*h_gat + (1-p)*h_hyper`` with
          the gate biased toward GAT at init (``p ≈ 0.88``).
        - ``'convex'`` — convex blend initialised at ``p = 0.5`` (equal
          weighting; the original behaviour).
    """

    def __init__(
        self,
        num_channels: int = 62,
        d_model: int = 64,
        d_node: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.3,
        use_hypergraph: bool = True,
        n_hgnn_layers: int = 2,
        num_learnable_hyperedges: int = 5,
        channel_order: list[str] | None = None,
        fusion: str = "residual",
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.d_model = d_model
        self.d_node = d_node
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.use_hypergraph = use_hypergraph
        self.fusion = fusion

        # ---------------------------------------------------------------
        # Static adjacency: learnable node embeddings
        # ---------------------------------------------------------------
        self.node_embeddings = nn.Parameter(
            torch.empty(num_channels, d_node)
        )
        nn.init.xavier_uniform_(self.node_embeddings)

        # ---------------------------------------------------------------
        # Dynamic adjacency: query / key MLPs
        # ---------------------------------------------------------------
        self.query_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_node),
        )
        self.key_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_node),
        )

        # ---------------------------------------------------------------
        # Gated fusion scalar (initialized so gate ≈ 0.5)
        # ---------------------------------------------------------------
        self.gate_logit = nn.Parameter(torch.zeros(1))

        # ---------------------------------------------------------------
        # Stacked multi-head GAT layers
        # ---------------------------------------------------------------
        per_head_dim = d_model // n_heads
        self.gat_layers = nn.ModuleList()
        for i in range(n_layers):
            in_dim = d_model  # residual projections keep dim consistent
            self.gat_layers.append(
                MultiHeadGAT(
                    d_in=in_dim,
                    d_out=per_head_dim,
                    n_heads=n_heads,
                    dropout=dropout,
                    concat=True,       # concat → n_heads * per_head_dim = d_model
                    residual=True,
                )
            )

        # ---------------------------------------------------------------
        # Parallel hypergraph pathway (higher-order interactions)
        # ---------------------------------------------------------------
        if use_hypergraph:
            self.hypergraph = HypergraphLearner(
                num_channels=num_channels,
                d_model=d_model,
                n_layers=n_hgnn_layers,
                num_learnable_hyperedges=num_learnable_hyperedges,
                dropout=dropout,
                channel_order=channel_order,
            )
            # Fusion of GAT (pairwise) and hypergraph (higher-order) outputs.
            if fusion == "residual":
                # ReZero scalar, init 0 → output == GAT path at init.
                self.pathway_scale = nn.Parameter(torch.zeros(1))
            elif fusion == "gat_convex":
                # Convex gate biased toward GAT: sigmoid(2.0) ≈ 0.88.
                self.pathway_gate = nn.Parameter(torch.full((1,), 2.0))
            elif fusion == "convex":
                # Convex gate at sigmoid(0) = 0.5 (original behaviour).
                self.pathway_gate = nn.Parameter(torch.zeros(1))
            else:
                raise ValueError(
                    f"Unknown fusion mode: {fusion!r} "
                    f"(expected 'residual', 'gat_convex', or 'convex')"
                )
        else:
            self.hypergraph = None

        self._init_mlp_weights()

    def _init_mlp_weights(self) -> None:
        """Kaiming init for MLP layers."""
        for mlp in (self.query_mlp, self.key_mlp):
            for m in mlp.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _compute_static_adjacency(self) -> torch.Tensor:
        """Compute static adjacency from learned node embeddings.

        Returns
        -------
        torch.Tensor
            Adjacency matrix of shape ``(N, N)`` with values in ``[0, 1]``.
        """
        # Scaled dot-product: (N, d_node) @ (d_node, N) → (N, N)
        scale = math.sqrt(self.d_node)
        logits = self.node_embeddings @ self.node_embeddings.T / scale
        return F.softmax(logits, dim=-1)

    def _compute_dynamic_adjacency(self, x: torch.Tensor) -> torch.Tensor:
        """Compute data-driven adjacency from input features.

        Parameters
        ----------
        x : torch.Tensor
            Node features ``(B, N, d_model)``.

        Returns
        -------
        torch.Tensor
            Batch of adjacency matrices ``(B, N, N)``.
        """
        q = self.query_mlp(x)  # (B, N, d_node)
        k = self.key_mlp(x)    # (B, N, d_node)
        scale = math.sqrt(self.d_node)
        logits = torch.bmm(q, k.transpose(-2, -1)) / scale  # (B, N, N)
        return F.softmax(logits, dim=-1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through one band's graph pathway.

        Parameters
        ----------
        x : torch.Tensor
            Embedded band features ``(B, N, d_model)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - ``h``: Output node features ``(B, N, d_model)``.
            - ``adj``: Fused adjacency matrix ``(B, N, N)``.
        """
        B = x.size(0)

        # --- Adjacency learning ---
        A_static = self._compute_static_adjacency()        # (N, N)
        A_dynamic = self._compute_dynamic_adjacency(x)      # (B, N, N)

        gate = torch.sigmoid(self.gate_logit)                # scalar in (0, 1)
        # Broadcast static to batch dimension
        adj = gate * A_static.unsqueeze(0) + (1 - gate) * A_dynamic  # (B, N, N)

        # --- GAT (pairwise) pathway ---
        h_gat = x
        for gat in self.gat_layers:
            h_gat, _ = gat(h_gat, adj)

        # --- Hypergraph (higher-order) pathway + fusion ---
        if self.hypergraph is not None:
            h_hyper = self.hypergraph(x)                      # (B, N, d_model)
            if self.fusion == "residual":
                # ReZero additive: at init scale=0 → h == h_gat exactly.
                h = h_gat + self.pathway_scale * h_hyper
            else:
                # Convex blend ('gat_convex' or 'convex').
                p_gate = torch.sigmoid(self.pathway_gate)     # scalar in (0, 1)
                h = p_gate * h_gat + (1 - p_gate) * h_hyper
        else:
            h = h_gat

        return h, adj


class FrequencyBandAdaptiveGraphLearning(nn.Module):
    """FBAGL — learns per-band graph structures and processes EEG features.

    Parameters
    ----------
    num_channels : int
        Number of EEG channels / graph nodes (default: ``62``).
    num_bands : int
        Number of frequency bands (default: ``5``).
    d_model : int
        Hidden dimensionality (default: ``64``).
    d_node : int
        Node embedding dimensionality for adjacency learning (default: ``32``).
    n_heads : int
        Number of GAT attention heads (default: ``4``).
    n_layers : int
        Number of stacked GAT layers per band (default: ``2``).
    dropout : float
        Dropout probability (default: ``0.3``).
    use_hypergraph : bool
        Enable the parallel hypergraph pathway per band (default: ``True``).
    n_hgnn_layers : int
        Number of hypergraph convolution layers per band (default: ``2``).
    num_learnable_hyperedges : int
        Extra learnable hyperedges beyond the neurophysiology prior
        (default: ``5``).
    channel_order : list[str] or None
        Electrode ordering for the neurophysiology hyperedge prior.
    fusion : str
        Pairwise/hypergraph fusion mode: ``'residual'`` (default),
        ``'gat_convex'`` or ``'convex'``. See :class:`_BandGraphPathway`.

    Examples
    --------
    >>> fbagl = FrequencyBandAdaptiveGraphLearning()
    >>> band_feats = [torch.randn(8, 62, 64) for _ in range(5)]
    >>> outputs, adjs = fbagl(band_feats)
    >>> [o.shape for o in outputs]
    [torch.Size([8, 62, 64]), ...]
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 5,
        d_model: int = 64,
        d_node: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.3,
        use_hypergraph: bool = True,
        n_hgnn_layers: int = 2,
        num_learnable_hyperedges: int = 5,
        channel_order: list[str] | None = None,
        fusion: str = "residual",
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.num_bands = num_bands
        self.d_model = d_model
        self.use_hypergraph = use_hypergraph

        # Independent pathway per frequency band
        self.band_pathways = nn.ModuleList([
            _BandGraphPathway(
                num_channels=num_channels,
                d_model=d_model,
                d_node=d_node,
                n_heads=n_heads,
                n_layers=n_layers,
                dropout=dropout,
                use_hypergraph=use_hypergraph,
                n_hgnn_layers=n_hgnn_layers,
                num_learnable_hyperedges=num_learnable_hyperedges,
                channel_order=channel_order,
                fusion=fusion,
            )
            for _ in range(num_bands)
        ])

    def forward(
        self,
        band_features: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Process each band through its own graph pathway.

        Parameters
        ----------
        band_features : list[torch.Tensor]
            List of ``num_bands`` tensors, each of shape ``(B, N, d_model)``
            (already embedded from raw DE features).

        Returns
        -------
        tuple[list[torch.Tensor], list[torch.Tensor]]
            - ``outputs``: List of ``num_bands`` tensors ``(B, N, d_model)``.
            - ``adjacencies``: List of ``num_bands`` adjacency matrices
              ``(B, N, N)``.
        """
        assert len(band_features) == self.num_bands, (
            f"Expected {self.num_bands} band features, got {len(band_features)}"
        )

        outputs: list[torch.Tensor] = []
        adjacencies: list[torch.Tensor] = []

        for pathway, feats in zip(self.band_pathways, band_features):
            h, adj = pathway(feats)
            outputs.append(h)
            adjacencies.append(adj)

        return outputs, adjacencies

    def extra_repr(self) -> str:
        return (f"num_channels={self.num_channels}, num_bands={self.num_bands}, "
                f"d_model={self.d_model}")
