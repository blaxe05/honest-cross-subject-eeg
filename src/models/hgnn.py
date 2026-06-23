"""Hypergraph Convolutional Network (HGNN) for higher-order EEG interactions.

Pairwise graphs (GAT/GCN) can only encode relations between *two* electrodes
at a time. Brain activity during emotion, however, is organised into
*functional networks* — groups of electrodes that co-activate as a unit
(e.g. the prefrontal valence network, the temporal emotional-memory
network). A **hypergraph** captures exactly this: a single *hyperedge* can
connect an arbitrary number of nodes, so one hyperedge represents one
functional region.

This module implements the hypergraph convolution of:
    Feng et al., "Hypergraph Neural Networks", AAAI 2019.
    Zhou et al., "Learning with Hypergraphs", NeurIPS 2006 (spectral basis).

Propagation rule (symmetric normalisation):

    X' = D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2} X Θ

where
    H   ∈ R^{N×M}  soft incidence matrix (node→hyperedge membership)
    W   ∈ R^{M×M}  diagonal learnable hyperedge weights (positive)
    D_v ∈ R^{N×N}  diagonal node degrees   (D_v[i] = Σ_e W[e] H[i,e])
    D_e ∈ R^{M×M}  diagonal hyperedge degrees (D_e[e] = Σ_i H[i,e])
    Θ              learnable feature transform.

**Novelty vs. prior EEG hypergraph work**: instead of building hyperedges
from a purely data-driven k-NN topology, we *initialise* the incidence
matrix from neurophysiologically-validated functional regions (frontal,
temporal, parietal, occipital, plus hemispheric-asymmetry edges) and then
let gradient descent *refine* them. Additional fully-learnable hyperedges
discover structure not covered by the prior. This bridges the neuroscience
prior with data-driven adaptation and yields interpretable hyperedges.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Canonical SEED / SEED-IV 62-channel order (from channel_62_pos.locs)
# ======================================================================

SEED_CHANNEL_ORDER: list[str] = [
    "Fp1", "Fpz", "Fp2", "AF3", "AF4",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8",
    "CB1", "O1", "Oz", "O2", "CB2",
]

# ======================================================================
# Neurophysiology-motivated functional hyperedges for emotion.
#
# Each entry maps a functional-region name to its constituent electrodes.
# Channels deliberately appear in MULTIPLE hyperedges (e.g. FC5 is both
# left-frontal and left-temporal) — this overlap is precisely what a
# hypergraph can represent and a pairwise graph cannot. Regions follow
# the affective-neuroscience literature: frontal asymmetry for valence
# (Davidson), temporal cortex for emotional memory, central for arousal,
# occipital for visual emotional processing.
# ======================================================================

NEURO_HYPEREDGES: dict[str, list[str]] = {
    "prefrontal":          ["Fp1", "Fpz", "Fp2", "AF3", "AF4"],
    "left_frontal":        ["F7", "F5", "F3", "F1", "FT7", "FC5", "FC3", "FC1"],
    "right_frontal":       ["F2", "F4", "F6", "F8", "FT8", "FC6", "FC4", "FC2"],
    "frontal_midline":     ["Fz", "FCz", "F1", "F2", "FC1", "FC2"],
    "left_temporal":       ["FT7", "T7", "TP7", "FC5", "C5", "CP5"],
    "right_temporal":      ["FT8", "T8", "TP8", "FC6", "C6", "CP6"],
    "central_motor":       ["C3", "C1", "Cz", "C2", "C4", "FC1", "FC2", "CP1", "CP2"],
    "centro_parietal":     ["CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"],
    "parietal":            ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8"],
    "parieto_occipital":   ["PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8"],
    "occipital":           ["CB1", "O1", "Oz", "O2", "CB2"],
    # Hemispheric asymmetry edges (frontal approach/withdrawal valence)
    "left_hemisphere_aff": ["Fp1", "AF3", "F7", "F5", "F3", "F1", "FC5", "FC3", "FC1"],
    "right_hemisphere_aff": ["Fp2", "AF4", "F8", "F6", "F4", "F2", "FC6", "FC4", "FC2"],
}


def build_neurophysiology_incidence(
    channel_order: list[str] | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Construct the prior incidence matrix from functional regions.

    Parameters
    ----------
    channel_order : list[str] or None, optional
        Ordered electrode names. Defaults to :data:`SEED_CHANNEL_ORDER`.

    Returns
    -------
    tuple[torch.Tensor, list[str]]
        - ``H_prior``: Binary incidence matrix ``(N, M_prior)`` where
          ``H_prior[i, e] = 1`` iff channel ``i`` belongs to hyperedge ``e``.
        - ``edge_names``: List of the ``M_prior`` functional-region names.
    """
    order = channel_order if channel_order is not None else SEED_CHANNEL_ORDER
    name_to_idx = {name: i for i, name in enumerate(order)}

    edge_names = list(NEURO_HYPEREDGES.keys())
    H = torch.zeros(len(order), len(edge_names))
    for e, ename in enumerate(edge_names):
        for ch in NEURO_HYPEREDGES[ename]:
            if ch in name_to_idx:
                H[name_to_idx[ch], e] = 1.0
    return H, edge_names


class HypergraphConv(nn.Module):
    """Single hypergraph convolution layer.

    Applies a *pre-computed* normalised incidence operator ``G`` (shared
    across the batch) followed by a learnable feature transform, residual
    connection, layer normalisation and an ELU non-linearity — mirroring
    the structure of :class:`MultiHeadGAT` for a fair pathway comparison.

    Parameters
    ----------
    d_in : int
        Input node-feature dimensionality.
    d_out : int
        Output node-feature dimensionality.
    dropout : float, optional
        Dropout applied to the transformed features (default: ``0.3``).
    residual : bool, optional
        Add a skip connection from input to output (default: ``True``).
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        dropout: float = 0.3,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out

        self.theta = nn.Linear(d_in, d_out)
        self.dropout = nn.Dropout(dropout)

        if residual:
            self.res_proj = (
                nn.Identity() if d_in == d_out else nn.Linear(d_in, d_out, bias=False)
            )
        else:
            self.res_proj = None

        self.norm = nn.LayerNorm(d_out)
        self.act = nn.ELU()

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.theta.weight)
        if self.theta.bias is not None:
            nn.init.zeros_(self.theta.bias)
        if isinstance(self.res_proj, nn.Linear):
            nn.init.xavier_uniform_(self.res_proj.weight)

    def forward(self, x: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Node features ``(B, N, d_in)``.
        G : torch.Tensor
            Normalised incidence operator ``(N, N)`` (broadcast over batch).

        Returns
        -------
        torch.Tensor
            Updated node features ``(B, N, d_out)``.
        """
        # Feature transform then hypergraph propagation: G @ (x Θ)
        h = self.theta(x)                    # (B, N, d_out)
        h = torch.matmul(G, h)               # (N, N) x (B, N, d_out) → (B, N, d_out)
        h = self.dropout(h)

        if self.res_proj is not None:
            h = h + self.res_proj(x)

        h = self.norm(h)
        h = self.act(h)
        return h

    def extra_repr(self) -> str:
        return f"d_in={self.d_in}, d_out={self.d_out}"


class HypergraphLearner(nn.Module):
    """Learnable hypergraph with neurophysiology-initialised hyperedges.

    Owns a soft incidence matrix ``H`` (initialised from functional brain
    regions and refined by gradient descent), positive hyperedge weights,
    and a stack of :class:`HypergraphConv` layers. The normalised operator
    ``G`` is recomputed each forward pass (cheap: ``O(N²M)``) so that the
    incidence and weights remain fully differentiable.

    Parameters
    ----------
    num_channels : int
        Number of EEG channels / hypergraph nodes (default: ``62``).
    d_model : int
        Node-feature dimensionality (default: ``64``).
    n_layers : int
        Number of stacked hypergraph convolution layers (default: ``2``).
    num_learnable_hyperedges : int
        Number of *extra* fully-learnable hyperedges added on top of the
        neurophysiology prior (default: ``5``).
    dropout : float
        Dropout probability (default: ``0.3``).
    channel_order : list[str] or None
        Electrode ordering for the prior. If ``None`` and
        ``num_channels == 62`` the canonical SEED order is used; otherwise
        no prior is applied and all hyperedges are learnable.
    prior_init_logit : float
        Logit magnitude used to seed prior memberships: members start at
        ``+prior_init_logit`` (sigmoid ≈ 0.88), non-members at the negative
        value (sigmoid ≈ 0.12). Default: ``2.0``.

    Examples
    --------
    >>> hg = HypergraphLearner(num_channels=62, d_model=64)
    >>> x = torch.randn(8, 62, 64)
    >>> out = hg(x)
    >>> out.shape
    torch.Size([8, 62, 64])
    """

    def __init__(
        self,
        num_channels: int = 62,
        d_model: int = 64,
        n_layers: int = 2,
        num_learnable_hyperedges: int = 5,
        dropout: float = 0.3,
        channel_order: list[str] | None = None,
        prior_init_logit: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.d_model = d_model
        self.n_layers = n_layers

        # ---------------------------------------------------------------
        # Build the neurophysiology prior (if channel count matches).
        # ---------------------------------------------------------------
        use_prior = (num_channels == 62) or (channel_order is not None)
        if use_prior:
            H_prior, edge_names = build_neurophysiology_incidence(channel_order)
            if H_prior.size(0) != num_channels:
                # Mismatch between provided order and node count → no prior.
                use_prior = False

        if use_prior:
            self.prior_edge_names: list[str] = edge_names
            num_prior = H_prior.size(1)
            # Seed incidence logits: members +L, non-members -L.
            prior_logits = (2.0 * H_prior - 1.0) * prior_init_logit  # (N, M_prior)
        else:
            self.prior_edge_names = []
            num_prior = 0
            prior_logits = torch.empty(num_channels, 0)

        self.num_prior_hyperedges = num_prior
        self.num_learnable_hyperedges = num_learnable_hyperedges
        self.num_hyperedges = num_prior + num_learnable_hyperedges

        # Learnable extra hyperedges seeded with small noise.
        learn_logits = 0.02 * torch.randn(num_channels, num_learnable_hyperedges)

        # Single incidence-logit parameter; sigmoid → soft membership (0, 1).
        self.incidence_logits = nn.Parameter(
            torch.cat([prior_logits, learn_logits], dim=1)
        )

        # Positive hyperedge weights (softplus of raw params → > 0).
        self.hyperedge_weight_raw = nn.Parameter(torch.zeros(self.num_hyperedges))

        # ---------------------------------------------------------------
        # Stacked hypergraph convolution layers.
        # ---------------------------------------------------------------
        self.layers = nn.ModuleList([
            HypergraphConv(d_model, d_model, dropout=dropout, residual=True)
            for _ in range(n_layers)
        ])

    def compute_incidence(self) -> torch.Tensor:
        """Return the soft incidence matrix ``H`` ``(N, M)`` in ``(0, 1)``."""
        return torch.sigmoid(self.incidence_logits)

    def _compute_operator(self) -> torch.Tensor:
        """Compute the symmetric-normalised hypergraph operator ``G``.

        Returns
        -------
        torch.Tensor
            Operator ``G = D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2}`` of
            shape ``(N, N)``.
        """
        eps = 1e-8
        H = self.compute_incidence()                       # (N, M)
        w = F.softplus(self.hyperedge_weight_raw) + eps     # (M,) positive

        # Degrees.
        d_v = (H * w.unsqueeze(0)).sum(dim=1)               # (N,)
        d_e = H.sum(dim=0)                                  # (M,)

        d_v_inv_sqrt = torch.rsqrt(d_v + eps)               # (N,)
        d_e_inv = 1.0 / (d_e + eps)                         # (M,)

        # G = D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2}
        # Fold W and D_e^{-1} into the columns of H.
        HW = H * (w * d_e_inv).unsqueeze(0)                 # (N, M)
        core = HW @ H.t()                                  # (N, N)
        G = d_v_inv_sqrt.unsqueeze(1) * core * d_v_inv_sqrt.unsqueeze(0)
        return G

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propagate node features over the learned hypergraph.

        Parameters
        ----------
        x : torch.Tensor
            Node features ``(B, N, d_model)``.

        Returns
        -------
        torch.Tensor
            Updated node features ``(B, N, d_model)``.
        """
        G = self._compute_operator()        # (N, N), shared across batch
        h = x
        for layer in self.layers:
            h = layer(h, G)
        return h

    def extra_repr(self) -> str:
        return (
            f"num_channels={self.num_channels}, d_model={self.d_model}, "
            f"n_layers={self.n_layers}, "
            f"num_prior_hyperedges={self.num_prior_hyperedges}, "
            f"num_learnable_hyperedges={self.num_learnable_hyperedges}"
        )
