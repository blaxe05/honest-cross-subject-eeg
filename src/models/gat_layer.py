"""Graph Attention Network (GAT) layers for spatial EEG graph processing.

This module implements the Graph Attention Network from:
    Veličković et al., "Graph Attention Networks", ICLR 2018.

Key design choices for the FBCGT-Net context:
- Supports *batched* adjacency matrices ``(B, N, N)`` **and** shared
  adjacency ``(N, N)`` that is broadcast across the batch.
- Masked attention: attention coefficients are set to ``-inf`` for
  unconnected node pairs before softmax, so the model only attends
  to neighbours defined by the adjacency matrix.
- Multi-head GAT supports both concatenation and mean-pooling of heads.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """Single-head Graph Attention layer.

    Computes attention-weighted message passing over a graph defined by
    an adjacency matrix (or fully-connected if no mask is supplied).

    Parameters
    ----------
    d_in : int
        Dimensionality of input node features.
    d_out : int
        Dimensionality of output node features.
    dropout : float, optional
        Dropout rate applied to attention coefficients (default: ``0.3``).
    negative_slope : float, optional
        Negative slope for the ``LeakyReLU`` in the attention mechanism
        (default: ``0.2``).
    use_bias : bool, optional
        Whether to add a learnable bias to the linear projection
        (default: ``True``).

    Notes
    -----
    Attention mechanism:
        e_ij = LeakyReLU(a^T [Wh_i || Wh_j])
        α_ij = softmax_j(e_ij)         (masked by adjacency)
        h'_i = σ(Σ_j α_ij · Wh_j)
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        dropout: float = 0.3,
        negative_slope: float = 0.2,
        use_bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.dropout = dropout
        self.negative_slope = negative_slope

        # Linear projection W ∈ R^{d_in × d_out}
        self.W = nn.Linear(d_in, d_out, bias=use_bias)

        # Attention parameters a ∈ R^{2*d_out}  (split into a_l, a_r)
        self.a_l = nn.Parameter(torch.empty(d_out, 1))
        self.a_r = nn.Parameter(torch.empty(d_out, 1))

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.attn_dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with Xavier uniform."""
        nn.init.xavier_uniform_(self.W.weight)
        if self.W.bias is not None:
            nn.init.zeros_(self.W.bias)
        nn.init.xavier_uniform_(self.a_l)
        nn.init.xavier_uniform_(self.a_r)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape ``(B, N, d_in)``.
        adj : torch.Tensor or None, optional
            Adjacency matrix of shape ``(B, N, N)`` or ``(N, N)``.
            Values > 0 indicate edges. If ``None``, a fully-connected
            graph is assumed.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - ``h_prime``: Updated node features ``(B, N, d_out)``.
            - ``attention``: Attention coefficients ``(B, N, N)``.
        """
        B, N, _ = x.shape

        # Linear projection: (B, N, d_out)
        Wh = self.W(x)

        # Compute attention scores
        # e_l[i] = Wh_i @ a_l,  e_r[j] = Wh_j @ a_r
        e_l = Wh @ self.a_l  # (B, N, 1)
        e_r = Wh @ self.a_r  # (B, N, 1)

        # Broadcast to get pairwise scores: e_ij = e_l_i + e_r_j
        # (B, N, 1) + (B, 1, N) → (B, N, N)
        e = e_l + e_r.transpose(-2, -1)
        e = self.leaky_relu(e)

        # Mask unconnected nodes
        if adj is not None:
            # Ensure adj is broadcastable to (B, N, N)
            if adj.dim() == 2:
                adj = adj.unsqueeze(0)  # (1, N, N)
            # Set attention for non-edges to -inf
            mask = (adj <= 0)
            e = e.masked_fill(mask, float("-inf"))

        # Softmax over neighbours
        attention = F.softmax(e, dim=-1)
        # Replace NaN from all-masked rows (isolated nodes) with zeros
        attention = attention.nan_to_num(0.0)
        attention = self.attn_dropout(attention)

        # Weighted aggregation
        h_prime = torch.bmm(attention, Wh)  # (B, N, d_out)

        return h_prime, attention

    def extra_repr(self) -> str:
        return (f"d_in={self.d_in}, d_out={self.d_out}, "
                f"dropout={self.dropout}, negative_slope={self.negative_slope}")


class MultiHeadGAT(nn.Module):
    """Multi-head Graph Attention Network layer.

    Runs multiple :class:`GraphAttentionLayer` heads in parallel and
    either concatenates or averages their outputs.

    Parameters
    ----------
    d_in : int
        Dimensionality of input node features.
    d_out : int
        Dimensionality of **each head's** output features.
    n_heads : int, optional
        Number of attention heads (default: ``4``).
    dropout : float, optional
        Dropout rate for attention coefficients (default: ``0.3``).
    negative_slope : float, optional
        LeakyReLU negative slope (default: ``0.2``).
    concat : bool, optional
        If ``True``, head outputs are concatenated (output dim =
        ``n_heads * d_out``). If ``False``, they are averaged (output
        dim = ``d_out``). Default: ``True``.
    residual : bool, optional
        If ``True``, add a skip connection from input to output
        (default: ``True``).

    Examples
    --------
    >>> layer = MultiHeadGAT(64, 16, n_heads=4, concat=True)
    >>> x = torch.randn(8, 62, 64)
    >>> adj = torch.ones(62, 62)
    >>> out, attn = layer(x, adj)
    >>> out.shape
    torch.Size([8, 62, 64])
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_heads: int = 4,
        dropout: float = 0.3,
        negative_slope: float = 0.2,
        concat: bool = True,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_heads = n_heads
        self.concat = concat
        self.residual = residual

        self.heads = nn.ModuleList([
            GraphAttentionLayer(
                d_in=d_in,
                d_out=d_out,
                dropout=dropout,
                negative_slope=negative_slope,
            )
            for _ in range(n_heads)
        ])

        # Output dimensionality
        self.out_dim = n_heads * d_out if concat else d_out

        # Residual projection (if input dim != output dim)
        if residual:
            if d_in != self.out_dim:
                self.res_proj = nn.Linear(d_in, self.out_dim, bias=False)
            else:
                self.res_proj = nn.Identity()
        else:
            self.res_proj = None

        self.norm = nn.LayerNorm(self.out_dim)
        self.act = nn.ELU()

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through all attention heads.

        Parameters
        ----------
        x : torch.Tensor
            Node features ``(B, N, d_in)``.
        adj : torch.Tensor or None, optional
            Adjacency matrix ``(B, N, N)`` or ``(N, N)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            - ``out``: Updated features ``(B, N, out_dim)``.
            - ``mean_attn``: Mean attention across heads ``(B, N, N)``.
        """
        head_outputs: list[torch.Tensor] = []
        head_attns: list[torch.Tensor] = []

        for head in self.heads:
            h, attn = head(x, adj)
            head_outputs.append(h)
            head_attns.append(attn)

        if self.concat:
            # Concatenate along feature dim: (B, N, n_heads * d_out)
            out = torch.cat(head_outputs, dim=-1)
        else:
            # Average: (B, N, d_out)
            out = torch.stack(head_outputs, dim=0).mean(dim=0)

        # Mean attention for visualisation
        mean_attn = torch.stack(head_attns, dim=0).mean(dim=0)

        # Residual connection
        if self.res_proj is not None:
            out = out + self.res_proj(x)

        out = self.norm(out)
        out = self.act(out)

        return out, mean_attn

    def extra_repr(self) -> str:
        return (f"d_in={self.d_in}, d_out={self.d_out}, n_heads={self.n_heads}, "
                f"concat={self.concat}, residual={self.residual}, "
                f"out_dim={self.out_dim}")
