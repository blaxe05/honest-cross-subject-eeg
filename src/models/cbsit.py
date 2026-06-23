"""Cross-Band Spectral Interaction Transformer (CBSIT).

This module captures **inter-band spectral interactions** using a
Transformer encoder that operates across the 5 frequency bands *for
each EEG channel independently*.

Architecture overview:
1. Stack per-band features to ``(B, C, 5, d_model)``.
2. Reshape to ``(B*C, 5, d_model)`` — each channel is an independent
   sequence of 5 "band tokens".
3. Apply ``L`` pre-norm Transformer encoder layers with multi-head
   self-attention across bands.
4. Reshape back to ``(B, C, 5, d_model)``.
5. **Band-importance weighted pooling**: learn per-sample band weights
   via a softmax-gated linear layer and produce a compact
   ``(B, d_model)`` representation.

The pre-norm (LayerNorm → Attention → Residual → LayerNorm → FFN →
Residual) formulation follows the conventions from Xiong et al., 2020
("On Layer Normalization in the Transformer Architecture").
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FeedForward(nn.Module):
    """Position-wise feed-forward network.

    Parameters
    ----------
    d_model : int
        Input/output dimensionality.
    expansion : int
        FFN hidden-layer expansion factor (default: ``4``).
    dropout : float
        Dropout probability (default: ``0.3``).
    """

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * d_model, d_model),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TransformerEncoderBlock(nn.Module):
    """Pre-norm Transformer encoder block.

    Parameters
    ----------
    d_model : int
        Model dimensionality.
    n_heads : int
        Number of attention heads.
    dropout : float
        Dropout probability.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _FeedForward(d_model, expansion=4, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor ``(B*C, 5, d_model)``.

        Returns
        -------
        torch.Tensor
            Output tensor ``(B*C, 5, d_model)``.
        """
        # Pre-norm self-attention + residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + attn_out

        # Pre-norm FFN + residual
        x = x + self.ffn(self.norm2(x))
        return x


class CrossBandSpectralInteractionTransformer(nn.Module):
    """CBSIT — Transformer for cross-band spectral interaction modelling.

    Parameters
    ----------
    d_model : int
        Feature dimensionality (default: ``64``).
    n_heads : int
        Number of attention heads (default: ``4``).
    n_layers : int
        Number of Transformer encoder layers (default: ``2``).
    num_bands : int
        Number of frequency bands (default: ``5``).
    dropout : float
        Dropout probability (default: ``0.3``).

    Examples
    --------
    >>> cbsit = CrossBandSpectralInteractionTransformer()
    >>> bands = [torch.randn(8, 62, 64) for _ in range(5)]
    >>> fused, weights, full = cbsit(bands)
    >>> fused.shape, weights.shape, full.shape
    (torch.Size([8, 64]), torch.Size([8, 5]), torch.Size([8, 62, 5, 64]))
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        num_bands: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.num_bands = num_bands

        # Learnable band-position embeddings
        self.band_pos_embed = nn.Parameter(
            torch.empty(1, num_bands, d_model)
        )
        nn.init.trunc_normal_(self.band_pos_embed, std=0.02)

        # Transformer encoder blocks
        self.encoder_layers = nn.ModuleList([
            _TransformerEncoderBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        # Band-importance weighted pooling
        # Operates on channel-mean features per band
        self.band_importance = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self._init_importance_weights()

    def _init_importance_weights(self) -> None:
        for m in self.band_importance.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        band_features: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        band_features : list[torch.Tensor]
            List of ``num_bands`` tensors, each ``(B, C, d_model)`` where
            ``C`` is the number of EEG channels.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            - ``fused``: Weighted-pooled representation ``(B, d_model)``.
            - ``band_weights``: Importance weights ``(B, num_bands)``.
            - ``full_features``: Full per-channel-per-band features
              ``(B, C, num_bands, d_model)`` after the Transformer.
        """
        B, C, D = band_features[0].shape
        num_bands = self.num_bands

        # --- Stack bands → (B, C, 5, d_model) ---
        stacked = torch.stack(band_features, dim=2)  # (B, C, 5, D)

        # --- Reshape to (B*C, 5, d_model) ---
        x = stacked.reshape(B * C, num_bands, D)

        # --- Add band positional embeddings ---
        x = x + self.band_pos_embed  # broadcast (1, 5, D)

        # --- Transformer encoder ---
        for layer in self.encoder_layers:
            x = layer(x)

        x = self.final_norm(x)

        # --- Reshape back → (B, C, 5, d_model) ---
        full_features = x.reshape(B, C, num_bands, D)

        # --- Band-importance weighted pooling ---
        # Mean over channels: (B, 5, D)
        channel_mean = full_features.mean(dim=1)  # (B, 5, D)

        # Importance scores per band: (B, 5, 1) → (B, 5)
        importance_logits = self.band_importance(channel_mean).squeeze(-1)  # (B, 5)
        band_weights = F.softmax(importance_logits, dim=-1)                 # (B, 5)

        # Weighted sum across bands: (B, D)
        # channel_mean: (B, 5, D), band_weights: (B, 5) → (B, 5, 1)
        fused = (channel_mean * band_weights.unsqueeze(-1)).sum(dim=1)  # (B, D)

        return fused, band_weights, full_features

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, n_heads={self.n_heads}, "
                f"n_layers={self.n_layers}, num_bands={self.num_bands}")
