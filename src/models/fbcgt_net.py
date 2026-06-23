"""FBCGT-Net: Frequency-Band-adaptive Cross-band Graph-Transformer Network.

This module integrates all sub-components into a single end-to-end
model for EEG-based emotion recognition:

1. **Band Embedding** — projects each band's 1-D DE feature to ``d_model``
   and adds learnable spatial positional encodings.
2. **FBAGL** — Frequency Band Adaptive Graph Learning with per-band
   static/dynamic adjacency fusion and multi-head GAT.
3. **CBSIT** — Cross-Band Spectral Interaction Transformer that models
   inter-band dependencies via self-attention.
4. **Classification Head** — maps the fused representation to emotion
   class logits.
5. **SI-PCL** — Subject-Invariant Prototypical Contrastive Learning for
   domain-adversarial training.

Expected input: ``(B, 62, 5)`` — batch of 62-channel, 5-band DE features.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fbagl import FrequencyBandAdaptiveGraphLearning
from .cbsit import CrossBandSpectralInteractionTransformer
from .si_pcl import SubjectInvariantPrototypicalContrastiveLearning


class FBCGTNet(nn.Module):
    """FBCGT-Net: complete EEG emotion recognition model.

    Parameters
    ----------
    num_channels : int
        Number of EEG channels (default: ``62``).
    num_bands : int
        Number of frequency bands (default: ``5``).
    num_classes : int
        Number of emotion classes.
    num_subjects : int
        Number of subjects for adversarial training.
    d_model : int
        Core feature dimensionality (default: ``64``).
    d_proj : int
        Projection dimensionality for SI-PCL (default: ``128``).
    d_node : int
        Node embedding dim for FBAGL adjacency learning (default: ``32``).
    n_heads : int
        Number of attention heads (default: ``4``).
    n_gat_layers : int
        Number of GAT layers per band in FBAGL (default: ``2``).
    n_cross_layers : int
        Number of Transformer encoder layers in CBSIT (default: ``2``).
    dropout : float
        Dropout probability (default: ``0.3``).
    temperature : float
        Temperature for SI-PCL prototype loss (default: ``0.07``).
    use_hypergraph : bool
        Enable the per-band hypergraph pathway in FBAGL (default: ``True``).
    n_hgnn_layers : int
        Number of hypergraph convolution layers per band (default: ``2``).
    num_learnable_hyperedges : int
        Extra learnable hyperedges beyond the neurophysiology prior
        (default: ``5``).
    channel_order : list[str] or None
        Electrode ordering for the neurophysiology hyperedge prior. If
        ``None``, the canonical SEED 62-channel order is used.
    fusion : str
        Pairwise/hypergraph fusion mode: ``'residual'`` (default),
        ``'gat_convex'`` or ``'convex'``.

    Examples
    --------
    >>> model = FBCGTNet(num_classes=3, num_subjects=15)
    >>> x = torch.randn(32, 62, 5)
    >>> out = model(x)
    >>> out['logits'].shape
    torch.Size([32, 3])
    """

    def __init__(
        self,
        num_channels: int = 62,
        num_bands: int = 5,
        num_classes: int = 3,
        num_subjects: int = 15,
        d_model: int = 64,
        d_proj: int = 128,
        d_node: int = 32,
        n_heads: int = 4,
        n_gat_layers: int = 2,
        n_cross_layers: int = 2,
        dropout: float = 0.3,
        temperature: float = 0.07,
        use_hypergraph: bool = True,
        n_hgnn_layers: int = 2,
        num_learnable_hyperedges: int = 5,
        channel_order: list[str] | None = None,
        fusion: str = "residual",
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.num_bands = num_bands
        self.num_classes = num_classes
        self.num_subjects = num_subjects
        self.d_model = d_model

        # ==============================================================
        # 1) Band Embedding: per-band Linear(1 → d_model) + spatial PE
        # ==============================================================
        self.band_embeddings = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(num_bands)
        ])
        # Learnable spatial positional encoding: (62, d_model)
        self.spatial_pos_encoding = nn.Parameter(
            torch.empty(num_channels, d_model)
        )
        nn.init.trunc_normal_(self.spatial_pos_encoding, std=0.02)

        # ==============================================================
        # 2) Frequency Band Adaptive Graph Learning
        # ==============================================================
        self.fbagl = FrequencyBandAdaptiveGraphLearning(
            num_channels=num_channels,
            num_bands=num_bands,
            d_model=d_model,
            d_node=d_node,
            n_heads=n_heads,
            n_layers=n_gat_layers,
            dropout=dropout,
            use_hypergraph=use_hypergraph,
            n_hgnn_layers=n_hgnn_layers,
            num_learnable_hyperedges=num_learnable_hyperedges,
            channel_order=channel_order,
            fusion=fusion,
        )

        # ==============================================================
        # 3) Cross-Band Spectral Interaction Transformer
        # ==============================================================
        self.cbsit = CrossBandSpectralInteractionTransformer(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_cross_layers,
            num_bands=num_bands,
            dropout=dropout,
        )

        # ==============================================================
        # 4) Classification Head
        # ==============================================================
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        # ==============================================================
        # 5) Subject-Invariant Prototypical Contrastive Learning
        # ==============================================================
        self.si_pcl = SubjectInvariantPrototypicalContrastiveLearning(
            d_model=d_model,
            d_proj=d_proj,
            num_classes=num_classes,
            num_subjects=num_subjects,
            temperature=temperature,
            dropout=dropout,
        )

        # ==============================================================
        # Weight initialisation
        # ==============================================================
        self._init_weights()
        self._print_param_count()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Apply Xavier/Kaiming initialisation to all sub-modules."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # Skip modules that have already been initialised by
                # their own __init__ (the init is idempotent anyway)
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Re-init prototypes with Xavier (they were init'd in SI-PCL too)
        nn.init.xavier_uniform_(self.si_pcl.prototypes)

    def _print_param_count(self) -> None:
        """Log total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"[FBCGTNet] Total parameters: {total:,} | "
            f"Trainable: {trainable:,}"
        )

    # ------------------------------------------------------------------
    # Adversarial (GRL) lambda control
    # ------------------------------------------------------------------

    def set_grl_lambda(self, value: float) -> None:
        """Set the gradient-reversal coefficient for the subject classifier.

        The :class:`~src.training.trainer.LOSOTrainer` calls this once per
        epoch with a sigmoid-scheduled value ramping ``0 → grl_max_lambda``.
        Without it the GRL's lambda stays at its ``0.0`` initialisation, so
        **no** reversed (adversarial) gradient reaches the feature extractor
        and the subject-invariance mechanism is silently inert.

        Parameters
        ----------
        value : float
            Gradient reversal strength (``λ``). ``0`` disables adversarial
            feedback; larger values push harder for subject invariance.
        """
        self.si_pcl.grl.set_lambda(value)

    def get_grl_lambda(self) -> float:
        """Return the GRL coefficient currently in effect."""
        return self.si_pcl.grl.current_lambda

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = False,
        progress: float | None = None,
    ) -> dict[str, Any]:
        """Full forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input DE features ``(B, C, 5)`` where ``C=62`` channels and
            ``5`` frequency bands.
        return_intermediates : bool, optional
            If ``True``, include adjacency matrices and full Transformer
            features in the output dict (default: ``False``).
        progress : float or None, optional
            Training progress ``[0, 1]`` for GRL scheduling.

        Returns
        -------
        dict[str, Any]
            Keys:
            - ``logits``: ``(B, num_classes)``
            - ``projected``: ``(B, d_proj)`` L2-normalised projections
            - ``subject_logits``: ``(B, num_subjects)``
            - ``band_weights``: ``(B, 5)``
            - ``features``: ``(B, d_model)`` fused features
            - ``adjacency_matrices``: list of 5 adj. matrices (if
              ``return_intermediates``)
            - ``full_features``: ``(B, C, 5, d_model)`` (if
              ``return_intermediates``)
        """
        B, C, num_bands = x.shape

        # ==============================================================
        # 1) Band Embedding
        # ==============================================================
        band_features: list[torch.Tensor] = []
        for b in range(self.num_bands):
            # Extract band b: (B, C, 1)
            x_b = x[:, :, b].unsqueeze(-1)

            # Project to d_model: (B, C, d_model)
            h_b = self.band_embeddings[b](x_b)

            # Add spatial positional encoding (broadcast over batch)
            h_b = h_b + self.spatial_pos_encoding.unsqueeze(0)  # (1, C, d_model)

            band_features.append(h_b)

        # ==============================================================
        # 2) FBAGL: per-band graph learning + GAT
        # ==============================================================
        graph_outputs, adjacency_matrices = self.fbagl(band_features)

        # ==============================================================
        # 3) CBSIT: cross-band Transformer
        # ==============================================================
        fused, band_weights, full_features = self.cbsit(graph_outputs)

        # ==============================================================
        # 4) Classification
        # ==============================================================
        logits = self.classifier(fused)  # (B, num_classes)

        # ==============================================================
        # 5) SI-PCL: projection + subject classifier
        # ==============================================================
        projected, subject_logits = self.si_pcl(fused, progress=progress)

        # ==============================================================
        # Build output dict
        # ==============================================================
        output: dict[str, Any] = {
            "logits": logits,
            "projected": projected,
            "subject_logits": subject_logits,
            "band_weights": band_weights,
            "features": fused,
        }

        if return_intermediates:
            output["adjacency_matrices"] = adjacency_matrices
            output["full_features"] = full_features

        return output

    def extra_repr(self) -> str:
        return (
            f"num_channels={self.num_channels}, num_bands={self.num_bands}, "
            f"num_classes={self.num_classes}, num_subjects={self.num_subjects}, "
            f"d_model={self.d_model}"
        )
