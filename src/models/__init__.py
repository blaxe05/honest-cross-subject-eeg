"""FBCGT-Net model components for EEG emotion recognition.

This package provides the full architecture:

- :class:`GradientReversalLayer` — reverses gradients for adversarial training.
- :class:`GraphAttentionLayer`, :class:`MultiHeadGAT` — graph attention layers.
- :class:`FrequencyBandAdaptiveGraphLearning` — per-band graph learning (FBAGL).
- :class:`CrossBandSpectralInteractionTransformer` — cross-band Transformer (CBSIT).
- :class:`SubjectInvariantPrototypicalContrastiveLearning` — SI-PCL losses.
- :class:`FBCGTNet` — the complete end-to-end model.
"""

from .gradient_reversal import GradientReversalFunction, GradientReversalLayer
from .gat_layer import GraphAttentionLayer, MultiHeadGAT
from .fbagl import FrequencyBandAdaptiveGraphLearning
from .cbsit import CrossBandSpectralInteractionTransformer
from .si_pcl import SubjectInvariantPrototypicalContrastiveLearning
from .fbcgt_net import FBCGTNet

__all__ = [
    "GradientReversalFunction",
    "GradientReversalLayer",
    "GraphAttentionLayer",
    "MultiHeadGAT",
    "FrequencyBandAdaptiveGraphLearning",
    "CrossBandSpectralInteractionTransformer",
    "SubjectInvariantPrototypicalContrastiveLearning",
    "FBCGTNet",
]
