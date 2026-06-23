"""
Configuration dataclasses for FBCGT-Net EEG emotion recognition.

Provides structured configuration for data paths, model architecture,
training hyperparameters, and experiment settings. All configs support
YAML loading via the ``from_yaml`` classmethod.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import yaml


# ======================================================================
# Label definitions
# ======================================================================

# SEED: 15 trials per session, 3 emotion classes
# Original labels: 1 = positive, 0 = neutral, -1 = negative
# Mapped to:      2 = positive, 1 = neutral,  0 = negative
SEED_LABELS: list[int] = [1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1]
SEED_LABEL_MAP: dict[int, int] = {-1: 0, 0: 1, 1: 2}
SEED_CLASS_NAMES: list[str] = ["negative", "neutral", "positive"]

# SEED-IV: 24 trials per session, 4 emotion classes
# Labels: 0 = neutral, 1 = sad, 2 = fear, 3 = happy
SEEDIV_SESSION1_LABELS: list[int] = [
    1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3
]
SEEDIV_SESSION2_LABELS: list[int] = [
    2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1
]
SEEDIV_SESSION3_LABELS: list[int] = [
    1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0
]
SEEDIV_SESSION_LABELS: dict[int, list[int]] = {
    1: SEEDIV_SESSION1_LABELS,
    2: SEEDIV_SESSION2_LABELS,
    3: SEEDIV_SESSION3_LABELS,
}
SEEDIV_CLASS_NAMES: list[str] = ["neutral", "sad", "fear", "happy"]

# SEED-VII: 20 trials per session, 7 emotion classes
# Labels: 0=happy, 1=neutral, 2=disgust, 3=sad, 4=anger, 5=fear, 6=surprise
SEEDVII_CLASS_NAMES: list[str] = [
    "happy", "neutral", "disgust", "sad", "anger", "fear", "surprise"
]
SEEDVII_EMOTION_TO_LABEL: dict[str, int] = {
    "happy": 0,
    "neutral": 1,
    "disgust": 2,
    "sad": 3,
    "anger": 4,
    "fear": 5,
    "surprise": 6,
}

# Dataset metadata
NUM_CLASSES: dict[str, int] = {"seed": 3, "seediv": 4, "seedvii": 7}
NUM_SUBJECTS: dict[str, int] = {"seed": 15, "seediv": 15, "seedvii": 20}


# ======================================================================
# Data configuration
# ======================================================================

@dataclass
class DataConfig:
    """Configuration for EEG dataset paths and feature parameters.

    Parameters
    ----------
    root_dir : str
        Root directory of the project (parent of SEED, SEED-IV, SEED-VII).
    seed_dir : str
        Relative path to SEED extracted features.
    seediv_dir : str
        Relative path to SEED-IV smoothed EEG features.
    seedvii_feature_dir : str
        Relative path to SEED-VII EEG features.
    seedvii_label_dir : str
        Relative path to SEED-VII save_info directory.
    feature_type : str
        Feature type prefix in .mat keys (e.g. ``'de_LDS'``).
    window_size : int
        Sliding window size in seconds used during feature extraction.
        SEED has both 1s and 4s; SEED-IV uses 4s; SEED-VII uses 4s.
    num_channels : int
        Number of EEG electrodes.
    num_bands : int
        Number of frequency bands.
    band_names : list[str]
        Names of the frequency bands.
    """

    root_dir: str = "."
    seed_dir: str = "SEED/ExtractedFeatures"
    seediv_dir: str = "SEED-IV/eeg_feature_smooth"
    seedvii_feature_dir: str = "SEED-VII/EEG_features"
    seedvii_label_dir: str = "SEED-VII/save_info"
    feature_type: str = "de_LDS"
    window_size: int = 4
    num_channels: int = 62
    num_bands: int = 5
    band_names: list[str] = field(
        default_factory=lambda: ["delta", "theta", "alpha", "beta", "gamma"]
    )

    @property
    def seed_path(self) -> Path:
        """Absolute path to SEED features directory."""
        # Support window_size suffix: ExtractedFeatures_1s or ExtractedFeatures_4s
        base = self.seed_dir
        if not base.endswith(f"_{self.window_size}s"):
            # Check if the directory name already ends with a window size
            base_path = Path(self.root_dir) / base
            if not base_path.exists():
                # Try with window size suffix
                suffix_path = Path(self.root_dir) / f"{base}_{self.window_size}s"
                if suffix_path.exists():
                    return suffix_path
            return base_path
        return Path(self.root_dir) / base

    @property
    def seediv_path(self) -> Path:
        """Absolute path to SEED-IV features directory."""
        return Path(self.root_dir) / self.seediv_dir

    @property
    def seedvii_feature_path(self) -> Path:
        """Absolute path to SEED-VII features directory."""
        return Path(self.root_dir) / self.seedvii_feature_dir

    @property
    def seedvii_label_path(self) -> Path:
        """Absolute path to SEED-VII save_info directory."""
        return Path(self.root_dir) / self.seedvii_label_dir

    @classmethod
    def from_yaml(cls, path: str | Path) -> DataConfig:
        """Load DataConfig from a YAML file.

        Parameters
        ----------
        path : str or Path
            Path to the YAML configuration file.

        Returns
        -------
        DataConfig
            Populated configuration instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            cfg: dict[str, Any] = yaml.safe_load(f)
        data_cfg = cfg.get("data", cfg)
        return cls(**{k: v for k, v in data_cfg.items() if k in cls.__dataclass_fields__})


# ======================================================================
# Model configuration
# ======================================================================

@dataclass
class ModelConfig:
    """Configuration for FBCGT-Net model architecture.

    Parameters
    ----------
    d_model : int
        Hidden feature dimensionality.
    d_proj : int
        Projection head output dimensionality for contrastive learning.
    d_node : int
        Node embedding dimension for graph adjacency learning.
    n_heads : int
        Number of attention heads in GAT and cross-attention layers.
    n_gat_layers : int
        Number of stacked GAT layers per frequency band.
    n_cross_layers : int
        Number of cross-band transformer layers.
    dropout : float
        Dropout probability.
    use_hypergraph : bool
        Enable the per-band hypergraph pathway in FBAGL.
    n_hgnn_layers : int
        Number of hypergraph convolution layers per band.
    num_learnable_hyperedges : int
        Extra learnable hyperedges beyond the neurophysiology prior.
    """

    d_model: int = 64
    d_proj: int = 128
    d_node: int = 32
    n_heads: int = 4
    n_gat_layers: int = 2
    n_cross_layers: int = 2
    dropout: float = 0.3
    use_hypergraph: bool = True
    n_hgnn_layers: int = 2
    num_learnable_hyperedges: int = 5
    fusion: str = "residual"

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        """Load ModelConfig from a YAML file.

        Parameters
        ----------
        path : str or Path
            Path to the YAML configuration file.

        Returns
        -------
        ModelConfig
            Populated configuration instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            cfg: dict[str, Any] = yaml.safe_load(f)
        model_cfg = cfg.get("model", cfg)
        return cls(**{k: v for k, v in model_cfg.items() if k in cls.__dataclass_fields__})


# ======================================================================
# Training configuration
# ======================================================================

@dataclass
class TrainingConfig:
    """Configuration for training hyperparameters.

    Parameters
    ----------
    lr : float
        Initial learning rate.
    weight_decay : float
        L2 regularisation weight.
    batch_size : int
        Mini-batch size.
    epochs : int
        Maximum number of training epochs.
    early_stopping_patience : int
        Number of epochs without improvement before stopping.
    temperature : float
        Temperature for prototypical contrastive loss.
    alpha : float
        Weight for prototypical contrastive loss.
    beta : float
        Weight for prototype consistency loss.
    gamma : float
        Weight for subject adversarial loss.
    grl_max_lambda : float
        Maximum lambda for gradient reversal layer scheduling.
    label_smoothing : float
        Label smoothing factor for cross-entropy.
    use_amp : bool
        Whether to use automatic mixed precision training.
    """

    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 100
    early_stopping_patience: int = 15
    temperature: float = 0.07
    alpha: float = 0.5
    beta: float = 0.1
    gamma: float = 0.3
    grl_max_lambda: float = 1.0
    label_smoothing: float = 0.1
    use_amp: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        """Load TrainingConfig from a YAML file.

        Parameters
        ----------
        path : str or Path
            Path to the YAML configuration file.

        Returns
        -------
        TrainingConfig
            Populated configuration instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            cfg: dict[str, Any] = yaml.safe_load(f)
        train_cfg = cfg.get("training", cfg)
        return cls(**{k: v for k, v in train_cfg.items() if k in cls.__dataclass_fields__})


# ======================================================================
# Experiment configuration (top-level)
# ======================================================================

@dataclass
class ExperimentConfig:
    """Top-level experiment configuration combining all sub-configs.

    Parameters
    ----------
    data : DataConfig
        Dataset configuration.
    model : ModelConfig
        Model architecture configuration.
    training : TrainingConfig
        Training hyperparameters.
    seed : int
        Global random seed for reproducibility.
    device : str
        Compute device (``'cuda'``, ``'cpu'``, or ``'mps'``).
    results_dir : str
        Directory to save experiment results.
    experiment_name : str
        Name tag for the experiment run.
    dataset_name : str
        Active dataset: ``'seed'``, ``'seediv'``, or ``'seedvii'``.
    """

    # Class-level constants (not instance fields)
    NUM_CLASSES: ClassVar[dict[str, int]] = NUM_CLASSES
    NUM_SUBJECTS: ClassVar[dict[str, int]] = NUM_SUBJECTS

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seed: int = 42
    device: str = "cuda"
    results_dir: str = "results"
    experiment_name: str = "fbcgt_net"
    dataset_name: str = "seed"

    @property
    def num_classes(self) -> int:
        """Number of emotion classes for the active dataset."""
        return NUM_CLASSES[self.dataset_name]

    @property
    def num_subjects(self) -> int:
        """Number of subjects for the active dataset."""
        return NUM_SUBJECTS[self.dataset_name]

    @property
    def results_path(self) -> Path:
        """Full path to the results directory for this experiment."""
        return Path(self.results_dir) / self.experiment_name / self.dataset_name

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Load the full experiment configuration from a YAML file.

        The YAML file should have top-level keys ``data``, ``model``,
        ``training``, and optionally ``seed``, ``device``,
        ``results_dir``, ``experiment_name``, ``dataset_name``.

        Parameters
        ----------
        path : str or Path
            Path to the YAML configuration file.

        Returns
        -------
        ExperimentConfig
            Fully populated experiment configuration.

        Examples
        --------
        >>> cfg = ExperimentConfig.from_yaml("configs/seed.yaml")
        >>> cfg.num_classes
        3
        """
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)

        # Parse sub-configs
        data_dict = raw.get("data", {})
        model_dict = raw.get("model", {})
        training_dict = raw.get("training", {})

        data_cfg = DataConfig(
            **{k: v for k, v in data_dict.items() if k in DataConfig.__dataclass_fields__}
        )
        model_cfg = ModelConfig(
            **{k: v for k, v in model_dict.items() if k in ModelConfig.__dataclass_fields__}
        )
        training_cfg = TrainingConfig(
            **{k: v for k, v in training_dict.items() if k in TrainingConfig.__dataclass_fields__}
        )

        # Top-level scalars
        top_fields = {
            k: v for k, v in raw.items()
            if k in cls.__dataclass_fields__ and k not in ("data", "model", "training")
        }

        return cls(
            data=data_cfg,
            model=model_cfg,
            training=training_cfg,
            **top_fields,
        )

    def save_yaml(self, path: str | Path) -> None:
        """Serialise the configuration to a YAML file.

        Parameters
        ----------
        path : str or Path
            Output file path.
        """
        from dataclasses import asdict

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        cfg_dict = asdict(self)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(cfg_dict, f, default_flow_style=False, sort_keys=False)
