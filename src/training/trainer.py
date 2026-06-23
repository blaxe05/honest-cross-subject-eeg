"""
Leave-One-Subject-Out (LOSO) Trainer for FBCGT-Net.

Implements the complete training loop with mixed-precision support,
gradient reversal lambda scheduling, early stopping, checkpointing,
and experiment resumption.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data.samplers import SubjectStratifiedBatchSampler
from src.training.losses import CombinedLoss, GroupDRO, coral_loss, mmd_rbf_loss
from src.training.metrics import MetricTracker, compute_accuracy, compute_f1
from src.utils.logger import ExperimentLogger
from src.utils.seed_utils import set_seed


@dataclass
class ExperimentConfig:
    """Full experiment configuration.

    Parameters
    ----------
    experiment_name : str
        Human-readable experiment name.
    seed : int
        Global random seed.
    device : str
        Device string (``'cuda'``, ``'cpu'``, ``'mps'``).
    dataset_name : str
        Dataset identifier (``'seed'``, ``'seediv'``, ``'seedvii'``).
    data_dir : str
        Path to dataset root.
    num_channels : int
        Number of EEG channels.
    num_bands : int
        Number of frequency bands.
    num_classes : int
        Number of emotion classes.
    num_subjects : int
        Number of subjects in the dataset.
    d_model : int
        Model embedding dimension.
    d_proj : int
        Projection head dimension.
    d_node : int
        GAT node feature dimension.
    n_heads : int
        Number of attention heads.
    n_gat_layers : int
        Number of GAT layers.
    n_cross_layers : int
        Number of cross-band attention layers.
    dropout : float
        Dropout rate.
    lr : float
        Learning rate.
    weight_decay : float
        AdamW weight decay.
    batch_size : int
        Training batch size.
    epochs : int
        Maximum number of training epochs.
    early_stopping_patience : int
        Patience for early stopping.
    temperature : float
        Temperature for prototypical contrastive loss.
    alpha : float
        Weight for prototypical contrastive loss.
    beta : float
        Weight for prototype consistency loss.
    gamma : float
        Weight for subject adversarial loss.
    grl_max_lambda : float
        Maximum lambda for gradient reversal scheduling.
    label_smoothing : float
        Label smoothing factor.
    use_amp : bool
        Whether to use automatic mixed precision.
    model_kwargs : dict
        Additional keyword arguments for the model constructor.
    """

    # Experiment
    experiment_name: str = "fbcgt_experiment"
    seed: int = 42
    device: str = "cuda"

    # Data
    dataset_name: str = "seed"
    data_dir: str = "SEED/ExtractedFeatures"
    num_channels: int = 62
    num_bands: int = 5
    num_classes: int = 3
    num_subjects: int = 15

    # Model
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

    # Training
    lr: float = 0.001
    weight_decay: float = 0.0001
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
    scheduler: str = "cosine_restart"   # 'cosine_restart' | 'cosine' | 'none'
    feature_noise: float = 0.0          # std of Gaussian noise added to features (train aug)

    # IRM (Contribution C1)
    use_irm: bool = False
    irm_weight: float = 10.0          # target delta after annealing
    irm_anneal_epochs: int = 10       # epochs of ERM warm-up before full IRM
    subjects_per_batch: int = 8       # P in the P×K subject-stratified sampler

    # GroupDRO — worst-subject (distribution-shift robust) optimisation
    use_groupdro: bool = False
    groupdro_eta: float = 0.01        # exponentiated-gradient step size η

    # Source-only model selection (DomainBed "training-domain validation"):
    # hold out a fraction of each SOURCE subject's TRIALS as validation, pick the
    # checkpoint by source-val accuracy, and evaluate the target ONCE at that
    # epoch. Removes the target-label leak of best-test-epoch (oracle) selection
    # — the honest protocol for a source-only DG claim. Split is by trial to
    # avoid within-trial window leakage into validation.
    use_source_val: bool = False
    source_val_frac: float = 0.2
    # 'trial'   : hold out a fraction of each subject's trials (within-subject
    #             validator — measures fit, blind to domain shift).
    # 'subject' : hold out whole source SUBJECTS as the validator (leave-source-
    #             subjects-out — measures the cross-subject transfer the DG
    #             objectives actually improve; the principled DG selector).
    source_val_mode: str = "trial"

    # VREx — variance-of-risk-extrapolation across subject environments
    # (Krueger et al. 2021). Penalises the VARIANCE of per-subject training
    # risk rather than reweighting it; survives train-loss saturation (where
    # GroupDRO degenerated to ERM) because it constrains risk geometry, not
    # loss magnitude. Needs the P×K subject-stratified sampler (≥2 subj/batch).
    use_vrex: bool = False
    vrex_weight: float = 1.0          # target β after annealing
    vrex_anneal_epochs: int = 10      # epochs of ERM warm-up before full β

    # Causal disentanglement (Contribution C3)
    epsilon: float = 0.0              # reconstruction weight
    zeta: float = 0.0                 # z_s → subject classification weight

    # Two-stage SSL pretrain (DMMR-style): N epochs of self-supervised
    # cross-subject denoising reconstruction (the model's recon/feat_target
    # outputs) BEFORE the supervised stage, to seed a subject-invariant,
    # emotion-preserving encoder. No-op unless >0 AND the model emits a recon
    # target (`wants_supervision`); leaves all existing models unaffected.
    pretrain_epochs: int = 0

    # Transductive domain adaptation (hybrid headline path)
    use_transductive: bool = False    # align to unlabeled target-subject features
    align_method: str = "coral"       # 'coral' | 'mmd'
    align_weight: float = 1.0         # weight of the alignment loss
    use_adabn: bool = False           # recompute BatchNorm stats on target (AdaBN)
    # Pseudo-labeling self-training (transductive)
    use_pseudo_label: bool = False
    pl_threshold: float = 0.9         # confidence threshold for a pseudo-label
    pl_weight: float = 1.0            # weight of the pseudo-label loss
    pl_warmup_epochs: int = 10        # source-only epochs before pseudo-labeling

    # Extra model kwargs (e.g., shared_graph, cross_band mode)
    model_kwargs: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        """Load configuration from a YAML file.

        Parameters
        ----------
        path : str
            Path to the YAML config file.

        Returns
        -------
        ExperimentConfig
            Populated configuration instance.
        """
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        flat: dict[str, Any] = {}
        for section in raw.values():
            if isinstance(section, dict):
                flat.update(section)

        # Rename 'name' → 'experiment_name' if present
        if "name" in flat:
            flat["experiment_name"] = flat.pop("name")

        # Filter to known fields
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in flat.items() if k in known}

        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the config to a plain dictionary."""
        import dataclasses
        return dataclasses.asdict(self)


class LOSOTrainer:
    """Leave-One-Subject-Out cross-validation trainer.

    Parameters
    ----------
    config : ExperimentConfig
        Full experiment configuration.
    dataset : torch.utils.data.Dataset
        Complete dataset with attributes ``subject_ids`` (array of subject IDs
        per sample) and ``num_subjects``.
    model_class : Type[nn.Module]
        Model constructor (e.g., ``FBCGTNet``).
    """

    def __init__(
        self,
        config: ExperimentConfig,
        dataset: Any,
        model_class: Type[nn.Module],
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.model_class = model_class
        self.device = torch.device(
            config.device if config.device != "cuda" or torch.cuda.is_available() else "cpu"
        )

        self.exp_logger = ExperimentLogger(
            experiment_name=config.experiment_name,
            base_dir="results",
            config=config.to_dict(),
        )

        # Determine unique subjects
        if hasattr(dataset, "subject_ids"):
            self.unique_subjects = sorted(set(
                int(s) if isinstance(s, (int, np.integer)) else s
                for s in dataset.subject_ids
            ))
        else:
            self.unique_subjects = list(range(config.num_subjects))

        self.exp_logger.info(f"Subjects: {self.unique_subjects}")
        self.exp_logger.info(f"Device  : {self.device}")
        self.exp_logger.info(f"Dataset : {len(dataset)} samples")

    # ------------------------------------------------------------------
    # Model creation
    # ------------------------------------------------------------------

    def _create_model(self, num_train_subjects: int) -> nn.Module:
        """Instantiate a fresh model for a fold.

        Parameters
        ----------
        num_train_subjects : int
            Number of training subjects (for subject classifier head).

        Returns
        -------
        nn.Module
            Model on the configured device.
        """
        model = self.model_class(
            num_channels=self.config.num_channels,
            num_bands=self.config.num_bands,
            num_classes=self.config.num_classes,
            num_subjects=num_train_subjects,
            d_model=self.config.d_model,
            d_proj=self.config.d_proj,
            d_node=self.config.d_node,
            n_heads=self.config.n_heads,
            n_gat_layers=self.config.n_gat_layers,
            n_cross_layers=self.config.n_cross_layers,
            dropout=self.config.dropout,
            use_hypergraph=self.config.use_hypergraph,
            n_hgnn_layers=self.config.n_hgnn_layers,
            num_learnable_hyperedges=self.config.num_learnable_hyperedges,
            fusion=self.config.fusion,
            **self.config.model_kwargs,
        )
        return model.to(self.device)

    # ------------------------------------------------------------------
    # GRL lambda schedule
    # ------------------------------------------------------------------

    @staticmethod
    def _grl_lambda(epoch: int, total_epochs: int, max_lambda: float) -> float:
        """Compute gradient reversal lambda using a sigmoid schedule.

        Parameters
        ----------
        epoch : int
            Current epoch (0-indexed).
        total_epochs : int
            Total number of epochs.
        max_lambda : float
            Maximum lambda value.

        Returns
        -------
        float
            Current lambda value.
        """
        progress = epoch / max(total_epochs - 1, 1)
        return float(max_lambda * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0))

    @staticmethod
    def _trial_level_accuracy(
        logits: torch.Tensor,
        labels: torch.Tensor,
        trial_ids: torch.Tensor,
    ) -> float:
        """Trial-level accuracy via per-trial soft voting.

        Averages the (softmax) window predictions within each trial, takes
        the argmax, and compares to the trial's (constant) label. This is the
        standard SEED reporting protocol and is less noisy than per-window
        accuracy.

        Parameters
        ----------
        logits : torch.Tensor
            Window logits ``(N, num_classes)``.
        labels : torch.Tensor
            Per-window labels ``(N,)``.
        trial_ids : torch.Tensor
            Per-window trial id ``(N,)``.

        Returns
        -------
        float
            Trial-level accuracy in ``[0, 100]``.
        """
        probs = torch.softmax(logits.float(), dim=-1)
        correct = 0
        total = 0
        for tid in torch.unique(trial_ids):
            mask = trial_ids == tid
            trial_pred = probs[mask].mean(dim=0).argmax()
            trial_label = labels[mask][0]  # constant within a trial
            correct += int(trial_pred == trial_label)
            total += 1
        return 100.0 * correct / max(total, 1)

    def _source_val_split(
        self, train_indices: np.ndarray, frac: float, seed: int,
        mode: str = "trial",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Split training indices into (train_core, val) for source-only
        model selection.

        ``mode='trial'`` holds out whole *trials* from each source subject
        (within-subject validator; leak-free by trial). ``mode='subject'``
        holds out whole source *subjects* (leave-source-subjects-out — the
        validator itself experiences a subject shift, so it selects for the
        cross-subject transfer the DG objectives target).
        """
        rng = np.random.RandomState(seed)
        train_indices = np.asarray(train_indices)
        subj = np.array([self.dataset.subject_ids[i] for i in train_indices])

        if mode == "subject":
            uniq = np.unique(subj)
            n_val = max(1, int(round(frac * len(uniq))))
            val_subj = set(rng.choice(uniq, size=n_val, replace=False).tolist())
            val_mask = np.array([s in val_subj for s in subj])
            return train_indices[~val_mask], train_indices[val_mask]

        trials = np.array([self.dataset.trial_ids[i] for i in train_indices])
        val_mask = np.zeros(len(train_indices), dtype=bool)
        for s in np.unique(subj):
            s_trials = np.unique(trials[subj == s])
            n_val = max(1, int(round(frac * len(s_trials))))
            val_trials = set(rng.choice(s_trials, size=n_val, replace=False).tolist())
            val_mask |= np.array([
                (subj[i] == s) and (trials[i] in val_trials)
                for i in range(len(train_indices))
            ])
        return train_indices[~val_mask], train_indices[val_mask]

    @torch.no_grad()
    def _eval_loader(self, model, loader, use_amp: bool) -> tuple[float, float]:
        """Evaluate a loader → (trial-level accuracy, macro-F1).

        Trial-level when ``trial_id`` is present (standard SEED protocol),
        else window-level. No labels of this loader influence training — used
        for both source-val selection and target reporting.
        """
        model.eval()
        logits_l, labels_l, trials_l = [], [], []
        for batch in loader:
            features = batch["features"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(features)
            logits_l.append(out["logits"].cpu())
            labels_l.append(batch["label"])
            if "trial_id" in batch:
                trials_l.append(batch["trial_id"])
        logits = torch.cat(logits_l)
        labels = torch.cat(labels_l)
        f1 = compute_f1(logits, labels, average="macro")
        if trials_l:
            acc = self._trial_level_accuracy(logits, labels, torch.cat(trials_l))
        else:
            acc = compute_accuracy(logits, labels)
        return acc, f1

    # ------------------------------------------------------------------
    # AdaBN — adapt BatchNorm statistics to the (unlabeled) target domain
    # ------------------------------------------------------------------

    @staticmethod
    def _adabn_adapt(model: nn.Module, target_loader: DataLoader, device: torch.device) -> dict:
        """Recompute BatchNorm running stats on the target features (AdaBN).

        Li et al., "Adaptive Batch Normalization for practical domain
        adaptation", 2017. Replaces source BN statistics with target ones —
        a parameter-free transductive adaptation. Saves the original BN
        buffers and returns them so the caller can restore (keeps training
        unaffected).
        """
        bn_state: dict = {}
        for name, m in model.named_modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                bn_state[name] = (
                    m.running_mean.clone(), m.running_var.clone(),
                    m.num_batches_tracked.clone(), m.momentum,
                )
                m.reset_running_stats()
                m.momentum = None  # cumulative moving average over target
        model.train()
        with torch.no_grad():
            for batch in target_loader:
                feats = batch["features"].to(device, non_blocking=True)
                model(feats)
        model.eval()
        return bn_state

    @staticmethod
    def _restore_bn(model: nn.Module, bn_state: dict) -> None:
        """Restore BatchNorm buffers saved by :meth:`_adabn_adapt`."""
        for name, m in model.named_modules():
            if name in bn_state:
                rm, rv, nbt, mom = bn_state[name]
                m.running_mean.copy_(rm)
                m.running_var.copy_(rv)
                m.num_batches_tracked.copy_(nbt)
                m.momentum = mom

    # ------------------------------------------------------------------
    # Single fold training
    # ------------------------------------------------------------------

    def train_one_fold(
        self,
        fold_id: int,
        train_indices: list[int] | np.ndarray,
        test_indices: list[int] | np.ndarray,
        test_subject: int | str = -1,
    ) -> tuple[float, dict[str, Any] | None, dict[str, list[float]]]:
        """Train and evaluate on one LOSO fold.

        Parameters
        ----------
        fold_id : int
            Fold index.
        train_indices : array-like
            Indices into the dataset for training.
        test_indices : array-like
            Indices into the dataset for testing.
        test_subject : int or str
            Identifier of the held-out test subject.

        Returns
        -------
        best_acc : float
            Best test accuracy achieved (0-100).
        best_state : dict | None
            State dict of the best model.
        history : dict[str, list[float]]
            Training history with per-epoch metrics.
        """
        cfg = self.config
        self.exp_logger.log_fold_start(fold_id, test_subject)

        # ---- Source-validation split (honest, source-only model selection) ----
        train_indices = np.asarray(train_indices)
        val_loader = None
        if cfg.use_source_val:
            train_core, val_indices = self._source_val_split(
                train_indices, cfg.source_val_frac, cfg.seed + fold_id,
                mode=cfg.source_val_mode,
            )
            val_loader = DataLoader(
                Subset(self.dataset, val_indices.tolist()),
                batch_size=cfg.batch_size, shuffle=False, num_workers=0,
                pin_memory=self.device.type == "cuda",
            )
        else:
            train_core = train_indices

        # ---- Data loaders ----
        train_subset = Subset(self.dataset, train_core.tolist())
        test_subset = Subset(self.dataset, test_indices)

        if cfg.use_irm or cfg.use_groupdro or cfg.use_vrex:
            # IRM, GroupDRO and VREx all need each batch to contain several
            # subject-environments — use a P×K subject-stratified sampler.
            subset_subject_ids = np.array([
                self.dataset.subject_ids[i] for i in train_core
            ])
            batch_sampler = SubjectStratifiedBatchSampler(
                subset_subject_ids,
                batch_size=cfg.batch_size,
                subjects_per_batch=cfg.subjects_per_batch,
                seed=cfg.seed + fold_id,
            )
            train_loader = DataLoader(
                train_subset,
                batch_sampler=batch_sampler,
                num_workers=0,
                pin_memory=self.device.type == "cuda",
            )
        else:
            train_loader = DataLoader(
                train_subset,
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=self.device.type == "cuda",
                drop_last=False,
            )
        test_loader = DataLoader(
            test_subset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )

        # ---- Transductive target loader (unlabeled test-subject features) ----
        # For domain adaptation we align to the *unlabeled* target distribution.
        # Labels are never read — only features feed the alignment loss.
        target_loader = None
        target_iter = None
        needs_target_iter = cfg.use_transductive or cfg.use_pseudo_label
        if needs_target_iter or cfg.use_adabn:
            target_loader = DataLoader(
                test_subset,
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=self.device.type == "cuda",
                drop_last=needs_target_iter,
            )
            if needs_target_iter:
                target_iter = iter(target_loader)

        # ---- Build subject label mapping (training subjects only) ----
        train_subject_ids = np.array([
            self.dataset.subject_ids[i] for i in train_indices
        ])
        unique_train_subjects = sorted(set(int(s) for s in train_subject_ids))
        subject_map = {s: idx for idx, s in enumerate(unique_train_subjects)}
        num_train_subjects = len(unique_train_subjects)

        # ---- Model, loss, optimiser, scheduler ----
        set_seed(cfg.seed + fold_id)
        model = self._create_model(num_train_subjects)

        # Learnable prototypes
        prototypes = nn.Parameter(
            torch.randn(cfg.num_classes, cfg.d_proj, device=self.device) * 0.01
        )

        criterion = CombinedLoss(
            alpha=cfg.alpha,
            beta=cfg.beta,
            gamma=cfg.gamma,
            delta=0.0,  # IRM weight is annealed per-epoch below
            epsilon=cfg.epsilon,
            zeta=cfg.zeta,
            label_smoothing=cfg.label_smoothing,
            temperature=cfg.temperature,
        )

        # GroupDRO: online worst-subject reweighting over training subjects.
        groupdro = (
            GroupDRO(num_train_subjects, eta=cfg.groupdro_eta, device=self.device)
            if cfg.use_groupdro else None
        )

        optimizer = torch.optim.AdamW(
            list(model.parameters()) + [prototypes],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        # LR scheduler. The warm-restart default periodically spikes the LR
        # (destabilising in the overfitting regime); plain cosine decays
        # smoothly to 0 over training and is the more stable choice.
        if cfg.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.epochs
            )
        elif cfg.scheduler == "none":
            scheduler = torch.optim.lr_scheduler.ConstantLR(
                optimizer, factor=1.0, total_iters=1
            )
        else:  # 'cosine_restart' (original default)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=10, T_mult=2
            )

        # AMP scaler (only on CUDA). IRM's second-order (double-backward)
        # penalty is unstable under fp16 AMP, so disable AMP when IRM is on.
        use_amp = cfg.use_amp and self.device.type == "cuda" and not cfg.use_irm
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # ---- Training state ----
        best_acc = 0.0          # target accuracy AT the selected epoch (reported)
        best_select = -1.0      # selection score (source-val acc, or target acc legacy)
        best_f1 = 0.0
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        patience_counter = 0
        history: dict[str, list[float]] = {
            "train_loss": [], "test_loss": [],
            "train_acc": [], "test_acc": [],
        }

        # ---- Optional SSL pretrain (two-stage, DMMR-style) ----
        # Train encoder+decoder on the model's self-supervised cross-subject
        # denoising-reconstruction target ONLY (no classifier gradient), giving a
        # subject-invariant init before the supervised stage. Gated: no-op unless
        # pretrain_epochs>0 and the model emits a recon target. Uses a separate
        # optimizer so the supervised stage's momentum starts clean.
        if cfg.pretrain_epochs > 0 and getattr(model, "wants_supervision", False):
            pre_opt = torch.optim.AdamW(
                model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
            )
            for pe in range(cfg.pretrain_epochs):
                model.train()
                pre_total, pre_n = 0.0, 0
                for batch in train_loader:
                    features = batch["features"].to(self.device, non_blocking=True)
                    labels = batch["label"].to(self.device, non_blocking=True)
                    raw_subj = batch["subject_id"]
                    if cfg.feature_noise > 0.0:
                        features = features + torch.randn_like(features) * cfg.feature_noise
                    mapped_subj = torch.tensor(
                        [subject_map.get(int(s), 0) for s in raw_subj],
                        dtype=torch.long, device=self.device,
                    )
                    outputs = model(features, labels=labels, subject_ids=mapped_subj)
                    if "recon" not in outputs or "feat_target" not in outputs:
                        break  # model exposes no recon target — nothing to pretrain
                    recon_loss = F.mse_loss(outputs["recon"], outputs["feat_target"])
                    pre_opt.zero_grad(set_to_none=True)
                    recon_loss.backward()
                    pre_opt.step()
                    pre_total += recon_loss.item() * features.size(0)
                    pre_n += features.size(0)
                if pre_n == 0:
                    break  # no recon target on the first batch → skip pretrain entirely
                if pe % 5 == 0 or pe == cfg.pretrain_epochs - 1:
                    self.exp_logger.info(
                        f"  [pretrain] epoch {pe:03d} | recon={pre_total / pre_n:.4f}"
                    )

        for epoch in range(cfg.epochs):
            # Update GRL lambda
            grl_lambda = self._grl_lambda(epoch, cfg.epochs, cfg.grl_max_lambda)
            if hasattr(model, "set_grl_lambda"):
                model.set_grl_lambda(grl_lambda)

            # Update IRM penalty weight (delta): ERM warm-up, then full weight.
            # The warm-up lets the representation form before invariance is
            # enforced — the standard IRM annealing recipe.
            if cfg.use_irm:
                irm_delta = cfg.irm_weight if epoch >= cfg.irm_anneal_epochs else 1.0
                criterion.update_weights(delta=irm_delta)

            # VREx β annealing: ERM warm-up lets the representation form before
            # the across-environment risk-variance penalty is enforced.
            vrex_beta = (cfg.vrex_weight if epoch >= cfg.vrex_anneal_epochs
                         else 0.0) if cfg.use_vrex else 0.0

            # ========== TRAIN ==========
            model.train()
            train_tracker = MetricTracker(["loss", "accuracy"])

            for batch in train_loader:
                features = batch["features"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)
                raw_subj = batch["subject_id"]

                # Feature-space augmentation: additive Gaussian noise slows
                # memorisation and improves cross-subject generalisation.
                if cfg.feature_noise > 0.0:
                    features = features + torch.randn_like(features) * cfg.feature_noise

                # Map subject IDs to contiguous training indices
                mapped_subj = torch.tensor(
                    [subject_map.get(int(s), 0) for s in raw_subj],
                    dtype=torch.long,
                    device=self.device,
                )

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    # Models that build a supervised auxiliary target (e.g. ReconDG's
                    # cross-subject reconstruction) need labels/subject_ids in forward.
                    # All other models accept and ignore these via **kwargs.
                    if getattr(model, "wants_supervision", False):
                        outputs = model(features, labels=labels, subject_ids=mapped_subj)
                    else:
                        outputs = model(features)

                    # GroupDRO: replace the mean CE with a worst-subject-weighted
                    # CE computed over the subjects present in this batch.
                    external_cls = None
                    if groupdro is not None:
                        per_sample = F.cross_entropy(
                            outputs["logits"], labels, reduction="none",
                            label_smoothing=cfg.label_smoothing,
                        )
                        external_cls = groupdro(per_sample, mapped_subj)

                    total_loss, loss_dict = criterion(
                        outputs, labels, mapped_subj, prototypes,
                        external_cls=external_cls,
                    )

                    # VREx: penalise the VARIANCE of per-subject risk across the
                    # environments present in this batch (Krueger et al. 2021).
                    # Equalising risk across source subjects pushes the model to
                    # rely on features that perform consistently for everyone —
                    # invariance enforced on risk *geometry*, not loss magnitude.
                    if vrex_beta > 0.0:
                        per_sample = F.cross_entropy(
                            outputs["logits"], labels, reduction="none",
                            label_smoothing=cfg.label_smoothing,
                        )
                        present = mapped_subj.unique()
                        if present.numel() >= 2:
                            risks = torch.stack([
                                per_sample[mapped_subj == g].mean()
                                for g in present
                            ])
                            vrex_pen = risks.var(unbiased=False)
                            total_loss = total_loss + vrex_beta * vrex_pen
                            loss_dict["vrex_loss"] = vrex_pen.item()

                    # Transductive alignment to the unlabeled target subject:
                    # pull source & target feature distributions together.
                    if cfg.use_transductive:
                        try:
                            tbatch = next(target_iter)
                        except StopIteration:
                            target_iter = iter(target_loader)
                            tbatch = next(target_iter)
                        tfeat = tbatch["features"].to(self.device, non_blocking=True)
                        t_out = model(tfeat)
                        src_f = outputs["features"].float()
                        tgt_f = t_out["features"].float()
                        if cfg.align_method == "mmd":
                            align = mmd_rbf_loss(src_f, tgt_f)
                        else:
                            align = coral_loss(src_f, tgt_f)
                        total_loss = total_loss + cfg.align_weight * align
                        loss_dict["align_loss"] = align.item()

                    # Pseudo-labeling: self-train on confident target predictions
                    # (no true target labels used). Warm up on source first.
                    if cfg.use_pseudo_label and epoch >= cfg.pl_warmup_epochs:
                        try:
                            ptb = next(target_iter)
                        except StopIteration:
                            target_iter = iter(target_loader)
                            ptb = next(target_iter)
                        pfeat = ptb["features"].to(self.device, non_blocking=True)
                        p_out = model(pfeat)
                        p_logits = p_out["logits"]
                        with torch.no_grad():
                            conf, pl = p_logits.softmax(dim=-1).max(dim=-1)
                            keep = conf > cfg.pl_threshold
                        if keep.any():
                            pl_loss = F.cross_entropy(p_logits[keep], pl[keep])
                            total_loss = total_loss + cfg.pl_weight * pl_loss
                            loss_dict["pl_loss"] = pl_loss.item()
                            loss_dict["pl_frac"] = keep.float().mean().item()

                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    list(model.parameters()) + [prototypes], max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()

                acc = compute_accuracy(outputs["logits"], labels)
                bs = labels.size(0)
                train_tracker.update({"loss": total_loss.item(), "accuracy": acc}, n=bs)

            scheduler.step()
            train_metrics = train_tracker.result()

            # ========== EVALUATE ==========
            model.eval()

            # AdaBN: replace source BN stats with target ones before eval,
            # then restore so the next training epoch is unaffected.
            adabn_state = None
            if cfg.use_adabn and target_loader is not None:
                adabn_state = self._adabn_adapt(model, target_loader, self.device)

            test_tracker = MetricTracker(["loss", "accuracy"])
            all_logits: list[torch.Tensor] = []
            all_labels: list[torch.Tensor] = []
            all_trials: list[torch.Tensor] = []

            with torch.no_grad():
                for batch in test_loader:
                    features = batch["features"].to(self.device, non_blocking=True)
                    labels = batch["label"].to(self.device, non_blocking=True)
                    raw_subj = batch["subject_id"]

                    # For test, subject IDs may not be in the map; use 0 as placeholder
                    mapped_subj = torch.zeros(
                        labels.size(0), dtype=torch.long, device=self.device
                    )

                    with torch.amp.autocast("cuda", enabled=use_amp):
                        outputs = model(features)
                        total_loss, _ = criterion(
                            outputs, labels, mapped_subj, prototypes
                        )

                    acc = compute_accuracy(outputs["logits"], labels)
                    bs = labels.size(0)
                    test_tracker.update({"loss": total_loss.item(), "accuracy": acc}, n=bs)
                    all_logits.append(outputs["logits"].cpu())
                    all_labels.append(labels.cpu())
                    if "trial_id" in batch:
                        all_trials.append(batch["trial_id"].cpu())

            # Restore source BN stats so the next training epoch is unaffected.
            if adabn_state is not None:
                self._restore_bn(model, adabn_state)

            test_metrics = test_tracker.result()

            # Compute F1 (window-level)
            epoch_logits = torch.cat(all_logits, dim=0)
            epoch_labels = torch.cat(all_labels, dim=0)
            epoch_f1 = compute_f1(epoch_logits, epoch_labels, average="macro")

            # Trial-level (segment-voting) accuracy — the standard SEED protocol:
            # average each trial's window logits, then argmax. Used as the
            # primary metric for checkpoint/early-stopping selection.
            if all_trials:
                epoch_trials = torch.cat(all_trials, dim=0)
                trial_acc = self._trial_level_accuracy(
                    epoch_logits, epoch_labels, epoch_trials
                )
                test_metrics["accuracy"] = trial_acc

            # Log
            current_lr = optimizer.param_groups[0]["lr"]
            self.exp_logger.log_epoch(
                fold_id=fold_id,
                epoch=epoch,
                train_loss=train_metrics["loss"],
                test_loss=test_metrics["loss"],
                train_acc=train_metrics["accuracy"],
                test_acc=test_metrics["accuracy"],
                loss_components=loss_dict if epoch == 0 or (epoch + 1) % 5 == 0 else None,
                lr=current_lr,
            )

            history["train_loss"].append(train_metrics["loss"])
            history["test_loss"].append(test_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["test_acc"].append(test_metrics["accuracy"])

            # ---- Model selection ----
            # Honest source-only protocol: select the checkpoint by SOURCE-val
            # accuracy (never the target). The target's accuracy at the selected
            # epoch is what we report. Falls back to target-acc selection only if
            # source-val is disabled (legacy / transductive paths).
            if val_loader is not None:
                val_acc, _ = self._eval_loader(model, val_loader, use_amp)
                selection_score = val_acc
            else:
                selection_score = test_metrics["accuracy"]

            # ---- Early stopping / checkpointing ----
            if selection_score > best_select:
                best_select = selection_score
                best_acc = test_metrics["accuracy"]
                best_f1 = epoch_f1
                best_epoch = epoch
                best_state = {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "prototypes": prototypes.detach().cpu(),
                    "epoch": epoch,
                    "accuracy": best_acc,
                    "f1": best_f1,
                }
                patience_counter = 0

                # Save checkpoint
                ckpt_path = os.path.join(
                    self.exp_logger.get_checkpoint_dir(),
                    f"fold_{fold_id}_best.pt",
                )
                torch.save(best_state, ckpt_path)
            else:
                patience_counter += 1

            if patience_counter >= cfg.early_stopping_patience:
                self.exp_logger.info(
                    f"  Early stopping at epoch {epoch} (patience={cfg.early_stopping_patience})"
                )
                break

        self.exp_logger.log_fold_result(
            fold_id=fold_id,
            test_subject=test_subject,
            best_acc=best_acc,
            best_f1=best_f1,
            best_epoch=best_epoch,
        )

        return best_acc, best_state, history

    # ------------------------------------------------------------------
    # Full LOSO cross-validation
    # ------------------------------------------------------------------

    def run_loso(
        self,
        folds: list[int] | str = "all",
        resume: bool = False,
    ) -> dict[str, Any]:
        """Run full LOSO cross-validation.

        Parameters
        ----------
        folds : list[int] or str
            Which folds to run. ``'all'`` runs every subject.
            A list of ints runs only those fold indices.
        resume : bool
            If True, skip folds whose checkpoint already exists.

        Returns
        -------
        dict[str, Any]
            Summary dictionary with per-fold and aggregate results.
        """
        t0 = time.time()

        # Determine which folds to run
        if folds == "all":
            fold_ids = list(range(len(self.unique_subjects)))
        else:
            fold_ids = list(folds)

        subject_ids_array = np.array(self.dataset.subject_ids)

        for fold_id in fold_ids:
            test_subject = self.unique_subjects[fold_id]

            # Check for existing checkpoint (resume support)
            if resume:
                ckpt_path = os.path.join(
                    self.exp_logger.get_checkpoint_dir(),
                    f"fold_{fold_id}_best.pt",
                )
                if os.path.exists(ckpt_path):
                    self.exp_logger.info(
                        f"Fold {fold_id} checkpoint found, skipping (resume=True)"
                    )
                    # Load result from checkpoint
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    self.exp_logger.log_fold_result(
                        fold_id=fold_id,
                        test_subject=test_subject,
                        best_acc=ckpt.get("accuracy", 0.0),
                        best_f1=ckpt.get("f1", 0.0),
                        best_epoch=ckpt.get("epoch", 0),
                    )
                    continue

            # Split indices
            test_mask = subject_ids_array == test_subject
            test_indices = np.where(test_mask)[0].tolist()
            train_indices = np.where(~test_mask)[0].tolist()

            self.exp_logger.info(
                f"Fold {fold_id}: train={len(train_indices)}, test={len(test_indices)}"
            )

            self.train_one_fold(
                fold_id=fold_id,
                train_indices=train_indices,
                test_indices=test_indices,
                test_subject=test_subject,
            )

        elapsed = time.time() - t0
        self.exp_logger.info(f"Total training time: {elapsed / 60:.1f} minutes")

        # Generate summary
        summary = self.exp_logger.generate_summary()
        summary["elapsed_minutes"] = elapsed / 60

        # Save comprehensive results JSON
        results_path = os.path.join(self.exp_logger.experiment_dir, "results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return summary
