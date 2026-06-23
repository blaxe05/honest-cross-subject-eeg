"""SEED / SEED-IV differential-entropy feature loading for LOSO experiments.

Each *sample* is a single time-window's differential-entropy (DE) feature
of shape ``(62 channels, 5 bands)`` — matching the ``(B, 62, 5)`` input
contract of :class:`~src.models.fbcgt_net.FBCGTNet`. All trials, windows
and sessions for every subject are flattened into one flat sample table,
with a parallel ``subject_ids`` array used by the LOSO trainer to build
leave-one-subject-out folds.

Datasets
--------
**SEED** (``ExtractedFeatures[_4s]``):
    One ``{subject}_{date}.mat`` per subject-session (15 subjects × 3
    sessions). Keys ``de_LDS1 .. de_LDS15`` (15 trials), each
    ``(62, n_windows, 5)``. Emotion labels come from ``label.mat`` and are
    identical across sessions: ``[1,0,-1,...]`` mapped via
    ``{-1:0, 0:1, 1:2}`` → {negative, neutral, positive}.

**SEED-IV** (``eeg_feature_smooth/{session}/``):
    One ``{subject}_{date}.mat`` per subject within each of 3 session
    folders. Keys ``de_LDS1 .. de_LDS24`` (24 trials), each
    ``(62, n_windows, 5)``. Per-session labels in {0:neutral, 1:sad,
    2:fear, 3:happy} are taken from the experiment protocol.

Normalisation
-------------
The default ``per_subject`` z-score standardises each subject's features by
that subject's *own* mean/std (computed per channel-band element). This
removes subject-level DC offsets without using any emotion labels, and is
the standard, leak-free normalisation for cross-subject SEED protocols.
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset

from ..config import (
    SEED_LABEL_MAP,
    SEEDIV_SESSION_LABELS,
)
from .asymmetry import augment_features


# ======================================================================
# Dataset object
# ======================================================================

class EEGFeatureDataset(Dataset):
    """In-memory DE-feature dataset returning the trainer's batch dict.

    Parameters
    ----------
    features : np.ndarray
        DE features of shape ``(N, 62, 5)``.
    labels : np.ndarray
        Emotion class indices of shape ``(N,)``.
    subject_ids : np.ndarray
        Subject identifier per sample of shape ``(N,)``.
    trial_ids : np.ndarray or None
        Global trial identifier per sample of shape ``(N,)``. Windows from
        the same trial share an id, enabling trial-level (voting) evaluation.
        If ``None``, a per-sample fallback id is used.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        subject_ids: np.ndarray,
        trial_ids: np.ndarray | None = None,
    ) -> None:
        # Band dim is normally 5 (DE/PSD), but Phase-3 manifold features (e.g.
        # tangent-space covariance vectors) carry a different last-dim; the dataset
        # is otherwise feature-agnostic (the model flattens), so only require 3D.
        assert features.ndim == 3, features.shape
        assert len(features) == len(labels) == len(subject_ids)
        self.features = torch.from_numpy(features.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))
        # Kept as a plain array — the trainer indexes ``dataset.subject_ids``.
        self.subject_ids = np.asarray(subject_ids).astype(np.int64)
        self.num_subjects = int(len(np.unique(self.subject_ids)))
        if trial_ids is None:
            trial_ids = np.arange(len(features))
        self.trial_ids = np.asarray(trial_ids).astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "features": self.features[idx],
            "label": self.labels[idx],
            "subject_id": int(self.subject_ids[idx]),
            "trial_id": int(self.trial_ids[idx]),
        }


# ======================================================================
# Helpers
# ======================================================================

def _subject_from_filename(path: str) -> int:
    """Extract the integer subject id from a ``{subject}_{date}.mat`` name."""
    base = os.path.basename(path)
    m = re.match(r"(\d+)_", base)
    if m is None:
        raise ValueError(f"Cannot parse subject id from filename: {base}")
    return int(m.group(1))


def _per_subject_zscore(
    features: np.ndarray,
    subject_ids: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Z-score each subject's features by that subject's own statistics.

    Stats are computed per channel-band element over the subject's samples;
    no labels are used, so this is leak-free for cross-subject evaluation.
    """
    out = features.copy()
    for s in np.unique(subject_ids):
        mask = subject_ids == s
        mu = out[mask].mean(axis=0, keepdims=True)      # (1, 62, 5)
        sd = out[mask].std(axis=0, keepdims=True)       # (1, 62, 5)
        out[mask] = (out[mask] - mu) / (sd + eps)
    return out


def _normalize_features(
    features: np.ndarray,
    subject_ids: np.ndarray,
    scheme: str,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply a feature-normalisation scheme.

    Schemes
    -------
    ``'per_subject'``
        Z-score each subject by its own per-(channel,band) stats. Removes
        subject DC offset/scale; leak-free; the standard cross-subject choice.
    ``'per_subject_band'``
        Per-subject z-score with stats pooled across channels (per band only)
        — coarser, preserves spatial topography within a band.
    ``'per_sample'``
        Z-score each window independently across its 62×5 values. Removes
        per-trial amplitude drift; fully transductive-safe (no cross-sample stats).
    ``'global'``
        Z-score by global per-(channel,band) stats over all samples.
    ``'none'``
        Raw DE features.
    """
    if scheme in ("none", None):
        return features

    if scheme == "per_subject":
        return _per_subject_zscore(features, subject_ids, eps)

    if scheme == "per_subject_band":
        out = features.copy()
        for s in np.unique(subject_ids):
            mask = subject_ids == s
            mu = out[mask].mean(axis=(0, 1), keepdims=True)   # (1,1,5)
            sd = out[mask].std(axis=(0, 1), keepdims=True)    # (1,1,5)
            out[mask] = (out[mask] - mu) / (sd + eps)
        return out

    if scheme == "per_sample":
        mu = features.mean(axis=(1, 2), keepdims=True)        # (N,1,1)
        sd = features.std(axis=(1, 2), keepdims=True)         # (N,1,1)
        return (features - mu) / (sd + eps)

    if scheme == "global":
        mu = features.mean(axis=0, keepdims=True)             # (1,62,5)
        sd = features.std(axis=0, keepdims=True)              # (1,62,5)
        return (features - mu) / (sd + eps)

    raise ValueError(f"Unknown normalization scheme: {scheme!r}")


def _resolve_seed_dir(seed_dir: str) -> str:
    """Resolve a SEED features directory, tolerating a ``_4s``/``_1s`` suffix."""
    if os.path.isdir(seed_dir):
        return seed_dir
    for suffix in ("_4s", "_1s"):
        cand = seed_dir + suffix
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(f"SEED directory not found: {seed_dir}")


# ======================================================================
# SEED loader
# ======================================================================

def load_seed(
    seed_dir: str,
    feature_type: str = "de_LDS",
    n_trials: int = 15,
    normalize: str = "per_subject",
    feature_mode: str = "de",
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the SEED dataset into flat ``(features, labels, subject_ids)``.

    Parameters
    ----------
    seed_dir : str
        Path to ``ExtractedFeatures`` (``_4s``/``_1s`` suffix auto-resolved).
    feature_type : str
        Key prefix for the DE feature (default ``'de_LDS'``).
    n_trials : int
        Trials per session (default ``15``).
    normalize : str
        Normalisation scheme (see :func:`_normalize_features`).
    verbose : bool
        Print a short summary.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``features (N,62,5)``, ``labels (N,)``, ``subject_ids (N,)``,
        ``trial_ids (N,)`` (unique per subject-session-trial).
    """
    seed_dir = _resolve_seed_dir(seed_dir)
    label_path = os.path.join(seed_dir, "label.mat")
    raw_labels = sio.loadmat(label_path)["label"].ravel()  # length 15, values {-1,0,1}

    files = sorted(
        f for f in glob.glob(os.path.join(seed_dir, "*.mat"))
        if "label" not in os.path.basename(f)
    )

    feat_list: list[np.ndarray] = []
    lab_list: list[np.ndarray] = []
    subj_list: list[np.ndarray] = []
    trial_list: list[np.ndarray] = []
    trial_counter = 0

    for fpath in files:
        subject = _subject_from_filename(fpath)
        mat = sio.loadmat(fpath)
        for t in range(1, n_trials + 1):
            key = f"{feature_type}{t}"
            if key not in mat:
                continue
            arr = mat[key]                      # (62, W, 5)
            arr = np.transpose(arr, (1, 0, 2))  # (W, 62, 5)
            w = arr.shape[0]
            label = SEED_LABEL_MAP[int(raw_labels[t - 1])]
            feat_list.append(arr)
            lab_list.append(np.full(w, label, dtype=np.int64))
            subj_list.append(np.full(w, subject, dtype=np.int64))
            trial_list.append(np.full(w, trial_counter, dtype=np.int64))
            trial_counter += 1

    features = np.concatenate(feat_list, axis=0)
    labels = np.concatenate(lab_list, axis=0)
    subject_ids = np.concatenate(subj_list, axis=0)
    trial_ids = np.concatenate(trial_list, axis=0)

    # Asymmetry features are derived from the RAW DE, then normalised together.
    features = augment_features(features, feature_mode)
    features = _normalize_features(features, subject_ids, normalize)

    if verbose:
        _print_summary("SEED", features, labels, subject_ids)
    return features, labels, subject_ids, trial_ids


# ======================================================================
# SEED-IV loader
# ======================================================================

def load_seediv(
    seediv_dir: str,
    feature_type: str = "de_LDS",
    n_trials: int = 24,
    normalize: str = "per_subject",
    feature_mode: str = "de",
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the SEED-IV dataset into flat ``(features, labels, subject_ids)``.

    Parameters
    ----------
    seediv_dir : str
        Path to ``eeg_feature_smooth`` (contains session folders ``1/2/3``).
    feature_type : str
        Key prefix for the DE feature (default ``'de_LDS'``).
    n_trials : int
        Trials per session (default ``24``).
    normalize : str
        Normalisation scheme (see :func:`_normalize_features`).
    verbose : bool
        Print a short summary.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``features (N,62,5)``, ``labels (N,)``, ``subject_ids (N,)``,
        ``trial_ids (N,)`` (unique per subject-session-trial).
    """
    feat_list: list[np.ndarray] = []
    lab_list: list[np.ndarray] = []
    subj_list: list[np.ndarray] = []
    trial_list: list[np.ndarray] = []
    trial_counter = 0

    for session in (1, 2, 3):
        sess_dir = os.path.join(seediv_dir, str(session))
        if not os.path.isdir(sess_dir):
            continue
        session_labels = SEEDIV_SESSION_LABELS[session]  # length 24, values {0..3}
        for fpath in sorted(glob.glob(os.path.join(sess_dir, "*.mat"))):
            subject = _subject_from_filename(fpath)
            mat = sio.loadmat(fpath)
            for t in range(1, n_trials + 1):
                key = f"{feature_type}{t}"
                if key not in mat:
                    continue
                arr = mat[key]                      # (62, W, 5)
                arr = np.transpose(arr, (1, 0, 2))  # (W, 62, 5)
                w = arr.shape[0]
                label = int(session_labels[t - 1])
                feat_list.append(arr)
                lab_list.append(np.full(w, label, dtype=np.int64))
                subj_list.append(np.full(w, subject, dtype=np.int64))
                trial_list.append(np.full(w, trial_counter, dtype=np.int64))
                trial_counter += 1

    features = np.concatenate(feat_list, axis=0)
    labels = np.concatenate(lab_list, axis=0)
    subject_ids = np.concatenate(subj_list, axis=0)
    trial_ids = np.concatenate(trial_list, axis=0)

    # Asymmetry features are derived from the RAW DE, then normalised together.
    features = augment_features(features, feature_mode)
    features = _normalize_features(features, subject_ids, normalize)

    if verbose:
        _print_summary("SEED-IV", features, labels, subject_ids)
    return features, labels, subject_ids, trial_ids


# ======================================================================
# Convenience
# ======================================================================

def build_dataset(
    dataset_name: str,
    root_dir: str = ".",
    normalize: str = "per_subject",
    feature_mode: str = "de",
    verbose: bool = True,
) -> EEGFeatureDataset:
    """Build an :class:`EEGFeatureDataset` for ``'seed'`` or ``'seediv'``.

    Parameters
    ----------
    dataset_name : str
        ``'seed'`` or ``'seediv'``.
    root_dir : str
        Project root containing the ``SEED`` / ``SEED-IV`` folders.
    normalize : str
        Normalisation mode passed to the loader.
    verbose : bool
        Print a short summary.
    """
    name = dataset_name.lower()
    if name == "seed":
        seed_dir = os.path.join(root_dir, "SEED", "ExtractedFeatures")
        f, y, s, tr = load_seed(seed_dir, normalize=normalize,
                                feature_mode=feature_mode, verbose=verbose)
    elif name == "seediv":
        seediv_dir = os.path.join(root_dir, "SEED-IV", "eeg_feature_smooth")
        f, y, s, tr = load_seediv(seediv_dir, normalize=normalize,
                                  feature_mode=feature_mode, verbose=verbose)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name!r} (use 'seed' or 'seediv')")
    return EEGFeatureDataset(f, y, s, tr)


def _print_summary(
    name: str,
    features: np.ndarray,
    labels: np.ndarray,
    subject_ids: np.ndarray,
) -> None:
    uniq, counts = np.unique(labels, return_counts=True)
    print(
        f"[{name}] samples={len(features):,} | shape={features.shape[1:]} | "
        f"subjects={len(np.unique(subject_ids))} | "
        f"classes={dict(zip(uniq.tolist(), counts.tolist()))}"
    )
