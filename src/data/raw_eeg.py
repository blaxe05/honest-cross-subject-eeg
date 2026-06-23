"""Raw / preprocessed-EEG loader for Phase 3 (input-side feature lever).

Every method audited in Phase 2 operated on the *precomputed* differential-entropy
(DE) features — fixed, hand-engineered, phase-discarding. This module loads the raw
preprocessed EEG instead and computes features per window, so we can test richer or
learned features under the **same** leak-free LOSO protocol the audit established.

Alignment contract (the load-bearing detail)
---------------------------------------------
The SEED ``ExtractedFeatures_4s`` DE is computed on **4 s non-overlapping windows**
(800 samples @ 200 Hz), dropping the final partial window. So for a trial of ``T``
samples there are ``W = T // 800`` windows, which matches ``de_LDS{t}.shape[1]``
exactly (verified: trial of 47001 samples → 58 windows = de_LDS1 second dim). We
segment identically, so the resulting ``(window, label, trial, subject)`` table is
1-to-1 with the DE table and reuses the entire LOSO trainer / honest harness — only
the per-window feature vector differs.

Preprocessed ``.mat`` layout
----------------------------
``SEED/Preprocessed_EEG/{subject}_{date}.mat`` holds 15 trial arrays keyed
``{name}_eeg{t}`` (the ``{name}`` prefix varies per recording, e.g. ``ww_eeg1``,
``djc_eeg1``), each ``(62, T)`` float64 at 200 Hz, band-passed 0–75 Hz. Labels are
the shared 15-trial ``label.mat`` (same as the DE folder), mapped via
``SEED_LABEL_MAP``.

Feature functions
-----------------
A feature fn maps one window ``(62, win)`` → a flat per-window vector. ``feat_de``
reproduces the 5-band DE (the sanity gate); richer fns (connectivity, etc.) plug in
the same way and the loader stacks their output into ``(N, C, K)`` for the model.
"""

from __future__ import annotations

import glob
import os
import re
from typing import Callable

import numpy as np
import scipy.io as sio
from scipy.signal import butter, hilbert, sosfiltfilt

from ..config import SEED_LABEL_MAP

# ----------------------------------------------------------------------
# Constants — SEED preprocessing
# ----------------------------------------------------------------------
FS = 200                      # sampling rate (Hz) of SEED Preprocessed_EEG
WIN = 4 * FS                  # 800 samples = 4 s window (matches ExtractedFeatures_4s)
HOP = WIN                     # non-overlapping, like the DE pipeline

# Standard SEED 5 frequency bands (Hz). Gamma capped at 50 (0–75 band-pass).
SEED_BANDS: tuple[tuple[float, float], ...] = (
    (1.0, 4.0),    # delta
    (4.0, 8.0),    # theta
    (8.0, 14.0),   # alpha
    (14.0, 31.0),  # beta
    (31.0, 50.0),  # gamma
)

_LOG_2PIE = float(np.log(2.0 * np.pi * np.e))


# ----------------------------------------------------------------------
# Band filtering + segmentation
# ----------------------------------------------------------------------
def _band_sos(low: float, high: float, fs: int = FS, order: int = 4):
    return butter(order, [low, high], btype="band", fs=fs, output="sos")


_BAND_SOS = [_band_sos(lo, hi) for lo, hi in SEED_BANDS]


def _filter_bands(trial: np.ndarray) -> list[np.ndarray]:
    """Band-pass a whole ``(62, T)`` trial into 5 band signals (filter once per trial)."""
    return [sosfiltfilt(sos, trial, axis=1) for sos in _BAND_SOS]


def _segment_indices(n_samples: int) -> int:
    """Number of non-overlapping 4 s windows in a trial (drops final partial)."""
    return max(0, (n_samples - WIN) // HOP + 1) if n_samples >= WIN else 0


# ----------------------------------------------------------------------
# Per-window feature functions  (each: window context -> (62, K) or (K,))
# ----------------------------------------------------------------------
def feat_de(band_windows: np.ndarray) -> np.ndarray:
    """5-band differential entropy from a window — the sanity-gate feature.

    DE of a band-limited Gaussian signal is ``0.5*log(2*pi*e*sigma^2)``. Input is the
    pre-filtered window stack ``(5, 62, win)``; returns ``(62, 5)`` to match the DE
    contract exactly.
    """
    var = band_windows.var(axis=2)                 # (5, 62)
    de = 0.5 * (np.log(var + 1e-12) + _LOG_2PIE)   # (5, 62)
    return de.T.astype(np.float32)                 # (62, 5)


def feat_raw(band_windows: np.ndarray) -> np.ndarray:
    """Broadband raw waveform of the window — the input for a *learned* frontend.

    Phase 3b: instead of collapsing the window to a hand-crafted per-channel
    descriptor (DE, PLV, covariance), return the raw multichannel time-series so an
    end-to-end conv network can learn its own temporal-spectral features. The
    broadband signal is the sum of the 5 SEED bands (≈1–50 Hz reconstruction, the
    same band-limited content DE/connectivity were computed from — so the learned
    frontend sees the identical information, only un-summarised).

    Input is the pre-filtered window stack ``(5, 62, win)``; returns ``(62, win)``
    float32 = ``(62, 800)`` at 200 Hz. The dataset treats this as
    ``num_channels=62, num_bands=800`` (it is feature-agnostic; the conv model
    reshapes to ``(B, 1, 62, 800)``).
    """
    return band_windows.sum(axis=0).astype(np.float32)   # (62, win) broadband


def feat_plv_strength(band_windows: np.ndarray) -> np.ndarray:
    """Band-wise PLV node strength — the connectivity sanity feature.

    For each band, the phase-locking value PLV_ij = |<exp(i(phi_i - phi_j))>_t|
    is computed across all 62×62 channel pairs from the analytic-signal phase
    (Hilbert transform of the band-limited window). The per-channel **node
    strength** = mean PLV to all other channels collapses the 62×62 matrix to a
    62-vector per band, giving a ``(62, 5)`` feature that matches the DE contract
    exactly so it drops into the same MLP / concatenates with DE.

    This is the cross-channel phase-coupling information that DE/PSD discard — the
    Phase-3 "real lever". Input is the pre-filtered window stack ``(5, 62, win)``.

    Note (v1): the Hilbert transform is applied per 800-sample window, so the
    instantaneous phase carries mild edge artefacts at the window boundaries;
    acceptable for a node-strength average over 800 samples. If connectivity moves
    the honest mean, refine to a per-trial analytic signal.
    """
    nb, nc, w = band_windows.shape                 # (5, 62, win)
    out = np.empty((nc, nb), dtype=np.float32)
    for b in range(nb):
        phase = np.angle(hilbert(band_windows[b], axis=1))   # (62, win)
        z = np.exp(1j * phase)                               # (62, win) unit phasors
        cross = z @ z.conj().T                               # (62, 62) complex; diag = w
        plv = np.abs(cross) / w                              # (62, 62), self-PLV = 1
        out[:, b] = (plv.sum(axis=1) - 1.0) / (nc - 1)       # mean PLV to others
    return out.astype(np.float32)


def feat_tangent_cov(band_windows: np.ndarray) -> np.ndarray:
    """Log-Euclidean tangent-space vector of the broadband spatial covariance.

    The 62×62 channel covariance lives on the manifold of SPD matrices; the
    standard Riemannian descriptor maps it to a Euclidean tangent vector so a
    flat classifier can use it. We use the **log-Euclidean** map (reference =
    identity): ``tangent = upper-tri( logm(C) )`` with off-diagonals scaled by
    √2 to preserve the Frobenius norm. Crucially this reference is *sample-
    independent* — unlike a Riemannian-mean reference, which would have to be
    estimated on data and would leak test covariances across the LOSO split. So
    this is a fully precomputable, leak-free manifold feature (the principled
    cousin of the MSMMTL Grassmann mapping, but calibration-free).

    Broadband signal = sum of the 5 SEED bands (≈1–50 Hz reconstruction). Output
    is a flat ``(D, 1)`` with ``D = 62·63/2 = 1953`` so the dataset/model treat it
    as ``num_channels=1953, num_bands=1`` (the model flattens regardless).
    """
    x = band_windows.sum(axis=0)                          # (62, win) broadband
    x = x - x.mean(axis=1, keepdims=True)
    n, w = x.shape
    c = (x @ x.T) / (w - 1)                               # (62, 62) covariance
    tr = np.trace(c) / n
    c = 0.95 * c + 0.05 * tr * np.eye(n)                  # shrinkage → SPD-stable
    evals, evecs = np.linalg.eigh(c)                      # symmetric eigendecomp
    logc = (evecs * np.log(evals)) @ evecs.T             # log-Euclidean map
    iu = np.triu_indices(n)
    vec = logc[iu].astype(np.float32)                    # (1953,)
    vec[iu[0] != iu[1]] *= np.sqrt(2.0)                  # off-diagonal scaling
    return vec.reshape(-1, 1)                             # (1953, 1)


# ----------------------------------------------------------------------
# SEED raw loader
# ----------------------------------------------------------------------
def _subject_from_filename(path: str) -> int:
    m = re.match(r"(\d+)_", os.path.basename(path))
    if m is None:
        raise ValueError(f"Cannot parse subject id from filename: {path}")
    return int(m.group(1))


def _trial_arrays(mat: dict, n_trials: int) -> list[np.ndarray]:
    """Return the ``n_trials`` ``(62, T)`` arrays in trial order, regardless of prefix."""
    keys = [k for k in mat if not k.startswith("__")]
    by_idx: dict[int, np.ndarray] = {}
    for k in keys:
        m = re.search(r"(\d+)$", k)
        if m and mat[k].ndim == 2 and mat[k].shape[0] == 62:
            by_idx[int(m.group(1))] = mat[k]
    return [by_idx[t] for t in range(1, n_trials + 1) if t in by_idx]


def load_seed_raw(
    preproc_dir: str,
    label_path: str,
    feature_fn: Callable[[np.ndarray], np.ndarray] = feat_de,
    n_trials: int = 15,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load SEED preprocessed EEG, computing ``feature_fn`` per DE-aligned window.

    Parameters
    ----------
    preproc_dir : str
        ``SEED/Preprocessed_EEG`` directory.
    label_path : str
        Path to the shared ``label.mat`` (15 trial labels in {-1,0,1}).
    feature_fn : callable
        Maps a pre-filtered window stack ``(5, 62, WIN)`` → ``(62, K)``.
    n_trials : int
        Trials per session (15 for SEED).

    Returns
    -------
    (features (N,62,K), labels (N,), subject_ids (N,), trial_ids (N,))
        Window table 1-to-1 with the DE pipeline; feed to ``EEGFeatureDataset``-style
        consumers (normalisation/z-score applied by the caller, as for DE).
    """
    raw_labels = sio.loadmat(label_path)["label"].ravel()  # length 15, {-1,0,1}
    files = sorted(
        f for f in glob.glob(os.path.join(preproc_dir, "*.mat"))
        if "label" not in os.path.basename(f).lower()
    )

    feat_list, lab_list, subj_list, trial_list = [], [], [], []
    trial_counter = 0
    for fpath in files:
        subject = _subject_from_filename(fpath)
        mat = sio.loadmat(fpath)
        trials = _trial_arrays(mat, n_trials)
        for t, trial in enumerate(trials):
            n_win = _segment_indices(trial.shape[1])
            if n_win == 0:
                continue
            bands = _filter_bands(trial)               # list of 5 × (62, T)
            label = SEED_LABEL_MAP[int(raw_labels[t])]
            win_feats = np.empty((n_win, *feature_fn(
                np.stack([b[:, :WIN] for b in bands], axis=0)).shape), dtype=np.float32)
            for w in range(n_win):
                s = w * HOP
                stack = np.stack([b[:, s:s + WIN] for b in bands], axis=0)  # (5,62,WIN)
                win_feats[w] = feature_fn(stack)
            feat_list.append(win_feats)
            lab_list.append(np.full(n_win, label, dtype=np.int64))
            subj_list.append(np.full(n_win, subject, dtype=np.int64))
            trial_list.append(np.full(n_win, trial_counter, dtype=np.int64))
            trial_counter += 1

    features = np.concatenate(feat_list, axis=0)
    labels = np.concatenate(lab_list, axis=0)
    subject_ids = np.concatenate(subj_list, axis=0)
    trial_ids = np.concatenate(trial_list, axis=0)
    if verbose:
        uniq, counts = np.unique(labels, return_counts=True)
        print(f"[SEED-raw] samples={len(features):,} | shape={features.shape[1:]} | "
              f"subjects={len(np.unique(subject_ids))} | trials={trial_counter} | "
              f"classes={dict(zip(uniq.tolist(), counts.tolist()))}")
    return features, labels, subject_ids, trial_ids
