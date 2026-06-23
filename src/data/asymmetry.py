"""Hemispheric-asymmetry features derived from DE (Zheng & Lu, 2015).

Motivation (cross-subject invariance)
-------------------------------------
The per-subject audit showed every subject is 100% within-subject decodable yet
collapses 20-49pt cross-subject — the barrier is *distribution shift*, not
missing signal, and cheap loss-level fixes (GroupDRO, ensembling) do not move
the ~77% DE ceiling. The remaining headroom must come from a representation
that transfers more invariantly. **Differential asymmetry (DASM)** —
the left-minus-right DE difference over symmetric electrode pairs — is the
canonical candidate: emotional valence is strongly lateralised (frontal alpha
asymmetry), and a *difference* of two homologous channels cancels any additive
common-mode component shared by the hemispheres, which is a plausible carrier of
subject-specific (not emotion-specific) variance. DASM was the single most
emotion-discriminative feature set in Zheng & Lu (2015, IEEE T-AMD).

We compute asymmetry from the *raw* DE (before per-subject z-score) so the
subtraction acts on the original scale; the augmented vector is normalised
downstream by the existing per-subject scheme.

Only the preprocessed 62×5 DE is available (no raw EEG), so connectivity
(PLV/coherence) is not computable — asymmetry is the richest *invariant* feature
derivable from what we have.
"""

from __future__ import annotations

import numpy as np

from ..models.hgnn import SEED_CHANNEL_ORDER

# ----------------------------------------------------------------------
# Symmetric left–right electrode pairs (27) over the canonical SEED montage.
# Midline channels (Fpz, Fz, FCz, Cz, CPz, Pz, POz, Oz) have no homologue and
# are intentionally excluded from the asymmetry set.
# ----------------------------------------------------------------------
_LR_PAIRS: list[tuple[str, str]] = [
    ("Fp1", "Fp2"),
    ("AF3", "AF4"),
    ("F7", "F8"), ("F5", "F6"), ("F3", "F4"), ("F1", "F2"),
    ("FT7", "FT8"), ("FC5", "FC6"), ("FC3", "FC4"), ("FC1", "FC2"),
    ("T7", "T8"), ("C5", "C6"), ("C3", "C4"), ("C1", "C2"),
    ("TP7", "TP8"), ("CP5", "CP6"), ("CP3", "CP4"), ("CP1", "CP2"),
    ("P7", "P8"), ("P5", "P6"), ("P3", "P4"), ("P1", "P2"),
    ("PO7", "PO8"), ("PO5", "PO6"), ("PO3", "PO4"),
    ("CB1", "CB2"),
    ("O1", "O2"),
]

_NAME_TO_IDX = {n: i for i, n in enumerate(SEED_CHANNEL_ORDER)}
_LEFT_IDX = np.array([_NAME_TO_IDX[l] for l, _ in _LR_PAIRS])
_RIGHT_IDX = np.array([_NAME_TO_IDX[r] for _, r in _LR_PAIRS])

N_DASM = len(_LR_PAIRS)  # 27


def compute_dasm(de: np.ndarray) -> np.ndarray:
    """Differential asymmetry: DE(left) − DE(right) per symmetric pair.

    Parameters
    ----------
    de : np.ndarray
        Raw DE features of shape ``(N, 62, 5)``.

    Returns
    -------
    np.ndarray
        DASM features of shape ``(N, 27, 5)``.
    """
    assert de.ndim == 3 and de.shape[1] == 62, de.shape
    return de[:, _LEFT_IDX, :] - de[:, _RIGHT_IDX, :]


def augment_features(de: np.ndarray, mode: str) -> np.ndarray:
    """Return the feature tensor for ``mode``, computed from raw DE.

    Modes
    -----
    ``'de'``        : the original 62-channel DE (no change).
    ``'de+dasm'``   : DE concatenated with DASM → 89 channels.
    ``'dasm'``      : DASM only → 27 channels (pure lateralisation).
    """
    if mode == "de":
        return de
    dasm = compute_dasm(de)
    if mode == "dasm":
        return dasm
    if mode == "de+dasm":
        return np.concatenate([de, dasm], axis=1)
    raise ValueError(f"Unknown feature mode: {mode!r}")


# Channel count produced by each mode (for configuring the model input dim).
FEATURE_CHANNELS = {"de": 62, "de+dasm": 62 + N_DASM, "dasm": N_DASM}
