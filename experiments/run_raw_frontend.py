"""Phase 3b — learned temporal-spectral frontend on raw SEED EEG, honest 15-fold LOSO.

The hand-crafted input-side feature lever is exhausted: DE beats PSD/rPSD (spectral) and
ties PLV/tangent (connectivity) under leak-free LOSO (see RESULTS.md). The one untouched
axis is a *learned* representation — an end-to-end conv frontend (EEGNet) that learns its
own temporal-spectral filters from the raw ``(62, 800)`` broadband waveform, trained under
the IDENTICAL honest source-only harness as every other method. Question: does a learned
representation transfer cross-subject any better than the flat-DE MLP (~73 honest), or does
it hit the same distributional wall?

Comparison basis = raw-recompute DE (the validated un-smoothed loader, RESULTS.md
"DE sanity-gate RESOLVED"), so any gain attributes to the *learned* frontend, not LDS
smoothing. Selectors run honest(trial) FIRST (the primary cross-method comparator), then
oracle, then honest(subject) — an interrupted overnight run still yields the core screen.

Run:  python experiments/run_raw_frontend.py [cache-only | '2' | '5' | 'all']
      cache-only -> extract+cache the raw broadband windows (CPU), then exit.
      '2'/'5'    -> smoke test on the first 2/5 folds.
      'all'      -> full 15-fold (the number of record).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.data.raw_eeg import load_seed_raw, feat_raw                # noqa: E402
from src.models.eeg_convnet import EEGConvNet                       # noqa: E402
from experiments.run_ablation import run_config                     # noqa: E402

CACHE = ROOT / "experiments" / "cache"
RAW_CACHE = CACHE / "raw_seed_waveform_f16.npz"
PREPROC = ROOT / "SEED" / "Preprocessed_EEG"
LABEL = PREPROC / "label.mat"

# Honest source-only recipe (RESULTS.md "Recipe") — identical to run_audit.RECIPE so the
# learned frontend is judged on the same training protocol as the DE baseline.
RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2, gamma=0.0)
SELECTIONS = {
    "honest(trial)":   dict(use_source_val=True, source_val_frac=0.2, source_val_mode="trial"),
    "oracle":          dict(use_source_val=False),
    "honest(subject)": dict(use_source_val=True, source_val_frac=0.2, source_val_mode="subject"),
}


def _per_subject_channel_zscore(raw: np.ndarray, subj: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-subject, per-channel z-score over (windows × time).

    The raw analogue of the DE ``per_subject`` z-score: removes each subject's
    per-channel amplitude offset/scale (the dominant subject-specific nuisance) using
    only that subject's own data — leak-free for cross-subject LOSO. Stats are pooled
    over time samples (unlike DE where each (channel,band) is a fixed feature).
    """
    out = raw.astype(np.float32)
    for s in np.unique(subj):
        m = subj == s
        x = out[m]                                   # (n, 62, T)
        mu = x.mean(axis=(0, 2), keepdims=True)      # (1, 62, 1)
        sd = x.std(axis=(0, 2), keepdims=True)       # (1, 62, 1)
        out[m] = (x - mu) / (sd + eps)
    return out


class RawWindowDataset(Dataset):
    """Float16-backed raw-waveform dataset (casts to float32 per item).

    Holds the ~3.7 GB raw windows as float16 in RAM (full float32 would be ~7.5 GB);
    each ``__getitem__`` casts the single window to float32 for the conv net. Exposes
    the same ``subject_ids`` / ``trial_ids`` attributes the LOSO trainer indexes.
    """

    def __init__(self, feats_f16: np.ndarray, labels, subject_ids, trial_ids) -> None:
        assert feats_f16.ndim == 3
        self.features = feats_f16                                  # (N, 62, T) float16
        self.labels = torch.from_numpy(np.asarray(labels).astype(np.int64))
        self.subject_ids = np.asarray(subject_ids).astype(np.int64)
        self.trial_ids = np.asarray(trial_ids).astype(np.int64)
        self.num_subjects = int(len(np.unique(self.subject_ids)))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "features": torch.from_numpy(self.features[idx].astype(np.float32)),
            "label": self.labels[idx],
            "subject_id": int(self.subject_ids[idx]),
            "trial_id": int(self.trial_ids[idx]),
        }


def _load_or_build_cache():
    if RAW_CACHE.exists():
        d = np.load(RAW_CACHE)
        return d["f"], d["y"], d["s"], d["t"]
    print("[cache] extracting raw broadband windows (this loads+filters 45 .mat files)...",
          flush=True)
    f, y, s, t = load_seed_raw(str(PREPROC), str(LABEL), feature_fn=feat_raw)  # (N,62,800) f32
    f = _per_subject_channel_zscore(f, s).astype(np.float16)                   # normalise → f16
    RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(RAW_CACHE, f=f, y=y, s=s, t=t)   # uncompressed: raw waveforms compress poorly
    print(f"[cache] saved {RAW_CACHE.name}  shape={f.shape}  dtype={f.dtype}", flush=True)
    return f, y, s, t


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    f, y, s, t = _load_or_build_cache()
    if arg == "cache-only":
        print(f"[cache-only] raw {f.shape} {f.dtype}  samples={len(f):,}", flush=True)
        return

    n = {"2": 2, "5": 5, "all": 15}.get(arg, 15)
    fold_ids = list(range(n))
    ds = RawWindowDataset(f, y, s, t)
    T = f.shape[2]
    extra = dict(num_channels=62, num_bands=T)   # num_bands carries the time length

    print(f"\n{'='*88}\nPHASE-3b LEARNED FRONTEND (EEGNet) | {n}-fold LOSO | raw {f.shape[1:]}\n{'='*88}",
          flush=True)

    rows: dict[str, np.ndarray] = {}
    for sel_name, sel in SELECTIONS.items():
        print(f"\n--- selector: {sel_name} ---", flush=True)
        t0 = time.time()
        res = run_config(
            dataset=ds, dataset_name="seed", use_hypergraph=False,
            fold_ids=fold_ids, epochs=40, patience=15, batch_size=256,
            device="cuda", seed=42, model_class=EEGConvNet,
            **{**RECIPE, **extra, **sel},
        )
        accs = np.array(list(res.values()))
        rows[sel_name] = accs
        print(f"  -> EEGConvNet | {sel_name:16s}: mean={accs.mean():.2f} "
              f"std={accs.std():.2f} worst={accs.min():.2f}  ({(time.time()-t0)/60:.1f} min)",
              flush=True)

    print(f"\n{'='*88}\nSUMMARY [{n}-fold LOSO] — learned frontend vs raw-DE baseline\n{'='*88}")
    hdr = f"{'selector':>16} | {'mean':>7} | {'std':>6} | {'worst':>6}"
    print(hdr); print("-" * len(hdr))
    for k, a in rows.items():
        print(f"{k:>16} | {a.mean():7.2f} | {a.std():6.2f} | {a.min():6.2f}")
    de_ref = {"honest(trial)": 71.11, "oracle": 79.85, "honest(subject)": 71.85}
    print("\n  vs raw-recompute DE (matched un-smoothed basis):")
    for k, a in rows.items():
        ref = de_ref.get(k, float("nan"))
        d = a.mean() - ref
        verdict = "MOVES the mean" if d > 0.5 else ("parity" if d > -0.5 else "below DE")
        print(f"    {k:16s}: {a.mean():.2f}  (DE {ref:.2f}, Δ={d:+.2f}) -> {verdict}")


if __name__ == "__main__":
    main()
