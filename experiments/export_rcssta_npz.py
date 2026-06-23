"""Export SEED / SEED-IV DE features (the SAME per-subject-normalized features the
paper's honest baseline uses) to merged NPZs for the RC-SSTA-MSDA package, so the
leak-free audit runs on identical data. Writes rc_ssta_msda/data/{seed,seediv}_merged.npz.
Run (conda EEG):  python experiments/export_rcssta_npz.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import build_dataset  # noqa: E402

for name in ["seed", "seediv"]:
    ds = build_dataset(name, root_dir=str(ROOT), normalize="per_subject", verbose=True)
    X = ds.features.numpy().astype(np.float32)          # (N, 62, 5)
    y = ds.labels.numpy().astype(np.int64)
    subject = np.asarray(ds.subject_ids).astype(np.int64)
    trial = np.asarray(ds.trial_ids).astype(np.int64)   # drives trial-consistency loss
    session = np.zeros(len(y), dtype=np.int64)           # metadata only (LOSO is by subject)
    window = np.arange(len(y), dtype=np.int64)
    out = ROOT / "rc_ssta_msda" / "data" / f"{name}_merged.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X, y=y, subject=subject, session=session, trial=trial, window=window)
    print(f"{name}: -> {out}  X={X.shape}  subjects={len(np.unique(subject))} "
          f"classes={sorted(np.unique(y).tolist())}  trials={len(np.unique(trial))}", flush=True)
