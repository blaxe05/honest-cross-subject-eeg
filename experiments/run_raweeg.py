"""Phase 3 — raw-EEG input-side lever, under the SAME leak-free protocol as the audit.

Loads SEED *preprocessed raw* EEG, computes a per-window feature (default: 5-band DE
recomputed from raw = the sanity gate), z-scores per subject, and runs the identical
oracle-vs-honest LOSO harness used in `run_audit.py` (SimpleMLP via `run_config`).

Sanity gate (feature='de'): recomputed-from-raw DE must reproduce the precomputed-DE
baseline (oracle ~76, honest(trial) ~73). If it lands near chance the loader/segment-
ation is broken — fix before trusting any richer feature. Only once it clears does a
new feature ('conn', learned frontend, …) earn the right to be compared on the mean.

Features are cached to experiments/cache/raw_seed_<feature>.npz (extraction is the
slow part; the audit itself is fast).

Run:  python experiments/run_raweeg.py [feature:de] [folds:'5'|'all']
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.data.raw_eeg import load_seed_raw, feat_de                 # noqa: E402
from src.data.seed_dataset import _normalize_features, EEGFeatureDataset  # noqa: E402
from src.models.simple_baseline import SimpleMLP                    # noqa: E402
from experiments.run_audit import RECIPE, SELECTIONS, _run          # noqa: E402

FEATURES = {"de": feat_de}                  # richer fns plug in here (conn, …)

# Precomputed-DE reference (from the audit, 5-fold subj 1-5 / 15-fold all).
DE_REF = {"oracle": 76.44, "honest(trial)": 73.04}


def _load_or_cache(feature: str, folds_arg: str):
    cache = ROOT / "experiments" / "cache" / f"raw_seed_{feature}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        print(f"[cache] loading {cache.name}", flush=True)
        d = np.load(cache)
        return d["f"], d["y"], d["s"], d["t"]
    preproc = ROOT / "SEED" / "Preprocessed_EEG"
    label = preproc / "label.mat"
    f, y, s, t = load_seed_raw(str(preproc), str(label), feature_fn=FEATURES[feature])
    np.savez_compressed(cache, f=f, y=y, s=s, t=t)
    print(f"[cache] saved {cache.name}", flush=True)
    return f, y, s, t


def main() -> None:
    feature = sys.argv[1] if len(sys.argv) > 1 else "de"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "5"
    if feature not in FEATURES:
        raise SystemExit(f"unknown feature {feature!r}; have {list(FEATURES)}")

    f, y, s, t = _load_or_cache(feature, folds_arg)
    f = _normalize_features(f, s, "per_subject")        # same leak-free z-score as DE
    dataset = EEGFeatureDataset(f, y, s, t)
    subjects = sorted(np.unique(s).tolist())
    folds = subjects if folds_arg == "all" else subjects[:5]
    # run_config builds folds from index positions; map subject ids -> 0-based folds.
    fold_ids = list(range(len(folds)))

    print(f"\n{'='*74}\nPHASE-3 RAW-EEG [{feature}] | {len(folds)}-fold | SimpleMLP | "
          f"oracle vs honest\n{'='*74}", flush=True)

    out = {}
    for sel_name in ("oracle", "honest(trial)"):
        accs = _run(dataset, "seed", fold_ids, SimpleMLP, dict(), SELECTIONS[sel_name])
        out[sel_name] = accs
        ref = DE_REF.get(sel_name)
        delta = f"(precomp-DE {ref}; Δ={accs.mean()-ref:+.2f})" if ref else ""
        print(f"  -> {feature} | {sel_name}: mean={accs.mean():.2f} std={accs.std():.2f} "
              f"worst={accs.min():.2f}  {delta}", flush=True)

    print(f"\n{'='*74}\nSANITY VERDICT [{feature}]\n{'='*74}")
    h = out["honest(trial)"].mean()
    if feature == "de":
        ok = abs(h - DE_REF["honest(trial)"]) <= 4.0
        print(f"  honest(trial)={h:.2f} vs precomputed-DE {DE_REF['honest(trial)']:.2f} "
              f"-> {'PASS (loader reproduces DE baseline)' if ok else 'FAIL (loader/segmentation suspect)'}")
    else:
        print(f"  honest(trial)={h:.2f} vs DE baseline {DE_REF['honest(trial)']:.2f} "
              f"-> Δmean={h-DE_REF['honest(trial)']:+.2f} (does the raw feature move the honest mean?)")


if __name__ == "__main__":
    main()
