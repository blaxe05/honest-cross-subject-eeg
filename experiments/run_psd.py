"""Phase 3 — PSD and rPSD spectral features, full 15-fold LOSO honest audit.

DE is the Gaussian log-band-power. Two cheap spectral alternatives are ALREADY
precomputed in ExtractedFeatures (`psd_LDS`, same (62,W,5) shape + LDS smoothing as
`de_LDS`), so they run through the identical leak-free harness with zero raw
extraction and a smoothing-matched comparison to DE:

  * PSD   — raw band power (no Gaussian assumption); per-element z-scored like DE.
  * rPSD  — relative PSD = band power / sum-over-bands (per window-channel). Removes
            per-window/﻿subject total-power scale → spectral *shape*, an amplitude-
            invariant feature (same spirit as our per-subject z-score finding).

Reported under all three selection rules at full 15-fold LOSO, vs the DE baseline:
DE 15-fold = oracle 76.44 / honest(trial) 73.04 / honest(subject) 71.70.

Run:  python experiments/run_psd.py [folds:'all'|'5']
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

from src.data.seed_dataset import load_seed, _normalize_features, EEGFeatureDataset  # noqa: E402
from src.models.simple_baseline import SimpleMLP                                      # noqa: E402
from experiments.run_audit import SELECTIONS, _run                                    # noqa: E402

DE_REF = dict(oracle=76.44, **{"honest(trial)": 73.04, "honest(subject)": 71.70})


def _build(feature: str):
    """Return an EEGFeatureDataset for 'psd' or 'rpsd' (per-subject z-scored)."""
    f, y, s, t = load_seed("SEED/ExtractedFeatures_4s", feature_type="psd_LDS",
                           normalize="none", feature_mode="de", verbose=False)
    f = np.maximum(f, 0.0)                       # PSD is power; guard tiny negatives
    if feature == "rpsd":
        f = f / (f.sum(axis=2, keepdims=True) + 1e-12)   # band share per (win,chan)
    f = _normalize_features(f, s, "per_subject")          # same leak-free z-score as DE
    return EEGFeatureDataset(f, y, s, t)


def main() -> None:
    folds_arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    n = 15 if folds_arg == "all" else 5
    fold_ids = list(range(n))

    print(f"\n{'='*82}\nPHASE-3 SPECTRAL FEATURES | {n}-fold LOSO | SimpleMLP | "
          f"oracle vs honest(trial) vs honest(subject)\n{'='*82}", flush=True)

    rows = {}
    for feature in ("psd", "rpsd"):
        ds = _build(feature)
        rows[feature] = {}
        for sel_name in ("oracle", "honest(trial)", "honest(subject)"):
            accs = _run(ds, "seed", fold_ids, SimpleMLP, dict(), SELECTIONS[sel_name])
            rows[feature][sel_name] = accs
            ref = DE_REF[sel_name]
            print(f"  -> {feature:5s} | {sel_name:16s}: mean={accs.mean():.2f} "
                  f"std={accs.std():.2f} worst={accs.min():.2f}  (DE {ref:.2f}; "
                  f"Δ={accs.mean()-ref:+.2f})", flush=True)

    print(f"\n{'='*82}\nSUMMARY [{n}-fold LOSO] — spectral features vs DE baseline\n{'='*82}")
    hdr = f"{'feature':>8} | {'oracle':>8} | {'hon(trial)':>10} | {'hon(subj)':>10}"
    print(hdr); print("-" * len(hdr))
    print(f"{'DE (ref)':>8} | {DE_REF['oracle']:8.2f} | {DE_REF['honest(trial)']:10.2f} "
          f"| {DE_REF['honest(subject)']:10.2f}")
    for feature, d in rows.items():
        print(f"{feature:>8} | {d['oracle'].mean():8.2f} | {d['honest(trial)'].mean():10.2f} "
              f"| {d['honest(subject)'].mean():10.2f}")
    # verdict on the mean-gate (honest(trial), the primary cross-method comparator)
    print()
    for feature, d in rows.items():
        h = d["honest(trial)"].mean()
        verdict = "MOVES the mean" if h > DE_REF["honest(trial)"] + 0.5 else (
            "parity" if h > DE_REF["honest(trial)"] - 0.5 else "below DE")
        print(f"  {feature}: honest(trial) {h:.2f} vs DE 73.04 -> {verdict}")


if __name__ == "__main__":
    main()
