"""Phase 3 — connectivity + manifold features, full 15-fold LOSO honest audit.

DE and PSD are per-channel spectral features: they discard cross-channel coupling and the
spatial-covariance geometry. This runner tests the two untouched input-side levers under
the identical leak-free harness, each as a (·) feature and concatenated with DE:

  * conn     — band-wise PLV node strength (phase coupling DE/PSD throw away). (62,5)
  * tangent  — log-Euclidean tangent vector of the broadband 62×62 covariance: the
               principled, *calibration-free* manifold feature (the leak-free cousin of
               MSMMTL's Grassmann mapping — reference = identity, so no test data leaks
               into the mapping). (1953,1)
  * de+conn / de+tangent — does the manifold/coupling info ADD beyond DE?

All vs the raw-recomputed DE row (same un-smoothed basis; loader validated, see RESULTS.md
"DE sanity-gate RESOLVED"), so any gain is attributable to the new feature, not smoothing.

Selectors are run honest(trial) FIRST across all features (the primary cross-method
comparator), then oracle, then honest(subject) — so an interrupted run still yields the
core screen. Every result line is flushed as it lands.

Run:  python experiments/run_connectivity.py [cache-only | '5' | 'all']
      cache-only  -> extract+cache PLV and tangent features (CPU, no GPU), then exit.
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

from src.data.raw_eeg import load_seed_raw, feat_plv_strength, feat_tangent_cov  # noqa: E402
from src.data.seed_dataset import _normalize_features, EEGFeatureDataset          # noqa: E402
from src.models.simple_baseline import SimpleMLP                                  # noqa: E402
from experiments.run_audit import SELECTIONS, _run                                # noqa: E402

CACHE = ROOT / "experiments" / "cache"
DE_CACHE = CACHE / "raw_seed_de.npz"
PLV_CACHE = CACHE / "raw_seed_plv.npz"
TAN_CACHE = CACHE / "raw_seed_tangent.npz"

PREPROC = ROOT / "SEED" / "Preprocessed_EEG"
LABEL = PREPROC / "label.mat"


def _cache(path: Path, feature_fn):
    if path.exists():
        d = np.load(path)
        return d["f"], d["y"], d["s"], d["t"]
    f, y, s, t = load_seed_raw(str(PREPROC), str(LABEL), feature_fn=feature_fn)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, f=f, y=y, s=s, t=t)
    print(f"[cache] saved {path.name}  shape={f.shape}", flush=True)
    return f, y, s, t


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"

    plv_f, _, plv_s, plv_t = _cache(PLV_CACHE, feat_plv_strength)
    tan_f, _, tan_s, tan_t = _cache(TAN_CACHE, feat_tangent_cov)
    if arg == "cache-only":
        print(f"[cache-only] PLV {plv_f.shape}  tangent {tan_f.shape}  "
              f"samples={len(plv_f):,}", flush=True)
        return

    de_d = np.load(DE_CACHE)
    de_f, y, s, t = de_d["f"], de_d["y"], de_d["s"], de_d["t"]
    # All three caches come from the identical loader iteration -> identical order.
    for name, (fs, ft) in {"plv": (plv_s, plv_t), "tan": (tan_s, tan_t)}.items():
        assert np.array_equal(s, fs) and np.array_equal(t, ft), f"{name} cache misaligned"

    n = 15 if arg == "all" else 5
    fold_ids = list(range(n))

    # (label, normalized feature array, extra model kwargs for input shape)
    de_flat = de_f.reshape(len(de_f), -1)
    tan_flat = tan_f.reshape(len(tan_f), -1)
    feature_sets = [
        ("de",        _normalize_features(de_f, s, "per_subject"), dict()),
        ("conn",      _normalize_features(plv_f, s, "per_subject"), dict()),
        ("tangent",   _normalize_features(tan_f, s, "per_subject"),
         dict(num_channels=tan_f.shape[1], num_bands=1)),
        ("de+conn",   _normalize_features(np.concatenate([de_f, plv_f], axis=1), s, "per_subject"),
         dict(num_channels=124)),
        ("de+tangent",
         _normalize_features(np.concatenate([de_flat, tan_flat], axis=1)[:, :, None], s, "per_subject"),
         dict(num_channels=de_flat.shape[1] + tan_flat.shape[1], num_bands=1)),
    ]
    datasets = [(label, EEGFeatureDataset(f, y, s, t), extra) for label, f, extra in feature_sets]

    print(f"\n{'='*88}\nPHASE-3 CONNECTIVITY + MANIFOLD | {n}-fold LOSO | SimpleMLP\n{'='*88}", flush=True)

    rows: dict[str, dict] = {lbl: {} for lbl, _, _ in datasets}
    for sel_name in ("honest(trial)", "oracle", "honest(subject)"):   # primary first
        print(f"\n--- selector: {sel_name} ---", flush=True)
        for label, ds, extra in datasets:
            accs = _run(ds, "seed", fold_ids, SimpleMLP, extra, SELECTIONS[sel_name])
            rows[label][sel_name] = accs
            print(f"  -> {label:10s} | {sel_name:16s}: mean={accs.mean():.2f} "
                  f"std={accs.std():.2f} worst={accs.min():.2f}", flush=True)

    print(f"\n{'='*88}\nSUMMARY [{n}-fold LOSO] — vs raw-DE (matched un-smoothed basis)\n{'='*88}")
    hdr = f"{'feature':>11} | {'oracle':>8} | {'hon(trial)':>10} | {'hon(subj)':>10}"
    print(hdr); print("-" * len(hdr))

    def g(d, k):
        return d[k].mean() if k in d else float("nan")
    for label, d in rows.items():
        print(f"{label:>11} | {g(d,'oracle'):8.2f} | {g(d,'honest(trial)'):10.2f} "
              f"| {g(d,'honest(subject)'):10.2f}")

    de_h = g(rows["de"], "honest(trial)")
    print(f"\n  Does the feature move honest(trial) above raw-DE ({de_h:.2f})?")
    for label in ("conn", "tangent", "de+conn", "de+tangent"):
        h = g(rows[label], "honest(trial)")
        verdict = "MOVES the mean" if h > de_h + 0.5 else (
            "parity" if h > de_h - 0.5 else "below DE")
        print(f"    {label:10s}: {h:.2f}  (Δ={h-de_h:+.2f}) -> {verdict}")


if __name__ == "__main__":
    main()
