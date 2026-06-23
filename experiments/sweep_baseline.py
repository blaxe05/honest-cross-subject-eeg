"""Baseline-tuning sweep to push inductive cross-subject SEED past 80%.

Runs a small set of regularisation/schedule recipes (pure baseline — no IRM,
no hypergraph) over the same 5 LOSO folds and tabulates mean accuracy. The
goal is a strong *inductive* (source-only) baseline before re-adding the
C1/C2/C3 contributions on top.

Each config is a dict of overrides to ``run_config``. Pure-ERM configs keep
AMP on and run fast (~13s/epoch).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import build_dataset  # noqa: E402
from experiments.run_ablation import run_config  # noqa: E402


# Each entry: (name, overrides). Common settings applied below.
CONFIGS: list[tuple[str, dict]] = [
    ("antioverfit+cosine",        dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
                                       scheduler="cosine", feature_noise=0.0)),
    ("+ noise0.2",                dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
                                       scheduler="cosine", feature_noise=0.2)),
    ("higherLR+noise0.2",         dict(lr=1e-3, weight_decay=1e-3, dropout=0.5,
                                       scheduler="cosine", feature_noise=0.2)),
    ("strongWD+noise0.2",         dict(lr=3e-4, weight_decay=5e-3, dropout=0.3,
                                       scheduler="cosine", feature_noise=0.2)),
]


def main() -> None:
    folds = [0, 1, 2, 3, 4]
    dataset = build_dataset("seed", root_dir=str(ROOT), verbose=True)

    results: dict[str, dict[int, float]] = {}
    for name, ov in CONFIGS:
        print(f"\n{'='*64}\nSWEEP CONFIG: {name}  ::  {ov}\n{'='*64}", flush=True)
        results[name] = run_config(
            dataset=dataset,
            dataset_name="seed",
            use_hypergraph=False,
            fold_ids=folds,
            epochs=40,
            patience=15,
            batch_size=512,
            device="cuda",
            seed=42,
            use_irm=False,
            gamma=0.0,   # GRL off (it hurts in this regime)
            **ov,
        )

    # ---- Comparison table ----
    print(f"\n{'='*64}\nBASELINE SWEEP SUMMARY (SEED, folds={folds})\n{'='*64}")
    names = [n for n, _ in CONFIGS]
    print("fold  " + "  ".join(f"{n[:16]:>16}" for n in names))
    for fid in folds:
        row = f"{fid:>4}  " + "  ".join(
            f"{results[n].get(fid, float('nan')):16.2f}" for n in names
        )
        print(row)
    print("-" * 80)
    best_name, best_mean = None, -1.0
    for n in names:
        accs = np.array(list(results[n].values()))
        m, s = accs.mean(), accs.std()
        print(f"{n:>22}: mean={m:.2f}%  std={s:.2f}")
        if m > best_mean:
            best_name, best_mean = n, m
    print(f"\nBEST: {best_name} @ {best_mean:.2f}%")


if __name__ == "__main__":
    main()
