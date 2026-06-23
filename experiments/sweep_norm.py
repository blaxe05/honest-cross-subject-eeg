"""Normalization-scheme sweep for inductive cross-subject SEED.

Cross-subject EEG performance is often dominated by feature normalisation.
This sweep fixes a reasonable anti-overfit recipe and varies only the
normalisation scheme, reloading the dataset for each. Reports trial-level
5-fold accuracy.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import build_dataset  # noqa: E402
from src.models.simple_baseline import SimpleMLP  # noqa: E402
from experiments.run_ablation import run_config  # noqa: E402


SCHEMES = ["per_subject", "per_sample", "per_subject_band", "global"]

RECIPE = dict(
    lr=3e-4, weight_decay=1e-3, dropout=0.5,
    scheduler="cosine", feature_noise=0.2, gamma=0.0,
)


def main() -> None:
    folds = [0, 1, 2, 3, 4]
    results: dict[str, dict[int, float]] = {}

    for scheme in SCHEMES:
        print(f"\n{'='*64}\nNORMALIZATION: {scheme}\n{'='*64}", flush=True)
        dataset = build_dataset("seed", root_dir=str(ROOT),
                                normalize=scheme, verbose=True)
        results[scheme] = run_config(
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
            model_class=SimpleMLP,
            **RECIPE,
        )

    print(f"\n{'='*64}\nNORMALIZATION SWEEP SUMMARY (SEED trial-level, folds={folds})\n{'='*64}")
    best_name, best_mean = None, -1.0
    for scheme in SCHEMES:
        accs = np.array(list(results[scheme].values()))
        m, s = accs.mean(), accs.std()
        print(f"{scheme:>18}: mean={m:.2f}%  std={s:.2f}  per-fold={np.round(accs,1).tolist()}")
        if m > best_mean:
            best_name, best_mean = scheme, m
    print(f"\nBEST normalization: {best_name} @ {best_mean:.2f}%")


if __name__ == "__main__":
    main()
