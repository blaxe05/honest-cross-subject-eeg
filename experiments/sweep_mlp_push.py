"""MLP capacity/recipe sweep — push the inductive baseline mean toward 80%.

Varies width, depth-via-width, epochs and LR around the 76% SimpleMLP recipe.
5-fold trial-level for speed; the winner is then validated on 15 folds.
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


# (name, run_config overrides, model_kwargs)
CONFIGS: list[tuple[str, dict, dict]] = [
    ("h256/ep40 (base)", dict(epochs=40, lr=3e-4), dict(hidden=256)),
    ("h512/ep40",        dict(epochs=40, lr=3e-4), dict(hidden=512)),
    ("h128/ep40",        dict(epochs=40, lr=3e-4), dict(hidden=128)),
    ("h256/ep80/lr2e-4", dict(epochs=80, lr=2e-4), dict(hidden=256)),
    ("h512/ep60/lr2e-4", dict(epochs=60, lr=2e-4), dict(hidden=512)),
]

COMMON = dict(
    weight_decay=1e-3, dropout=0.5, scheduler="cosine",
    feature_noise=0.2, gamma=0.0,
)


def main() -> None:
    folds = [0, 1, 2, 3, 4]
    dataset = build_dataset("seed", root_dir=str(ROOT), verbose=True)

    results: dict[str, dict[int, float]] = {}
    for name, ov, mk in CONFIGS:
        print(f"\n{'='*64}\nMLP PUSH: {name}  ::  {ov} {mk}\n{'='*64}", flush=True)
        results[name] = run_config(
            dataset=dataset,
            dataset_name="seed",
            use_hypergraph=False,
            fold_ids=folds,
            patience=15,
            batch_size=512,
            device="cuda",
            seed=42,
            use_irm=False,
            model_class=SimpleMLP,
            model_kwargs=mk,
            **COMMON,
            **ov,
        )

    print(f"\n{'='*64}\nMLP PUSH SUMMARY (SEED trial-level, folds={folds})\n{'='*64}")
    best_name, best_mean = None, -1.0
    for name, _, _ in CONFIGS:
        accs = np.array(list(results[name].values()))
        m, s = accs.mean(), accs.std()
        print(f"{name:>20}: mean={m:.2f}%  std={s:.2f}  per-fold={np.round(accs,1).tolist()}")
        if m > best_mean:
            best_name, best_mean = name, m
    print(f"\nBEST: {best_name} @ {best_mean:.2f}%")


if __name__ == "__main__":
    main()
