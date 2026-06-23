"""IRM-weight sweep on the SimpleMLP backbone (source-only).

At weight 10, IRM cut variance 41% but lowered the mean ~1.8%. This sweep
finds the weight that lifts hard subjects (variance down) without the mean
cost. 5-fold trial-level.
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


WEIGHTS = [0.0, 1.0, 2.0, 5.0]   # 0.0 = no-IRM reference

COMMON = dict(
    lr=3e-4, weight_decay=1e-3, dropout=0.5, scheduler="cosine",
    feature_noise=0.2, gamma=0.0,
)


def main() -> None:
    folds = [0, 1, 2, 3, 4]
    dataset = build_dataset("seed", root_dir=str(ROOT), verbose=True)

    results: dict[float, dict[int, float]] = {}
    for w in WEIGHTS:
        use_irm = w > 0
        print(f"\n{'='*64}\nIRM weight = {w}\n{'='*64}", flush=True)
        results[w] = run_config(
            dataset=dataset,
            dataset_name="seed",
            use_hypergraph=False,
            fold_ids=folds,
            epochs=40,
            patience=15,
            batch_size=512,
            device="cuda",
            seed=42,
            use_irm=use_irm,
            irm_weight=w if use_irm else 10.0,
            irm_anneal_epochs=0,
            subjects_per_batch=8,
            model_class=SimpleMLP,
            **COMMON,
        )

    print(f"\n{'='*64}\nIRM-WEIGHT SWEEP SUMMARY (SEED trial-level, folds={folds})\n{'='*64}")
    for w in WEIGHTS:
        accs = np.array(list(results[w].values()))
        tag = "no-IRM" if w == 0 else f"w={w:g}"
        print(f"{tag:>8}: mean={accs.mean():.2f}%  std={accs.std():.2f}  "
              f"per-fold={np.round(accs,1).tolist()}")


if __name__ == "__main__":
    main()
