"""Consolidation ablation — full 15-fold LOSO source-only results (paper table).

Ablation on the SimpleMLP backbone:
  baseline → +C1(IRM w5) → +C3(disentangle) → +C1+C3 (full).
Trial-level, all 15 subjects. Dataset selectable via argv[1] ('seed'|'seediv').
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NUM_SUBJECTS  # noqa: E402
from src.data import build_dataset  # noqa: E402
from src.models.simple_baseline import SimpleMLP  # noqa: E402
from src.models.causal_mlp import CausalMLP  # noqa: E402
from experiments.run_ablation import run_config  # noqa: E402


RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2)

# (name, model_class, extra run_config kwargs)
CONFIGS = [
    ("baseline",      SimpleMLP, dict(gamma=0.0)),
    ("+C1 IRM(w5)",   SimpleMLP, dict(gamma=0.0, use_irm=True, irm_weight=5.0,
                                      irm_anneal_epochs=0, subjects_per_batch=8)),
    ("+C3 disentangle", CausalMLP, dict(gamma=0.3, epsilon=1.0, zeta=0.5)),
    ("+C1+C3 (full)", CausalMLP, dict(gamma=0.3, epsilon=1.0, zeta=0.5,
                                      use_irm=True, irm_weight=5.0,
                                      irm_anneal_epochs=0, subjects_per_batch=8)),
]


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds = list(range(NUM_SUBJECTS[dataset_name]))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)

    results: dict[str, dict[int, float]] = {}
    for name, mcls, extra in CONFIGS:
        print(f"\n{'='*64}\nCONSOLIDATE [{dataset_name}]: {name}\n{'='*64}", flush=True)
        results[name] = run_config(
            dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
            fold_ids=folds, epochs=40, patience=15, batch_size=512,
            device="cuda", seed=42, model_class=mcls, **RECIPE, **extra,
        )

    print(f"\n{'='*64}\nCONSOLIDATION SUMMARY [{dataset_name}], {len(folds)}-fold trial-level\n{'='*64}")
    for name, _, _ in CONFIGS:
        accs = np.array(list(results[name].values()))
        print(f"{name:>18}: mean={accs.mean():.2f}%  std={accs.std():.2f}")


if __name__ == "__main__":
    main()
