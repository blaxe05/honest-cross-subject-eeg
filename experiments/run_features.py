"""Richer-feature experiment: does hemispheric asymmetry transfer more invariantly?

The two cheap levers (GroupDRO, seed-ensemble) failed to move the ~77% source-only
DE ceiling — the barrier is representational. This runner tests whether augmenting
DE with **DASM** (differential asymmetry, left−right DE over 27 symmetric pairs)
lifts the cross-subject mean and/or cuts variance, under the SAME LOSO source-only
protocol and recipe as the consolidation table (directly comparable numbers).

Feature modes (built from raw DE, then per-subject z-scored):
  de       : 62-ch DE (baseline, reproduces the consolidation).
  de+dasm  : DE ⊕ DASM → 89 ch.
  dasm     : DASM only → 27 ch (pure lateralisation).

For each mode we run baseline (ERM) and +C1 IRM(w5) on SimpleMLP.

Run:  python experiments/run_features.py [seed|seediv] [folds: '5'|'all']
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NUM_SUBJECTS  # noqa: E402
from src.data import build_dataset  # noqa: E402
from src.data.asymmetry import FEATURE_CHANNELS  # noqa: E402
from src.models.simple_baseline import SimpleMLP  # noqa: E402
from experiments.run_ablation import run_config  # noqa: E402

RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2)

FEATURE_MODES = ["de", "de+dasm", "dasm"]

# (name, extra run_config kwargs) — SimpleMLP backbone.
CONFIGS = [
    ("baseline",    dict(gamma=0.0)),
    ("+C1 IRM(w5)", dict(gamma=0.0, use_irm=True, irm_weight=5.0,
                         irm_anneal_epochs=0, subjects_per_batch=8)),
]


def _run(dataset, dataset_name, n_ch, folds, name, extra):
    print(f"\n{'='*64}\n[{dataset_name}] {name}  (channels={n_ch})\n{'='*64}",
          flush=True)
    res = run_config(
        dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
        fold_ids=folds, epochs=40, patience=15, batch_size=512,
        device="cuda", seed=42, model_class=SimpleMLP,
        num_channels=n_ch, **RECIPE, **extra,
    )
    accs = np.array(list(res.values()))
    print(f"  -> {name}: mean={accs.mean():.2f}%  std={accs.std():.2f}  "
          f"worst={accs.min():.2f}", flush=True)
    return accs


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "all"
    n_subj = NUM_SUBJECTS[dataset_name]
    folds = list(range(n_subj)) if folds_arg == "all" else list(range(5))

    summary = {}  # (mode, config) -> accs
    for mode in FEATURE_MODES:
        n_ch = FEATURE_CHANNELS[mode]
        dataset = build_dataset(dataset_name, root_dir=str(ROOT),
                                feature_mode=mode, verbose=True)
        for cname, extra in CONFIGS:
            accs = _run(dataset, dataset_name, n_ch, folds,
                        f"{mode} | {cname}", extra)
            summary[(mode, cname)] = accs

    print(f"\n{'='*64}\nFEATURE SUMMARY [{dataset_name}], {len(folds)}-fold\n{'='*64}")
    print(f"{'mode':>10} {'config':>14} | {'mean':>6} {'std':>5} {'worst':>6}")
    for (mode, cname), accs in summary.items():
        print(f"{mode:>10} {cname:>14} | {accs.mean():6.2f} {accs.std():5.2f} "
              f"{accs.min():6.2f}")


if __name__ == "__main__":
    main()
