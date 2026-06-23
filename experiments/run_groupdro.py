"""GroupDRO — worst-subject optimisation experiments (source-only).

Motivated by the per-subject audit: emotion is 100% within-subject decodable
yet collapses 20-49pt cross-subject for EVERY subject (pure distribution
shift, worst-group-shaped). GroupDRO minimises the worst training-subject risk
instead of the mean — the objective-level fix the audit points to.

Modes (argv[2]):
  sweep : 5-fold η sweep {0.001, 0.01, 0.05, 0.1} to find the step size.
  full  : 15-fold headline — baseline vs GroupDRO vs GroupDRO+IRM(w5).

Run:  python experiments/run_groupdro.py [seed|seediv] [sweep|full] [eta]
      (in 'full', optional argv[3] overrides the GroupDRO η.)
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
from experiments.run_ablation import run_config  # noqa: E402

RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2)


def _run(dataset, dataset_name, folds, name, extra):
    print(f"\n{'='*64}\nGroupDRO [{dataset_name}]: {name}\n{'='*64}", flush=True)
    res = run_config(
        dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
        fold_ids=folds, epochs=40, patience=15, batch_size=512,
        device="cuda", seed=42, model_class=SimpleMLP, **RECIPE, **extra,
    )
    accs = np.array(list(res.values()))
    print(f"  -> {name}: mean={accs.mean():.2f}%  std={accs.std():.2f}", flush=True)
    return accs


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    mode = sys.argv[2] if len(sys.argv) > 2 else "sweep"
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    n_subj = NUM_SUBJECTS[dataset_name]

    gd = dict(use_groupdro=True, subjects_per_batch=8, gamma=0.0)

    if mode == "sweep":
        folds = list(range(5))
        summary = {}
        summary["baseline"] = _run(dataset, dataset_name, folds, "baseline",
                                    dict(gamma=0.0))
        for eta in (0.001, 0.01, 0.05, 0.1):
            summary[f"GroupDRO(eta={eta})"] = _run(
                dataset, dataset_name, folds, f"GroupDRO(eta={eta})",
                dict(**gd, groupdro_eta=eta))
    else:  # full
        folds = list(range(n_subj))
        eta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
        summary = {}
        summary["baseline"] = _run(dataset, dataset_name, folds, "baseline",
                                   dict(gamma=0.0))
        summary[f"GroupDRO(eta={eta})"] = _run(
            dataset, dataset_name, folds, f"GroupDRO(eta={eta})",
            dict(**gd, groupdro_eta=eta))
        summary[f"GroupDRO+IRM(w5)"] = _run(
            dataset, dataset_name, folds, "GroupDRO+IRM(w5)",
            dict(**gd, groupdro_eta=eta, use_irm=True, irm_weight=5.0,
                 irm_anneal_epochs=0))

    print(f"\n{'='*64}\nGroupDRO SUMMARY [{dataset_name}, {mode}], {len(folds)}-fold\n{'='*64}")
    for name, accs in summary.items():
        # Worst-fold accuracy is the metric GroupDRO targets — report it too.
        print(f"{name:>22}: mean={accs.mean():5.2f}  std={accs.std():4.2f}  "
              f"worst={accs.min():5.2f}")


if __name__ == "__main__":
    main()
