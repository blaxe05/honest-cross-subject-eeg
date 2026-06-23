"""Honest source-only re-baseline — DomainBed training-domain model selection.

Prior numbers used best-target-epoch (oracle) checkpoint selection, which peeks
at the held-out subject's labels and (a) inflates accuracy and (b) masks the DG
contributions by always grabbing the lucky early-overfit epoch. This runner
re-evaluates every config under honest source-only selection: hold out 20% of
each SOURCE subject's trials as validation, pick the checkpoint by source-val
accuracy, report the target accuracy at that epoch.

Configs (SimpleMLP, source-only): baseline / +IRM(w5) / +VREx(β) / +VREx+IRM.
The question: under honest selection, do the invariance objectives now show a
real gain (the oracle previously hid)?

Run:  python experiments/run_sourceval.py [seed|seediv] [folds:'5'|'all'] [beta] [trial|subject]
      val mode 'trial'   = training-domain validation (within-subject; DomainBed std).
      val mode 'subject' = leave-source-subjects-out (validator sees subject shift).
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


def _run(dataset, dataset_name, folds, name, sv, extra):
    print(f"\n{'='*64}\n[source-val:{sv['source_val_mode']} | {dataset_name}] {name}\n{'='*64}",
          flush=True)
    res = run_config(
        dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
        fold_ids=folds, epochs=40, patience=15, batch_size=512,
        device="cuda", seed=42, model_class=SimpleMLP, **RECIPE, **sv, **extra,
    )
    accs = np.array(list(res.values()))
    print(f"  -> {name}: mean={accs.mean():.2f}%  std={accs.std():.2f}  "
          f"worst={accs.min():.2f}", flush=True)
    return accs


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "all"
    beta = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
    val_mode = sys.argv[4] if len(sys.argv) > 4 else "trial"
    n_subj = NUM_SUBJECTS[dataset_name]
    folds = list(range(n_subj)) if folds_arg == "all" else list(range(5))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)

    sv = dict(use_source_val=True, source_val_frac=0.2, source_val_mode=val_mode)
    irm = dict(use_irm=True, irm_weight=5.0, irm_anneal_epochs=0)
    vrex = dict(use_vrex=True, vrex_weight=beta, vrex_anneal_epochs=0)
    pk = dict(subjects_per_batch=8)

    summary = {}
    summary["baseline"] = _run(dataset, dataset_name, folds, "baseline", sv,
                               dict(gamma=0.0))
    summary["+IRM(w5)"] = _run(dataset, dataset_name, folds, "+IRM(w5)", sv,
                               dict(gamma=0.0, **irm, **pk))
    summary[f"+VREx(b{beta:g})"] = _run(dataset, dataset_name, folds,
                                        f"+VREx(b{beta:g})", sv, dict(gamma=0.0, **vrex, **pk))
    summary["+VREx+IRM"] = _run(dataset, dataset_name, folds, "+VREx+IRM", sv,
                                dict(gamma=0.0, **vrex, **irm, **pk))

    print(f"\n{'='*64}\nSOURCE-VAL[{val_mode}] SUMMARY [{dataset_name}], {len(folds)}-fold\n{'='*64}")
    for name, accs in summary.items():
        print(f"{name:>16}: mean={accs.mean():5.2f}  std={accs.std():4.2f}  "
              f"worst={accs.min():5.2f}")


if __name__ == "__main__":
    main()
