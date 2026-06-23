"""VREx — variance-of-risk-extrapolation across subject environments (C1').

Why VREx, why now: GroupDRO degenerated to ERM (all source subjects fit to
~100% train acc → equal group losses → uniform q), and feature engineering on
DE is linearly redundant for an MLP (DASM hurt). The remaining leverage is in
the OBJECTIVE. VREx (Krueger et al., ICML 2021) penalises the *variance* of
per-subject training risk rather than reweighting it — equalising risk across
source subjects forces reliance on features that perform consistently for
everyone. Unlike GroupDRO's loss-magnitude reweighting, the variance penalty
constrains risk *geometry* and stays active even after train loss saturates.

Modes (argv[2]):
  sweep : 5-fold β sweep {1, 10, 100, 1000} (+ baseline) to find the weight.
  full  : 15-fold headline — baseline vs VREx vs VREx+IRM(w5).

Run:  python experiments/run_vrex.py [seed|seediv] [sweep|full] [beta]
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
    print(f"\n{'='*64}\nVREx [{dataset_name}]: {name}\n{'='*64}", flush=True)
    res = run_config(
        dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
        fold_ids=folds, epochs=40, patience=15, batch_size=512,
        device="cuda", seed=42, model_class=SimpleMLP, **RECIPE, **extra,
    )
    accs = np.array(list(res.values()))
    print(f"  -> {name}: mean={accs.mean():.2f}%  std={accs.std():.2f}  "
          f"worst={accs.min():.2f}", flush=True)
    return accs


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    mode = sys.argv[2] if len(sys.argv) > 2 else "sweep"
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    n_subj = NUM_SUBJECTS[dataset_name]

    # VREx needs ≥2 subjects per batch; reuse the P×K sampler (8 subj/batch).
    # anneal=0 (active from epoch 0): cross-subject test acc peaks at epoch 0-5
    # then overfits, so the best checkpoint is selected early — a penalty that
    # warms up later never influences the selected model (the bug that made the
    # anneal=10 sweep bit-identical across β). Enforce invariance from the start.
    vx = dict(use_vrex=True, subjects_per_batch=8, gamma=0.0,
              vrex_anneal_epochs=0)

    if mode == "sweep":
        folds = list(range(5))
        summary = {}
        summary["baseline"] = _run(dataset, dataset_name, folds, "baseline",
                                   dict(gamma=0.0))
        for beta in (1.0, 10.0, 100.0, 1000.0):
            summary[f"VREx(beta={beta:g})"] = _run(
                dataset, dataset_name, folds, f"VREx(beta={beta:g})",
                dict(**vx, vrex_weight=beta))
    else:  # full
        folds = list(range(n_subj))
        beta = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
        summary = {}
        summary["baseline"] = _run(dataset, dataset_name, folds, "baseline",
                                   dict(gamma=0.0))
        summary[f"VREx(beta={beta:g})"] = _run(
            dataset, dataset_name, folds, f"VREx(beta={beta:g})",
            dict(**vx, vrex_weight=beta))
        summary["VREx+IRM(w5)"] = _run(
            dataset, dataset_name, folds, "VREx+IRM(w5)",
            dict(**vx, vrex_weight=beta, use_irm=True, irm_weight=5.0,
                 irm_anneal_epochs=0))

    print(f"\n{'='*64}\nVREx SUMMARY [{dataset_name}, {mode}], {len(folds)}-fold\n{'='*64}")
    for name, accs in summary.items():
        print(f"{name:>22}: mean={accs.mean():5.2f}  std={accs.std():4.2f}  "
              f"worst={accs.min():5.2f}")


if __name__ == "__main__":
    main()
