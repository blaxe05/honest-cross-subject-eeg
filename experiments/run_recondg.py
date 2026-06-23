"""ReconDG signal run (Workstream B4) — does cross-subject reconstruction move the MEAN?

Honest source-only selection only (use_source_val=True) — never oracle. Compares the
SimpleMLP baseline against ReconDG at several reconstruction weights (epsilon). The bar
ReconDG must clear to count as "moving the mean":
    honest baseline ~73   AND   +IRM 74.2 (consistency-only ceiling).
The key indicator is the worst subject (subj 3, stuck ~66.67 across every prior lever).

Run:  python experiments/run_recondg.py [seed|seediv] [folds:'5'|'all'] [trial|subject]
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
from src.models.recon_dg import ReconDG  # noqa: E402
from experiments.run_ablation import run_config  # noqa: E402

RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2, gamma=0.0)
RECON_NOISE = 0.3


def _run(dataset, dataset_name, folds, name, model_class, sv, extra):
    print(f"\n{'='*64}\n[{dataset_name}] {name}\n{'='*64}", flush=True)
    res = run_config(
        dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
        fold_ids=folds, epochs=40, patience=15, batch_size=512,
        device="cuda", seed=42, model_class=model_class, **RECIPE, **sv, **extra,
    )
    accs = np.array(list(res.values()))
    print(f"  -> {name}: mean={accs.mean():.2f}  std={accs.std():.2f}  worst={accs.min():.2f}",
          flush=True)
    return accs


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "5"
    val_mode = sys.argv[3] if len(sys.argv) > 3 else "trial"
    n_subj = NUM_SUBJECTS[dataset_name]
    folds = list(range(n_subj)) if folds_arg == "all" else list(range(5))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)

    sv = dict(use_source_val=True, source_val_frac=0.2, source_val_mode=val_mode)
    mk = dict(recon_noise=RECON_NOISE)

    summary = {}
    summary["baseline"] = _run(dataset, dataset_name, folds, "baseline (SimpleMLP)",
                               SimpleMLP, sv, dict())
    for eps in (0.5, 2.0, 5.0):
        summary[f"ReconDG(eps{eps:g})"] = _run(
            dataset, dataset_name, folds, f"ReconDG(eps={eps:g}, noise={RECON_NOISE})",
            ReconDG, sv, dict(epsilon=eps, model_kwargs=mk))

    print(f"\n{'='*64}\nRECONDG[{val_mode}] SUMMARY [{dataset_name}], {len(folds)}-fold\n{'='*64}")
    for name, accs in summary.items():
        print(f"{name:>20}: mean={accs.mean():5.2f}  std={accs.std():4.2f}  worst={accs.min():5.2f}")


if __name__ == "__main__":
    main()
