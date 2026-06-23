"""Source-validation fraction sensitivity: 10%-50% sweep (SimpleMLP, 15-fold LOSO).

Tests whether the honest result (~73% SEED) is robust to the choice of how much
source data is withheld as the validation set for model selection.  We sweep
frac in {0.10, 0.20, 0.30, 0.40, 0.50} with val_mode='trial' (within-subject,
the primary mode used in the paper).  Both baseline and IRM(w5) are swept so
we can also check that the IRM SD-reduction story holds across fractions.

Usage
-----
    python experiments/run_srcval_frac_sensitivity.py [seed|seediv] [trial|subject]

Output
------
Prints a LaTeX-friendly table of mean ± std (worst) for each fraction.
Saves results to cache/srcval_frac_sensitivity_{dataset}_{mode}.json.
"""

from __future__ import annotations

import json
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
FRACS = [0.10, 0.20, 0.30, 0.40, 0.50]


def _run_frac(dataset, dataset_name: str, folds: list[int],
              frac: float, val_mode: str, name: str, extra: dict) -> np.ndarray:
    label = f"frac={frac:.0%} | {name}"
    print(f"\n{'='*60}\n[{label}]\n{'='*60}", flush=True)
    res = run_config(
        dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
        fold_ids=folds, epochs=40, patience=15, batch_size=512,
        device="cuda", seed=42, model_class=SimpleMLP,
        use_source_val=True, source_val_frac=frac, source_val_mode=val_mode,
        **RECIPE, **extra,
    )
    accs = np.array(list(res.values()))
    print(f"  -> {label}: mean={accs.mean():.2f}  std={accs.std():.2f}  "
          f"worst={accs.min():.2f}", flush=True)
    return accs


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    val_mode = sys.argv[2] if len(sys.argv) > 2 else "trial"

    n_subj = NUM_SUBJECTS[dataset_name]
    folds = list(range(n_subj))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)

    irm_extra = dict(use_irm=True, irm_weight=5.0, irm_anneal_epochs=0,
                     subjects_per_batch=8, gamma=0.0)
    base_extra = dict(gamma=0.0)

    results: dict[str, dict] = {}

    for frac in FRACS:
        key = f"{frac:.2f}"
        base_accs = _run_frac(dataset, dataset_name, folds, frac,
                              val_mode, "baseline", base_extra)
        irm_accs = _run_frac(dataset, dataset_name, folds, frac,
                             val_mode, "IRM(w5)", irm_extra)
        results[key] = {
            "baseline": {"mean": float(base_accs.mean()),
                         "std": float(base_accs.std()),
                         "worst": float(base_accs.min()),
                         "per_fold": base_accs.tolist()},
            "irm_w5":   {"mean": float(irm_accs.mean()),
                         "std": float(irm_accs.std()),
                         "worst": float(irm_accs.min()),
                         "per_fold": irm_accs.tolist()},
        }

    # --- print table ---
    hdr = f"{'Frac':>6}  {'Base mean':>10}  {'Base std':>9}  {'Base worst':>11}  " \
          f"{'IRM mean':>9}  {'IRM std':>8}  {'IRM worst':>10}  {'Δmean':>6}"
    print(f"\n{'='*80}\nSOURCE-VAL FRACTION SENSITIVITY [{dataset_name}, {val_mode}, {n_subj}-fold]\n{'='*80}")
    print(hdr)
    print("-" * len(hdr))
    for key, v in results.items():
        b, r = v["baseline"], v["irm_w5"]
        delta = r["mean"] - b["mean"]
        print(f"{float(key)*100:5.0f}%  "
              f"{b['mean']:10.2f}  {b['std']:9.2f}  {b['worst']:11.2f}  "
              f"{r['mean']:9.2f}  {r['std']:8.2f}  {r['worst']:10.2f}  "
              f"{delta:+6.2f}")

    # --- LaTeX snippet ---
    print(f"\n% LaTeX table rows (dataset={dataset_name}, mode={val_mode})")
    print(r"\midrule")
    for key, v in results.items():
        b, r = v["baseline"], v["irm_w5"]
        pct = int(float(key) * 100)
        delta = r["mean"] - b["mean"]
        print(f"$f={pct}\\%$ & "
              f"${b['mean']:.2f}\\pm{b['std']:.2f}$ & "
              f"${b['worst']:.2f}$ & "
              f"${r['mean']:.2f}\\pm{r['std']:.2f}$ & "
              f"${r['worst']:.2f}$ & "
              f"${delta:+.2f}$ \\\\")

    # --- save ---
    cache_dir = ROOT / "cache"
    cache_dir.mkdir(exist_ok=True)
    out_path = cache_dir / f"srcval_frac_sensitivity_{dataset_name}_{val_mode}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
