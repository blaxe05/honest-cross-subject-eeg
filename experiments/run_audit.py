"""Honest-benchmark audit (Workstream A1a) — oracle vs leak-free selection.

Controlled experiment: hold data / features / folds / eval constant and toggle
ONLY the checkpoint-selection rule, to quantify the inflation produced by the
oracle (best-target-epoch) leak. For every config we report three numbers:

  * oracle          — use_source_val=False  -> select by TARGET accuracy (the leak)
  * honest(trial)   — use_source_val=True, source_val_mode='trial'   (DomainBed)
  * honest(subject) — use_source_val=True, source_val_mode='subject' (leave-src-subj-out)

Inflation Δ = oracle − honest. The hypothesis (RESULTS.md "oracle leak") is that
this Δ is a consistent ~3-12 pt across methods — i.e. published SOTA numbers that
use best-target-epoch selection are inflated by roughly this much.

Sanity gate: SimpleMLP must reproduce the known ~76.4 (oracle) -> ~73 (honest)
drop. If it does not, the harness is wrong — stop and fix before trusting the rest.

Run:  python experiments/run_audit.py [seed|seediv] [folds:'5'|'all']
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Force UTF-8 stdout: the final inflation table prints Δ, which crashes a cp1252
# console/redirected log. (Per-config '-> mean/std/worst' lines are ASCII and
# survive regardless, so a crash here never loses the computed numbers.)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.config import NUM_SUBJECTS  # noqa: E402
from src.data import build_dataset  # noqa: E402
from src.models.simple_baseline import SimpleMLP  # noqa: E402
from src.models.causal_mlp import CausalMLP  # noqa: E402
from src.models.rgnn import RGNN  # noqa: E402
from experiments.run_ablation import run_config  # noqa: E402

# Honest source-only recipe (the current best baseline — RESULTS.md "Recipe").
RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2, gamma=0.0)

# Selection rules to compare (the ONLY thing that varies per config).
SELECTIONS = {
    "oracle":          dict(use_source_val=False),
    "honest(trial)":   dict(use_source_val=True, source_val_frac=0.2,
                            source_val_mode="trial"),
    "honest(subject)": dict(use_source_val=True, source_val_frac=0.2,
                            source_val_mode="subject"),
}

# Configs to audit. Each = (key, label, model_class, extra-kwargs). `key` lets a
# single config be selected from the CLI (e.g. audit RGNN alone without re-running
# the MLPs while the main grid is in flight).
CONFIGS = [
    ("mlp",    "SimpleMLP",         SimpleMLP, dict()),
    ("irm",    "SimpleMLP+IRM(w5)", SimpleMLP, dict(use_irm=True, irm_weight=5.0,
                                                    irm_anneal_epochs=0, subjects_per_batch=8)),
    ("causal", "CausalMLP(C3)",     CausalMLP, dict(epsilon=1.0, zeta=1.0)),
    ("rgnn",   "RGNN",              RGNN,      dict(gamma=0.3)),
]


def _run(dataset, dataset_name, folds, model_class, extra, sel):
    kw = {**RECIPE, **extra, **sel}        # extra/sel override RECIPE on key clash
    res = run_config(
        dataset=dataset, dataset_name=dataset_name, use_hypergraph=False,
        fold_ids=folds, epochs=40, patience=15, batch_size=512,
        device="cuda", seed=42, model_class=model_class, **kw,
    )
    return np.array(list(res.values()))


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "all"
    only = sys.argv[3] if len(sys.argv) > 3 else None     # optional config key filter
    n_subj = NUM_SUBJECTS[dataset_name]
    folds = list(range(n_subj)) if folds_arg == "all" else list(range(5))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)

    configs = [c for c in CONFIGS if (only is None or c[0] == only)]
    print(f"\n{'='*78}\nHONEST-BENCHMARK AUDIT [{dataset_name}] | {len(folds)}-fold "
          f"| oracle vs leak-free selection | configs={[c[0] for c in configs]}\n{'='*78}",
          flush=True)

    rows = {}
    for _key, label, model_class, extra in configs:
        rows[label] = {}
        for sel_name, sel in SELECTIONS.items():
            print(f"\n--- {label} | {sel_name} ---", flush=True)
            accs = _run(dataset, dataset_name, folds, model_class, extra, sel)
            rows[label][sel_name] = accs
            print(f"  -> {label} | {sel_name}: mean={accs.mean():.2f} "
                  f"std={accs.std():.2f} worst={accs.min():.2f}", flush=True)

    # Inflation summary table
    print(f"\n{'='*78}\nINFLATION TABLE [{dataset_name}], {len(folds)}-fold "
          f"(mean%, Δ = oracle − honest)\n{'='*78}")
    hdr = f"{'config':>20} | {'oracle':>8} | {'hon(trial)':>10} | {'hon(subj)':>10} | {'Δtrial':>7} | {'Δsubj':>7}"
    print(hdr)
    print("-" * len(hdr))
    for label, d in rows.items():
        o = d["oracle"].mean()
        ht = d["honest(trial)"].mean()
        hs = d["honest(subject)"].mean()
        print(f"{label:>20} | {o:8.2f} | {ht:10.2f} | {hs:10.2f} | "
              f"{o-ht:7.2f} | {o-hs:7.2f}")


if __name__ == "__main__":
    main()
