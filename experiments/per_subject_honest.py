"""Per-subject honest(trial) accuracy for the DE-MLP baseline (for W5 P3 correlation).

Runs the plain SimpleMLP under the honest source-validation(trial) selector, full 15-fold
SEED, and dumps the per-fold (per-target-subject) accuracy so it can be correlated against
the per-subject between-subject distribution shift (analyze_distribution_shift.py).

Run: python experiments/per_subject_honest.py [cpu|cuda]
Output: experiments/cache/per_subject_honest.json
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.data import build_dataset                       # noqa: E402
from src.models.simple_baseline import SimpleMLP         # noqa: E402
from experiments.run_ablation import run_config          # noqa: E402

RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2, gamma=0.0)
SEL = dict(use_source_val=True, source_val_frac=0.2, source_val_mode="trial")


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    ds = build_dataset("seed", root_dir=str(ROOT), verbose=True)
    res = run_config(dataset=ds, dataset_name="seed", use_hypergraph=False,
                     fold_ids=list(range(15)), epochs=40, patience=15, batch_size=512,
                     device=device, seed=42, model_class=SimpleMLP, **{**RECIPE, **SEL})
    # res: {fold_id -> accuracy}; subject = fold_id+1
    per_fold = {int(k): float(v) for k, v in res.items()}
    accs = np.array([per_fold[i] for i in sorted(per_fold)])
    out = {"selector": "honest(trial)", "model": "SimpleMLP",
           "per_fold_acc": per_fold, "mean": float(accs.mean()), "std": float(accs.std())}
    json.dump(out, open(ROOT / "experiments" / "cache" / "per_subject_honest.json", "w"), indent=2)
    print(f"\nper-subject honest(trial): mean={accs.mean():.2f} std={accs.std():.2f}")
    print("per fold:", {k: round(v, 3) for k, v in sorted(per_fold.items())})


if __name__ == "__main__":
    main()
