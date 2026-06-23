"""Table II completion: full 15-fold honest runs for the transductive MLP-DA
methods (CORAL, AdaBN, pseudo-label) that previously existed only at 5-fold.

Mirrors the proven honest harness of ``run_sourceval.py`` (SimpleMLP, source-val
trial selection, same RECIPE) but drives ``LOSOTrainer.train_one_fold`` directly
so we can capture, per fold and in a SINGLE pass, all Table II columns:

    honest (src-val) = best_acc returned (checkpoint chosen by source-val)
    oracle           = max over epochs of the target accuracy trajectory
    last             = final-epoch target accuracy
    f1               = macro-F1 at the honest-selected checkpoint

Writes ``experiments/cache/table2_extra.json``.

Run (conda EEG):  python experiments/run_table2_extra.py [seed] [all|5]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NUM_CLASSES, NUM_SUBJECTS  # noqa: E402
from src.data import build_dataset  # noqa: E402
from src.models.simple_baseline import SimpleMLP  # noqa: E402
from src.training.trainer import ExperimentConfig, LOSOTrainer  # noqa: E402

RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2)

# Each method = the extra flags that turn the honest SimpleMLP into that DA method.
METHODS = {
    "CORAL":       dict(use_transductive=True, align_method="coral", align_weight=1.0),
    "AdaBN":       dict(use_adabn=True),
    "pseudo-label": dict(use_pseudo_label=True, pl_threshold=0.9, pl_weight=1.0,
                         pl_warmup_epochs=10),
}


def make_cfg(dataset_name, name, extra):
    return ExperimentConfig(
        experiment_name=f"table2_{dataset_name}_{name}",
        seed=42, device="cuda", dataset_name=dataset_name,
        num_channels=62, num_bands=5,
        num_classes=NUM_CLASSES[dataset_name],
        num_subjects=NUM_SUBJECTS[dataset_name],
        epochs=40, early_stopping_patience=15, batch_size=512,
        gamma=0.0, use_hypergraph=False, fusion="residual",
        use_source_val=True, source_val_frac=0.2, source_val_mode="trial",
        model_kwargs={},
        **RECIPE, **extra,
    )


def run_method(dataset, dataset_name, name, extra, folds):
    cfg = make_cfg(dataset_name, name, extra)
    trainer = LOSOTrainer(cfg, dataset, SimpleMLP)
    subject_ids = np.array(dataset.subject_ids)
    uniq = trainer.unique_subjects
    rows = []
    for fold_id in folds:
        tsub = uniq[fold_id]
        test_mask = subject_ids == tsub
        test_idx = np.where(test_mask)[0].tolist()
        train_idx = np.where(~test_mask)[0].tolist()
        t0 = time.time()
        best_acc, best_state, history = trainer.train_one_fold(
            fold_id=fold_id, train_indices=train_idx,
            test_indices=test_idx, test_subject=tsub,
        )
        ta = history["test_acc"]
        oracle = float(np.max(ta))
        last = float(ta[-1])
        honest = float(best_acc)
        f1 = float(best_state.get("f1", 0.0))
        rows.append(dict(subject=int(tsub), oracle=oracle, honest=honest,
                         last=last, f1=f1))
        print(f"  [{name}] fold {fold_id:>2} (subj {tsub:>2}): "
              f"oracle={oracle:6.2f} honest={honest:6.2f} last={last:6.2f} "
              f"f1={f1:6.2f}  ({time.time()-t0:5.1f}s)", flush=True)
    return rows


def summarize(name, rows):
    o = np.array([r["oracle"] for r in rows])
    h = np.array([r["honest"] for r in rows])
    l = np.array([r["last"] for r in rows])
    f = np.array([r["f1"] for r in rows])
    print(f"  >>> {name}: oracle={o.mean():.2f}+/-{o.std(ddof=1):.2f}  "
          f"honest(src-val)={h.mean():.2f}+/-{h.std(ddof=1):.2f}  "
          f"last={l.mean():.2f}  macroF1={f.mean():.2f}  "
          f"infl={(o-h).mean():.2f}  worst={h.min():.2f}", flush=True)


def main():
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "all"
    n = NUM_SUBJECTS[dataset_name]
    folds = list(range(n)) if folds_arg == "all" else list(range(2))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)

    out = {}
    print(f"\n{'='*64}\nTABLE II extra | {dataset_name} | {len(folds)} folds\n{'='*64}",
          flush=True)
    for name, extra in METHODS.items():
        print(f"\n--- {name} ---", flush=True)
        rows = run_method(dataset, dataset_name, name, extra, folds)
        out[name] = rows
        summarize(name, rows)

    cache = ROOT / "experiments" / "cache" / "table2_extra.json"
    cache.write_text(json.dumps(out, indent=1))
    print(f"\n-> wrote {cache}", flush=True)


if __name__ == "__main__":
    main()
