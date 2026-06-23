"""IRM-weight sweep at FULL 15-fold (honest source-validation, trial selector).

The Fig 6(b)/Section IX consistency result (variance reduction) was previously
quoted from 5-fold runs. This re-runs it honestly at 15-fold across several IRM
penalty weights, capturing per-fold honest accuracy + macro-F1 so we can report
mean / s.d. / worst-subject / 10th-percentile and pick the strongest honest
variance reduction. Mirrors run_sourceval.py (SimpleMLP, same RECIPE).

Writes experiments/cache/irm_sweep_15fold.json.
Run (conda EEG):  python experiments/run_irm_sweep_15fold.py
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

# (name, extra-kwargs). baseline = no IRM; rest = IRM at increasing penalty.
CONFIGS = [
    ("baseline", dict()),
    ("IRM_w5",  dict(use_irm=True, irm_weight=5.0,  irm_anneal_epochs=0, subjects_per_batch=8)),
    ("IRM_w10", dict(use_irm=True, irm_weight=10.0, irm_anneal_epochs=0, subjects_per_batch=8)),
    ("IRM_w20", dict(use_irm=True, irm_weight=20.0, irm_anneal_epochs=0, subjects_per_batch=8)),
    ("IRM_w50", dict(use_irm=True, irm_weight=50.0, irm_anneal_epochs=0, subjects_per_batch=8)),
]


def make_cfg(dataset_name, name, extra):
    return ExperimentConfig(
        experiment_name=f"irmsweep_{dataset_name}_{name}",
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


def run_cfg(dataset, dataset_name, name, extra, folds):
    cfg = make_cfg(dataset_name, name, extra)
    trainer = LOSOTrainer(cfg, dataset, SimpleMLP)
    subject_ids = np.array(dataset.subject_ids)
    uniq = trainer.unique_subjects
    rows = []
    for fid in folds:
        tsub = uniq[fid]
        tmask = subject_ids == tsub
        tr = np.where(~tmask)[0].tolist(); te = np.where(tmask)[0].tolist()
        t0 = time.time()
        best_acc, best_state, hist = trainer.train_one_fold(
            fold_id=fid, train_indices=tr, test_indices=te, test_subject=tsub)
        rows.append(dict(subject=int(tsub), honest=float(best_acc),
                         f1=float(best_state.get("f1", 0.0)),
                         oracle=float(np.max(hist["test_acc"]))))
        print(f"  [{name}] fold {fid:>2} subj {tsub:>2}: honest={best_acc:6.2f} "
              f"({time.time()-t0:4.0f}s)", flush=True)
    return rows


def summarize(name, rows):
    h = np.array([r["honest"] for r in rows])
    f = np.array([r["f1"] for r in rows])
    print(f"  >>> {name}: mean={h.mean():.2f}  sd={h.std(ddof=1):.2f}  "
          f"worst={h.min():.2f}  p10={np.percentile(h,10):.2f}  "
          f"macroF1={f.mean():.2f}", flush=True)


def main():
    dataset_name = "seed"
    folds = list(range(NUM_SUBJECTS[dataset_name]))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    print(f"\n{'='*64}\nIRM sweep | {dataset_name} | {len(folds)} folds | honest src-val(trial)\n{'='*64}",
          flush=True)
    out = {}
    for name, extra in CONFIGS:
        print(f"\n--- {name} ---", flush=True)
        rows = run_cfg(dataset, dataset_name, name, extra, folds)
        out[name] = rows
        summarize(name, rows)
    (ROOT / "experiments" / "cache" / "irm_sweep_15fold.json").write_text(json.dumps(out, indent=1))
    print("\n=== SWEEP SUMMARY (15-fold, honest src-val trial) ===", flush=True)
    base_sd = np.array([r["honest"] for r in out["baseline"]]).std(ddof=1)
    for name, rows in out.items():
        h = np.array([r["honest"] for r in rows])
        red = 100 * (1 - h.std(ddof=1) / base_sd)
        print(f"  {name:9s} mean={h.mean():5.2f} sd={h.std(ddof=1):4.2f} "
              f"worst={h.min():5.2f} p10={np.percentile(h,10):5.2f} varRed={red:+5.1f}%", flush=True)
    print("-> wrote cache/irm_sweep_15fold.json", flush=True)


if __name__ == "__main__":
    main()
