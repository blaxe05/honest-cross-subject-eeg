"""Seed-ensemble of the source-only stack (near-free mean lift).

Trains the SimpleMLP backbone with N different seeds per LOSO fold, averages
the per-window softmax probabilities across seeds, then trial-votes. Reports
single-seed mean (avg over seeds) vs the seed-ensemble for each config, so the
ensemble lift is explicit. Ensembling reduces the variance of a noisy
cross-subject predictor and reliably adds +1-3% on the mean.

Run:  python experiments/ensemble_seeds.py [seed|seediv] [folds: '5'|'all'] [nseeds]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NUM_CLASSES, NUM_SUBJECTS  # noqa: E402
from src.data import build_dataset  # noqa: E402
from src.models.simple_baseline import SimpleMLP  # noqa: E402
from src.training.trainer import ExperimentConfig, LOSOTrainer  # noqa: E402

RECIPE = dict(lr=3e-4, weight_decay=1e-3, dropout=0.5,
              scheduler="cosine", feature_noise=0.2)

# (name, extra kwargs) — built on SimpleMLP.
CONFIGS = [
    ("baseline",    dict(gamma=0.0)),
    ("+C1 IRM(w5)", dict(gamma=0.0, use_irm=True, irm_weight=5.0,
                         irm_anneal_epochs=0, subjects_per_batch=8)),
]


def _trial_vote(proba: np.ndarray, y: np.ndarray, tr: np.ndarray) -> float:
    correct = total = 0
    for tid in np.unique(tr):
        m = tr == tid
        correct += int(proba[m].mean(axis=0).argmax() == y[m][0])
        total += 1
    return 100.0 * correct / max(total, 1)


def _make_cfg(dataset_name: str, seed: int, extra: dict) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name=f"ensemble_{dataset_name}_s{seed}",
        seed=seed, device="cuda", dataset_name=dataset_name,
        num_channels=62, num_bands=5,
        num_classes=NUM_CLASSES[dataset_name],
        num_subjects=NUM_SUBJECTS[dataset_name],
        epochs=40, early_stopping_patience=15, batch_size=512,
        **RECIPE, **extra,
    )


def _fold_test_probs(trainer, best_state, test_indices, num_train_subjects):
    """Rebuild the best model and return per-window (probs, labels, trials)."""
    model = trainer._create_model(num_train_subjects)
    model.load_state_dict(best_state["model"])
    model.eval()
    loader = DataLoader(Subset(trainer.dataset, test_indices),
                        batch_size=512, shuffle=False)
    P, Y, T = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["features"].to(trainer.device))
            P.append(out["logits"].softmax(-1).cpu().numpy())
            Y.append(batch["label"].numpy())
            T.append(batch["trial_id"].numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(T)


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "all"
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    seeds = [42 + i for i in range(n_seeds)]

    n_subj = NUM_SUBJECTS[dataset_name]
    folds = list(range(n_subj)) if folds_arg == "all" else list(range(5))
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    subject_ids = np.array(dataset.subject_ids)

    print(f"\nSeed ensemble [{dataset_name}] | folds={folds} | seeds={seeds}\n")

    summary = {}
    for name, extra in CONFIGS:
        # per-fold: list of per-seed single accs, and accumulated probs.
        single_accs = {f: [] for f in folds}      # trial acc per seed
        ens_probs = {f: None for f in folds}       # summed probs across seeds
        ref = {}                                   # (labels, trials) per fold

        for seed in seeds:
            cfg = _make_cfg(dataset_name, seed, extra)
            trainer = LOSOTrainer(cfg, dataset, SimpleMLP)
            uniq = trainer.unique_subjects
            for f in folds:
                test_subject = uniq[f]
                test_mask = subject_ids == test_subject
                test_idx = np.where(test_mask)[0].tolist()
                train_idx = np.where(~test_mask)[0].tolist()
                n_train_subj = len(set(int(s) for s in subject_ids[~test_mask]))

                _, best_state, _ = trainer.train_one_fold(
                    fold_id=f, train_indices=train_idx,
                    test_indices=test_idx, test_subject=test_subject,
                )
                P, Y, T = _fold_test_probs(trainer, best_state, test_idx, n_train_subj)
                single_accs[f].append(_trial_vote(P, Y, T))
                ens_probs[f] = P if ens_probs[f] is None else ens_probs[f] + P
                ref[f] = (Y, T)
            print(f"  [{name}] seed {seed} done", flush=True)

        single_mean = np.array([np.mean(single_accs[f]) for f in folds])
        ens_acc = np.array([_trial_vote(ens_probs[f] / len(seeds), *ref[f]) for f in folds])
        summary[name] = (single_mean, ens_acc)
        print(f"\n[{name}] single-seed mean={single_mean.mean():.2f}±{single_mean.std():.2f}"
              f"  | ENSEMBLE={ens_acc.mean():.2f}±{ens_acc.std():.2f}"
              f"  (lift {ens_acc.mean()-single_mean.mean():+.2f})\n", flush=True)

    print(f"\n{'='*64}\nENSEMBLE SUMMARY [{dataset_name}], {len(folds)}-fold trial-level\n{'='*64}")
    for name, (sm, ea) in summary.items():
        print(f"{name:>14}: single={sm.mean():5.2f}±{sm.std():4.2f}  "
              f"ensemble={ea.mean():5.2f}±{ea.std():4.2f}  lift={ea.mean()-sm.mean():+.2f}")


if __name__ == "__main__":
    main()
