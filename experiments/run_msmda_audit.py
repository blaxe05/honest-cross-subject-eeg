"""MS-MDA selection audit (Workstream A1b) — oracle vs honest on a SOTA-style DA method.

`run_msmda.py` reports MS-MDA at the FINAL epoch (no selection). This script instead
records, every source epoch, BOTH the target trial-acc and a leak-free source-val
trial-acc, then reports the same fold under three selection rules:

  * oracle  — argmax over epochs of TARGET acc        (best-target-epoch = the leak)
  * honest  — TARGET acc at the epoch with best SOURCE-VAL acc (leak-free)
  * final   — last epoch (what run_msmda currently reports)

If oracle ≫ honest/final by ~the same margin we see on our own models, that is direct
evidence that a published-style DA method's headline number is inflated by oracle
checkpoint selection — the core honest-benchmark claim. Source-val = 20% of each source
subject's trials held out (mirrors source_val_mode='trial').

Run:  python experiments/run_msmda_audit.py [seed|seediv] [folds:'5'|'all'] [lam_mmd] [lam_disc]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Windows consoles/redirected logs default to cp1252, which can't encode the Δ
# glyph in the summary table — force UTF-8 so the run doesn't crash at print time.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.config import NUM_CLASSES, NUM_SUBJECTS          # noqa: E402
from src.data import build_dataset                         # noqa: E402
from src.models.msmda import (                             # noqa: E402
    MSMDA, classifier_discrepancy, gaussian_mmd,
)

SRC_EPOCHS = 40
BATCH = 48
LR = 1e-3
WEIGHT_DECAY = 5e-4
COMMON_DIM = SPECIFIC_DIM = 64
HIDDEN = 256
DROPOUT = 0.5


@torch.no_grad()
def _eval_trial(model, feats_gpu, labels, trial_ids, idx, device):
    model.eval()
    probs = model.predict_proba(feats_gpu[idx]).cpu().numpy()
    y = labels[idx].numpy()
    tr = trial_ids[idx]
    correct = total = 0
    for t in np.unique(tr):
        m = tr == t
        correct += int(probs[m].mean(0).argmax() == y[m][0])
        total += 1
    return 100.0 * correct / total


def _source_val_split(src_idx, trial_ids, frac, rng):
    """Hold out `frac` of each source subject's TRIALS as validation (leak-free)."""
    train_idx, val_idx = {}, []
    for k, rows in src_idx.items():
        trials = np.unique(trial_ids[rows])
        n_val = max(1, int(round(len(trials) * frac)))
        val_trials = set(rng.choice(trials, size=n_val, replace=False).tolist())
        is_val = np.array([trial_ids[r] in val_trials for r in rows])
        train_idx[k] = rows[~is_val]
        val_idx.extend(rows[is_val].tolist())
    return train_idx, np.array(sorted(val_idx))


def _run_fold(dataset, target_subj, num_classes, device, seed, lam_mmd, lam_disc):
    feats_all, labels_all = dataset.features, dataset.labels
    subj, trial_ids = dataset.subject_ids, dataset.trial_ids
    num_channels = feats_all.shape[1]

    source_subjects = sorted(s for s in np.unique(subj) if s != target_subj)
    K = len(source_subjects)
    src_idx = {k: np.where(subj == s)[0] for k, s in enumerate(source_subjects)}
    tgt_idx = np.where(subj == target_subj)[0]

    rng = np.random.default_rng(seed + int(target_subj))
    src_train, src_val = _source_val_split(src_idx, trial_ids, 0.2, rng)

    model = MSMDA(num_channels=num_channels, num_classes=num_classes, num_sources=K,
                  common_dim=COMMON_DIM, specific_dim=SPECIFIC_DIM,
                  hidden=HIDDEN, dropout=DROPOUT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    feats_gpu = feats_all.to(device)
    labels_gpu = labels_all.to(device)

    src_sizes = [len(src_train[k]) for k in range(K)]
    steps_per_epoch = max(1, int(np.median(src_sizes)) // BATCH)
    total_steps = SRC_EPOCHS * steps_per_epoch
    step = 0

    tgt_curve, val_curve = [], []
    for epoch in range(SRC_EPOCHS):
        model.train()
        for _ in range(steps_per_epoch):
            p = step / max(1, total_steps)
            ramp = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
            step += 1
            s_batches = [rng.choice(src_train[k], size=BATCH,
                                    replace=len(src_train[k]) < BATCH) for k in range(K)]
            t_batch = rng.choice(tgt_idx, size=BATCH, replace=len(tgt_idx) < BATCH)
            all_rows = np.concatenate(s_batches + [t_batch])
            common = model.common(feats_gpu[all_rows])
            common_src = common[: K * BATCH].view(K, BATCH, -1)
            common_tgt = common[K * BATCH:]
            cls_loss = mmd_loss = 0.0
            tgt_logits = []
            for k in range(K):
                feat_s, logit_s = model.branch(common_src[k], k)
                cls_loss = cls_loss + F.cross_entropy(logit_s, labels_gpu[s_batches[k]])
                feat_t, logit_t = model.branch(common_tgt, k)
                mmd_loss = mmd_loss + gaussian_mmd(feat_s, feat_t)
                tgt_logits.append(logit_t)
            loss = (cls_loss / K) + ramp * (lam_mmd * (mmd_loss / K)
                                            + lam_disc * classifier_discrepancy(tgt_logits))
            opt.zero_grad(); loss.backward(); opt.step()

        tgt_curve.append(_eval_trial(model, feats_gpu, labels_all, trial_ids, tgt_idx, device))
        val_curve.append(_eval_trial(model, feats_gpu, labels_all, trial_ids, src_val, device))

    tgt_curve = np.array(tgt_curve); val_curve = np.array(val_curve)
    oracle = tgt_curve.max()                       # best-target-epoch (leak)
    honest = tgt_curve[int(val_curve.argmax())]    # target at best source-val epoch
    final = tgt_curve[-1]
    return oracle, honest, final


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "5"
    lam_mmd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    lam_disc = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); np.random.seed(42); torch.cuda.manual_seed_all(42)
    num_classes = NUM_CLASSES[dataset_name]
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    subjects = sorted(np.unique(dataset.subject_ids).tolist())
    folds = subjects if folds_arg == "all" else subjects[:5]

    print(f"\n{'='*70}\nMS-MDA SELECTION AUDIT [{dataset_name}] | {len(folds)} folds\n{'='*70}",
          flush=True)
    O, H, Fi = [], [], []
    for tsub in folds:
        o, h, f = _run_fold(dataset, tsub, num_classes, device, 42, lam_mmd, lam_disc)
        O.append(o); H.append(h); Fi.append(f)
        print(f"  subj {tsub:>2}:  oracle={o:6.2f}  honest={h:6.2f}  final={f:6.2f}  "
              f"(Δoracle-honest={o-h:+.2f})", flush=True)

    O, H, Fi = np.array(O), np.array(H), np.array(Fi)
    print(f"\n{'='*70}\nSUMMARY [{dataset_name}], {len(folds)}-fold (trial-level)\n{'='*70}")
    print(f"   oracle (best-target-epoch): mean={O.mean():5.2f}  std={O.std():4.2f}")
    print(f"   honest (source-val select): mean={H.mean():5.2f}  std={H.std():4.2f}")
    print(f"   final  (last epoch)       : mean={Fi.mean():5.2f}  std={Fi.std():4.2f}")
    print(f"   >>> INFLATION Δ = oracle − honest = {O.mean()-H.mean():+.2f} pts")


if __name__ == "__main__":
    main()
