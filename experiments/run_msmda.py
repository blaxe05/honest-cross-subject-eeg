"""MS-MDA + SHOT — transductive cross-subject EEG emotion recognition.

The transductive *headline* path. Reports two numbers per fold:
  * **MS-MDA**      — averaged-branch ensemble after multi-source training
                      (deep-feature MMD alignment + classifier discrepancy).
  * **+SHOT**       — after source-free target adaptation (information
                      maximisation + centroid pseudo-labels), classifiers frozen.

Honest transductive protocol: fixed source epochs + fixed SHOT epochs, the
target accuracy is read off at the *final* epoch — there is NO model selection
by target labels (the oracle leak that inflated the source-only numbers). The
target's unlabelled features are used during training (that is what makes it
transductive / domain-adaptation, and it is the fair regime to compare against
MS-MDA / DANN / CORAL SOTA — see docs/LITERATURE_COMPARISON.md).

Run:  python experiments/run_msmda.py [seed|seediv] [folds:'5'|'all'] \
            [lambda_mmd] [lambda_disc] [shot_beta]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NUM_CLASSES, NUM_SUBJECTS          # noqa: E402
from src.data import build_dataset                         # noqa: E402
from src.models.msmda import (                             # noqa: E402
    MSMDA,
    classifier_discrepancy,
    gaussian_mmd,
    information_maximization,
    shot_pseudo_labels,
)

# ----------------------------------------------------------------------
# Hyper-parameters (defaults; CLI can override the three loss weights).
# ----------------------------------------------------------------------
SRC_EPOCHS = 40
SHOT_EPOCHS = 15
BATCH = 48              # per-source (and target) minibatch size
LR = 1e-3
WEIGHT_DECAY = 5e-4
COMMON_DIM = 64
SPECIFIC_DIM = 64
HIDDEN = 256
DROPOUT = 0.5


def _seed_everything(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------
# Trial-level (voting) evaluation
# ----------------------------------------------------------------------
@torch.no_grad()
def _eval_trial(model, feats, labels, trial_ids, idx, device):
    """Averaged-branch trial-level accuracy over target samples ``idx``."""
    model.eval()
    x = feats[idx].to(device)
    probs = model.predict_proba(x).cpu().numpy()        # (n, K)
    y = labels[idx].numpy()
    tr = trial_ids[idx]
    correct = total = 0
    for t in np.unique(tr):
        m = tr == t
        pred = probs[m].mean(0).argmax()
        correct += int(pred == y[m][0])
        total += 1
    return 100.0 * correct / total


# ----------------------------------------------------------------------
# One LOSO fold: source training (MS-MDA) then SHOT adaptation
# ----------------------------------------------------------------------
def _run_fold(dataset, target_subj, num_classes, device, seed,
              lam_mmd, lam_disc, shot_beta):
    feats_all = dataset.features                          # CPU tensor (N, C, 5)
    labels_all = dataset.labels                           # CPU tensor (N,)
    subj = dataset.subject_ids                            # np (N,)
    trial_ids = dataset.trial_ids                         # np (N,)
    num_channels = feats_all.shape[1]

    source_subjects = sorted(s for s in np.unique(subj) if s != target_subj)
    K = len(source_subjects)
    src_idx = {k: np.where(subj == s)[0] for k, s in enumerate(source_subjects)}
    tgt_idx = np.where(subj == target_subj)[0]

    model = MSMDA(num_channels=num_channels, num_classes=num_classes,
                  num_sources=K, common_dim=COMMON_DIM,
                  specific_dim=SPECIFIC_DIM, hidden=HIDDEN, dropout=DROPOUT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    feats_gpu = feats_all.to(device)
    labels_gpu = labels_all.to(device)
    rng = _rng(seed + int(target_subj))

    # ----- source training (MS-MDA) -----
    src_sizes = [len(src_idx[k]) for k in range(K)]
    steps_per_epoch = max(1, int(np.median(src_sizes)) // BATCH)
    total_steps = SRC_EPOCHS * steps_per_epoch
    step = 0
    for epoch in range(SRC_EPOCHS):
        model.train()
        for _ in range(steps_per_epoch):
            # DANN-style ramp for the alignment weights (0 -> 1).
            p = step / max(1, total_steps)
            ramp = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
            step += 1

            # sample one labelled minibatch per source + one target minibatch
            s_batches = [rng.choice(src_idx[k], size=BATCH,
                                    replace=len(src_idx[k]) < BATCH)
                         for k in range(K)]
            t_batch = rng.choice(tgt_idx, size=BATCH, replace=len(tgt_idx) < BATCH)

            all_rows = np.concatenate(s_batches + [t_batch])
            x = feats_gpu[all_rows]
            common = model.common(x)                      # (K*BATCH + BATCH, common_dim)
            common_src = common[: K * BATCH].view(K, BATCH, -1)
            common_tgt = common[K * BATCH:]               # (BATCH, common_dim)

            cls_loss = 0.0
            mmd_loss = 0.0
            tgt_logits = []
            for k in range(K):
                feat_s, logit_s = model.branch(common_src[k], k)
                y_s = labels_gpu[s_batches[k]]
                cls_loss = cls_loss + F.cross_entropy(logit_s, y_s)
                feat_t, logit_t = model.branch(common_tgt, k)
                mmd_loss = mmd_loss + gaussian_mmd(feat_s, feat_t)
                tgt_logits.append(logit_t)
            cls_loss = cls_loss / K
            mmd_loss = mmd_loss / K
            disc_loss = classifier_discrepancy(tgt_logits)

            loss = cls_loss + ramp * (lam_mmd * mmd_loss + lam_disc * disc_loss)
            opt.zero_grad()
            loss.backward()
            opt.step()

    acc_msmda = _eval_trial(model, feats_all, labels_all, trial_ids, tgt_idx, device)

    # ----- SHOT target adaptation (freeze classifiers) -----
    for dsc in model.dsc:
        for prm in dsc.parameters():
            prm.requires_grad_(False)
    shot_opt = torch.optim.AdamW(
        [prm for prm in model.parameters() if prm.requires_grad],
        lr=LR * 0.1, weight_decay=WEIGHT_DECAY)

    tgt_all = tgt_idx.copy()
    for epoch in range(SHOT_EPOCHS):
        # refresh centroid pseudo-labels on the whole target each epoch
        model.eval()
        with torch.no_grad():
            xt = feats_gpu[tgt_all]
            common_t = model.common(xt)
            probs_t = model.predict_proba(xt)
            pseudo = shot_pseudo_labels(common_t, probs_t, num_classes)
        model.train()
        order = rng.permutation(len(tgt_all))
        for i in range(0, len(order), BATCH):
            rows = tgt_all[order[i:i + BATCH]]
            if len(rows) < 2:
                continue
            x = feats_gpu[rows]
            common = model.common(x)
            _, logits = model.all_branches(common)
            probs = torch.stack([F.softmax(lg, 1) for lg in logits], 0).mean(0)
            im_loss = information_maximization(probs)
            pl = pseudo[order[i:i + BATCH]]
            pl_loss = F.nll_loss(torch.log(probs + 1e-8), pl)
            loss = im_loss + shot_beta * pl_loss
            shot_opt.zero_grad()
            loss.backward()
            shot_opt.step()

    acc_shot = _eval_trial(model, feats_all, labels_all, trial_ids, tgt_all, device)
    return acc_msmda, acc_shot


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "5"
    lam_mmd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    lam_disc = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
    shot_beta = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _seed_everything(42)

    n_subj = NUM_SUBJECTS[dataset_name]
    num_classes = NUM_CLASSES[dataset_name]
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    subjects = sorted(np.unique(dataset.subject_ids).tolist())
    folds = subjects if folds_arg == "all" else subjects[:5]

    print(f"\n{'='*66}\nMS-MDA + SHOT [{dataset_name}] | {len(folds)} folds | "
          f"lam_mmd={lam_mmd} lam_disc={lam_disc} beta_shot={shot_beta}\n{'='*66}", flush=True)

    msmda_accs, shot_accs = [], []
    for tsub in folds:
        a_ms, a_shot = _run_fold(dataset, tsub, num_classes, device, 42,
                                 lam_mmd, lam_disc, shot_beta)
        msmda_accs.append(a_ms)
        shot_accs.append(a_shot)
        print(f"  target subj {tsub:>2}:  MS-MDA={a_ms:6.2f}   +SHOT={a_shot:6.2f}",
              flush=True)

    ms = np.array(msmda_accs)
    sh = np.array(shot_accs)
    print(f"\n{'='*66}\nSUMMARY [{dataset_name}], {len(folds)}-fold (trial-level, honest/final-epoch)\n{'='*66}")
    print(f"   MS-MDA : mean={ms.mean():5.2f}  std={ms.std():4.2f}  worst={ms.min():5.2f}")
    print(f"   +SHOT  : mean={sh.mean():5.2f}  std={sh.std():4.2f}  worst={sh.min():5.2f}")


if __name__ == "__main__":
    main()
