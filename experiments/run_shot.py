"""SHOT + multi-source marginal alignment — transductive headline (v2).

Stronger reading of "SHOT + MS-MDA" than ``run_msmda.py``. The per-source-branch
MS-MDA fragmented the classifier into K weak single-subject heads and scored
*below* our own source-only baseline (68.9 vs 73). Here the classifier is
**shared** (trained on all sources jointly → inherits the ~73% strength), the
MS-MDA idea is kept as **multi-source marginal MMD alignment** (each source's
marginal pulled to the target in a shared feature space), and **SHOT** adapts
the feature extractor on the unlabelled target with the classifier frozen
(information maximisation + centroid pseudo-labels).

Reports three numbers per fold so each contribution is visible:
  * **source**  — shared model after multi-source training (pre-adaptation).
  * **+align**  — included in source training when lam_mmd>0 (marginal MMD).
  * **+SHOT**   — after source-free target adaptation.

Honest transductive protocol: fixed epochs, final-epoch target accuracy, NO
target-label model selection.

Run:  python experiments/run_shot.py [seed|seediv] [folds:'5'|'all'] \
            [lam_mmd] [shot_beta] [shot_epochs]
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
    SHOTModel,
    gaussian_mmd,
    information_maximization,
    shot_pseudo_labels,
)

SRC_EPOCHS = 40
BATCH = 48
LR = 1e-3
WEIGHT_DECAY = 5e-4
FEAT_DIM = 64
HIDDEN = 256
DROPOUT = 0.5
LABEL_SMOOTH = 0.1
SHOT_LR = 5e-4


def _seed_everything(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _eval(model, feats, labels, trial_ids, idx, device):
    """Return ``(trial_level_acc, segment_level_acc)`` over target samples ``idx``.

    Segment-level = per-window argmax (the metric SOTA DA papers report).
    Trial-level = soft-vote over a trial's windows (our coarser, higher metric).
    """
    model.eval()
    x = feats[idx].to(device)
    probs = model.predict_proba(x).cpu().numpy()
    y = labels[idx].numpy()
    seg_acc = 100.0 * (probs.argmax(1) == y).mean()
    tr = trial_ids[idx]
    correct = total = 0
    for t in np.unique(tr):
        m = tr == t
        correct += int(probs[m].mean(0).argmax() == y[m][0])
        total += 1
    return 100.0 * correct / total, seg_acc


def _run_fold(dataset, target_subj, num_classes, device, seed,
              lam_mmd, shot_beta, shot_epochs):
    feats_all = dataset.features
    labels_all = dataset.labels
    subj = dataset.subject_ids
    trial_ids = dataset.trial_ids
    num_channels = feats_all.shape[1]

    source_subjects = sorted(s for s in np.unique(subj) if s != target_subj)
    K = len(source_subjects)
    src_idx = {k: np.where(subj == s)[0] for k, s in enumerate(source_subjects)}
    tgt_idx = np.where(subj == target_subj)[0]

    model = SHOTModel(num_channels=num_channels, num_classes=num_classes,
                      feat_dim=FEAT_DIM, hidden=HIDDEN, dropout=DROPOUT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    feats_gpu = feats_all.to(device)
    labels_gpu = labels_all.to(device)
    rng = np.random.default_rng(seed + int(target_subj))

    # ----- source training: shared classifier + multi-source marginal MMD -----
    src_sizes = [len(src_idx[k]) for k in range(K)]
    steps_per_epoch = max(1, int(np.median(src_sizes)) // BATCH)
    total_steps = SRC_EPOCHS * steps_per_epoch
    step = 0
    for epoch in range(SRC_EPOCHS):
        model.train()
        for _ in range(steps_per_epoch):
            p = step / max(1, total_steps)
            ramp = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
            step += 1

            s_batches = [rng.choice(src_idx[k], size=BATCH,
                                    replace=len(src_idx[k]) < BATCH)
                         for k in range(K)]
            t_batch = rng.choice(tgt_idx, size=BATCH, replace=len(tgt_idx) < BATCH)

            rows = np.concatenate(s_batches + [t_batch])
            f = model.feat(feats_gpu[rows])               # (K*BATCH + BATCH, feat_dim)
            f_src = f[: K * BATCH]
            f_tgt = f[K * BATCH:]
            y_src = labels_gpu[np.concatenate(s_batches)]
            cls_loss = F.cross_entropy(model.classifier(f_src), y_src,
                                       label_smoothing=LABEL_SMOOTH)

            mmd_loss = f.new_zeros(())
            if lam_mmd > 0.0:
                f_src_k = f_src.view(K, BATCH, -1)
                for k in range(K):
                    mmd_loss = mmd_loss + gaussian_mmd(f_src_k[k], f_tgt)
                mmd_loss = mmd_loss / K

            loss = cls_loss + ramp * lam_mmd * mmd_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

    src_trial, src_seg = _eval(model, feats_all, labels_all, trial_ids, tgt_idx, device)

    # ----- SHOT: freeze classifier, adapt feature extractor on target -----
    for prm in model.classifier.parameters():
        prm.requires_grad_(False)
    shot_opt = torch.optim.AdamW(model.feature.parameters(),
                                 lr=SHOT_LR, weight_decay=WEIGHT_DECAY)
    tgt_all = tgt_idx.copy()
    for epoch in range(shot_epochs):
        model.eval()
        with torch.no_grad():
            xt = feats_gpu[tgt_all]
            feat_t = model.feat(xt)
            probs_t = F.softmax(model.classifier(feat_t), dim=1)
            pseudo = shot_pseudo_labels(feat_t, probs_t, num_classes)
        model.train()
        order = rng.permutation(len(tgt_all))
        for i in range(0, len(order), BATCH):
            sel = order[i:i + BATCH]
            if len(sel) < 2:
                continue
            rows = tgt_all[sel]
            feat = model.feat(feats_gpu[rows])
            logits = model.classifier(feat)
            probs = F.softmax(logits, dim=1)
            im_loss = information_maximization(probs)
            pl_loss = F.cross_entropy(logits, pseudo[sel])
            loss = im_loss + shot_beta * pl_loss
            shot_opt.zero_grad()
            loss.backward()
            shot_opt.step()

    shot_trial, shot_seg = _eval(model, feats_all, labels_all, trial_ids, tgt_all, device)
    return src_trial, src_seg, shot_trial, shot_seg


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "5"
    lam_mmd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    shot_beta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
    shot_epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 20

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _seed_everything(42)

    num_classes = NUM_CLASSES[dataset_name]
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    subjects = sorted(np.unique(dataset.subject_ids).tolist())
    folds = subjects if folds_arg == "all" else subjects[:5]

    print(f"\n{'='*66}\nSHOT + multi-source align [{dataset_name}] | {len(folds)} folds | "
          f"lam_mmd={lam_mmd} beta_shot={shot_beta} shot_ep={shot_epochs}\n{'='*66}",
          flush=True)

    src_t, src_s, shot_t, shot_s = [], [], [], []
    for tsub in folds:
        a_st, a_ss, a_ht, a_hs = _run_fold(dataset, tsub, num_classes, device, 42,
                                           lam_mmd, shot_beta, shot_epochs)
        src_t.append(a_st); src_s.append(a_ss); shot_t.append(a_ht); shot_s.append(a_hs)
        print(f"  subj {tsub:>2}:  source[trial={a_st:6.2f} seg={a_ss:6.2f}]   "
              f"+SHOT[trial={a_ht:6.2f} seg={a_hs:6.2f}]  "
              f"(dseg={a_hs - a_ss:+.2f})", flush=True)

    src_t, src_s = np.array(src_t), np.array(src_s)
    shot_t, shot_s = np.array(shot_t), np.array(shot_s)
    print(f"\n{'='*66}\nSUMMARY [{dataset_name}], {len(folds)}-fold (honest/final-epoch)\n{'='*66}")
    print(f"   source : trial={src_t.mean():5.2f}+/-{src_t.std():4.2f}   "
          f"seg={src_s.mean():5.2f}+/-{src_s.std():4.2f}")
    print(f"   +SHOT  : trial={shot_t.mean():5.2f}+/-{shot_t.std():4.2f}   "
          f"seg={shot_s.mean():5.2f}+/-{shot_s.std():4.2f}")


if __name__ == "__main__":
    main()
