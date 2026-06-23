"""DANN — domain-adversarial transductive cross-subject (the boundary-mover).

The one standard transductive lever untested on this pipeline that can actually
*restructure* features (vs MMD/CORAL/SHOT which only align marginals or sharpen
existing predictions). A domain discriminator is trained through a gradient
reversal layer to distinguish source from target; the feature extractor is
pushed to fool it -> domain-invariant features that *can* flip target argmaxes.

Two domain modes:
  * binary (default)   — source-pool vs target (classic DANN).
  * multi  (domains>2) — each source subject + target (multi-source adversarial).

Honest transductive protocol: fixed epochs, final-epoch target accuracy (trial
AND segment), NO target-label model selection.

Run:  python experiments/run_dann.py [seed|seediv] [folds:'5'|'all'] \
            [lam_domain] [domain_mode:binary|multi]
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
from src.models.msmda import DANNModel                      # noqa: E402

SRC_EPOCHS = 50
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 5e-4
FEAT_DIM = 64
HIDDEN = 256
DROPOUT = 0.5
LABEL_SMOOTH = 0.1


def _seed_everything(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _eval(model, feats, labels, trial_ids, idx, device):
    model.eval()
    x = feats[idx].to(device)
    probs = model.predict_proba(x).cpu().numpy()
    y = labels[idx].numpy()
    seg = 100.0 * (probs.argmax(1) == y).mean()
    tr = trial_ids[idx]
    correct = total = 0
    for t in np.unique(tr):
        m = tr == t
        correct += int(probs[m].mean(0).argmax() == y[m][0])
        total += 1
    return 100.0 * correct / total, seg


def _run_fold(dataset, target_subj, num_classes, device, seed,
              lam_domain, domain_mode):
    feats_all = dataset.features
    labels_all = dataset.labels
    subj = dataset.subject_ids
    trial_ids = dataset.trial_ids
    num_channels = feats_all.shape[1]

    source_subjects = sorted(s for s in np.unique(subj) if s != target_subj)
    K = len(source_subjects)
    src_idx = {k: np.where(subj == s)[0] for k, s in enumerate(source_subjects)}
    src_all = np.concatenate([src_idx[k] for k in range(K)])
    tgt_idx = np.where(subj == target_subj)[0]

    # domain labels: multi -> [0..K-1] sources, K = target ; binary -> 0 src, 1 tgt
    num_domains = (K + 1) if domain_mode == "multi" else 2
    # per-sample source-domain id (only used in multi mode)
    src_dom = np.empty(subj.shape[0], dtype=np.int64)
    for k in range(K):
        src_dom[src_idx[k]] = k

    model = DANNModel(num_channels=num_channels, num_classes=num_classes,
                      num_domains=num_domains, feat_dim=FEAT_DIM, hidden=HIDDEN,
                      dropout=DROPOUT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    feats_gpu = feats_all.to(device)
    labels_gpu = labels_all.to(device)
    rng = np.random.default_rng(seed + int(target_subj))

    steps_per_epoch = max(1, len(src_all) // BATCH)
    total_steps = SRC_EPOCHS * steps_per_epoch
    step = 0
    for epoch in range(SRC_EPOCHS):
        model.train()
        for _ in range(steps_per_epoch):
            p = step / max(1, total_steps)
            grl_lambda = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
            step += 1

            s_rows = rng.choice(src_all, size=BATCH, replace=False)
            t_rows = rng.choice(tgt_idx, size=BATCH, replace=len(tgt_idx) < BATCH)

            f_s = model.feat(feats_gpu[s_rows])
            f_t = model.feat(feats_gpu[t_rows])
            cls_loss = F.cross_entropy(model.classifier(f_s),
                                       labels_gpu[s_rows], label_smoothing=LABEL_SMOOTH)

            d_s = model.domain_logits(f_s, grl_lambda)
            d_t = model.domain_logits(f_t, grl_lambda)
            if domain_mode == "multi":
                dom_s = torch.as_tensor(src_dom[s_rows], device=device)
                dom_t = torch.full((len(t_rows),), K, device=device, dtype=torch.long)
            else:
                dom_s = torch.zeros(len(s_rows), device=device, dtype=torch.long)
                dom_t = torch.ones(len(t_rows), device=device, dtype=torch.long)
            dom_loss = (F.cross_entropy(d_s, dom_s) + F.cross_entropy(d_t, dom_t)) * 0.5

            loss = cls_loss + lam_domain * dom_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

    return _eval(model, feats_all, labels_all, trial_ids, tgt_idx, device)


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "5"
    lam_domain = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    domain_mode = sys.argv[4] if len(sys.argv) > 4 else "binary"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _seed_everything(42)

    num_classes = NUM_CLASSES[dataset_name]
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    subjects = sorted(np.unique(dataset.subject_ids).tolist())
    folds = subjects if folds_arg == "all" else subjects[:5]

    print(f"\n{'='*66}\nDANN [{dataset_name}] | {len(folds)} folds | "
          f"lam_domain={lam_domain} mode={domain_mode}\n{'='*66}", flush=True)

    trial_a, seg_a = [], []
    for tsub in folds:
        a_t, a_s = _run_fold(dataset, tsub, num_classes, device, 42,
                             lam_domain, domain_mode)
        trial_a.append(a_t); seg_a.append(a_s)
        print(f"  subj {tsub:>2}:  trial={a_t:6.2f}  seg={a_s:6.2f}", flush=True)

    ta, sa = np.array(trial_a), np.array(seg_a)
    print(f"\n{'='*66}\nSUMMARY [{dataset_name}], {len(folds)}-fold DANN (honest/final-epoch)\n{'='*66}")
    print(f"   DANN : trial={ta.mean():5.2f}+/-{ta.std():4.2f}  worst={ta.min():5.2f}   "
          f"seg={sa.mean():5.2f}+/-{sa.std():4.2f}")


if __name__ == "__main__":
    main()
