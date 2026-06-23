"""A2b — instrument the ORIGINAL DDA/UDDA code for the oracle->honest selection drop.

DDA/UDDA (pooled single-source DA: an MLP encoder + linear classifier, trained with a
classification loss plus a global-distribution (gdd) alignment and a local semantic (lsd)
loss using target pseudo-labels) selects its reported result as ``best_acc = max over epochs
of acc`` where ``acc`` is evaluated on the held-out TARGET subject (``train.py:89-92``) — the
oracle model-selection leak.

This runner is NOT a re-implementation: it imports the authors' own ``network.Encoder`` /
``network.ClassClassifier``, ``gdd``, ``lsd`` and ``load_data.load4train`` and copies their
``main`` training loop verbatim (same SGD, cls + 0.30*((1-w)*gdd + w*lsd) objective, sigmoid
weight schedule, 600 epochs, test-every-10). The only additions are (1) a leak-free
source-validation split (20% of the pooled source windows held out — the target is never used
for selection), and (2) per-checkpoint recording of target accuracy (their oracle signal) and
source-val accuracy (honest signal). Target *features* + pseudo-labels are used in training
(legit transductive DA); target *labels* are never used for selection.

Per LOSO fold:
  * oracle          = max_checkpoint(target_acc)                    (the authors' metric)
  * honest(last)    = target_acc at the final checkpoint
  * honest(src-val) = target_acc at argmax_checkpoint(source_val_acc)

Reported = mean over 15 LOSO folds (SEED, session 1). Runs on CPU or GPU.

Run (from this directory):
    python run_dda_audit.py [smoke|full] [n_folds]
        smoke -> epochs=40 ; full -> epochs=600 (the authors' default)
"""

from __future__ import annotations

import os
import sys
import json
import time
import copy
import random

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from gdd import gdd                                       # noqa: E402
from lsd import lsd                                       # noqa: E402
from load_data import get_data_path, load4train           # noqa: E402
from network import Encoder, ClassClassifier              # noqa: E402

EXT = os.path.normpath(os.path.join(HERE, "..", "..", "MS-MDA", "ExtractedFeatures"))
SESSION = "1"
FILE_DIR = os.path.join(EXT, SESSION) + os.sep
LABEL_PATH = os.path.normpath(os.path.join(HERE, "..", "..", "DMMR", "seed_data", "label.mat"))

cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if cuda else "cpu")


def set_seed(seed=10):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)


def _acc(loader, model):
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.max(1)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()
            n += y.size(0)
    return correct / max(n, 1)


def train_fold(src_loader, val_loader, tgt_loader, epochs, interval=10, seed=3):
    set_seed(seed)
    encoder = Encoder(310).to(device)
    cls_classifier = ClassClassifier(3).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        list(encoder.parameters()) + list(cls_classifier.parameters()),
        lr=1e-3, weight_decay=0.0005)
    eval_model = nn.Sequential(encoder, cls_classifier)

    tgt_traj, val_traj = [], []
    for epoch in range(1, epochs + 1):
        encoder.train(); cls_classifier.train()
        for src_examples, tar_examples in zip(src_loader, tgt_loader):
            src_data, src_label = src_examples
            tar_data, _ = tar_examples
            src_data, src_label = src_data.to(device), src_label.to(device)
            tar_data = tar_data.to(device)

            src_feature = encoder(src_data)
            tar_feature = encoder(tar_data)
            src_out = cls_classifier(src_feature)
            tar_out = cls_classifier(tar_feature)
            cls_loss = criterion(src_out, src_label)
            w = 1.0 / (1.0 + torch.exp(torch.tensor(100.0 - epoch)))
            gdd_loss = gdd(src_feature, tar_feature)
            tar_soft = torch.softmax(tar_out, dim=1)
            max_prob, pseudo = torch.max(tar_soft, dim=1)
            conf = max_prob >= 0.60
            lsd_loss = lsd(src_feature, tar_feature[conf], src_label, pseudo[conf])
            optimizer.zero_grad()
            loss = cls_loss + 0.30 * ((1 - w) * gdd_loss + w * lsd_loss)
            loss.backward()
            optimizer.step()

        if epoch % interval == 0:
            tgt_traj.append(_acc(tgt_loader, eval_model))   # oracle signal (target)
            val_traj.append(_acc(val_loader, eval_model))   # honest signal (held-out source)
    return np.array(tgt_traj), np.array(val_traj)


def make_loaders(subject_id, val_frac=0.2):
    paths = get_data_path(FILE_DIR)
    paths = [p for p in paths if os.path.isfile(p)]
    paths.sort()
    target_path = paths[subject_id]
    source_paths = [p for p in paths if p != target_path]

    src_X, src_y = load4train(source_paths, LABEL_PATH)   # pooled, normalized, (N,310)
    tgt_X, tgt_y = load4train([target_path], LABEL_PATH)

    rng = np.random.RandomState(20 + subject_id)
    idx = rng.permutation(len(src_X))
    n_val = int(len(src_X) * val_frac)
    v, t = idx[:n_val], idx[n_val:]

    src_dset = torch.utils.data.TensorDataset(src_X[t], src_y[t])
    val_dset = torch.utils.data.TensorDataset(src_X[v], src_y[v])
    tgt_dset = torch.utils.data.TensorDataset(tgt_X, tgt_y)
    src_loader = torch.utils.data.DataLoader(src_dset, batch_size=30, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_dset, batch_size=64, shuffle=False)
    tgt_loader = torch.utils.data.DataLoader(tgt_dset, batch_size=30, shuffle=True, drop_last=True)
    return src_loader, val_loader, tgt_loader


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    epochs = 40 if mode == "smoke" else 600
    if len(sys.argv) > 3:
        epochs = int(sys.argv[3])
    val_frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2   # source-val fraction sweep
    set_seed(10)
    tag = f"frac{int(round(val_frac*100)):02d}"

    print(f"{'='*80}\nA2b — DDA/UDDA (original code) oracle vs honest selection | SEED session1 | "
          f"{mode} | {n_folds} folds | epochs={epochs} | val_frac={val_frac:.0%} | dev={device}\n{'='*80}", flush=True)

    rows = []
    for subject_id in range(n_folds):
        t0 = time.time()
        src_loader, val_loader, tgt_loader = make_loaders(subject_id, val_frac=val_frac)
        tgt, val = train_fold(src_loader, val_loader, tgt_loader, epochs)
        oracle = float(tgt.max())
        honest_last = float(tgt[-1])
        honest_val = float(tgt[int(np.argmax(val))])
        rows.append(dict(subject=subject_id + 1, oracle=oracle, honest_last=honest_last,
                         honest_srcval=honest_val, best_val_ckpt=int(np.argmax(val))))
        print(f"  [fold {subject_id+1:2d}] oracle={oracle:.4f} honest(last)={honest_last:.4f} "
              f"honest(src-val)={honest_val:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(rows, open(os.path.join(HERE, f"dda_audit_results_{tag}.json"), "w"), indent=2)

    o = np.array([r["oracle"] for r in rows]) * 100
    hl = np.array([r["honest_last"] for r in rows]) * 100
    hv = np.array([r["honest_srcval"] for r in rows]) * 100
    print(f"\n{'='*80}\nSUMMARY — DDA/UDDA original code, {len(rows)} LOSO folds (SEED session 1)\n{'='*80}")
    print(f"  oracle (max target ckpt)    : {o.mean():.2f} +/- {o.std():.2f}")
    print(f"  honest (last ckpt)          : {hl.mean():.2f} +/- {hl.std():.2f}   (Δ = {hl.mean()-o.mean():+.2f})")
    print(f"  honest (source-val select)  : {hv.mean():.2f} +/- {hv.std():.2f}   (Δ = {hv.mean()-o.mean():+.2f})")
    print(f"\n  >>> oracle inflation in the AUTHORS' OWN CODE: "
          f"{o.mean()-hv.mean():.2f} pts (src-val) / {o.mean()-hl.mean():.2f} pts (last-ckpt)")


if __name__ == "__main__":
    main()
