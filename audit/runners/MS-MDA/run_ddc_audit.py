"""A2b — instrument the ORIGINAL Deep Domain Confusion (DDC) code for the oracle->honest drop.

DDC (Tzeng et al., 2014; applied to cross-subject SEED by Zhang et al., 2019) is the canonical
Common-Shared-Space method and the single-kernel ancestor of the multi-kernel/multi-source MMD
in MS-MDA. The DDC implementation audited here ships verbatim inside the MS-MDA repository
(``DDC.py`` + ``models.DDC``). Its reported result is selected as
``correct = max over checkpoints of t_correct`` where ``t_correct = self.test(i)`` evaluates the
held-out TARGET subject (``DDC.py:98-102``) — the oracle model-selection leak.

This runner is NOT a re-implementation: it imports the authors' own ``models.DDC`` and ``utils``
and copies their ``DDC.train`` / ``cross_subject`` loop verbatim (single pooled source, RBF-MMD
confusion loss ``utils.mmd_rbf_accelerate``, ``cls_loss + gamma * mmd_loss``, Adam, the same
``gamma`` schedule, ``ele`` normalization). The only additions are (1) a leak-free
source-validation split (a fraction of the pooled source windows held out — the target is never
used for selection), and (2) per-checkpoint recording of target accuracy (their oracle signal)
and source-val accuracy (the honest signal).

Per LOSO fold:
  * oracle          = max_checkpoint(target_acc)                    (the authors' metric)
  * honest(last)    = target_acc at the final checkpoint
  * honest(src-val) = target_acc at argmax_checkpoint(source_val_acc)

Reported = mean over 15 LOSO folds (SEED, one session). Runs on CPU or GPU.

Run (from this directory):
    python run_ddc_audit.py [smoke|full] [n_folds] [iteration_override]
        smoke -> iteration=400
        full  -> iteration=ceil(200*3394/256)=2652   (the authors' DDC default: epoch=200, bs=256)
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import utils                          # noqa: E402
import models                         # noqa: E402

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def setup_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True


class DDC_audit:
    """Verbatim DDC.train, plus a source-val checkpoint signal (no target peeking)."""

    def __init__(self, model, source_loader, target_loader, val_loader,
                 batch_size, iteration, lr, log_interval=10):
        self.model = model.to(device)
        self.source_loader = source_loader
        self.target_loader = target_loader
        self.val_loader = val_loader
        self.batch_size = batch_size
        self.iteration = iteration
        self.lr = lr
        self.log_interval = log_interval

    def _eval(self, loader):
        self.model.eval()
        correct, n = 0, 0
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                preds, _ = self.model(data, data)          # eval branch: data_tgt unused
                pred = preds.data.max(1)[1]
                correct += pred.eq(target.data.squeeze()).cpu().sum().item()
                n += len(target)
        return correct / max(n, 1)

    def train(self):
        source_iter = iter(self.source_loader)
        target_iter = iter(self.target_loader)
        tgt_traj, val_traj = [], []
        for i in range(1, self.iteration + 1):
            self.model.train()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
            try:
                source_data, source_label = next(source_iter)
            except Exception:
                source_iter = iter(self.source_loader)
                source_data, source_label = next(source_iter)
            try:
                target_data, _ = next(target_iter)
            except Exception:
                target_iter = iter(self.target_loader)
                target_data, _ = next(target_iter)
            source_data, source_label = source_data.to(device), source_label.to(device)
            target_data = target_data.to(device)

            optimizer.zero_grad()
            source_prediction, mmd_loss = self.model(source_data, data_tgt=target_data)
            cls_loss = F.nll_loss(F.log_softmax(source_prediction, dim=1),
                                  source_label.squeeze())
            gamma = 2 / (1 + math.exp(-10 * i / self.iteration)) - 1
            loss = cls_loss + gamma * mmd_loss
            loss.backward()
            optimizer.step()
            if i % (self.log_interval * 20) == 0:
                t_acc = self._eval(self.target_loader)     # oracle signal (target)
                v_acc = self._eval(self.val_loader)        # honest signal (held-out source)
                tgt_traj.append(t_acc); val_traj.append(v_acc)
                if (i // (self.log_interval * 20)) % 5 == 1:
                    print(f"    iter {i:5d} | target={t_acc:.4f} src_val={v_acc:.4f}", flush=True)
        return np.array(tgt_traj), np.array(val_traj)


def cross_subject_audit(data, label, session_id, subject_id, n_cls, batch_size,
                        iteration, lr, val_frac=0.2):
    one_data, one_label = copy.deepcopy(data[session_id]), copy.deepcopy(label[session_id])
    train_idxs = list(range(15)); del train_idxs[subject_id]
    target_data, target_label = one_data[subject_id], one_label[subject_id]
    source_data, source_label = one_data[train_idxs], one_label[train_idxs]

    # DDC pools all source subjects into one domain (DDC.py:143-147)
    src_X = source_data[0]; src_y = source_label[0]
    for j in range(1, len(source_data)):
        src_X = np.vstack((src_X, source_data[j]))
        src_y = np.vstack((src_y, source_label[j]))

    # leak-free source-validation split of the pooled source (target never consulted)
    rng = np.random.RandomState(20 + subject_id)
    idx = rng.permutation(len(src_X))
    n_val = int(len(src_X) * val_frac)
    v_idx, t_idx = idx[:n_val], idx[n_val:]
    tr_X, tr_y = src_X[t_idx], src_y[t_idx]
    va_X, va_y = src_X[v_idx], src_y[v_idx]

    source_loader = torch.utils.data.DataLoader(
        dataset=utils.CustomDataset(tr_X, tr_y), batch_size=batch_size,
        shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        dataset=utils.CustomDataset(va_X, va_y), batch_size=batch_size,
        shuffle=False, drop_last=False)
    target_loader = torch.utils.data.DataLoader(
        dataset=utils.CustomDataset(target_data, target_label), batch_size=batch_size,
        shuffle=True, drop_last=True)

    model = models.DDC(pretrained=False, number_of_category=n_cls)
    runner = DDC_audit(model, source_loader, target_loader, val_loader,
                       batch_size, iteration, lr)
    return runner.train()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    # DDC.py default: epoch=200, batch_size=256, seed3 -> iteration=ceil(200*3394/256)=2652
    batch_size, lr, n_cls, session_id = 256, 0.01, 3, 0
    iteration = 400 if mode == "smoke" else math.ceil(200 * 3394 / batch_size)
    if len(sys.argv) > 3:                       # explicit iteration budget override
        iteration = int(sys.argv[3])
    setup_seed(20)

    print(f"{'='*80}\nA2b — DDC (original code, ships in MS-MDA repo) oracle vs honest selection | "
          f"SEED session1 | {mode} | {n_folds} folds | iters={iteration} | bs={batch_size} | "
          f"dev={device}\n{'='*80}", flush=True)

    # ele normalization (the authors' default norm_type='ele')
    data, label = utils.load_data("seed3")
    data, label = copy.deepcopy(data), copy.deepcopy(label)
    for i in range(len(data)):
        for j in range(len(data[0])):
            data[i][j] = utils.norminy(data[i][j])

    rows = []
    for subject_id in range(n_folds):
        t0 = time.time()
        tgt, val = cross_subject_audit(data, label, session_id, subject_id, n_cls,
                                       batch_size, iteration, lr)
        oracle = float(tgt.max())
        honest_last = float(tgt[-1])
        honest_val = float(tgt[int(np.argmax(val))])
        rows.append(dict(subject=subject_id + 1, oracle=oracle, honest_last=honest_last,
                         honest_srcval=honest_val, best_val_ckpt=int(np.argmax(val))))
        print(f"  [fold {subject_id+1:2d}] oracle={oracle:.4f} honest(last)={honest_last:.4f} "
              f"honest(src-val)={honest_val:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(rows, open(os.path.join(HERE, "ddc_audit_results.json"), "w"), indent=2)

    o = np.array([r["oracle"] for r in rows]) * 100
    hl = np.array([r["honest_last"] for r in rows]) * 100
    hv = np.array([r["honest_srcval"] for r in rows]) * 100
    print(f"\n{'='*80}\nSUMMARY — DDC original code, {len(rows)} LOSO folds (SEED session 1)\n{'='*80}")
    print(f"  oracle (max target ckpt)    : {o.mean():.2f} +/- {o.std():.2f}")
    print(f"  honest (last ckpt)          : {hl.mean():.2f} +/- {hl.std():.2f}   (Δ = {hl.mean()-o.mean():+.2f})")
    print(f"  honest (source-val select)  : {hv.mean():.2f} +/- {hv.std():.2f}   (Δ = {hv.mean()-o.mean():+.2f})")
    print(f"\n  >>> oracle inflation in the AUTHORS' OWN CODE: "
          f"{o.mean()-hv.mean():.2f} pts (src-val) / {o.mean()-hl.mean():.2f} pts (last-ckpt)")


if __name__ == "__main__":
    main()
