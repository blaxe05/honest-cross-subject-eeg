"""A2b — instrument the ORIGINAL ASJDA code for the oracle->honest model-selection drop.

ASJDA (multi-source DA: shared CFE + per-source DSFE/classifier, averaged-softmax
inference, plus an MMD + discrepancy + LSD objective and a JS-divergence source-subject
selection step) reports its result as ``correct = max over checkpoints of t_correct`` where
``t_correct = self.test(i)`` evaluates the held-out TARGET subject (``main.py:88-91``) — the
oracle model-selection leak.

This runner is NOT a re-implementation: it imports the authors' own ``models.ASJDANet``,
``utils`` and ``lsd`` and copies their ``ASJDA.train`` loop verbatim (same
cls + alpha*mmd + beta*disc + gamma*lsd objective, Adam, alpha schedule, averaged-branch
inference, JS-divergence source selection). The only additions are (1) a leak-free
source-validation split (a fraction of each selected source subject's windows held out,
pooled — the target is never used for selection), and (2) per-checkpoint recording of
target accuracy (their oracle signal) and source-val accuracy (honest signal). Target
*features* are still used in training (legit transductive DA); target *labels* are never
used for selection.

Per LOSO fold:
  * oracle          = max_checkpoint(target_acc)                    (the authors' metric)
  * honest(last)    = target_acc at the final checkpoint
  * honest(src-val) = target_acc at argmax_checkpoint(source_val_acc)

Reported = mean over 15 LOSO folds (SEED, one session). Runs on CPU or GPU.

Run (from this directory):
    python run_asjda_audit.py [smoke|full] [n_folds]
        smoke -> iteration=400   (pipeline check)
        full  -> iteration=10000 (audit budget, matches the MS-MDA-family runners)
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
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import utils                          # noqa: E402
import models                         # noqa: E402

# point the authors' loader at the raw SEED DE features shipped in the MS-MDA repo
utils.dataset_path["seed3"] = os.path.normpath(
    os.path.join(HERE, "..", "MS-MDA", "ExtractedFeatures"))

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

N_SRC = 7   # ASJDA keeps the 7 JS-closest source subjects (main.py fallback selection)


def setup_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True


def select_sources_js(data_tmp, label_tmp, session_id, subject_id, n_keep=N_SRC):
    """ASJDA's source-subject selection: the n_keep subjects whose DE distribution is
    closest (Jensen-Shannon) to the target. Deterministic; matches main.py's fallback."""
    target_data, _ = utils.get_one_data_and_label(data_tmp, label_tmp, session_id, subject_id)
    target_pdf = entropy(target_data, base=math.e)
    train_idxs = list(range(15)); del train_idxs[subject_id]
    js = []
    for value in train_idxs:
        src_data, _ = utils.get_one_data_and_label(data_tmp, label_tmp, session_id, value)
        js.append(jensenshannon(entropy(src_data, base=math.e), target_pdf))
    order = sorted(range(len(js)), key=lambda k: js[k])[:n_keep]
    return [train_idxs[k] for k in order]


class ASJDA_audit:
    """Verbatim ASJDA.train, plus a source-val checkpoint signal (no target peeking)."""

    def __init__(self, model, source_loaders, target_loader, val_loader,
                 iteration, lr, log_interval=10):
        self.model = model.to(device)
        self.source_loaders = source_loaders
        self.target_loader = target_loader
        self.val_loader = val_loader
        self.iteration = iteration
        self.lr = lr
        self.log_interval = log_interval

    def _eval(self, loader):
        self.model.eval()
        correct, n = 0, 0
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                preds = self.model(data, len(self.source_loaders))
                preds = [F.softmax(p, dim=1) for p in preds]
                pred = (sum(preds) / len(preds)).data.max(1)[1]
                correct += pred.eq(target.data.squeeze()).cpu().sum().item()
                n += len(target)
        return correct / max(n, 1)

    def train(self):
        source_iters = [iter(s) for s in self.source_loaders]
        target_iter = iter(self.target_loader)
        tgt_traj, val_traj = [], []
        ckpt_every = max(1, self.iteration // 20)   # ~20 ckpts; =500 at full (their *50)
        for i in range(1, self.iteration + 1):
            self.model.train()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
            for j in range(len(source_iters)):
                try:
                    source_data, source_label = next(source_iters[j])
                except Exception:
                    source_iters[j] = iter(self.source_loaders[j])
                    source_data, source_label = next(source_iters[j])
                try:
                    target_data, _ = next(target_iter)
                except Exception:
                    target_iter = iter(self.target_loader)
                    target_data, _ = next(target_iter)
                source_data, source_label = source_data.to(device), source_label.to(device)
                target_data = target_data.to(device)
                optimizer.zero_grad()
                cls_loss, mmd_loss, disc_loss, lsd_loss = self.model(
                    source_data, number_of_source=len(source_iters),
                    data_tgt=target_data, label_src=source_label, mark=j)
                alpha = 2 / (1 + math.exp(-10 * i / self.iteration)) - 1
                beta = alpha / 100
                gamma = alpha - 1
                loss = cls_loss + alpha * mmd_loss + beta * disc_loss + gamma * lsd_loss
                loss.backward()
                optimizer.step()
            if i % ckpt_every == 0:
                t_acc = self._eval(self.target_loader)     # oracle signal (target)
                v_acc = self._eval(self.val_loader)        # honest signal (held-out source)
                tgt_traj.append(t_acc); val_traj.append(v_acc)
                if (i // ckpt_every) % 5 == 1:
                    print(f"    iter {i:5d} | target={t_acc:.4f} src_val={v_acc:.4f}", flush=True)
        return np.array(tgt_traj), np.array(val_traj)


def _split_source(data_j, label_j, val_frac, rng):
    n = len(data_j)
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    v, t = idx[:n_val], idx[n_val:]
    return data_j[t], label_j[t], data_j[v], label_j[v]


def cross_subject_audit(data, label, session_id, subject_id, src_idxs, n_cls,
                        batch_size, iteration, lr, val_frac=0.2):
    one_data, one_label = copy.deepcopy(data[session_id]), copy.deepcopy(label[session_id])
    target_data, target_label = one_data[subject_id], one_label[subject_id]
    source_data = [one_data[k] for k in src_idxs]
    source_label = [one_label[k] for k in src_idxs]

    rng = np.random.RandomState(20 + subject_id)
    source_loaders, val_X, val_y = [], [], []
    for j in range(len(source_data)):
        tx, ty, vx, vy = _split_source(source_data[j], source_label[j], val_frac, rng)
        source_loaders.append(torch.utils.data.DataLoader(
            dataset=utils.CustomDataset(tx, ty), batch_size=batch_size,
            shuffle=True, drop_last=True))
        val_X.append(vx); val_y.append(vy)
    val_loader = torch.utils.data.DataLoader(
        dataset=utils.CustomDataset(np.vstack(val_X), np.vstack(val_y)),
        batch_size=batch_size, shuffle=False, drop_last=True)
    target_loader = torch.utils.data.DataLoader(
        dataset=utils.CustomDataset(target_data, target_label),
        batch_size=batch_size, shuffle=True, drop_last=True)

    model = models.ASJDANet(pretrained=False, number_of_source=len(source_loaders),
                            number_of_category=n_cls)
    runner = ASJDA_audit(model, source_loaders, target_loader, val_loader, iteration, lr)
    return runner.train()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    iteration = 400 if mode == "smoke" else 10000
    if len(sys.argv) > 3:
        iteration = int(sys.argv[3])
    val_frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2   # source-val fraction sweep
    batch_size, lr, n_cls, session_id = 128, 0.001, 3, 0
    setup_seed(20)
    tag = f"frac{int(round(val_frac*100)):02d}"

    print(f"{'='*80}\nA2b — ASJDA (original code) oracle vs honest selection | SEED session1 | "
          f"{mode} | {n_folds} folds | iters={iteration} | val_frac={val_frac:.0%} | dev={device}\n{'='*80}", flush=True)

    data, label = utils.load_data("seed3")
    data, label = copy.deepcopy(data), copy.deepcopy(label)
    for i in range(len(data)):
        for j in range(len(data[0])):
            data[i][j] = utils.norminy(data[i][j])

    rows = []
    for subject_id in range(n_folds):
        t0 = time.time()
        src_idxs = select_sources_js(data, label, session_id, subject_id)
        tgt, val = cross_subject_audit(data, label, session_id, subject_id, src_idxs,
                                       n_cls, batch_size, iteration, lr, val_frac=val_frac)
        oracle = float(tgt.max())
        honest_last = float(tgt[-1])
        honest_val = float(tgt[int(np.argmax(val))])
        rows.append(dict(subject=subject_id + 1, oracle=oracle, honest_last=honest_last,
                         honest_srcval=honest_val, best_val_ckpt=int(np.argmax(val)),
                         sources=src_idxs))
        print(f"  [fold {subject_id+1:2d}] oracle={oracle:.4f} honest(last)={honest_last:.4f} "
              f"honest(src-val)={honest_val:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(rows, open(os.path.join(HERE, f"asjda_audit_results_{tag}.json"), "w"), indent=2)

    o = np.array([r["oracle"] for r in rows]) * 100
    hl = np.array([r["honest_last"] for r in rows]) * 100
    hv = np.array([r["honest_srcval"] for r in rows]) * 100
    print(f"\n{'='*80}\nSUMMARY — ASJDA original code, {len(rows)} LOSO folds (SEED session 1)\n{'='*80}")
    print(f"  oracle (max target ckpt)    : {o.mean():.2f} +/- {o.std():.2f}")
    print(f"  honest (last ckpt)          : {hl.mean():.2f} +/- {hl.std():.2f}   (Δ = {hl.mean()-o.mean():+.2f})")
    print(f"  honest (source-val select)  : {hv.mean():.2f} +/- {hv.std():.2f}   (Δ = {hv.mean()-o.mean():+.2f})")
    print(f"\n  >>> oracle inflation in the AUTHORS' OWN CODE: "
          f"{o.mean()-hv.mean():.2f} pts (src-val) / {o.mean()-hl.mean():.2f} pts (last-ckpt)")


if __name__ == "__main__":
    main()
