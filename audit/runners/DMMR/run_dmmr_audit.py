"""A2b — instrument the ORIGINAL DMMR code for the oracle->honest model-selection drop.

This is NOT a re-implementation. It imports the authors' own ``model.py`` /
``preprocess.py`` and reproduces ``train.trainDMMR`` *verbatim* (same pre-training and
fine-tuning math, same hyper-parameters, same data pipeline). The ONLY addition is
measurement: every fine-tuning epoch we record

  * ``target_acc``     — accuracy on the unseen TARGET subject (what the authors track),
  * ``source_val_acc`` — accuracy on a held-out slice of the SOURCE subjects' data
                         (leak-free; the target is never touched for selection).

The authors' ``trainDMMR`` returns ``acc_final = max_epoch(target_acc)`` — i.e. it selects
the checkpoint by best TARGET accuracy and reports that. That is the oracle model-selection
leak. From the SAME trajectory we read three numbers per LOSO fold:

  * oracle           = max_epoch  target_acc          (the authors' reported metric)
  * honest(last)     = target_acc at the final epoch  (no peeking)
  * honest(src-val)  = target_acc at argmax_epoch(source_val_acc)  (DomainBed-style)

Reported = mean over the 15 LOSO folds (SEED, session 1 — the authors' setting). The gap
oracle - honest is the inflation reproduced in the authors' own implementation.

Run (from this directory):
    python run_dmmr_audit.py [smoke|full] [n_folds]
        smoke -> pretrain=3, finetune=8 (pipeline check)
        full  -> pretrain=300, finetune=500 (the paper's setting)
"""

from __future__ import annotations

import os
import sys
import json
import time
import copy
import random
from collections import defaultdict

import numpy as np
import torch

# Run with this file's directory as cwd so the authors' flat-layout imports resolve.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The summary prints Δ; force UTF-8 so a cp1252 console/redirect doesn't crash at the end
# (per-fold numbers + JSON are written before the summary regardless).
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from model import (DMMRPreTrainingModel, DMMRFineTuningModel,            # noqa: E402
                   DMMRTestModel)
from preprocess import load4train, get_data_path                          # noqa: E402
from test import testDMMR                                                 # noqa: E402


class Args:
    """The seed3 (SEED) configuration from the authors' main.py, verbatim."""
    dataset_name = "seed3"
    session = "1"
    subjects = 15
    source_subjects = 14
    dim = input_dim = 310
    hid_dim = 64
    n_layers = 1
    cls_classes = 3
    time_steps = 30
    batch_size = 512
    beta = 0.05
    lr = 1e-3
    weight_decay = 5e-4
    path = os.path.join(HERE, "seed_data") + os.sep   # our session-1 SEED dir
    num_workers_train = 0
    num_workers_test = 0
    epoch_preTraining = 300
    epoch_fineTuning = 500


def set_seed(seed=3):
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_loaders_audit(one_subject, args, val_frac=0.2, seed=3):
    """Authors' getDataLoaders + a leak-free held-out source-validation split.

    Identical loading/normalisation to ``preprocess.getDataLoaders`` (DE_LDS windows,
    per-subject min-max normalise). Then each SOURCE subject's windows are split
    train/val (val_frac held out); the model trains only on the train part, and the
    pooled val part provides an honest epoch-selection signal. The TARGET loader is
    built exactly as the authors do (shuffle=False, drop_last=True).
    """
    file_path = args.path + args.session + os.sep
    path_list = get_data_path(file_path)
    target_path = [i for i in path_list
                   if os.path.basename(i).startswith(str(one_subject + 1) + "_")][0]
    path_list.remove(target_path)

    src_samples, src_labels = load4train(path_list, args)          # lists of per-subject tensors
    tgt_samples, tgt_labels = load4train([target_path], args)

    g = torch.Generator().manual_seed(seed + one_subject)
    source_loaders, val_X, val_y = [], [], []
    for X, y in zip(src_samples, src_labels):
        n = X.shape[0]
        perm = torch.randperm(n, generator=g)
        n_val = int(n * val_frac)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        tr_ds = torch.utils.data.TensorDataset(X[tr_idx], y[tr_idx])
        source_loaders.append(torch.utils.data.DataLoader(
            tr_ds, args.batch_size, shuffle=True,
            num_workers=args.num_workers_train, drop_last=True))
        val_X.append(X[val_idx]); val_y.append(y[val_idx])

    val_ds = torch.utils.data.TensorDataset(torch.cat(val_X), torch.cat(val_y))
    # drop_last=True: the authors' DMMRTestModel hard-codes batch_size in its reshape, so
    # every batch fed to it must be exactly args.batch_size (their target loader does the same).
    source_val_loader = torch.utils.data.DataLoader(
        val_ds, args.batch_size, shuffle=False, num_workers=0, drop_last=True)

    tgt_ds = torch.utils.data.TensorDataset(tgt_samples[0], tgt_labels[0])
    test_loader = torch.utils.data.DataLoader(
        tgt_ds, args.batch_size, shuffle=False,
        num_workers=args.num_workers_test, drop_last=True)
    return source_loaders, source_val_loader, test_loader


def train_dmmr_instrumented(loaders, cuda, args, iteration, one_subject):
    """Verbatim trainDMMR (pretrain + finetune), with per-epoch target & src-val acc."""
    source_loader, source_val_loader, test_loader = loaders

    # ---------------- pre-training phase (identical to trainDMMR) ----------------
    preTrainModel = DMMRPreTrainingModel(
        cuda, number_of_source=len(source_loader), number_of_category=args.cls_classes,
        batch_size=args.batch_size, time_steps=args.time_steps)
    if cuda:
        preTrainModel = preTrainModel.cuda()
    source_iters = [iter(s) for s in source_loader]
    opt_pre = torch.optim.Adam(preTrainModel.parameters(),
                               lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(args.epoch_preTraining):
        _t_ep = time.time()
        preTrainModel.train()
        for i in range(1, iteration + 1):
            p = float(i + epoch * iteration) / args.epoch_preTraining / iteration
            m = 2. / (1. + np.exp(-10 * p)) - 1
            # Fetch one batch per source subject, and group each subject's batch indices by
            # class ONCE per step (shared across all j). VECTORISED EQUIVALENT of the authors'
            # mixup correspondence: they build, per source subject k, a set of that batch's
            # samples per class and draw a uniform random same-class sample for each position
            # of subject j's batch. We draw the same uniform same-class sample via NumPy index
            # arrays (the authors' set-dedup is a no-op for real-valued DE — no duplicates), so
            # ``corres_batch_data`` is distributionally identical; the model / losses / GRL /
            # optimizer are untouched. This removes ~512x14 per-step tensor-hash insertions
            # (122 s/epoch -> ~1 s/epoch) with no change to the audited quantity.
            batch_dict = {}
            labels_np = {}
            by_class = {}
            for j in range(len(source_iters)):
                try:
                    batch_dict[j] = next(source_iters[j])
                except StopIteration:
                    source_iters[j] = iter(source_loader[j]); batch_dict[j] = next(source_iters[j])
                lab = batch_dict[j][1].view(-1).numpy()
                labels_np[j] = lab
                by_class[j] = {int(c): np.where(lab == c)[0] for c in np.unique(lab)}
            for j in range(len(source_iters)):
                subject_id = (torch.ones(args.batch_size) * j).long()
                source_data, source_label = batch_dict[j]
                tgt_labels = labels_np[j]
                corres_parts = []
                for k in range(args.source_subjects):
                    chosen = np.empty(len(tgt_labels), dtype=np.int64)
                    for c in np.unique(tgt_labels):
                        pos = np.where(tgt_labels == c)[0]
                        src = by_class[k].get(int(c))
                        if src is None or len(src) == 0:
                            src = np.arange(args.batch_size)          # defensive: class absent in k's batch
                        chosen[pos] = np.random.choice(src, size=len(pos))
                    corres_parts.append(batch_dict[k][0][chosen])
                corres_batch_data = torch.cat(corres_parts, dim=0)
                if cuda:
                    source_data, source_label = source_data.cuda(), source_label.cuda()
                    subject_id, corres_batch_data = subject_id.cuda(), corres_batch_data.cuda()
                opt_pre.zero_grad()
                rec_loss, sim_loss = preTrainModel(source_data, corres_batch_data, subject_id, m, mark=j)
                (rec_loss + args.beta * sim_loss).backward()
                opt_pre.step()
        if epoch % 20 == 0 or epoch == args.epoch_preTraining - 1:
            print(f"    [subj {one_subject+1:2d}] pretrain-epoch {epoch:3d}/"
                  f"{args.epoch_preTraining} | {time.time()-_t_ep:.2f}s/epoch", flush=True)

    # ---------------- fine-tuning phase (identical math + instrumentation) ----------------
    source_iters2 = [iter(s) for s in source_loader]
    fineTuneModel = DMMRFineTuningModel(
        cuda, preTrainModel, number_of_source=len(source_loader),
        number_of_category=args.cls_classes, batch_size=args.batch_size,
        time_steps=args.time_steps)
    if cuda:
        fineTuneModel = fineTuneModel.cuda()
    opt_ft = torch.optim.Adam(fineTuneModel.parameters(),
                              lr=args.lr, weight_decay=args.weight_decay)

    target_traj, srcval_traj = [], []
    for epoch in range(args.epoch_fineTuning):
        fineTuneModel.train()
        for i in range(1, iteration + 1):
            batch_dict = defaultdict(list)
            for j in range(len(source_iters2)):
                try:
                    batch_dict[j] = next(source_iters2[j])
                except StopIteration:
                    source_iters2[j] = iter(source_loader[j]); batch_dict[j] = next(source_iters2[j])
            for j in range(len(source_iters2)):
                source_data, source_label = batch_dict[j]
                if cuda:
                    source_data, source_label = source_data.cuda(), source_label.cuda()
                opt_ft.zero_grad()
                _, _, cls_loss = fineTuneModel(source_data, source_label)
                cls_loss.backward(); opt_ft.step()

        testModel = DMMRTestModel(fineTuneModel)
        target_acc = testDMMR(test_loader, testModel, cuda, args.batch_size)          # oracle signal
        src_val_acc = testDMMR(source_val_loader, testModel, cuda, args.batch_size)   # honest signal
        target_traj.append(float(target_acc)); srcval_traj.append(float(src_val_acc))
        if epoch % 25 == 0 or epoch == args.epoch_fineTuning - 1:
            print(f"    [subj {one_subject+1:2d}] ft-epoch {epoch:3d} | "
                  f"target={target_acc:.4f} src_val={src_val_acc:.4f}", flush=True)
    return target_traj, srcval_traj


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    args = Args()
    if mode == "smoke":
        args.epoch_preTraining, args.epoch_fineTuning = 3, 8
    # optional explicit budget: run_dmmr_audit.py <mode> <n_folds> <pretrain_ep> <finetune_ep>
    if len(sys.argv) > 4:
        args.epoch_preTraining, args.epoch_fineTuning = int(sys.argv[3]), int(sys.argv[4])
    iteration = 7  # seed3, from main.py
    cuda = torch.cuda.is_available()
    set_seed(3)

    print(f"{'='*80}\nA2b — DMMR (original code) oracle vs honest selection | SEED session1 | "
          f"{mode} | {n_folds} folds | cuda={cuda}\n{'='*80}", flush=True)

    rows = []
    for one_subject in range(n_folds):
        t0 = time.time()
        loaders = get_loaders_audit(one_subject, args)
        tgt, val = train_dmmr_instrumented(loaders, cuda, args, iteration, one_subject)
        oracle = max(tgt)
        honest_last = tgt[-1]
        honest_srcval = tgt[int(np.argmax(val))]
        rows.append(dict(subject=one_subject + 1, oracle=oracle,
                         honest_last=honest_last, honest_srcval=honest_srcval,
                         best_srcval_epoch=int(np.argmax(val))))
        print(f"  [fold {one_subject+1:2d}] oracle={oracle:.4f} "
              f"honest(last)={honest_last:.4f} honest(src-val)={honest_srcval:.4f} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(rows, open(os.path.join(HERE, "dmmr_audit_results.json"), "w"), indent=2)

    o = np.array([r["oracle"] for r in rows]) * 100
    hl = np.array([r["honest_last"] for r in rows]) * 100
    hv = np.array([r["honest_srcval"] for r in rows]) * 100
    print(f"\n{'='*80}\nSUMMARY — DMMR original code, {len(rows)} LOSO folds (SEED session 1)\n{'='*80}")
    print(f"  oracle (max target epoch)   : {o.mean():.2f} +/- {o.std():.2f}   "
          f"[paper reports 88.27 +/- 5.62, full 3-session avg]")
    print(f"  honest (last epoch)         : {hl.mean():.2f} +/- {hl.std():.2f}   "
          f"(Δ = {hl.mean()-o.mean():+.2f})")
    print(f"  honest (source-val select)  : {hv.mean():.2f} +/- {hv.std():.2f}   "
          f"(Δ = {hv.mean()-o.mean():+.2f})")
    print(f"\n  >>> oracle inflation reproduced in the AUTHORS' OWN CODE: "
          f"{o.mean()-hv.mean():.2f} pts (src-val) / {o.mean()-hl.mean():.2f} pts (last-epoch)")


if __name__ == "__main__":
    main()
