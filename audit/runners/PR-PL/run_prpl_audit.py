"""A2b — instrument the ORIGINAL PR-PL code for the oracle->honest model-selection drop.

PR-PL (Zhou et al., IEEE TAC 2023) is the top-reported method in our literature table
(93.06 single-session / 85.56 cross-session SEED). Its official ``implementation_PR_PL.py``
selects the result as ``best_acc = max(target_acc, best_acc)`` over 1000 epochs, where
``target_acc = model.target_domain_evaluation(test_features, test_labels)`` is the held-out
TARGET subject's labeled accuracy — the oracle model-selection leak, verbatim.

This runner is NOT a re-implementation: it imports the authors' own ``model_PR_PL`` and
``Adversarial`` and copies their ``train_model`` / ``train_and_test_GAN`` verbatim (same
prototype/pairwise/DANN math, same RMSprop+GRL schedule, same hyper-parameters). The only
changes are (1) ``get_dataset`` reads our local SEED ExtractedFeatures DE instead of the
authors' hard-coded ``F:\\...`` path, and (2) we keep the per-epoch ``source_acc`` and
``target_acc`` curves the authors already compute, and read three numbers from them per
LOSO fold:

  * oracle          = max_epoch(target_acc)                      (the authors' reported metric)
  * honest(last)    = target_acc at the final epoch              (no target peeking)
  * honest(src-acc) = target_acc at argmax_epoch(source_acc)     (target-free early stop)

Reported = mean over the 15 LOSO folds (SEED, session 1 — the authors' setting). The gap
oracle - honest is the inflation reproduced in PR-PL's own implementation.

PR-PL hard-codes ``.cuda()`` throughout, so this requires a GPU.

Run (from this directory):
    python run_prpl_audit.py [smoke|full] [n_folds]
        smoke -> max_iter=40   (pipeline check)
        full  -> max_iter=1000 (the paper's setting)
"""

from __future__ import annotations

import os
import sys
import json
import time
import random

import numpy as np
import torch
import torch.utils.data as Data
from torch.autograd import Variable
from torch.optim import RMSprop
from sklearn import preprocessing
import scipy.io as scio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from model_PR_PL import Domain_adaption_model, discriminator          # noqa: E402
from Adversarial import DomainAdversarialLoss                          # noqa: E402

# Our local SEED DE (session-1 ExtractedFeatures, the same files DMMR uses).
SEED_DIR = os.path.join(HERE, "..", "..", "SEED", "ExtractedFeatures_1s")
LABEL_MAT = os.path.join(SEED_DIR, "label.mat")


# ----------------------------- helpers (verbatim from the repo) -----------------------------
def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def weigth_init(m):
    import torch.nn as nn
    from torch.nn import init
    if isinstance(m, nn.Linear):
        m.weight.data.normal_(0, 0.03); m.bias.data.zero_()


class StepwiseLR_GRL:
    def __init__(self, optimizer, init_lr=0.01, gamma=0.001, decay_rate=0.75, max_iter=1000):
        self.init_lr, self.gamma, self.decay_rate = init_lr, gamma, decay_rate
        self.optimizer, self.iter_num, self.max_iter = optimizer, 0, max_iter

    def get_lr(self):
        return self.init_lr / (1.0 + self.gamma * (self.iter_num / self.max_iter)) ** self.decay_rate

    def step(self):
        lr = self.get_lr()
        for pg in self.optimizer.param_groups:
            pg.setdefault('lr_mult', 1.); pg['lr'] = lr * pg['lr_mult']
        self.iter_num += 1


def get_generated_targets(model, x_s, x_t, labels_s):
    with torch.no_grad():
        model.eval()
        _, _, _, _, dist_matrix = model(x_s, x_t, labels_s)
        sim_matrix = model.get_cos_similarity_distance(labels_s)
        sim_matrix_target = model.get_cos_similarity_by_threshold(dist_matrix)
        return sim_matrix, sim_matrix_target


# ----------------------------- our SEED DE loader (replaces get_dataset) ---------------------
def get_dataset_ours(test_id, session=1):
    """Per-subject [N,310] DE + one-hot label from local SEED ExtractedFeatures (session 1).

    Mirrors the authors' get_dataset contract: target_set / source_set dicts with float32
    'feature' ([N,310], MinMax-scaled to [-1,1] per subject) and 'label' ([N,3] one-hot,
    SEED label + 1). DE_LDS trial tensors (62,T,5) -> (T,310) via transpose(1,0,2).reshape,
    matching DMMR's window flattening.
    """
    seed_labels = scio.loadmat(LABEL_MAT)["label"].reshape(-1)   # 15 trial labels in {-1,0,1}
    from collections import defaultdict
    by_subj = defaultdict(list)
    for f in os.listdir(SEED_DIR):
        if f.endswith(".mat") and not f.startswith("label"):
            subj = int(f.split("_")[0]); by_subj[subj].append(f)
    feature_list, label_list = [], []
    for subj in range(1, 16):
        f = sorted(by_subj[subj])[session - 1]                    # session 1 = earliest date
        m = scio.loadmat(os.path.join(SEED_DIR, f), verify_compressed_data_integrity=False)
        feats, labs = [], []
        for k in range(1, 16):
            de = m[f"de_LDS{k}"]                                  # (62, T, 5)
            T = de.shape[1]
            feats.append(np.transpose(de, (1, 0, 2)).reshape(T, 310))
            labs.extend([int(seed_labels[k - 1]) + 1] * T)
        feature = np.vstack(feats).astype("float32")
        feature = preprocessing.MinMaxScaler(feature_range=(-1, 1)).fit_transform(feature).astype("float32")
        onehot = np.eye(3, dtype="float32")[np.asarray(labs)]
        feature_list.append(feature); label_list.append(onehot)
    target_feature, target_label = feature_list[test_id], label_list[test_id]
    del feature_list[test_id]; del label_list[test_id]
    source_feature, source_label = np.vstack(feature_list), np.vstack(label_list)
    return ({"feature": target_feature, "label": target_label},
            {"feature": source_feature, "label": source_label})


# ----------------------------- training (verbatim math) -----------------------------
def train_model(loader_train, loader_test, model, dann_loss, optimizer, scheduler,
                hidden_4, epoch, batch_size, parameter, threshold_update=True):
    model.train(); dann_loss.train()
    src_iter, tgt_iter = iter(loader_train), iter(loader_test)
    T = len(loader_test)                       # = authors' 3394//batch, generalised to our N
    cls_loss_sum = transfer_loss_sum = 0
    boost_factor = parameter['cluster_weight'] * (epoch / model.max_iter)   # 'linear'
    for i in range(T):
        model.train()
        try:
            x_s, labels_s = next(src_iter)
        except StopIteration:
            src_iter = iter(loader_train); x_s, labels_s = next(src_iter)
        x_s, labels_s = Variable(x_s.cuda()), Variable(labels_s.cuda())
        try:
            x_t, _ = next(tgt_iter)
        except StopIteration:
            tgt_iter = iter(loader_test); x_t, _ = next(tgt_iter)
        x_t = Variable(x_t.cuda())
        if x_s.size(0) != batch_size or x_t.size(0) != batch_size:
            continue                            # the DANN noise term needs full batches
        est, est_t = get_generated_targets(model, x_s, x_t, labels_s)
        _, f_s, f_t, sim, sim_t = model(x_s, x_t, labels_s)
        eta = 1e-5
        bce = -(torch.log(sim + eta) * est) - (1 - est) * torch.log(1 - sim + eta)
        bce_t = -(torch.log(sim_t + eta) * est_t) - (1 - est_t) * torch.log(1 - sim_t + eta)
        cls_loss = torch.mean(bce)
        ind, nb = model.compute_indicator(sim_t)
        cluster_loss = torch.sum(ind * bce_t) / nb
        P_loss = torch.norm(torch.matmul(model.P.T, model.P) - torch.eye(hidden_4).cuda(), 'fro')
        transfer_loss = dann_loss(f_s + 0.005 * torch.randn((batch_size, hidden_4)).cuda(),
                                  f_t + 0.005 * torch.randn((batch_size, hidden_4)).cuda())
        cls_loss_sum += cls_loss.data; transfer_loss_sum += transfer_loss.data
        loss = cls_loss + transfer_loss + 0.01 * P_loss + boost_factor * cluster_loss
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    if threshold_update:
        model.update_threshold(epoch)
    return float(cls_loss_sum), float(transfer_loss_sum)


def train_and_test(test_id, max_iter, parameter, session, threshold_update=True):
    setup_seed(20)
    h1, h2, h3, h4 = parameter['hidden_1'], parameter['hidden_2'], parameter['hidden_1'], parameter['hidden_2']
    ncls, low_rank = parameter['num_of_class'], parameter['low_rank']
    up, lo = parameter['upper_threshold'], parameter['lower_threshold']
    BATCH = 96
    target_set, source_set = get_dataset_ours(test_id, session)
    train_ds = Data.TensorDataset(torch.from_numpy(source_set['feature']), torch.from_numpy(source_set['label']))
    test_ds = Data.TensorDataset(torch.from_numpy(target_set['feature']), torch.from_numpy(target_set['label']))
    test_features = torch.from_numpy(target_set['feature'])
    test_labels = torch.from_numpy(target_set['label'])
    source_features = torch.from_numpy(source_set['feature'])
    source_labels = torch.from_numpy(source_set['label'])
    loader_train = Data.DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    loader_test = Data.DataLoader(test_ds, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    setup_seed(20)
    model = Domain_adaption_model(h1, h2, h3, h4, ncls, low_rank, max_iter, up, lo).cuda(0)
    model.apply(weigth_init)
    disc = discriminator(h2).cuda(); disc.apply(weigth_init)
    dann_loss = DomainAdversarialLoss(disc).cuda()
    optimizer = RMSprop(model.get_parameters() + disc.get_parameters(), lr=1e-3, weight_decay=1e-5)
    sched = StepwiseLR_GRL(optimizer, init_lr=1e-3, gamma=10, decay_rate=0.75, max_iter=max_iter)
    tgt_acc, src_acc = np.zeros(max_iter), np.zeros(max_iter)
    for epoch in range(max_iter):
        model.train()
        train_model(loader_train, loader_test, model, dann_loss, optimizer, sched, h4, epoch, BATCH, parameter, threshold_update)
        s_acc, _ = model.cluster_label_update(source_features.cuda(), source_labels.cuda())
        model.eval()
        t_acc, _ = model.target_domain_evaluation(test_features.cuda(), test_labels.cuda())
        tgt_acc[epoch], src_acc[epoch] = t_acc, s_acc
        if epoch % 25 == 0 or epoch == max_iter - 1:
            print(f"    [subj {test_id+1:2d}] epoch {epoch:4d} | target={t_acc:.4f} src={s_acc:.4f}", flush=True)
    return tgt_acc, src_acc


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    max_iter = 40 if mode == "smoke" else 1000
    parameter = {'hidden_1': 64, 'hidden_2': 64, 'num_of_class': 3, 'cluster_weight': 2,
                 'low_rank': 32, 'upper_threshold': 0.9, 'lower_threshold': 0.5, 'boost_type': 'linear'}
    assert torch.cuda.is_available(), "PR-PL hard-codes .cuda(); a GPU is required."

    # 'traj <fold_id>': run a single fold and dump its FULL per-epoch (target, src) trajectory
    # for the money figure (the periodic stdout log subsamples and misses the true peak).
    if mode == "traj":
        fold = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        tgt, src = train_and_test(fold, max_iter, parameter, session=1, threshold_update=True)
        json.dump({"fold": fold, "target": tgt.tolist(), "src": src.tolist()},
                  open(os.path.join(HERE, "prpl_traj_fold.json"), "w"))
        print(f"[traj] fold {fold}: oracle={tgt.max():.4f} last={tgt[-1]:.4f} "
              f"src-sel={tgt[int(np.argmax(src))]:.4f} -> prpl_traj_fold.json", flush=True)
        return
    print(f"{'='*80}\nA2b — PR-PL (original code) oracle vs honest selection | SEED session1 | "
          f"{mode} | {n_folds} folds | max_iter={max_iter}\n{'='*80}", flush=True)

    rows = []
    for test_id in range(n_folds):
        t0 = time.time()
        tgt, src = train_and_test(test_id, max_iter, parameter, session=1, threshold_update=True)
        oracle = float(tgt.max())
        honest_last = float(tgt[-1])
        honest_srcacc = float(tgt[int(np.argmax(src))])
        rows.append(dict(subject=test_id + 1, oracle=oracle, honest_last=honest_last,
                         honest_srcacc=honest_srcacc, best_src_epoch=int(np.argmax(src))))
        print(f"  [fold {test_id+1:2d}] oracle={oracle:.4f} honest(last)={honest_last:.4f} "
              f"honest(src-acc)={honest_srcacc:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(rows, open(os.path.join(HERE, "prpl_audit_results.json"), "w"), indent=2)

    o = np.array([r["oracle"] for r in rows]) * 100
    hl = np.array([r["honest_last"] for r in rows]) * 100
    hs = np.array([r["honest_srcacc"] for r in rows]) * 100
    print(f"\n{'='*80}\nSUMMARY — PR-PL original code, {len(rows)} LOSO folds (SEED session 1)\n{'='*80}")
    print(f"  oracle (max target epoch)   : {o.mean():.2f} +/- {o.std():.2f}   "
          f"[paper reports 93.06 single-session / 85.56 cross-session]")
    print(f"  honest (last epoch)         : {hl.mean():.2f} +/- {hl.std():.2f}   (Δ = {hl.mean()-o.mean():+.2f})")
    print(f"  honest (best source-acc ep) : {hs.mean():.2f} +/- {hs.std():.2f}   (Δ = {hs.mean()-o.mean():+.2f})")
    print(f"\n  >>> oracle inflation in the AUTHORS' OWN CODE: "
          f"{o.mean()-hs.mean():.2f} pts (src-acc) / {o.mean()-hl.mean():.2f} pts (last-epoch)")


if __name__ == "__main__":
    main()
