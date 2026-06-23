"""A2b -- instrument the ORIGINAL DS-AGC code for the oracle->honest selection drop.

DS-AGC (Ye et al., 2024; semi-supervised dual-stream self-attentive adversarial graph
contrastive learning) selects its reported result as ``best_test_acc = max over epochs of
target_test_acc`` where ``target_test_acc`` is evaluated on the held-out TARGET subject
(``implementation_DS_AGC.py:125-131``) -- the oracle model-selection leak.

This runner is NOT a re-implementation: it copies the authors' ``get_dataset`` (SEED, 3-class)
and ``train_GCN_contrast`` / ``test_GCN_contrast`` verbatim, and imports the authors' own
``models_DS_AGC.SemiGCL`` / ``AutomaticWeightedLoss``. Only two things change: (1) the
hard-coded data path is redirected to our converted struct dir (os.listdir sorted for a
deterministic subject 1..15 indexing); (2) the per-epoch model-checkpoint ``torch.save`` is
dropped (irrelevant to the audit). The objective, optimizer, semi-supervised schedule and
100-epoch budget are unchanged.

Added instrumentation: a leak-free source-validation signal -- accuracy on the source-UNLABELED
partition (the ``num_of_U`` source subjects whose labels are withheld from the loss; target
labels are never used for selection). Per LOSO fold:

  * oracle          = max_epoch(target_test_acc)                    (the authors' metric)
  * honest(last)    = target_test_acc at the final epoch
  * honest(src-val) = target_test_acc at argmax_epoch(source_val_acc)

Reported = mean over 15 LOSO folds (SEED, session 1). Requires CUDA (authors' code calls .cuda()).

Run (from this directory):
    python run_dsagc_audit.py [smoke|full] [n_folds]
        smoke -> epochs=20 ; full -> epochs=100 (the authors' default)
"""
from __future__ import annotations

import os
import sys
import json
import time
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.nn import init
from torch.optim import RMSprop
from sklearn import preprocessing
import scipy.io as scio
import torch.utils.data as Data

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

warnings.filterwarnings("ignore")
for _alias, _builtin in (("float", float), ("int", int), ("bool", bool), ("object", object)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _builtin)

import models_DS_AGC                                   # noqa: E402
from AutoWeight import AutomaticWeightedLoss           # noqa: E402

STRUCT_ROOT = os.path.normpath(os.path.join(HERE, "..", "_eeg_struct"))


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---- verbatim from implementation_DS_AGC.py -------------------------------------
def weigth_init(m):
    if isinstance(m, nn.Conv2d):
        setup_seed(20); init.xavier_uniform_(m.weight.data); init.constant_(m.bias.data, 0.3)
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1); m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm1d):
        m.weight.data.fill_(1); m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        setup_seed(20); m.weight.data.normal_(0, 0.03)
        if m.bias is not None:
            m.bias.data.zero_()


def test_GCN_contrast(model, target_loader, device):
    model.eval()
    data_target = target_loader.dataset.tensors[0].to(device)
    labels_target = target_loader.dataset.tensors[1].to(device)
    pred = model.predict(data_target)
    target_scores = pred.detach().argmax(dim=1)
    target_acc = ((target_scores == labels_target.argmax(dim=1)).float().sum().item()) / len(data_target)
    return target_acc


def get_dataset(test_id, session, parameter):
    """Verbatim from implementation_DS_AGC.get_dataset (SEED 3-class), except path -> our
    converted struct dir and os.listdir sorted for deterministic subject indexing."""
    session = session + 1
    path = os.path.join(STRUCT_ROOT, f"feature_for_net_session{session}_LDS_de")
    feature_list_source_labeled = []; label_list_source_labeled = []
    feature_list_source_unlabeled = []; label_list_source_unlabeled = []
    feature_list_target = []; label_list_target = []
    min_max_scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1))
    video_time = [235, 233, 206, 238, 185, 195, 237, 216, 265, 237, 235, 233, 235, 238, 206]
    index = 0
    u_list = []
    for u in range(parameter["num_of_U"]):
        if test_id + u + 1 >= 15:
            u_list.append(test_id + u + 1 - 15)
        else:
            u_list.append(test_id + u + 1)
    for info in sorted(os.listdir(path)):
        info_ = os.path.join(path, info)
        feature = scio.loadmat(info_)[f'dataset_session{session}']['feature'][0, 0]
        label = scio.loadmat(info_)[f'dataset_session{session}']['label'][0, 0]
        one_hot_label_mat = np.zeros((len(label), 3))
        for i in range(len(label)):
            if label[i] == 0:
                one_hot_label_mat[i, :] = np.hstack([1, 0, 0]).reshape(1, 3)
            if label[i] == 1:
                one_hot_label_mat[i, :] = np.hstack([0, 1, 0]).reshape(1, 3)
            if label[i] == 2:
                one_hot_label_mat[i, :] = np.hstack([0, 0, 1]).reshape(1, 3)
        if index != test_id:
            feature = min_max_scaler.fit_transform(feature).astype('float32')
            feature = feature.reshape(feature.shape[0], 62, 5, order='F')
            if parameter['semi'] == 1:
                if index in u_list:
                    feature_list_source_unlabeled.append(feature)
                    label_list_source_unlabeled.append(one_hot_label_mat)
                else:
                    feature_list_source_labeled.append(feature)
                    label_list_source_labeled.append(one_hot_label_mat)
            elif parameter['semi'] == 2:
                video = 3
                cut = np.cumsum(video_time[0:video])[-1]
                feature_list_source_labeled.append(feature[0:cut, :])
                label_list_source_labeled.append(one_hot_label_mat[0:cut, :])
                feature_list_source_unlabeled.append(feature[cut:len(feature), :])
                label_list_source_unlabeled.append(one_hot_label_mat[cut:len(feature), :])
            else:
                feature_list_source_labeled.append(feature)
                label_list_source_labeled.append(one_hot_label_mat)
        else:
            feature = min_max_scaler.fit_transform(feature).astype('float32')
            feature = feature.reshape(feature.shape[0], 62, 5, order='F')
            feature_list_target.append(feature)
            label_list_target.append(one_hot_label_mat)
        index += 1

    source_feature_labeled, source_label_labeled = np.vstack(feature_list_source_labeled), np.vstack(label_list_source_labeled)
    source_feature_unlabeled, source_label_unlabeled = np.vstack(feature_list_source_unlabeled), np.vstack(label_list_source_unlabeled)
    target_feature = feature_list_target[0]; target_label = label_list_target[0]
    target_set = {'feature': target_feature, 'label': target_label}
    source_set_labeled = {'feature': source_feature_labeled, 'label': source_label_labeled}
    source_set_unlabeled = {'feature': source_feature_unlabeled, 'label': source_label_unlabeled}
    return target_set, source_set_labeled, source_set_unlabeled


def _eval_acc(model, X, Y, device, bs=256):
    """Accuracy of model.predict over (X,Y) one-hot set, batched. Used for the source-val signal."""
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs].to(device)
            pred = model.predict(xb).detach().argmax(dim=1)
            yb = Y[i:i + bs].to(device).argmax(dim=1)
            correct += (pred == yb).float().sum().item(); n += len(xb)
    return correct / max(n, 1)


def train_GCN_contrast(subject_id, parameter, net_params, source_labeled_loaders,
                       source_unlabeled_loaders, target_loader, val_X, val_Y):
    """Verbatim authors' loop; drops per-epoch torch.save; records target (oracle) and
    source-val (honest) accuracy each epoch."""
    device = net_params['DEVICE']
    setup_seed(20)
    model = models_DS_AGC.SemiGCL(net_params).to(device)
    setup_seed(20)
    model.apply(weigth_init)
    awl = AutomaticWeightedLoss(4)
    optimizer = RMSprop([{'params': model.parameters(), 'lr': parameter['init_lr'], 'weight_decay': parameter['weight_decay']},
                         {'params': awl.parameters(), 'weight_decay': 0}])
    threshold = parameter['threshold']
    tgt_traj = np.zeros(parameter['epochs'])
    val_traj = np.zeros(parameter['epochs'])
    for epoch in range(parameter['epochs']):
        model.train()
        total_loss, total_num = 0.0, 0
        train_source_iter_labeled = enumerate(source_labeled_loaders)
        train_source_iter_unlabeled = enumerate(source_unlabeled_loaders)
        setup_seed(20)
        for data_target, label_target in target_loader:
            _, (data_source, labels_source) = next(train_source_iter_labeled)
            _, (x_un, _) = next(train_source_iter_unlabeled)
            x_un = x_un.to(device)
            data_source, labels_source = data_source.to(device), labels_source.to(device)
            data_target, labels_target = data_target.to(device), label_target.to(device)
            tripleada = 0 if parameter['T_DANN'] else 1
            if epoch >= threshold:
                pred, domain_loss, ajloss, contrastive_loss, sim_weight, L2 = model(
                    torch.cat((data_source, x_un, data_target)), tripleada=tripleada, threshold=1)
            else:
                pred, domain_loss, ajloss, contrastive_loss, sim_weight, L2 = model(
                    torch.cat((data_source, data_target)), tripleada=0, threshold=0)
            source_pred = pred[0:len(data_source), :]
            if epoch >= threshold:
                log_prob = torch.nn.functional.log_softmax(sim_weight * source_pred, dim=1)
            else:
                log_prob = torch.nn.functional.log_softmax(source_pred, dim=1)
            celoss = -torch.sum(log_prob * labels_source) / len(labels_source)
            loss = celoss + parameter['DANN'] * domain_loss + parameter['dynamic_adj'] * ajloss \
                + parameter['GCL'] * contrastive_loss
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_num += parameter['batch_size']; total_loss += loss.item() * parameter['batch_size']
        tgt_traj[epoch] = test_GCN_contrast(model, target_loader, device)      # oracle signal (target)
        val_traj[epoch] = _eval_acc(model, val_X, val_Y, device)               # honest signal (source-unlabeled)
    return tgt_traj, val_traj


def cross_subject(target_set, source_set_labeled, source_set_unlabeled, subject_id, parameter, net_params):
    setup_seed(20)
    torch_dataset_test = Data.TensorDataset(torch.from_numpy(target_set['feature']), torch.from_numpy(target_set['label']))
    torch_dataset_source_labeled = Data.TensorDataset(torch.from_numpy(source_set_labeled['feature']), torch.from_numpy(source_set_labeled['label']))
    torch_dataset_source_unlabeled = Data.TensorDataset(torch.from_numpy(source_set_unlabeled['feature']), torch.from_numpy(source_set_unlabeled['label']))
    source_labeled_loaders = Data.DataLoader(dataset=torch_dataset_source_labeled, batch_size=parameter['batch_size'], shuffle=True, drop_last=True)
    source_unlabeled_loaders = Data.DataLoader(dataset=torch_dataset_source_unlabeled, batch_size=parameter['batch_size'], shuffle=True, drop_last=True)
    target_loader = Data.DataLoader(dataset=torch_dataset_test, batch_size=parameter['batch_size'], shuffle=True, drop_last=True)
    # leak-free source-val: the source-unlabeled partition (labels withheld from the loss)
    val_X = torch.from_numpy(source_set_unlabeled['feature'])
    val_Y = torch.from_numpy(source_set_unlabeled['label'])
    return train_GCN_contrast(subject_id, parameter, net_params, source_labeled_loaders,
                              source_unlabeled_loaders, target_loader, val_X, val_Y)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    epochs = 20 if mode == "smoke" else 100
    if len(sys.argv) > 3:
        epochs = int(sys.argv[3])
    setup_seed(20)
    parameter = {'epochs': epochs, 'batch_size': 48, 'init_lr': 1e-3, 'weight_decay': 1e-5,
                 'semi': 1, 'threshold': 30, 'num_of_U': 2, 'drop_rate': 0.8, 'GLalpha': 0.01,
                 'node_feature_hidden1': 5, 'linearsize': 128, 'category_number': 3,
                 'DEVICE': 'cuda:0' if torch.cuda.is_available() else 'cpu', 'K': 3,
                 'num_of_vertices': 62, 'num_of_features': 5, 'GCL': 1, 'dynamic_adj': 1,
                 'DANN': 1, 'Multi_att': 1, 'T_DANN': 1}
    session_id = 0
    print(f"{'='*80}\nA2b -- DS-AGC (original code) oracle vs honest selection | SEED session1 | "
          f"{mode} | {n_folds} folds | epochs={epochs} | dev={parameter['DEVICE']}\n{'='*80}", flush=True)

    rows = []
    for subject_id in range(n_folds):
        t0 = time.time()
        tgt, val = get_and_run(subject_id, session_id, parameter)
        oracle = float(tgt.max())
        honest_last = float(tgt[-1])
        honest_val = float(tgt[int(np.argmax(val))])
        rows.append(dict(subject=subject_id + 1, oracle=oracle, honest_last=honest_last,
                         honest_srcval=honest_val, best_val_epoch=int(np.argmax(val))))
        print(f"  [fold {subject_id+1:2d}] oracle={oracle:.4f} honest(last)={honest_last:.4f} "
              f"honest(src-val)={honest_val:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(rows, open(os.path.join(HERE, "dsagc_audit_results.json"), "w"), indent=2)

    o = np.array([r["oracle"] for r in rows]) * 100
    hl = np.array([r["honest_last"] for r in rows]) * 100
    hv = np.array([r["honest_srcval"] for r in rows]) * 100
    print(f"\n{'='*80}\nSUMMARY -- DS-AGC original code, {len(rows)} LOSO folds (SEED session 1)\n{'='*80}")
    print(f"  oracle (max target epoch)   : {o.mean():.2f} +/- {o.std():.2f}")
    print(f"  honest (last epoch)         : {hl.mean():.2f} +/- {hl.std():.2f}   (delta = {hl.mean()-o.mean():+.2f})")
    print(f"  honest (source-val select)  : {hv.mean():.2f} +/- {hv.std():.2f}   (delta = {hv.mean()-o.mean():+.2f})")
    print(f"\n  >>> oracle inflation in the AUTHORS' OWN CODE: "
          f"{o.mean()-hv.mean():.2f} pts (src-val) / {o.mean()-hl.mean():.2f} pts (last-epoch)")


def get_and_run(subject_id, session_id, parameter):
    target_set, source_set_labeled, source_set_unlabeled = get_dataset(subject_id, session_id, parameter)
    return cross_subject(target_set, source_set_labeled, source_set_unlabeled, subject_id, parameter, parameter)


if __name__ == "__main__":
    main()
