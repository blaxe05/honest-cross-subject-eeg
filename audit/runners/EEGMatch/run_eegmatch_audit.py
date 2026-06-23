"""A2b -- instrument the ORIGINAL EEGMatch code for the oracle->honest selection drop.

EEGMatch (Zhou et al., IEEE TNNLS 2023; semi-supervised cross-subject DA with a low-rank
prototype classifier + triple-domain adversarial alignment + pairwise clustering) selects its
reported result as ``best_acc = max over epochs of target_acc`` where ``target_acc`` is
evaluated on the held-out TARGET subject (``implementation_EEGMatch.py:373``) -- the oracle
model-selection leak.

This runner is NOT a re-implementation: it copies the authors' own ``augmentation``,
``weigth_init``, ``get_generated_targets``, ``train_model`` and ``get_dataset_aug`` verbatim
(only the hard-coded data path is redirected to our converted struct dir, and os.listdir is
sorted for a deterministic subject 1..15 indexing), and imports the authors' own
``Domain_adaption_model`` / ``discriminator_DG`` / ``TripleDomainAdversarialLoss``. The
training objective, optimizer, schedule and 1000-epoch budget are unchanged.

The only added instrumentation is per-epoch logging of the source-validation signal that the
authors ALREADY compute but never select on: ``valid_acc`` = accuracy on the source-unlabeled
partition (source subjects whose labels are withheld from the loss -- target labels are never
used for selection). Per LOSO fold:

  * oracle          = max_epoch(target_acc)                          (the authors' metric)
  * honest(last)    = target_acc at the final epoch
  * honest(src-val) = target_acc at argmax_epoch(source_val_acc)

Reported = mean over 15 LOSO folds (SEED, session 1). Requires CUDA (authors' code calls .cuda()).

Run (from this directory):
    python run_eegmatch_audit.py [smoke|full] [n_folds]
        smoke -> max_iter=30 ; full -> max_iter=1000 (the authors' default)
"""
from __future__ import annotations

import os
import sys
import json
import time
import random
import warnings

import numpy as np

# Environment-compat shims for the authors' NumPy-1.x-era code (behaviour-preserving:
# these aliases were always just the builtins). Required by Adversarial_DG.py (np.float).
warnings.filterwarnings("ignore")
for _alias, _builtin in (("float", float), ("int", int), ("bool", bool), ("object", object)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _builtin)
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.utils.data as Data
from torch.nn import init
from torch.optim import RMSprop
from sklearn import preprocessing

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from Adversarial_DG import TripleDomainAdversarialLoss          # noqa: E402
from model_EEGMatch import Domain_adaption_model, discriminator_DG  # noqa: E402

# our converted struct dir (replaces the authors' hard-coded F:\zhourushuang\... path)
STRUCT_ROOT = os.path.normpath(os.path.join(HERE, "..", "_eeg_struct"))


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---- verbatim from implementation_EEGMatch.py -----------------------------------
def weigth_init(m):
    if isinstance(m, nn.Conv2d):
        init.xavier_uniform_(m.weight.data)
        init.constant_(m.bias.data, 0.3)
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1); m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm1d):
        m.weight.data.fill_(1); m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0, 0.03); m.bias.data.zero_()


def augmentation(feature_seqence, label_seqence, video_time, alpha=0.5):
    augment_data = []; augment_label = []; flag = 0
    if len(feature_seqence) == 0:
        return feature_seqence, label_seqence
    for i in range(len(video_time)):
        video_feature = feature_seqence[flag:flag + video_time[i], :]
        video_label = label_seqence[flag:flag + video_time[i], :]
        for j in range(len(video_feature)):
            index = np.random.randint(0, len(video_feature), 2)
            weight_sequence = 0.5 * np.ones(2).reshape((1, 2))
            lam = np.random.beta(alpha, alpha)
            weight_sequence[0, 0] = lam
            weight_sequence[0, 1] = 1 - lam
            augment_data.append(np.dot(weight_sequence, video_feature[index, :]))
            augment_label.append(video_label[j, :])
        flag += video_time[i]
    return np.vstack(augment_data), np.vstack(augment_label)


def get_generated_targets(model, x_s, x_un, x_t, labels_s, semi):
    with torch.no_grad():
        model.eval()
        un_predict = model.predict(x_un)
        t_predict = model.predict(x_t)
        if semi == 1:
            X, Y = torch.cat((x_s, x_un)), torch.cat((labels_s, un_predict.to(labels_s)))
        else:
            X, Y = x_s, labels_s
        _, _, _, _, dist_matrix_t = model(X, x_t, Y.to(X))
        sim_matrix = model.get_cos_similarity_distance(Y.to(X))
        sim_matrix_target = model.get_cos_similarity_by_threshold(dist_matrix_t)
        return sim_matrix, sim_matrix_target, un_predict, t_predict


def train_model(loader_train_labeled, loader_train_unlabeled, loader_test, model, dann_loss,
                optimizer, hidden_4, epoch, batch_size, parameter, threshold_update=True):
    model.train(); dann_loss.train()
    train_source_iter_labeled = enumerate(loader_train_labeled)
    train_source_iter_unlabeled = enumerate(loader_train_unlabeled)
    train_target_iter = enumerate(loader_test)
    T = 2 * 3394 // batch_size
    cls_loss_sum = 0; transfer_loss_sum = 0
    if parameter['boost_type'] == 'linear':
        boost_factor = parameter['cluster_weight'] * (epoch / model.max_iter)
    elif parameter['boost_type'] == 'exp':
        boost_factor = parameter['cluster_weight'] * (2.0 / (1.0 + np.exp(-1 * epoch / model.max_iter)) - 1)
    elif parameter['boost_type'] == 'constant':
        boost_factor = parameter['cluster_weight']
    for i in range(T):
        model.train()
        _, (x_s, labels_s) = next(train_source_iter_labeled)
        _, (x_un, _) = next(train_source_iter_unlabeled)
        _, (x_t, _) = next(train_target_iter)
        x_t = Variable(x_t.cuda())
        x_s, labels_s, x_un = Variable(x_s.cuda()), Variable(labels_s.cuda()), Variable(x_un.cuda())
        with torch.no_grad():
            estimated_sim_truth, estimated_sim_truth_target, un_predict, t_predict = \
                get_generated_targets(model, x_s, x_un, x_t, labels_s, 1)
            X, Y = torch.cat((x_s, x_un)), torch.cat((labels_s, un_predict.to(labels_s)))
        source_predict, feature_source_f, feature_target_f, sim_matrix, sim_matrix_target = \
            model(X, x_t, Y.to(X))
        eta = 0.00001
        bce_loss = -(torch.log(sim_matrix + eta) * estimated_sim_truth) \
            - (1 - estimated_sim_truth) * torch.log(1 - sim_matrix + eta)
        bce_loss_target = -(torch.log(sim_matrix_target + eta) * estimated_sim_truth_target) \
            - (1 - estimated_sim_truth_target) * torch.log(1 - sim_matrix_target + eta)
        indicator, nb_selected = model.compute_indicator(sim_matrix_target)
        cls_loss = torch.mean(bce_loss)
        cluster_loss = torch.sum(indicator * bce_loss_target) / nb_selected
        P_loss = torch.norm(torch.matmul(model.P.T, model.P) - torch.eye(hidden_4).cuda(), 'fro')
        transfer_loss = dann_loss(feature_source_f[0:len(x_s), :], feature_target_f,
                                  feature_source_f[len(x_s):len(feature_source_f), :])
        cls_loss_sum += cls_loss.data
        transfer_loss_sum += transfer_loss.data
        loss = cls_loss + transfer_loss + 0.01 * P_loss + boost_factor * cluster_loss
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    if threshold_update:
        model.update_threshold(epoch)
    return cls_loss_sum.cpu().detach().numpy(), transfer_loss_sum.cpu().detach().numpy()


def get_dataset_aug(test_id, session, video, parameter):
    """Verbatim from implementation_EEGMatch.get_dataset_aug, except: (1) path -> our converted
    struct dir, (2) os.listdir sorted so subject index == 1..15 deterministically."""
    alpha = parameter['alpha']
    path = os.path.join(STRUCT_ROOT, f"feature_for_net_session{session}_LDS_de")
    feature_list_source_labeled = []; label_list_source_labeled = []
    feature_list_source_unlabeled = []; label_list_source_unlabeled = []
    feature_list_target = []; label_list_target = []
    feature_list_source_labeled_aug = []; label_list_source_labeled_aug = []
    feature_list_source_unlabeled_aug = []; label_list_source_unlabeled_aug = []
    feature_list_target_aug = []; label_list_target_aug = []
    min_max_scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1))
    video_time = [235, 233, 206, 238, 185, 195, 237, 216, 265, 237, 235, 233, 235, 238, 206]
    index = 0
    import scipy.io as scio
    for info in sorted(os.listdir(path)):
        info_ = os.path.join(path, info)
        feature = scio.loadmat(info_)[f'dataset_session{session}']['feature'][0, 0]
        label = scio.loadmat(info_)[f'dataset_session{session}']['label'][0, 0]
        feature = min_max_scaler.fit_transform(feature).astype('float32')
        one_hot_label_mat = np.zeros((len(label), 3))
        for i in range(len(label)):
            if label[i] == 0:
                one_hot_label_mat[i, :] = np.hstack([1, 0, 0]).reshape(1, 3)
            if label[i] == 1:
                one_hot_label_mat[i, :] = np.hstack([0, 1, 0]).reshape(1, 3)
            if label[i] == 2:
                one_hot_label_mat[i, :] = np.hstack([0, 0, 1]).reshape(1, 3)
        if index != test_id:
            feature_labeled = feature[0:np.cumsum(video_time[0:video])[-1], :]
            label_labeled = one_hot_label_mat[0:np.cumsum(video_time[0:video])[-1], :]
            feature_list_source_labeled.append(feature_labeled)
            label_list_source_labeled.append(label_labeled)
            feature_labeled_origin, label_labeled_origin = np.copy(feature_labeled), np.copy(label_labeled)
            feature_labeled_aug, label_labeled_aug = augmentation(
                feature_labeled_origin, label_labeled_origin, video_time[0:video], alpha)
            feature_labeled = np.row_stack((feature_labeled, feature_labeled_aug)).astype('float32')
            label_labeled = np.row_stack((label_labeled, label_labeled_aug)).astype('float32')
            feature_list_source_labeled_aug.append(feature_labeled)
            label_list_source_labeled_aug.append(label_labeled)
            feature_unlabeled = feature[np.cumsum(video_time[0:video])[-1]:len(feature), :]
            label_unlabeled = one_hot_label_mat[np.cumsum(video_time[0:video])[-1]:len(feature), :]
            feature_list_source_unlabeled.append(feature_unlabeled)
            label_list_source_unlabeled.append(label_unlabeled)
            feature_unlabeled_origin, label_unlabeled_origin = np.copy(feature_unlabeled), np.copy(label_unlabeled)
            feature_unlabeled_aug, label_unlabeled_aug = augmentation(
                feature_unlabeled_origin, label_unlabeled_origin, video_time[video:len(video_time)], alpha)
            feature_unlabeled = np.row_stack((feature_unlabeled, feature_unlabeled_aug)).astype('float32')
            label_unlabeled = np.row_stack((label_unlabeled, label_unlabeled_aug)).astype('float32')
            feature_list_source_unlabeled_aug.append(feature_unlabeled)
            label_list_source_unlabeled_aug.append(label_unlabeled)
        else:
            feature_list_target.append(feature)
            label_list_target.append(one_hot_label_mat)
            label = one_hot_label_mat
            feature_origin, label_origin = np.copy(feature), np.copy(label)
            feature_aug, label_aug = augmentation(feature_origin, label_origin, video_time, alpha)
            feature = np.row_stack((feature, feature_aug)).astype('float32')
            label = np.row_stack((label, label_aug)).astype('float32')
            feature_list_target_aug.append(feature)
            label_list_target_aug.append(label)
        index += 1

    source_feature_labeled, source_label_labeled = np.vstack(feature_list_source_labeled), np.vstack(label_list_source_labeled)
    source_feature_unlabeled, source_label_unlabeled = np.vstack(feature_list_source_unlabeled), np.vstack(label_list_source_unlabeled)
    target_feature = feature_list_target[0]; target_label = label_list_target[0]
    source_feature_labeled_aug, source_label_labeled_aug = np.vstack(feature_list_source_labeled_aug), np.vstack(label_list_source_labeled_aug)
    source_feature_unlabeled_aug, source_label_unlabeled_aug = np.vstack(feature_list_source_unlabeled_aug), np.vstack(label_list_source_unlabeled_aug)
    target_feature_aug = feature_list_target_aug[0]; target_label_aug = label_list_target_aug[0]
    target_set = {'feature': target_feature, 'label': target_label, 'feature_aug': target_feature_aug, 'label_aug': target_label_aug}
    source_set_labeled = {'feature': source_feature_labeled, 'label': source_label_labeled, 'feature_aug': source_feature_labeled_aug, 'label_aug': source_label_labeled_aug}
    source_set_unlabeled = {'feature': source_feature_unlabeled, 'label': source_label_unlabeled, 'feature_aug': source_feature_unlabeled_aug, 'label_aug': source_label_unlabeled_aug}
    return target_set, source_set_labeled, source_set_unlabeled


def train_and_test_GAN(test_id, max_iter, parameter, session, threshold_update=True):
    """Verbatim training, plus storing the per-epoch source-val (valid) trajectory."""
    setup_seed(20)
    hidden_1, hidden_2, hidden_3, hidden_4, num_of_class, low_rank, upper_threshold, lower_threshold, temp = \
        parameter['hidden_1'], parameter['hidden_2'], parameter['hidden_1'], parameter['hidden_2'], \
        parameter['num_of_class'], parameter['low_rank'], parameter['upper_threshold'], \
        parameter['lower_threshold'], parameter['temp']
    BATCH_SIZE = parameter['batch_size']; video = parameter['video']
    target_set, source_set_labeled, source_set_unlabeled = get_dataset_aug(test_id, session, video, parameter)
    torch_dataset_source_labeled = Data.TensorDataset(
        torch.from_numpy(source_set_labeled['feature_aug']), torch.from_numpy(source_set_labeled['label_aug']))
    torch_dataset_source_unlabeled = Data.TensorDataset(
        torch.from_numpy(source_set_unlabeled['feature_aug']), torch.from_numpy(source_set_unlabeled['label_aug']))
    torch_dataset_test = Data.TensorDataset(
        torch.from_numpy(target_set['feature_aug']), torch.from_numpy(target_set['label_aug']))
    test_features, test_labels = torch.from_numpy(target_set['feature']), torch.from_numpy(target_set['label'])
    source_features, source_labels = torch.from_numpy(source_set_labeled['feature']), torch.from_numpy(source_set_labeled['label'])
    valid_features, valid_labels = torch.from_numpy(source_set_unlabeled['feature']), torch.from_numpy(source_set_unlabeled['label'])
    loader_train_labeled = Data.DataLoader(dataset=torch_dataset_source_labeled, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    loader_train_unlabeled = Data.DataLoader(dataset=torch_dataset_source_unlabeled, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    loader_test = Data.DataLoader(dataset=torch_dataset_test, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    setup_seed(20)
    model = Domain_adaption_model(hidden_1, hidden_2, hidden_3, hidden_4, num_of_class, low_rank,
                                  max_iter, upper_threshold, lower_threshold, temp).cuda(0)
    model.apply(weigth_init)
    domain_discriminator = discriminator_DG(hidden_2).cuda()
    domain_discriminator.apply(weigth_init)
    dann_loss = TripleDomainAdversarialLoss(domain_discriminator).cuda()
    optimizer = RMSprop(model.get_parameters() + domain_discriminator.get_parameters(), lr=1e-3, weight_decay=1e-5)
    target_acc_list = np.zeros(max_iter)
    valid_acc_list = np.zeros(max_iter)
    for epoch in range(max_iter):
        if len(np.unique(model.cluster_label)) != 3:
            model.cluster_label = np.hstack([0, 1, 2])
        model.train()
        train_model(loader_train_labeled, loader_train_unlabeled, loader_test, model, dann_loss,
                    optimizer, hidden_4, epoch, BATCH_SIZE, parameter, threshold_update)
        model.cluster_label_update(source_features.cuda(), source_labels.cuda())
        model.eval()
        target_acc, _ = model.target_domain_evaluation(test_features.cuda(), test_labels.cuda())
        valid_acc, _ = model.target_domain_evaluation(valid_features.cuda(), valid_labels.cuda())
        target_acc_list[epoch] = target_acc      # oracle signal (target)
        valid_acc_list[epoch] = valid_acc         # honest signal (source-unlabeled, no target labels)
    return target_acc_list, valid_acc_list


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    n_folds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    max_iter = 30 if mode == "smoke" else 1000
    if len(sys.argv) > 3:
        max_iter = int(sys.argv[3])
    session = 1
    parameter = {'hidden_1': 64, 'hidden_2': 64, 'num_of_class': 3, 'cluster_weight': 2,
                 'low_rank': 32, 'upper_threshold': 0.9, 'lower_threshold': 0.5,
                 'boost_type': 'linear', 'video': 3, 'temp': 0.9, 'batch_size': 48, 'alpha': 0.5}
    setup_seed(20)
    dev = "cuda" if torch.cuda.is_available() else "cpu(WILL FAIL: authors' code calls .cuda())"
    print(f"{'='*80}\nA2b -- EEGMatch (original code) oracle vs honest selection | SEED session1 | "
          f"{mode} | {n_folds} folds | max_iter={max_iter} | dev={dev}\n{'='*80}", flush=True)

    rows = []
    for subject_id in range(n_folds):
        t0 = time.time()
        target_acc_list, valid_acc_list = train_and_test_GAN(subject_id, max_iter, parameter, session, True)
        oracle = float(target_acc_list.max())
        honest_last = float(target_acc_list[-1])
        honest_val = float(target_acc_list[int(np.argmax(valid_acc_list))])
        rows.append(dict(subject=subject_id + 1, oracle=oracle, honest_last=honest_last,
                         honest_srcval=honest_val, best_val_epoch=int(np.argmax(valid_acc_list))))
        print(f"  [fold {subject_id+1:2d}] oracle={oracle:.4f} honest(last)={honest_last:.4f} "
              f"honest(src-val)={honest_val:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(rows, open(os.path.join(HERE, "eegmatch_audit_results.json"), "w"), indent=2)

    o = np.array([r["oracle"] for r in rows]) * 100
    hl = np.array([r["honest_last"] for r in rows]) * 100
    hv = np.array([r["honest_srcval"] for r in rows]) * 100
    print(f"\n{'='*80}\nSUMMARY -- EEGMatch original code, {len(rows)} LOSO folds (SEED session 1)\n{'='*80}")
    print(f"  oracle (max target epoch)   : {o.mean():.2f} +/- {o.std():.2f}")
    print(f"  honest (last epoch)         : {hl.mean():.2f} +/- {hl.std():.2f}   (delta = {hl.mean()-o.mean():+.2f})")
    print(f"  honest (source-val select)  : {hv.mean():.2f} +/- {hv.std():.2f}   (delta = {hv.mean()-o.mean():+.2f})")
    print(f"\n  >>> oracle inflation in the AUTHORS' OWN CODE: "
          f"{o.mean()-hv.mean():.2f} pts (src-val) / {o.mean()-hl.mean():.2f} pts (last-epoch)")


if __name__ == "__main__":
    main()
