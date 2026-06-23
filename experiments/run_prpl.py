"""PR-PL replication + honest audit (Task #8).

Reproduces PR-PL (Zhou et al., IEEE TAC 2023) — the single highest-reported cross-subject
SEED method (85.56 cross-session / 93.06 single-session LOSO) — on OUR standard all-sessions
cross-subject LOSO pipeline (per-subject z-scored DE-LDS features), so the number is
directly comparable to our SimpleMLP baseline (~73) and the other audited methods.

It is transductive (uses unlabeled target data), so per fold we report the same three
selection rules as the rest of the audit:
  * oracle  — target trial-acc at the best-target-epoch        (the leak)
  * honest  — target trial-acc at the best-source-val epoch    (leak-free, 20% source trials)
  * final   — last epoch

Faithful replication target on THIS protocol = PR-PL Table II 85.56±4.78 (oracle-style).
The audit question: how far does that fall under honest selection, vs our ~73 baseline?

Run:  python experiments/run_prpl.py [seed|seediv] [folds:'5'|'all'] [epochs] [delta]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from src.config import NUM_CLASSES, NUM_SUBJECTS          # noqa: E402
from src.data import build_dataset                         # noqa: E402
from src.models.prpl import PRPL                           # noqa: E402

BATCH = 96
LR = 1e-3
WEIGHT_DECAY = 1e-5            # L2 regulariser (paper)
BETA = 0.01                   # prototype orthogonality weight (paper)
TAU_U0, TAU_L0 = 0.9, 0.5     # initial pseudo-label thresholds (paper)
LAMBDA_MAX = 0.5              # cap on GRL strength (stability; full λ→1 collapses)
EPS = 1e-6


def _pairwise_bce(sim: torch.Tensor, r_pos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Binary CE of similarity `sim` against target pairing `r_pos` over `valid` pairs."""
    g = sim.clamp(EPS, 1.0 - EPS)
    loss = -(r_pos * torch.log(g) + (1.0 - r_pos) * torch.log(1.0 - g))
    denom = valid.sum().clamp_min(1.0)
    return (loss * valid).sum() / denom


@torch.no_grad()
def _source_prototypes(model, feats_gpu, labels_gpu, src_train_idx, num_classes):
    """Class-mean prototypes from the FULL source-train set (for eval)."""
    model.eval()
    f = model.features(feats_gpu[src_train_idx])
    y = labels_gpu[src_train_idx]
    protos = []
    for c in range(num_classes):
        m = y == c
        protos.append(f[m].mean(0) if m.any() else torch.zeros(model.feat_dim, device=f.device))
    return torch.stack(protos, 0)


@torch.no_grad()
def _eval_trial(model, feats_gpu, labels, trial_ids, idx, protos):
    """Trial-level accuracy (soft-vote over a trial's windows)."""
    model.eval()
    l = model.interaction(model.features(feats_gpu[idx]), protos).cpu().numpy()
    y = labels[idx].numpy()
    tr = trial_ids[idx]
    correct = total = 0
    for t in np.unique(tr):
        m = tr == t
        correct += int(l[m].mean(0).argmax() == y[m][0])
        total += 1
    return 100.0 * correct / total


def _source_val_split(src_idx, trial_ids, frac, rng):
    """Hold out `frac` of each source subject's TRIALS as leak-free validation."""
    train_idx, val_idx = [], []
    for s, rows in src_idx.items():
        trials = np.unique(trial_ids[rows])
        n_val = max(1, int(round(len(trials) * frac)))
        val_trials = set(rng.choice(trials, size=n_val, replace=False).tolist())
        is_val = np.array([trial_ids[r] in val_trials for r in rows])
        train_idx.extend(rows[~is_val].tolist())
        val_idx.extend(rows[is_val].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


def _run_fold(dataset, target_subj, num_classes, device, seed, max_epoch, delta):
    feats = dataset.features
    labels = dataset.labels
    subj = dataset.subject_ids
    trial_ids = dataset.trial_ids

    source_subjects = sorted(s for s in np.unique(subj) if s != target_subj)
    src_idx = {s: np.where(subj == s)[0] for s in source_subjects}
    tgt_idx = np.where(subj == target_subj)[0]

    rng = np.random.default_rng(seed + int(target_subj))
    src_train, src_val = _source_val_split(src_idx, trial_ids, 0.2, rng)

    model = PRPL(in_dim=feats.shape[1] * feats.shape[2], num_classes=num_classes).to(device)
    opt = torch.optim.RMSprop(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    feats_gpu = feats.to(device)
    labels_gpu = labels.to(device)

    steps_per_epoch = max(1, len(src_train) // BATCH)
    total_steps = max_epoch * steps_per_epoch
    step = 0
    tgt_curve, val_curve = [], []

    for epoch in range(max_epoch):
        model.train()
        ep = epoch / max(1, max_epoch - 1)
        gamma = delta * (epoch / max_epoch)                 # γ = δ·epoch/maxepoch (Eq. 18)
        # Thresholds anneal toward each other but PRESERVE an exclusion band — fully
        # converging them (τu=τl) forces a hard pseudo-label on every pair and, with
        # 3-d interaction features whose cosine sims sit at 0.7–1.0, collapses the
        # representation. Keep τu≥0.82, τl≤0.58 so low-confidence pairs stay excluded.
        tau_u = TAU_U0 - 0.08 * ep                           # 0.90 → 0.82
        tau_l = TAU_L0 + 0.08 * ep                           # 0.50 → 0.58
        for _ in range(steps_per_epoch):
            p = step / max(1, total_steps)
            # GRL schedule (Eq. 3) capped at 0.5 — a full λ→1 adversarial pull also
            # collapses the shared features here.
            lam = LAMBDA_MAX * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
            step += 1

            s_rows = rng.choice(src_train, size=BATCH, replace=len(src_train) < BATCH)
            t_rows = rng.choice(tgt_idx, size=BATCH, replace=len(tgt_idx) < BATCH)
            xs, ys = feats_gpu[s_rows], labels_gpu[s_rows]
            xt = feats_gpu[t_rows]

            f_s = model.features(xs)
            f_t = model.features(xt)
            protos = model.class_prototypes(f_s, ys)
            l_s = model.interaction(f_s, protos)
            l_t = model.interaction(f_t, protos)

            # --- source supervised pairwise loss (Eq. 11) ---
            off = 1.0 - torch.eye(BATCH, device=device)
            r_s = (ys.unsqueeze(0) == ys.unsqueeze(1)).float()
            L_s = _pairwise_bce(model.similarity_matrix(l_s), r_s, off)
            L_s = L_s + BETA * model.proto_orthogonality_reg(protos)
            # CE anchor on interaction features: the pairwise loss clusters same-class
            # samples but is permutation-invariant w.r.t. which prototype index maps to
            # which label, so argmax(l) need not align with the true class. Anchoring l
            # (a softmax over prototype similarities) to y pins prototype-c → class-c.
            L_s = L_s + F.nll_loss(torch.log(l_s.clamp_min(EPS)), ys)

            # --- target unsupervised pairwise loss (Eq. 13–14, adaptive thresholds) ---
            sim_t = model.similarity_matrix(l_t)
            r_t = (sim_t >= tau_u).float()
            valid_t = ((sim_t >= tau_u) | (sim_t < tau_l)).float() * off
            L_t = _pairwise_bce(sim_t, r_t, valid_t)

            # --- domain adversarial loss (Eq. 1–2, via GRL) ---
            d_s = model.domain_logits(f_s, lam)
            d_t = model.domain_logits(f_t, lam)
            L_disc = (F.binary_cross_entropy_with_logits(d_s, torch.ones_like(d_s))
                      + F.binary_cross_entropy_with_logits(d_t, torch.zeros_like(d_t)))

            loss = L_s + gamma * L_t + L_disc
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        protos_full = _source_prototypes(model, feats_gpu, labels_gpu, src_train, num_classes)
        ta = _eval_trial(model, feats_gpu, labels, trial_ids, tgt_idx, protos_full)
        va = _eval_trial(model, feats_gpu, labels, trial_ids, src_val, protos_full)
        tgt_curve.append(ta); val_curve.append(va)
        if epoch % 20 == 0 or epoch == max_epoch - 1:
            print(f"    [subj {target_subj} ep {epoch:>3}] tgt={ta:5.2f} val={va:5.2f} "
                  f"γ={gamma:.2f} λ={lam:.2f} τu={tau_u:.2f} τl={tau_l:.2f}", flush=True)

    tgt_curve = np.array(tgt_curve); val_curve = np.array(val_curve)
    oracle = tgt_curve.max()
    honest = tgt_curve[int(val_curve.argmax())]
    final = tgt_curve[-1]
    return oracle, honest, final


def main() -> None:
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "seed"
    folds_arg = sys.argv[2] if len(sys.argv) > 2 else "5"
    max_epoch = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    delta = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); np.random.seed(42); torch.cuda.manual_seed_all(42)
    num_classes = NUM_CLASSES[dataset_name]
    dataset = build_dataset(dataset_name, root_dir=str(ROOT), verbose=True)
    subjects = sorted(np.unique(dataset.subject_ids).tolist())
    folds = subjects if folds_arg == "all" else subjects[:5]

    print(f"\n{'='*70}\nPR-PL REPLICATION + AUDIT [{dataset_name}] | {len(folds)} folds | "
          f"epochs={max_epoch} δ={delta}\n{'='*70}", flush=True)
    O, H, Fi = [], [], []
    for tsub in folds:
        o, h, f = _run_fold(dataset, tsub, num_classes, device, 42, max_epoch, delta)
        O.append(o); H.append(h); Fi.append(f)
        print(f"  subj {tsub:>2}:  oracle={o:6.2f}  honest={h:6.2f}  final={f:6.2f}  "
              f"(Δoracle-honest={o-h:+.2f})", flush=True)

    O, H, Fi = np.array(O), np.array(H), np.array(Fi)
    print(f"\n{'='*70}\nPR-PL SUMMARY [{dataset_name}], {len(folds)}-fold (trial-level)\n{'='*70}")
    print(f"   oracle (best-target-epoch): mean={O.mean():5.2f}  std={O.std():4.2f}  worst={O.min():5.2f}")
    print(f"   honest (source-val select): mean={H.mean():5.2f}  std={H.std():4.2f}  worst={H.min():5.2f}")
    print(f"   final  (last epoch)       : mean={Fi.mean():5.2f}  std={Fi.std():4.2f}")
    print(f"   >>> published (Table II, cross-session) = 85.56±4.78 ; our baseline ~73")
    print(f"   >>> INFLATION Δ = oracle − honest = {O.mean()-H.mean():+.2f} pts")


if __name__ == "__main__":
    main()
