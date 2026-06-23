"""LOSO ablation runner: hypergraph ON (A1) vs OFF (A0).

Validates Contribution C2 (neurophysiology-constrained hypergraph) by
running identical Leave-One-Subject-Out training with the hypergraph
pathway toggled, and reporting per-fold and aggregate accuracy.

Examples
--------
Quick signal (3 folds, 25 epochs) on SEED::

    python experiments/run_ablation.py --dataset seed --folds 0,1,2 \
        --epochs 40 --configs off,on

Full LOSO on SEED-IV::

    python experiments/run_ablation.py --dataset seediv --folds all \
        --epochs 100 --configs off,on
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NUM_CLASSES, NUM_SUBJECTS  # noqa: E402
from src.data import build_dataset  # noqa: E402
from src.models.fbcgt_net import FBCGTNet  # noqa: E402
from src.models.simple_baseline import SimpleMLP  # noqa: E402
from src.models.causal_mlp import CausalMLP  # noqa: E402
from src.models.recon_dg import ReconDG  # noqa: E402
from src.models.rgnn import RGNN  # noqa: E402
from src.training.trainer import ExperimentConfig, LOSOTrainer  # noqa: E402

MODELS = {"fbcgt": FBCGTNet, "mlp": SimpleMLP, "causal": CausalMLP,
          "recondg": ReconDG, "rgnn": RGNN}


def run_config(
    dataset,
    dataset_name: str,
    use_hypergraph: bool,
    fold_ids: list[int],
    epochs: int,
    patience: int,
    batch_size: int,
    device: str,
    seed: int,
    fusion: str = "residual",
    use_irm: bool = False,
    irm_weight: float = 10.0,
    irm_anneal_epochs: int = 10,
    subjects_per_batch: int = 8,
    use_groupdro: bool = False,
    groupdro_eta: float = 0.01,
    use_vrex: bool = False,
    vrex_weight: float = 1.0,
    vrex_anneal_epochs: int = 10,
    use_source_val: bool = False,
    source_val_frac: float = 0.2,
    source_val_mode: str = "trial",
    num_channels: int = 62,
    num_bands: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
    gamma: float = 0.3,
    scheduler: str = "cosine_restart",
    feature_noise: float = 0.0,
    model_class=FBCGTNet,
    model_kwargs: dict | None = None,
    epsilon: float = 0.0,
    zeta: float = 0.0,
    pretrain_epochs: int = 0,
    use_transductive: bool = False,
    align_method: str = "coral",
    align_weight: float = 1.0,
    use_adabn: bool = False,
    use_pseudo_label: bool = False,
    pl_threshold: float = 0.9,
    pl_weight: float = 1.0,
    pl_warmup_epochs: int = 10,
) -> dict[int, float]:
    """Run the requested LOSO folds for one model configuration.

    Returns
    -------
    dict[int, float]
        Mapping ``fold_id -> best test accuracy``.
    """
    tag = f"hypergraph_on_{fusion}" if use_hypergraph else "hypergraph_off"
    if use_irm:
        tag += f"_irm{irm_weight:g}"
    cfg = ExperimentConfig(
        experiment_name=f"ablation_{dataset_name}_{tag}",
        seed=seed,
        device=device,
        dataset_name=dataset_name,
        num_channels=num_channels,
        num_bands=num_bands,
        num_classes=NUM_CLASSES[dataset_name],
        num_subjects=NUM_SUBJECTS[dataset_name],
        epochs=epochs,
        early_stopping_patience=patience,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        gamma=gamma,
        scheduler=scheduler,
        feature_noise=feature_noise,
        use_hypergraph=use_hypergraph,
        fusion=fusion,
        use_irm=use_irm,
        irm_weight=irm_weight,
        irm_anneal_epochs=irm_anneal_epochs,
        subjects_per_batch=subjects_per_batch,
        use_groupdro=use_groupdro,
        groupdro_eta=groupdro_eta,
        use_vrex=use_vrex,
        vrex_weight=vrex_weight,
        vrex_anneal_epochs=vrex_anneal_epochs,
        use_source_val=use_source_val,
        source_val_frac=source_val_frac,
        source_val_mode=source_val_mode,
        epsilon=epsilon,
        zeta=zeta,
        pretrain_epochs=pretrain_epochs,
        use_transductive=use_transductive,
        align_method=align_method,
        align_weight=align_weight,
        use_adabn=use_adabn,
        use_pseudo_label=use_pseudo_label,
        pl_threshold=pl_threshold,
        pl_weight=pl_weight,
        pl_warmup_epochs=pl_warmup_epochs,
        model_kwargs=model_kwargs or {},
    )

    trainer = LOSOTrainer(cfg, dataset, model_class)
    subject_ids = np.array(dataset.subject_ids)
    unique_subjects = trainer.unique_subjects

    results: dict[int, float] = {}
    for fold_id in fold_ids:
        test_subject = unique_subjects[fold_id]
        test_mask = subject_ids == test_subject
        test_indices = np.where(test_mask)[0].tolist()
        train_indices = np.where(~test_mask)[0].tolist()

        t0 = time.time()
        best_acc, _, _ = trainer.train_one_fold(
            fold_id=fold_id,
            train_indices=train_indices,
            test_indices=test_indices,
            test_subject=test_subject,
        )
        dt = time.time() - t0
        results[fold_id] = best_acc
        print(
            f"  [{tag}] fold {fold_id:>2} (subj {test_subject:>2}): "
            f"acc={best_acc:6.2f}%  ({dt:5.1f}s)",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["seed", "seediv"], default="seed")
    ap.add_argument("--folds", default="0,1,2",
                    help="'all' or comma-separated fold ids, e.g. 0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--configs", default="off,on",
                    help="which configs to run: 'off', 'on', or 'off,on'")
    ap.add_argument("--fusion", default="residual",
                    choices=["residual", "gat_convex", "convex"],
                    help="hypergraph/GAT fusion mode for the ON config")
    ap.add_argument("--use_irm", action="store_true",
                    help="enable IRM penalty + subject-stratified batching (C1)")
    ap.add_argument("--irm_weight", type=float, default=10.0,
                    help="target IRM penalty weight (delta) after annealing")
    ap.add_argument("--irm_anneal_epochs", type=int, default=10,
                    help="ERM warm-up epochs before full IRM weight")
    ap.add_argument("--subjects_per_batch", type=int, default=8,
                    help="P in the P×K subject-stratified sampler")
    ap.add_argument("--use_groupdro", action="store_true",
                    help="GroupDRO: minimise worst training-subject risk")
    ap.add_argument("--groupdro_eta", type=float, default=0.01,
                    help="GroupDRO exponentiated-gradient step size")
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.3,
                    help="subject-adversarial (GRL) loss weight; 0 disables")
    ap.add_argument("--scheduler", default="cosine_restart",
                    choices=["cosine_restart", "cosine", "none"],
                    help="LR scheduler; 'cosine' decays smoothly (more stable)")
    ap.add_argument("--feature_noise", type=float, default=0.0,
                    help="std of Gaussian noise added to features (train aug)")
    ap.add_argument("--model", default="fbcgt", choices=["fbcgt", "mlp", "causal"],
                    help="model: full FBCGT-Net, simple MLP, or CausalMLP (C3)")
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="reconstruction loss weight (C3 disentanglement)")
    ap.add_argument("--zeta", type=float, default=0.0,
                    help="z_s→subject loss weight (C3 disentanglement)")
    ap.add_argument("--use_transductive", action="store_true",
                    help="align to unlabeled target-subject features (domain adaptation)")
    ap.add_argument("--align_method", default="coral", choices=["coral", "mmd"],
                    help="transductive alignment loss")
    ap.add_argument("--align_weight", type=float, default=1.0,
                    help="weight of the transductive alignment loss")
    ap.add_argument("--use_adabn", action="store_true",
                    help="AdaBN: recompute BatchNorm stats on target before eval")
    ap.add_argument("--use_pseudo_label", action="store_true",
                    help="self-train on confident target pseudo-labels (transductive)")
    ap.add_argument("--pl_threshold", type=float, default=0.9)
    ap.add_argument("--pl_weight", type=float, default=1.0)
    ap.add_argument("--pl_warmup_epochs", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() or args.device != "cuda" else "cpu"
    print(f"Device: {device} | dataset: {args.dataset} | epochs: {args.epochs}")

    dataset = build_dataset(args.dataset, root_dir=str(ROOT), verbose=True)
    n_subjects = len(np.unique(dataset.subject_ids))

    if args.folds == "all":
        fold_ids = list(range(n_subjects))
    else:
        fold_ids = [int(x) for x in args.folds.split(",") if x.strip() != ""]

    configs = [c.strip() for c in args.configs.split(",")]
    all_results: dict[str, dict[int, float]] = {}

    for c in configs:
        use_hg = (c == "on")
        label = f"ON (A1, fusion={args.fusion})" if use_hg else "OFF (A0)"
        if args.use_irm:
            label += f" +IRM(w={args.irm_weight:g})"
        print(f"\n{'='*60}\nCONFIG: hypergraph {label}\n{'='*60}")
        all_results[c] = run_config(
            dataset=dataset,
            dataset_name=args.dataset,
            use_hypergraph=use_hg,
            fold_ids=fold_ids,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
            fusion=args.fusion,
            use_irm=args.use_irm,
            irm_weight=args.irm_weight,
            irm_anneal_epochs=args.irm_anneal_epochs,
            subjects_per_batch=args.subjects_per_batch,
            use_groupdro=args.use_groupdro,
            groupdro_eta=args.groupdro_eta,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            gamma=args.gamma,
            scheduler=args.scheduler,
            feature_noise=args.feature_noise,
            model_class=MODELS[args.model],
            epsilon=args.epsilon,
            zeta=args.zeta,
            use_transductive=args.use_transductive,
            align_method=args.align_method,
            align_weight=args.align_weight,
            use_adabn=args.use_adabn,
            use_pseudo_label=args.use_pseudo_label,
            pl_threshold=args.pl_threshold,
            pl_weight=args.pl_weight,
            pl_warmup_epochs=args.pl_warmup_epochs,
        )

    # ---- Comparison report ----
    print(f"\n{'='*60}\nABLATION SUMMARY ({args.dataset}, folds={fold_ids})\n{'='*60}")
    header = "fold  " + "  ".join(f"{c:>8}" for c in configs)
    print(header)
    for fid in fold_ids:
        row = f"{fid:>4}  " + "  ".join(
            f"{all_results[c].get(fid, float('nan')):8.2f}" for c in configs
        )
        print(row)
    print("-" * len(header))
    for c in configs:
        accs = np.array(list(all_results[c].values()))
        print(f"{c:>8}: mean={accs.mean():.2f}%  std={accs.std():.2f}  "
              f"(n={len(accs)})")

    if "off" in all_results and "on" in all_results:
        off = np.array([all_results["off"][f] for f in fold_ids])
        on = np.array([all_results["on"][f] for f in fold_ids])
        print(f"\nHypergraph delta (on - off): "
              f"mean={ (on - off).mean():+.2f}%  per-fold={np.round(on - off, 2).tolist()}")


if __name__ == "__main__":
    main()
