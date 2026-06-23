"""Parameter / FLOP profile for the nine Audit-I re-implementations (Table II).

All audited models operate on the flattened 62x5 = 310-d DE vector, so every
multiply-add lives in nn.Linear layers (no conv/attention over raw signal).
We therefore report, per model, exactly and reproducibly:
  * Params  -- total trainable parameters (sum of numel), incl. BN/heads.
  * MFLOPs  -- per-sample forward cost = 2 * sum_{Linear} (in_features*out_features)
               (multiply + add), expressed in millions.
Several "methods" (MLP, IRM, Deep CORAL, AdaBN, pseudo-label) are the *same*
SimpleMLP backbone trained with a different loss -> identical footprint; that is
the point. Bespoke architectures (Causal MLP, MS-MDA, PR-PL, DANN) differ.

Run (conda EEG):  python experiments/profile_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.simple_baseline import SimpleMLP   # noqa: E402
from src.models.causal_mlp import CausalMLP        # noqa: E402
from src.models.msmda import MSMDA, DANNModel      # noqa: E402
from src.models.prpl import PRPL                   # noqa: E402


def profile(model: nn.Module) -> tuple[int, float]:
    params = sum(p.numel() for p in model.parameters())
    macs = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features
    mflops = 2 * macs / 1e6
    return params, mflops


def main() -> None:
    K = 14  # LOSO source domains for SEED (15 subjects - 1 held out)
    models = {
        "SimpleMLP (MLP/IRM/CORAL/AdaBN/pseudo)":
            SimpleMLP(num_channels=62, num_bands=5, num_classes=3, num_subjects=15),
        "CausalMLP":
            CausalMLP(num_channels=62, num_bands=5, num_classes=3, num_subjects=15),
        "MS-MDA":
            MSMDA(num_channels=62, num_classes=3, num_sources=K,
                  common_dim=64, specific_dim=64, hidden=256, dropout=0.5),
        "PR-PL":
            PRPL(in_dim=310, num_classes=3),
        "DANN":
            DANNModel(num_channels=62, num_classes=3, num_domains=2,
                      feat_dim=64, hidden=256, dropout=0.5),
    }
    print(f"\n{'model':40s} {'params':>10s} {'K params':>9s} {'MFLOPs':>8s}")
    print("-" * 70)
    for name, m in models.items():
        p, f = profile(m)
        print(f"{name:40s} {p:10,d} {p/1e3:8.1f}K {f:8.3f}")


if __name__ == "__main__":
    main()
