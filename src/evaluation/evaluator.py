"""
LOSO Evaluator for FBCGT-Net.

Loads best checkpoints from each fold, computes per-subject and aggregate
metrics, and generates comprehensive evaluation reports.
"""

from __future__ import annotations

import json
import os
from typing import Any, Type

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.training.metrics import compute_accuracy, compute_confusion_matrix, compute_f1


class LOSOEvaluator:
    """Evaluate LOSO cross-validation results from saved checkpoints.

    Parameters
    ----------
    experiment_dir : str
        Path to the experiment directory containing checkpoints.
    dataset : Any
        Complete dataset with ``subject_ids`` attribute.
    model_class : Type[nn.Module]
        Model constructor.
    num_channels : int
        Number of EEG channels.
    num_bands : int
        Number of frequency bands.
    num_classes : int
        Number of emotion classes.
    num_subjects : int
        Total number of subjects.
    d_model : int
        Model embedding dimension.
    d_proj : int
        Projection dimension.
    d_node : int
        GAT node dimension.
    n_heads : int
        Number of attention heads.
    n_gat_layers : int
        Number of GAT layers.
    n_cross_layers : int
        Number of cross-band attention layers.
    dropout : float
        Dropout rate.
    batch_size : int
        Evaluation batch size.
    device : str
        Device to evaluate on.
    model_kwargs : dict
        Additional model keyword arguments.
    """

    def __init__(
        self,
        experiment_dir: str,
        dataset: Any,
        model_class: Type[nn.Module],
        num_channels: int = 62,
        num_bands: int = 5,
        num_classes: int = 3,
        num_subjects: int = 15,
        d_model: int = 64,
        d_proj: int = 128,
        d_node: int = 32,
        n_heads: int = 4,
        n_gat_layers: int = 2,
        n_cross_layers: int = 2,
        dropout: float = 0.3,
        batch_size: int = 256,
        device: str = "cuda",
        model_kwargs: dict | None = None,
    ) -> None:
        self.experiment_dir = experiment_dir
        self.checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        self.dataset = dataset
        self.model_class = model_class
        self.num_channels = num_channels
        self.num_bands = num_bands
        self.num_classes = num_classes
        self.num_subjects = num_subjects
        self.d_model = d_model
        self.d_proj = d_proj
        self.d_node = d_node
        self.n_heads = n_heads
        self.n_gat_layers = n_gat_layers
        self.n_cross_layers = n_cross_layers
        self.dropout = dropout
        self.batch_size = batch_size
        self.device = torch.device(
            device if device != "cuda" or torch.cuda.is_available() else "cpu"
        )
        self.model_kwargs = model_kwargs or {}

        # Determine unique subjects
        self.unique_subjects = sorted(set(
            int(s) if isinstance(s, (int, np.integer)) else s
            for s in dataset.subject_ids
        ))

    def _load_model(self, checkpoint_path: str, num_train_subjects: int) -> nn.Module:
        """Load a model from a checkpoint.

        Parameters
        ----------
        checkpoint_path : str
            Path to the ``.pt`` checkpoint file.
        num_train_subjects : int
            Number of training subjects (for subject classifier head size).

        Returns
        -------
        nn.Module
            Model with loaded weights, in eval mode.
        """
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        model = self.model_class(
            num_channels=self.num_channels,
            num_bands=self.num_bands,
            num_classes=self.num_classes,
            num_subjects=num_train_subjects,
            d_model=self.d_model,
            d_proj=self.d_proj,
            d_node=self.d_node,
            n_heads=self.n_heads,
            n_gat_layers=self.n_gat_layers,
            n_cross_layers=self.n_cross_layers,
            dropout=self.dropout,
            **self.model_kwargs,
        )

        model.load_state_dict(ckpt["model"])
        model = model.to(self.device)
        model.eval()
        return model

    def evaluate_fold(self, fold_id: int) -> dict[str, Any]:
        """Evaluate a single fold from its checkpoint.

        Parameters
        ----------
        fold_id : int
            Fold index.

        Returns
        -------
        dict[str, Any]
            Evaluation results including accuracy, F1, and confusion matrix.
        """
        test_subject = self.unique_subjects[fold_id]
        subject_ids_array = np.array(self.dataset.subject_ids)

        test_mask = subject_ids_array == test_subject
        test_indices = np.where(test_mask)[0].tolist()
        train_mask = ~test_mask
        num_train_subjects = len(set(subject_ids_array[train_mask].tolist()))

        # Load checkpoint
        ckpt_path = os.path.join(self.checkpoint_dir, f"fold_{fold_id}_best.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        model = self._load_model(ckpt_path, num_train_subjects)

        # DataLoader
        test_subset = Subset(self.dataset, test_indices)
        test_loader = DataLoader(
            test_subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
        )

        all_logits: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        all_features: list[torch.Tensor] = []
        all_projected: list[torch.Tensor] = []

        with torch.no_grad():
            for batch in test_loader:
                features = batch["features"].to(self.device, non_blocking=True)
                labels = batch["label"]

                outputs = model(features)
                all_logits.append(outputs["logits"].cpu())
                all_labels.append(labels)

                if "features" in outputs:
                    all_features.append(outputs["features"].cpu())
                if "projected" in outputs:
                    all_projected.append(outputs["projected"].cpu())

        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)

        acc = compute_accuracy(logits, labels)
        f1 = compute_f1(logits, labels, average="macro")
        cm = compute_confusion_matrix(logits, labels, self.num_classes)

        # Per-class accuracy
        per_class_acc: list[float] = []
        for c in range(self.num_classes):
            class_mask = labels == c
            if class_mask.sum() > 0:
                class_acc = compute_accuracy(logits[class_mask], labels[class_mask])
                per_class_acc.append(class_acc)
            else:
                per_class_acc.append(0.0)

        result: dict[str, Any] = {
            "fold_id": fold_id,
            "test_subject": int(test_subject),
            "accuracy": acc,
            "f1_macro": f1,
            "per_class_accuracy": per_class_acc,
            "confusion_matrix": cm.tolist(),
            "num_test_samples": len(test_indices),
        }

        if all_features:
            result["features"] = torch.cat(all_features, dim=0)
        if all_projected:
            result["projected"] = torch.cat(all_projected, dim=0)
        result["logits"] = logits
        result["labels"] = labels

        return result

    def evaluate_all(self) -> dict[str, Any]:
        """Evaluate all folds and aggregate results.

        Returns
        -------
        dict[str, Any]
            Comprehensive evaluation summary.
        """
        results: list[dict[str, Any]] = []
        accuracies: list[float] = []
        f1_scores: list[float] = []
        confusion_matrices: list[np.ndarray] = []

        num_folds = len(self.unique_subjects)
        for fold_id in range(num_folds):
            ckpt_path = os.path.join(self.checkpoint_dir, f"fold_{fold_id}_best.pt")
            if not os.path.exists(ckpt_path):
                print(f"[WARN] Checkpoint for fold {fold_id} not found, skipping.")
                continue

            fold_result = self.evaluate_fold(fold_id)
            results.append(fold_result)
            accuracies.append(fold_result["accuracy"])
            f1_scores.append(fold_result["f1_macro"])
            confusion_matrices.append(np.array(fold_result["confusion_matrix"]))

        # Aggregate
        mean_cm = np.mean(confusion_matrices, axis=0) if confusion_matrices else np.zeros(
            (self.num_classes, self.num_classes)
        )

        summary: dict[str, Any] = {
            "num_folds_evaluated": len(results),
            "mean_accuracy": float(np.mean(accuracies)) if accuracies else 0.0,
            "std_accuracy": float(np.std(accuracies)) if accuracies else 0.0,
            "mean_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
            "std_f1": float(np.std(f1_scores)) if f1_scores else 0.0,
            "max_accuracy": float(np.max(accuracies)) if accuracies else 0.0,
            "min_accuracy": float(np.min(accuracies)) if accuracies else 0.0,
            "per_fold": [
                {
                    "fold_id": r["fold_id"],
                    "test_subject": r["test_subject"],
                    "accuracy": r["accuracy"],
                    "f1_macro": r["f1_macro"],
                    "per_class_accuracy": r["per_class_accuracy"],
                }
                for r in results
            ],
            "mean_confusion_matrix": mean_cm.tolist(),
        }

        # Save results
        self._save_results(summary, results)

        return summary

    def _save_results(
        self,
        summary: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> None:
        """Save evaluation results to JSON and CSV.

        Parameters
        ----------
        summary : dict[str, Any]
            Aggregate summary.
        results : list[dict[str, Any]]
            Per-fold results.
        """
        # JSON
        json_path = os.path.join(self.experiment_dir, "evaluation_results.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # CSV (per-fold summary)
        rows = []
        for r in results:
            row = {
                "fold_id": r["fold_id"],
                "test_subject": r["test_subject"],
                "accuracy": r["accuracy"],
                "f1_macro": r["f1_macro"],
                "num_test_samples": r["num_test_samples"],
            }
            for i, acc in enumerate(r["per_class_accuracy"]):
                row[f"class_{i}_accuracy"] = acc
            rows.append(row)

        # Append mean row
        if rows:
            mean_row = {"fold_id": "mean", "test_subject": "---"}
            for key in ["accuracy", "f1_macro"]:
                mean_row[key] = np.mean([r[key] for r in rows])
            rows.append(mean_row)

        df = pd.DataFrame(rows)
        csv_path = os.path.join(self.experiment_dir, "evaluation_results.csv")
        df.to_csv(csv_path, index=False)

        print(f"Results saved to:\n  {json_path}\n  {csv_path}")

    def print_summary(self, summary: dict[str, Any]) -> None:
        """Pretty-print the evaluation summary.

        Parameters
        ----------
        summary : dict[str, Any]
            Summary from ``evaluate_all()``.
        """
        print("=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(f"  Folds evaluated : {summary['num_folds_evaluated']}")
        print(f"  Accuracy        : {summary['mean_accuracy']:.2f} ± {summary['std_accuracy']:.2f}%")
        print(f"  F1 (macro)      : {summary['mean_f1']:.2f} ± {summary['std_f1']:.2f}%")
        print(f"  Best fold       : {summary['max_accuracy']:.2f}%")
        print(f"  Worst fold      : {summary['min_accuracy']:.2f}%")
        print("-" * 60)
        for fold in summary["per_fold"]:
            print(
                f"  Fold {fold['fold_id']:>2d} | Subject {fold['test_subject']:>3} | "
                f"Acc={fold['accuracy']:.2f}% | F1={fold['f1_macro']:.2f}%"
            )
        print("=" * 60)
