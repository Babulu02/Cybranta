"""Evaluation metrics for closed-set triage, confidence gating, and Stage 2 novelty discovery."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    normalized_mutual_info_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)


def compute_closed_set_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, object]:
    """Compute primary (macro-F1, MCC, balanced acc, per-class recall, PR-AUC) and secondary (acc) metrics."""
    n_classes = len(class_names)
    labels = list(range(n_classes))

    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))

    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_recall = {name: float(recalls[i]) for i, name in enumerate(class_names)}

    per_class_pr_auc: Dict[str, float] = {}
    pr_vals: List[float] = []
    for i, name in enumerate(class_names):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
            ap = float(average_precision_score(y_bin, y_prob[:, i]))
            per_class_pr_auc[name] = ap
            pr_vals.append(ap)
        else:
            per_class_pr_auc[name] = float("nan")
    pr_auc_macro = float(np.nanmean(pr_vals)) if pr_vals else float("nan")

    return {
        "macro_f1": macro_f1,
        "mcc": mcc,
        "balanced_accuracy": bal_acc,
        "pr_auc_macro": pr_auc_macro,
        "accuracy": acc,
        "per_class_recall": per_class_recall,
        "per_class_pr_auc": per_class_pr_auc,
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) using max predicted probability."""
    conf = y_prob.max(axis=1)
    preds = y_prob.argmax(axis=1)
    correct = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_ood_gating_metrics(
    is_novel: np.ndarray,
    max_prob: np.ndarray,
    tau: float,
) -> Dict[str, float]:
    """Evaluate confidence gating (routing max_prob < tau to Stage 2) for open-set detection."""
    ood_score = 1.0 - max_prob
    n_novel = int(is_novel.sum())
    n_known = int((~is_novel).sum())

    if n_novel == 0 or n_known == 0:
        return {
            "auroc_ood": float("nan"),
            "aupr_ood": float("nan"),
            "fpr_at_95_tpr": float("nan"),
            "novel_capture_rate": float("nan"),
            "known_retention_rate": float("nan"),
            "gated_fraction": float((max_prob < tau).mean()),
        }

    auroc = float(roc_auc_score(is_novel.astype(int), ood_score))
    aupr = float(average_precision_score(is_novel.astype(int), ood_score))
    fpr, tpr, _ = roc_curve(is_novel.astype(int), ood_score)
    idx95 = np.searchsorted(tpr, 0.95, side="left")
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])

    routed_to_stage2 = max_prob < tau
    novel_capture = float(routed_to_stage2[is_novel].mean())
    known_retention = float((~routed_to_stage2[~is_novel]).mean())

    return {
        "auroc_ood": auroc,
        "aupr_ood": aupr,
        "fpr_at_95_tpr": fpr95,
        "novel_capture_rate": novel_capture,
        "known_retention_rate": known_retention,
        "gated_fraction": float(routed_to_stage2.mean()),
    }


def compute_clustering_metrics(
    embedding: np.ndarray,
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
) -> Dict[str, float]:
    """Evaluate Stage 2 density clustering quality on gated sessions."""
    n_total = len(cluster_labels)
    non_noise = cluster_labels != -1
    unique_clusters = set(cluster_labels[non_noise])
    n_clusters = len(unique_clusters)
    noise_frac = float((~non_noise).mean()) if n_total > 0 else 1.0

    sil = float("nan")
    if n_clusters >= 2 and non_noise.sum() > n_clusters:
        try:
            sil = float(silhouette_score(embedding[non_noise], cluster_labels[non_noise]))
        except Exception:
            sil = float("nan")

    ari = float(adjusted_rand_score(true_labels[non_noise], cluster_labels[non_noise])) if non_noise.sum() > 1 else float("nan")
    nmi = float(normalized_mutual_info_score(true_labels[non_noise], cluster_labels[non_noise])) if non_noise.sum() > 1 else float("nan")

    # Cluster purity on non-noise points
    purity = float("nan")
    if non_noise.sum() > 0:
        correct = 0
        for cid in unique_clusters:
            mask = cluster_labels == cid
            vals, counts = np.unique(true_labels[mask], return_counts=True)
            correct += int(counts.max())
        purity = float(correct / non_noise.sum())

    return {
        "n_gated": int(n_total),
        "n_clusters": int(n_clusters),
        "noise_fraction": noise_frac,
        "silhouette": sil,
        "ari": ari,
        "nmi": nmi,
        "cluster_purity": purity,
    }
