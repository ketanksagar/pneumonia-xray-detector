"""Screening metrics."""
import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(y_true, probs, threshold):
    y = np.asarray(y_true)
    pred = (np.asarray(probs) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "roc_auc": float(roc_auc_score(y, probs)),
        "threshold": float(threshold),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def pick_threshold(y_true, probs, target_sensitivity=0.95):
    """Highest threshold that still reaches the target sensitivity."""
    positives = np.sort(np.asarray(probs)[np.asarray(y_true) == 1])
    needed = int(np.ceil(target_sensitivity * len(positives)))
    return float(positives[len(positives) - needed])
