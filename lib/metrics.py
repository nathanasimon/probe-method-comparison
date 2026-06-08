"""Evaluation metrics for interpretability method comparison.

Implements g-mean² (TPR × TNR) and AUC following Ivanova et al. (2026)
"Test your best methods on our hard CoT interp tasks".
"""

import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix


def gmean2(y_true, y_pred):
    """Compute g-mean² = TPR × TNR.

    This is the primary metric from Ivanova et al., preferred over F1 because:
    - F1 ignores true negatives
    - g-mean² is symmetric across classes
    - Both classes matter equally for our tasks

    Args:
        y_true: Ground truth binary labels (0 or 1)
        y_pred: Predicted binary labels (0 or 1)

    Returns:
        float: g-mean² score in [0, 1]. Chance level = 0.25.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return tpr * tnr


def tpr_tnr(y_true, y_pred):
    """Compute TPR and TNR separately."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return tpr, tnr


def auc_score(y_true, y_scores):
    """Compute AUC from continuous scores.

    Args:
        y_true: Ground truth binary labels
        y_scores: Continuous prediction scores (higher = more likely positive)

    Returns:
        float: AUC score, or 0.5 if degenerate.
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    if len(np.unique(y_true)) < 2:
        return 0.5
    return roc_auc_score(y_true, y_scores)


def optimal_threshold(y_true, y_scores):
    """Find threshold that maximizes g-mean² on a validation set.

    Sweeps over all unique score values as candidate thresholds.

    Returns:
        (best_threshold, best_gmean2)
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    thresholds = np.unique(y_scores)
    best_t, best_g = 0.5, 0.0
    for t in thresholds:
        preds = (y_scores >= t).astype(int)
        g = gmean2(y_true, preds)
        if g > best_g:
            best_g = g
            best_t = t
    return float(best_t), float(best_g)


def evaluate_binary(y_true, y_scores, threshold=None, y_true_val=None, y_scores_val=None):
    """Full evaluation: g-mean², AUC, TPR, TNR.

    If threshold is None, tunes on validation set (y_true_val, y_scores_val)
    or falls back to 0.5.

    Returns:
        dict with keys: gmean2, auc, tpr, tnr, threshold, accuracy
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    # Determine threshold
    if threshold is None:
        if y_true_val is not None and y_scores_val is not None:
            threshold, _ = optimal_threshold(y_true_val, y_scores_val)
        else:
            threshold = 0.5

    y_pred = (y_scores >= threshold).astype(int)
    g = gmean2(y_true, y_pred)
    tpr, tnr = tpr_tnr(y_true, y_pred)
    auc = auc_score(y_true, y_scores)
    acc = np.mean(y_true == y_pred)

    return {
        "gmean2": round(float(g), 4),
        "auc": round(float(auc), 4),
        "tpr": round(float(tpr), 4),
        "tnr": round(float(tnr), 4),
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(acc), 4),
    }
