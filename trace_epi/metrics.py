"""Evaluation metrics and significance tests used by TRACE-EPI.

This module provides the six evaluation metrics reported in the manuscript
(Accuracy, Precision, Recall, F1, AUC, AUPR) together with the paired
Wilcoxon signed-rank test used for statistical significance analysis.
"""
from typing import Dict, Sequence

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary_classification(
    y_true: Sequence[float],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute all six metrics reported in the manuscript.

    Args:
        y_true: Binary ground-truth labels (0/1).
        y_score: Predicted probabilities in [0, 1].
        threshold: Classification threshold for the hard-label metrics
            (Accuracy, Precision, Recall, F1).

    Returns:
        A dict mapping metric names to their values.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_score),
        "AUPR": average_precision_score(y_true, y_score),
    }


def paired_wilcoxon_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alternative: str = "two-sided",
) -> float:
    """Paired Wilcoxon signed-rank p-value between two score lists.

    Returns 1.0 when all paired differences are zero (test not applicable).
    """
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)
    if scores_a.shape != scores_b.shape:
        raise ValueError("score sequences must have the same length")
    diff = scores_a - scores_b
    if np.all(diff == 0):
        return 1.0
    _, p_value = wilcoxon(scores_a, scores_b, alternative=alternative)
    return float(p_value)
