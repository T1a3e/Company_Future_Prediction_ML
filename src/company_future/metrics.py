"""Scores used to choose and compare the models (main metric: PR-AUC / average precision)."""

import numpy as np
import pandas as pd
from sklearn import metrics


def financial_scores(actual, predicted, baseline, split):
    rows = []
    for column in actual:
        mask = actual[column].notna()
        if mask.sum() < 2:
            continue
        y = actual.loc[mask, column]
        for label, estimates in (("selected_transition", predicted), ("persistence", baseline)):
            pred = estimates.loc[mask, column]
            rows.append({"split": split, "code": column, "method": label, "n": int(mask.sum()),
                         "rmse": np.sqrt(metrics.mean_squared_error(y, pred)),
                         "r2": metrics.r2_score(y, pred)})
    return pd.DataFrame(rows)


def choose_threshold(y, probability):
    """Decision threshold with the best F1 on the precision-recall curve."""
    probability = np.round(probability, 10)  # Stable ties despite parallel floating-point summation.
    precision, recall, thresholds = metrics.precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def classification_scores(y, probability, threshold):
    probability = np.round(probability, 10)
    predicted = probability >= threshold
    return {"AP": metrics.average_precision_score(y, probability),
            "ROC_AUC": metrics.roc_auc_score(y, probability) if y.nunique() == 2 else np.nan,
            "precision": metrics.precision_score(y, predicted, zero_division=0),
            "recall": metrics.recall_score(y, predicted, zero_division=0),
            "F1": metrics.f1_score(y, predicted, zero_division=0),
            "brier": metrics.brier_score_loss(y, probability)}