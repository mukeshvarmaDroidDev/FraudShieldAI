from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_eval_inputs(
    models: dict[str, Any],
    X_eval: pd.DataFrame | np.ndarray,
    y_eval: pd.Series | np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, float]:
    if not models:
        raise ValueError("models must not be empty.")
    if X_eval is None or y_eval is None:
        raise ValueError("X_eval and y_eval must not be None.")
    if len(X_eval) == 0 or len(y_eval) == 0:
        raise ValueError("X_eval and y_eval must not be empty.")
    if len(X_eval) != len(y_eval):
        raise ValueError("X_eval and y_eval must have the same number of rows.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0.")

    y_arr = np.asarray(y_eval)
    return y_arr, float(threshold)


def evaluate_models(
    models: dict[str, Any],
    X_eval: pd.DataFrame | np.ndarray,
    y_eval: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Evaluate trained supervised classifiers on held-out or validation data."""
    y_true, thresh = _validate_eval_inputs(models, X_eval, y_eval, threshold)
    has_both_classes = len(np.unique(y_true)) >= 2

    results: dict[str, dict[str, Any]] = {}
    for model_name, model in models.items():
        if hasattr(model, "predict_proba"):
            fraud_proba = np.asarray(model.predict_proba(X_eval)[:, 1], dtype=float)
        elif hasattr(model, "decision_function"):
            raw_scores = np.asarray(model.decision_function(X_eval), dtype=float)
            fraud_proba = 1.0 / (1.0 + np.exp(-raw_scores))
        else:
            raise AttributeError(
                f"Model '{model_name}' must implement predict_proba or decision_function."
            )

        y_pred = (fraud_proba >= thresh).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())

        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        pr_auc = float(average_precision_score(y_true, fraud_proba)) if has_both_classes else None
        roc_auc = float(roc_auc_score(y_true, fraud_proba)) if has_both_classes else None

        results[model_name] = {
            "threshold": thresh,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "confusion_matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

    return results