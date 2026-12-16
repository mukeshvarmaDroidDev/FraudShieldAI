from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def _validate_predict_inputs(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    threshold: float,
) -> float:
    if model is None:
        raise ValueError("model must not be None.")
    if X is None:
        raise ValueError("X must not be None.")
    if len(X) == 0:
        raise ValueError("X must not be empty.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0.")
    return float(threshold)


def predict_transactions(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Return fraud probability estimates and thresholded predictions for transactions."""
    thresh = _validate_predict_inputs(model, X, threshold)

    if hasattr(model, "predict_proba"):
        fraud_proba = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    elif hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(X), dtype=float)
        fraud_proba = 1.0 / (1.0 + np.exp(-raw_scores))
    else:
        raise AttributeError(
            "Model must implement predict_proba or decision_function."
        )

    fraud_proba = np.clip(fraud_proba, 0.0, 1.0)
    predicted_label = (fraud_proba >= thresh).astype(int)

    index = X.index if isinstance(X, pd.DataFrame) else None
    return pd.DataFrame(
        {
            "fraud_probability": fraud_proba,
            "predicted_label": predicted_label,
        },
        index=index,
    )


def save_model(model: Any, file_path: str | Path) -> Path:
    """Save a fitted model or pipeline to disk using joblib."""
    if model is None:
        raise ValueError("model must not be None.")

    target_path = Path(file_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target_path)
    return target_path


def load_model(file_path: str | Path) -> Any:
    """Load a saved model or pipeline from disk using joblib."""
    source_path = Path(file_path)
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(f"Model file not found: {source_path}")
    return joblib.load(source_path)