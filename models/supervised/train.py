from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _validate_training_inputs(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
) -> tuple[pd.DataFrame | np.ndarray, np.ndarray]:
    if X_train is None or y_train is None:
        raise ValueError("X_train and y_train must not be None.")
    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("X_train and y_train must not be empty.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of rows.")

    y_arr = np.asarray(y_train)
    unique_classes = np.unique(y_arr)
    if len(unique_classes) < 2:
        raise ValueError("y_train must contain at least two classes for classification.")

    return X_train, y_arr


def train_models(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train supervised fraud classification models on training data only."""
    X_valid, y_valid = _validate_training_inputs(X_train, y_train)
    cfg = config or {}

    random_state = int(cfg.get("random_state", 42))
    max_iter = int(cfg.get("max_iter", 1000))
    c_value = float(cfg.get("lr_c", 1.0))

    logreg_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    C=c_value,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )
    logreg_model.fit(X_valid, y_valid)

    rf_n_estimators = int(cfg.get("rf_n_estimators", 200))
    rf_max_depth_raw = cfg.get("rf_max_depth", None)
    rf_max_depth = None if rf_max_depth_raw is None else int(rf_max_depth_raw)

    rf_model = RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=rf_max_depth,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_valid, y_valid)

    return {
        "logistic_regression": logreg_model,
        "random_forest": rf_model,
    }