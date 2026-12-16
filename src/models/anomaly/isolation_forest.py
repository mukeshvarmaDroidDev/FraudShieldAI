"""Unsupervised anomaly detection using Isolation Forest for FraudShield AI.

Score Direction & Semantics:
- Canonical `anomaly_scores` equal `-detector.model.decision_function(X)`:
  HIGHER values indicate MORE anomalous transactions (scores > threshold flag anomalies).
- `normalized_scores` scale `anomaly_scores` to [0.0, 1.0] using training-set min/max
  bounds (clipped at inference) for downstream illustrative combinations.
- `sklearn_decision_scores` preserve raw `decision_function(X)` values (lower = more anomalous).
- IMPORTANT: Anomaly scores measure statistical isolation in feature space. They are NOT
  calibrated fraud probabilities and must not be interpreted as proof of fraud.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

DEFAULT_ANOMALY_CONFIG: dict[str, Any] = {
    "n_estimators": 200,
    "max_samples": "auto",
    "contamination": 0.01,
    "max_features": 1.0,
    "bootstrap": False,
    "random_state": 42,
    "n_jobs": -1,
    "threshold_method": "contamination",
    "threshold_quantile": 0.99,
    "fixed_threshold": 0.0,
}

SCORE_DIRECTION_NOTE = (
    "Higher `anomaly_scores` and `normalized_scores` indicate greater statistical "
    "unusualness. Scores are unsupervised isolation metrics, NOT calibrated fraud probabilities."
)


@dataclass
class AnomalyDetectionArtifact:
    """Trained Isolation Forest bundle with training-derived thresholding metadata."""

    model: IsolationForest
    feature_names: list[str]
    threshold: float
    threshold_method: str
    train_score_min: float
    train_score_max: float
    config: dict[str, Any]
    score_direction: str = SCORE_DIRECTION_NOTE
    is_calibrated_probability: bool = False

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize non-estimator metadata for logging or contract inspection."""
        return {
            "feature_names": list(self.feature_names),
            "threshold": self.threshold,
            "threshold_method": self.threshold_method,
            "train_score_min": self.train_score_min,
            "train_score_max": self.train_score_max,
            "config": dict(self.config),
            "score_direction": self.score_direction,
            "is_calibrated_probability": self.is_calibrated_probability,
        }


@dataclass
class AnomalyDetectionResult:
    """Structured inference output from `detect_anomalies`."""

    anomaly_scores: np.ndarray
    normalized_scores: np.ndarray
    sklearn_decision_scores: np.ndarray
    is_anomaly: np.ndarray
    threshold: float
    threshold_method: str
    anomaly_rate: float
    score_direction: str = SCORE_DIRECTION_NOTE
    is_calibrated_probability: bool = False

    def to_dataframe(self) -> pd.DataFrame:
        """Convert per-row outputs into a tabular DataFrame for analysis or UI display."""
        return pd.DataFrame(
            {
                "anomaly_score": self.anomaly_scores,
                "normalized_anomaly_score": self.normalized_scores,
                "sklearn_decision_score": self.sklearn_decision_scores,
                "is_anomaly": self.is_anomaly.astype(int),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize result fields for cross-module contract handoff."""
        return {
            "anomaly_scores": self.anomaly_scores.tolist(),
            "normalized_scores": self.normalized_scores.tolist(),
            "sklearn_decision_scores": self.sklearn_decision_scores.tolist(),
            "is_anomaly": self.is_anomaly.tolist(),
            "threshold": self.threshold,
            "threshold_method": self.threshold_method,
            "anomaly_rate": self.anomaly_rate,
            "score_direction": self.score_direction,
            "is_calibrated_probability": self.is_calibrated_probability,
        }


@dataclass
class AnomalyEvaluationReport:
    """Experimental evaluation of unsupervised anomaly flags/scores against binary labels."""

    precision: float
    recall: float
    f1: float
    pr_auc: float | None
    roc_auc: float | None
    confusion_matrix: list[list[int]]
    threshold: float
    flagged_rate: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics as plain Python types."""
        return asdict(self)


def _validate_and_prepare_features(
    X: pd.DataFrame | np.ndarray,
    expected_features: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Validate tabular features and return a clean float64 NumPy array plus column names."""
    if isinstance(X, pd.DataFrame):
        if X.empty:
            raise ValueError("Input DataFrame 'X' must not be empty.")
        if expected_features is not None:
            missing = [col for col in expected_features if col not in X.columns]
            if missing:
                raise ValueError(f"Missing required feature columns: {missing}")
            X_ordered = X.loc[:, list(expected_features)]
        else:
            X_ordered = X

        non_numeric = [
            col
            for col in X_ordered.columns
            if not pd.api.types.is_numeric_dtype(X_ordered[col])
        ]
        if non_numeric:
            raise ValueError(
                f"Isolation Forest requires numeric features; found non-numeric columns: {non_numeric}"
            )
        feature_names = [str(col) for col in X_ordered.columns]
        array = X_ordered.to_numpy(dtype=np.float64)

    elif isinstance(X, np.ndarray):
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Input array 'X' must be a non-empty 2D numeric array.")
        try:
            array = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Input array 'X' must be a non-empty 2D numeric array."
            ) from exc
        if expected_features is not None and len(expected_features) != array.shape[1]:
            raise ValueError(
                f"Expected {len(expected_features)} features, received {array.shape[1]}."
            )
        feature_names = (
            list(expected_features)
            if expected_features is not None
            else [f"feature_{i}" for i in range(array.shape[1])]
        )
    else:
        raise TypeError(
            f"Expected a pandas DataFrame or numpy ndarray for 'X', got {type(X).__name__}."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Input features contain NaN or infinite values. Preprocess before scoring."
        )
    return array, feature_names


def _compute_inverted_scores(
    model: IsolationForest, X_array: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (inverted_anomaly_scores, raw_sklearn_decision_scores)."""
    sklearn_decision = model.decision_function(X_array)
    inverted_scores = -sklearn_decision
    return inverted_scores, sklearn_decision


def _normalize_scores(scores: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Scale inverted anomaly scores to [0.0, 1.0] using training bounds, clipped at inference."""
    span = max_val - min_val
    if span <= 1e-12:
        return np.zeros_like(scores, dtype=np.float64)
    scaled = (scores - min_val) / span
    return np.clip(scaled, 0.0, 1.0)
