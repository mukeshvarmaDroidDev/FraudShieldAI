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
from typing import Any, Mapping, Sequence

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
    "threshold_method": "contamination",  # "contamination" | "quantile" | "fixed"
    "threshold_quantile": 0.99,
    "fixed_threshold": 0.0,
}

SCORE_DIRECTION_NOTE = (
    "Higher `anomaly_scores` and `normalized_scores` indicate greater statistical "
    "unusualness. Scores are unsupervised isolation metrics, NOT calibrated fraud probabilities."
)


@dataclass
class AnomalyDetectorArtifact:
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
    positive_label_rate: float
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
            raise ValueError("Input DataFrame `X` must not be empty.")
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
            raise ValueError("Input array `X` must be a non-empty 2D numeric array.")
        try:
            array = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Input array `X` must contain numeric values only.") from exc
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
        raise TypeError(f"Expected pandas.DataFrame or numpy.ndarray, got {type(X).__name__}.")

    if not np.all(np.isfinite(array)):
        raise ValueError("Input features contain NaN or infinite values. Preprocess before scoring.")

    return array, feature_names


def _compute_inverted_scores(model: IsolationForest, X_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def train_anomaly_detector(
    X_train: pd.DataFrame | np.ndarray,
    config: Mapping[str, Any] | None = None,
) -> AnomalyDetectorArtifact:
    """Train an unsupervised Isolation Forest detector on preprocessed numeric features.

    Args:
        X_train: Training feature matrix (labels are intentionally unused).
        config: Optional hyperparameters and thresholding settings overriding defaults.

    Returns:
        AnomalyDetectorArtifact containing the fitted estimator, training threshold,
        normalization bounds, and score direction documentation.
    """
    merged_config = dict(DEFAULT_ANOMALY_CONFIG)
    if config is not None:
        merged_config.update(dict(config))

    X_array, feature_names = _validate_and_prepare_features(X_train)

    threshold_method = str(merged_config["threshold_method"]).lower()
    if threshold_method not in {"contamination", "quantile", "fixed"}:
        raise ValueError(
            f"Unsupported threshold_method '{threshold_method}'. "
            "Choose from 'contamination', 'quantile', or 'fixed'."
        )

    model = IsolationForest(
        n_estimators=int(merged_config["n_estimators"]),
        max_samples=merged_config["max_samples"],
        contamination=merged_config["contamination"],
        max_features=merged_config["max_features"],
        bootstrap=bool(merged_config["bootstrap"]),
        random_state=merged_config["random_state"],
        n_jobs=merged_config["n_jobs"],
    )
    model.fit(X_array)

    train_inverted_scores, _ = _compute_inverted_scores(model, X_array)
    train_min = float(np.min(train_inverted_scores))
    train_max = float(np.max(train_inverted_scores))

    if threshold_method == "contamination":
        # decision_function(X) < 0 corresponds to -decision_function(X) > 0.0
        threshold = 0.0
    elif threshold_method == "quantile":
        q = float(merged_config["threshold_quantile"])
        if not 0.0 < q < 1.0:
            raise ValueError("`threshold_quantile` must lie strictly between 0.0 and 1.0.")
        threshold = float(np.quantile(train_inverted_scores, q))
    else:
        threshold = float(merged_config["fixed_threshold"])

    return AnomalyDetectorArtifact(
        model=model,
        feature_names=feature_names,
        threshold=threshold,
        threshold_method=threshold_method,
        train_score_min=train_min,
        train_score_max=train_max,
        config=merged_config,
    )


def detect_anomalies(
    detector: AnomalyDetectorArtifact,
    X: pd.DataFrame | np.ndarray,
) -> AnomalyDetectionResult:
    """Score transactions and flag statistical anomalies using a trained detector.

    Args:
        detector: Trained AnomalyDetectorArtifact returned by `train_anomaly_detector`.
        X: Feature matrix with the same feature schema used during training.

    Returns:
        AnomalyDetectionResult with inverted anomaly scores (higher = more anomalous),
        training-bounded normalized scores in [0, 1], raw scikit-learn decision scores,
        boolean anomaly flags, and threshold metadata.
    """
    if not isinstance(detector, AnomalyDetectorArtifact):
        raise TypeError("`detector` must be an AnomalyDetectorArtifact instance.")

    X_array, _ = _validate_and_prepare_features(X, expected_features=detector.feature_names)
    inverted_scores, sklearn_decision = _compute_inverted_scores(detector.model, X_array)
    normalized = _normalize_scores(
        inverted_scores,
        min_val=detector.train_score_min,
        max_val=detector.train_score_max,
    )
    is_anomaly = inverted_scores > detector.threshold
    anomaly_rate = float(np.mean(is_anomaly))

    return AnomalyDetectionResult(
        anomaly_scores=inverted_scores,
        normalized_scores=normalized,
        sklearn_decision_scores=sklearn_decision,
        is_anomaly=is_anomaly,
        threshold=detector.threshold,
        threshold_method=detector.threshold_method,
        anomaly_rate=anomaly_rate,
    )


def evaluate_anomaly_detector(
    detector: AnomalyDetectorArtifact,
    X_eval: pd.DataFrame | np.ndarray,
    y_eval: pd.Series | np.ndarray,
) -> AnomalyEvaluationReport:
    """Evaluate unsupervised anomaly detections against ground-truth fraud labels for analysis.

    Note: Because Isolation Forest is trained without labels, evaluation metrics measure
    alignment between statistical outliers and known fraud labels, not supervised calibration.
    """
    y_array = np.asarray(y_eval, dtype=int)
    if y_array.ndim != 1:
        raise ValueError("`y_eval` must be a 1D binary label sequence.")

    detection = detect_anomalies(detector, X_eval)
    if len(y_array) != len(detection.anomaly_scores):
        raise ValueError("`X_eval` and `y_eval` must have the same number of rows.")

    y_pred = detection.is_anomaly.astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_array,
        y_pred,
        average="binary",
        zero_division=0,
    )
    cm = confusion_matrix(y_array, y_pred, labels=[0, 1]).tolist()

    notes = [
        "Evaluation is experimental: Isolation Forest detects statistical rarity, not fraud intent.",
        "High false positives can occur on rare legitimate transactions; stealthy fraud may be missed.",
    ]

    unique_classes = np.unique(y_array)
    if len(unique_classes) < 2:
        pr_auc = None
        roc_auc = None
        notes.append("PR-AUC and ROC-AUC are undefined because `y_eval` contains fewer than 2 classes.")
    else:
        pr_auc = float(average_precision_score(y_array, detection.anomaly_scores))
        roc_auc = float(roc_auc_score(y_array, detection.anomaly_scores))

    return AnomalyEvaluationReport(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        confusion_matrix=cm,
        threshold=detection.threshold,
        flagged_rate=detection.anomaly_rate,
        positive_label_rate=float(np.mean(y_array == 1)),
        notes=notes,
    )
