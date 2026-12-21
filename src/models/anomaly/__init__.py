"""Public interface for FraudShield AI unsupervised anomaly detection."""

from src.models.anomaly.isolation_forest import (
    DEFAULT_ANOMALY_CONFIG,
    SCORE_DIRECTION_NOTE,
    AnomalyDetectionResult,
    AnomalyDetectorArtifact,
    AnomalyEvaluationReport,
    detect_anomalies,
    evaluate_anomaly_detector,
    train_anomaly_detector,
)

__all__ = [
    "DEFAULT_ANOMALY_CONFIG",
    "SCORE_DIRECTION_NOTE",
    "AnomalyDetectionResult",
    "AnomalyDetectorArtifact",
    "AnomalyEvaluationReport",
    "train_anomaly_detector",
    "detect_anomalies",
    "evaluate_anomaly_detector",
]