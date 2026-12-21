"""Unit tests for FraudShield AI Isolation Forest anomaly detection module."""

import numpy as np
import pandas as pd
import pytest

from src.models.anomaly import (
    AnomalyDetectionResult,
    AnomalyDetectorArtifact,
    detect_anomalies,
    evaluate_anomaly_detector,
    train_anomaly_detector,
)


def _make_synthetic_transactions(n_normal: int = 300, n_outliers: int = 6, seed: int = 42):
    rng = np.random.default_rng(seed)
    normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 4))
    outliers = rng.normal(loc=8.0, scale=0.5, size=(n_outliers, 4))
    X = np.vstack([normal, outliers])
    y = np.array([0] * n_normal + [1] * n_outliers, dtype=int)
    df = pd.DataFrame(X, columns=["V1", "V2", "V3", "Amount_scaled"])
    return df, y


def test_train_and_detect_score_direction():
    df, y = _make_synthetic_transactions()
    detector = train_anomaly_detector(df, config={"contamination": 0.03, "random_state": 42})

    assert isinstance(detector, AnomalyDetectorArtifact)
    assert detector.is_calibrated_probability is False
    assert detector.feature_names == ["V1", "V2", "V3", "Amount_scaled"]

    result = detect_anomalies(detector, df)
    assert isinstance(result, AnomalyDetectionResult)
    assert result.is_calibrated_probability is False
    assert result.anomaly_scores.shape == (len(df),)
    assert np.all((result.normalized_scores >= 0.0) & (result.normalized_scores <= 1.0))

    # Higher anomaly_score = more anomalous (opposite sign of sklearn decision_function)
    assert np.allclose(result.anomaly_scores, -result.sklearn_decision_scores)
    mean_normal_score = float(np.mean(result.anomaly_scores[y == 0]))
    mean_outlier_score = float(np.mean(result.anomaly_scores[y == 1]))
    assert mean_outlier_score > mean_normal_score

    # Outliers should be flagged as anomalies
    assert result.is_anomaly[y == 1].all()


def test_quantile_threshold_uses_training_distribution():
    df, _ = _make_synthetic_transactions()
    detector = train_anomaly_detector(
        df,
        config={"threshold_method": "quantile", "threshold_quantile": 0.95, "random_state": 42},
    )
    assert detector.threshold_method == "quantile"
    result = detect_anomalies(detector, df)
    # Roughly 5% of training rows should exceed the 95th percentile threshold
    assert 0.03 <= result.anomaly_rate <= 0.08


def test_input_validation_errors():
    df, _ = _make_synthetic_transactions()
    detector = train_anomaly_detector(df)

    # Missing feature column
    with pytest.raises(ValueError, match="Missing required feature columns"):
        detect_anomalies(detector, df[["V1", "V2"]])

    # Non-numeric column
    bad_df = df.copy()
    bad_df["merchant"] = "store_a"
    with pytest.raises(ValueError, match="non-numeric"):
        train_anomaly_detector(bad_df)

    # NaN values
    nan_df = df.copy()
    nan_df.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        detect_anomalies(detector, nan_df)


def test_evaluate_anomaly_detector_and_single_class_edge_case():
    df, y = _make_synthetic_transactions()
    detector = train_anomaly_detector(df, config={"contamination": 0.03, "random_state": 42})

    report = evaluate_anomaly_detector(detector, df, y)
    assert report.recall >= 0.8
    assert report.pr_auc is not None and report.pr_auc > 0.8
    assert report.roc_auc is not None and report.roc_auc > 0.9
    assert len(report.confusion_matrix) == 2

    # Single-class edge case should handle undefined AUC safely
    single_class_report = evaluate_anomaly_detector(detector, df.iloc[:50], np.zeros(50, dtype=int))
    assert single_class_report.pr_auc is None
    assert single_class_report.roc_auc is None
    assert any("undefined" in note.lower() for note in single_class_report.notes)