"""Unit tests for FraudShield AI local explanations (SHAP + fallbacks) and risk scoring."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import src.explainability.local_explanations as le
from src.explainability import (
    Explanation,
    RiskAssessment,
    calculate_risk_score,
    explain_prediction,
)


def _make_supervised_data(n_rows: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    x_pos = rng.normal(0.0, 1.0, size=n_rows)
    x_neg = rng.normal(0.0, 1.0, size=n_rows)
    x_noise = rng.normal(0.0, 1.0, size=n_rows)
    logit = 2.5 * x_pos - 2.5 * x_neg + rng.normal(0.0, 0.3, size=n_rows)
    y = (logit > 0.0).astype(int)
    df = pd.DataFrame({"x_pos": x_pos, "x_neg": x_neg, "x_noise": x_noise})
    return df, y


def test_explain_prediction_logistic_shap_and_pipeline():
    df, y = _make_supervised_data()
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
    pipe.fit(df, y)

    exp = explain_prediction(pipe, df.iloc[0], background_data=df, top_k=2)
    assert isinstance(exp, Explanation)
    assert exp.is_causal is False
    assert exp.output_space == "log_odds"
    assert exp.predicted_fraud_probability is not None
    assert 0.0 <= exp.predicted_fraud_probability <= 1.0
    assert exp.method == "shap_linear"
    assert exp.used_shap is True
    assert exp.additivity_error is not None and exp.additivity_error < 1e-4
    assert len(exp.contributions) == 3
    assert len(exp.top_contributions(2)) == 2
    assert "not causal" in exp.summary.lower()
    assert exp.to_dict()["is_causal"] is False


def test_explain_prediction_random_forest_shap_tree_paths():
    df, y = _make_supervised_data()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=40, random_state=42)),
        ]
    )
    pipe.fit(df, y)

    # Interventional SHAP with background_data
    exp_bg = explain_prediction(pipe, df.iloc[[0]], background_data=df.iloc[:80])
    assert exp_bg.method == "shap_tree"
    assert exp_bg.used_shap is True
    assert exp_bg.output_space == "probability"
    assert exp_bg.is_causal is False
    assert exp_bg.additivity_error is not None and exp_bg.additivity_error < 1e-4

    # Tree-path-dependent SHAP without background_data
    exp_nobg = explain_prediction(pipe, df.iloc[0], background_data=None)
    assert exp_nobg.method == "shap_tree"
    assert exp_nobg.used_shap is True
    assert exp_nobg.output_space == "probability"


def test_explain_prediction_fallbacks_when_shap_unavailable(monkeypatch):
    df, y = _make_supervised_data()
    pipe_lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
    pipe_lr.fit(df, y)
    pipe_rf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=20, random_state=42)),
        ]
    )
    pipe_rf.fit(df, y)

    monkeypatch.setattr(le, "_try_import_shap", lambda: None)

    exp_lr_bg = explain_prediction(pipe_lr, df.iloc[0], background_data=df)
    assert exp_lr_bg.method == "linear_contribution_fallback"
    assert exp_lr_bg.used_shap is False
    assert exp_lr_bg.additivity_error is not None and exp_lr_bg.additivity_error < 1e-8
    assert any("not installed" in w for w in exp_lr_bg.warnings)

    exp_lr_nobg = explain_prediction(pipe_lr, df.iloc[0], background_data=None)
    assert exp_lr_nobg.method == "linear_contribution_fallback"
    assert any("zero baseline" in w for w in exp_lr_nobg.warnings)

    exp_rf_bg = explain_prediction(pipe_rf, df.iloc[0], background_data=df)
    assert exp_rf_bg.method == "feature_deviation_fallback"
    assert all(c.direction == "context_only" for c in exp_rf_bg.contributions)

    exp_rf_nobg = explain_prediction(pipe_rf, df.iloc[0], background_data=None)
    assert exp_rf_nobg.method == "unavailable_fallback"
    assert exp_rf_nobg.contributions == []


def test_explain_prediction_validation_and_column_alignment():
    df, y = _make_supervised_data()
    pipe_lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
    pipe_lr.fit(df, y)

    ref = explain_prediction(pipe_lr, df.iloc[0], background_data=df, use_shap=False)
    reordered = df.iloc[[0]][["x_noise", "x_neg", "x_pos"]]
    aligned = explain_prediction(pipe_lr, reordered, background_data=df, use_shap=False)
    assert math.isclose(
        aligned.predicted_fraud_probability, ref.predicted_fraud_probability, abs_tol=1e-12
    )

    with pytest.raises(ValueError, match="exactly 1"):
        explain_prediction(pipe_lr, df.iloc[:2], use_shap=False)

    with pytest.raises(ValueError, match="Missing required feature columns"):
        explain_prediction(pipe_lr, df.iloc[[0]][["x_pos"]], use_shap=False)

    nan_row = df.iloc[0].copy()
    nan_row.iloc[0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        explain_prediction(pipe_lr, nan_row, use_shap=False)


def test_calculate_risk_score_separates_signals_and_validates():
    combined = calculate_risk_score(0.8, anomaly_score=0.4)
    assert isinstance(combined, RiskAssessment)
    assert combined.fraud_probability == 0.8
    assert combined.anomaly_score == 0.4
    assert math.isclose(combined.combined_risk_score, 0.75 * 0.8 + 0.25 * 0.4)
    assert combined.combined_risk_score_100 == 70.0
    assert combined.risk_band == "HIGH"
    assert combined.is_illustrative is True
    assert combined.is_calibrated_probability is False
    assert combined.to_dict()["risk_band"] == "HIGH"

    prob_only = calculate_risk_score(0.2, anomaly_score=None)
    assert prob_only.anomaly_score is None
    assert prob_only.combined_risk_score == 0.2
    assert prob_only.weights_used == {"fraud_weight": 1.0, "anomaly_weight": 0.0}
    assert prob_only.risk_band == "LOW"

    custom = calculate_risk_score(
        0.9, anomaly_score=0.9, config={"fraud_weight": 0.6, "anomaly_weight": 0.4}
    )
    assert custom.risk_band == "CRITICAL"

    with pytest.raises(ValueError, match="0.0, 1.0"):
        calculate_risk_score(1.2, 0.2)
    with pytest.raises(ValueError, match="0.0, 1.0"):
        calculate_risk_score(0.5, -0.1)
    with pytest.raises(ValueError, match="equal 1.0"):
        calculate_risk_score(0.5, 0.5, config={"fraud_weight": 0.8, "anomaly_weight": 0.5})
    with pytest.raises(ValueError, match="low_max < medium_max < high_max"):
        calculate_risk_score(
            0.5, 0.5, config={"bands": {"low_max": 0.6, "medium_max": 0.5, "high_max": 0.8}}
        )
    with pytest.raises(TypeError, match="real number"):
        calculate_risk_score(True, 0.2)


def test_calculate_risk_score_accepts_numpy_float32_and_rejects_np_bool():
    assessment = calculate_risk_score(np.float32(0.8), anomaly_score=np.float32(0.4))
    assert math.isclose(assessment.combined_risk_score, 0.7, abs_tol=1e-6)
    assert assessment.risk_band == "HIGH"

    with pytest.raises(TypeError, match="real number"):
        calculate_risk_score(np.bool_(True), anomaly_score=0.2)
