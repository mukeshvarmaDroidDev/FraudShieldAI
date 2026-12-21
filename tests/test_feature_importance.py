"""Unit tests for FraudShield AI global feature importance utilities."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.explainability import (
    FeatureImportanceReport,
    compute_permutation_importance,
    extract_feature_importance,
)


def _make_supervised_data(n_rows: int = 240, seed: int = 42):
    rng = np.random.default_rng(seed)
    x_pos = rng.normal(0.0, 1.0, size=n_rows)
    x_neg = rng.normal(0.0, 1.0, size=n_rows)
    x_noise = rng.normal(0.0, 1.0, size=n_rows)
    logit = 2.5 * x_pos - 2.5 * x_neg + rng.normal(0.0, 0.3, size=n_rows)
    y = (logit > 0.0).astype(int)
    df = pd.DataFrame({"x_pos": x_pos, "x_neg": x_neg, "x_noise": x_noise})
    return df, y


def test_logistic_regression_coefficients_and_direction():
    df, y = _make_supervised_data()
    clf = LogisticRegression(random_state=42).fit(df, y)

    report = extract_feature_importance(clf)
    assert isinstance(report, FeatureImportanceReport)
    assert report.method == "linear_coefficient"
    assert report.is_causal is False

    by_name = {item.feature: item for item in report.items}
    assert by_name["x_pos"].signed_value > 0
    assert by_name["x_pos"].direction == "toward_fraud"
    assert by_name["x_neg"].signed_value < 0
    assert by_name["x_neg"].direction == "toward_legitimate"
    assert report.items[-1].feature == "x_noise"

    table = report.to_dataframe()
    assert list(table.columns) == ["feature", "importance", "signed_value", "std", "direction"]
    assert len(table) == 3
    assert report.to_dict()["method"] == "linear_coefficient"


def test_random_forest_pipeline_importance():
    df, y = _make_supervised_data()
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=60, random_state=42)),
        ]
    )
    pipe.fit(df, y)

    report = extract_feature_importance(pipe, top_k=2)
    assert report.method == "tree_impurity"
    assert len(report.items) == 2
    assert all(item.direction == "unsigned" for item in report.items)
    assert all(item.signed_value is None for item in report.items)
    assert {item.feature for item in report.items} == {"x_pos", "x_neg"}


def test_permutation_importance_imbalanced_and_single_class_error():
    rng = np.random.default_rng(7)
    n_normal, n_fraud = 200, 20
    normal = rng.normal(0.0, 1.0, size=(n_normal, 2))
    fraud = np.column_stack(
        [
            rng.normal(5.0, 0.5, size=n_fraud),
            rng.normal(0.0, 1.0, size=n_fraud),
        ]
    )
    X = pd.DataFrame(np.vstack([normal, fraud]), columns=["signal_amt", "noise_col"])
    y = np.array([0] * n_normal + [1] * n_fraud, dtype=int)

    clf = LogisticRegression(random_state=42).fit(X, y)
    report = compute_permutation_importance(clf, X, y, n_repeats=5, random_state=42)
    assert report.method == "permutation"
    assert report.scoring == "average_precision"
    assert report.is_causal is False
    assert report.items[0].feature == "signal_amt"
    assert report.items[0].importance > report.items[1].importance
    assert report.items[0].std is not None

    with pytest.raises(ValueError, match="fewer than 2 classes"):
        compute_permutation_importance(clf, X.iloc[:30], np.zeros(30, dtype=int))


def test_unsupported_model_and_mismatched_feature_names():
    class DummyModel:
        pass

    with pytest.raises(TypeError, match="does not expose"):
        extract_feature_importance(DummyModel())

    df, y = _make_supervised_data()
    clf = LogisticRegression(random_state=42).fit(df, y)
    with pytest.raises(ValueError, match="Expected 3 feature names"):
        extract_feature_importance(clf, feature_names=["only_one"])
