from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Update import path if your files are under src.models.supervised or spelled evalute
from models.supervised.evaluate import evaluate_models
from models.supervised.train import train_models


@pytest.fixture()
def sample_eval_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    legit_tr = rng.normal(loc=[12.0, 1.0], scale=[2.5, 0.4], size=(16, 2))
    fraud_tr = rng.normal(loc=[85.0, 7.0], scale=[8.0, 1.2], size=(4, 2))
    X_train = pd.DataFrame(np.vstack([legit_tr, fraud_tr]), columns=["amount", "velocity"])
    y_train = pd.Series([0] * 16 + [1] * 4, name="is_fraud")

    legit_ev = rng.normal(loc=[12.0, 1.0], scale=[2.5, 0.4], size=(6, 2))
    fraud_ev = rng.normal(loc=[85.0, 7.0], scale=[8.0, 1.2], size=(3, 2))
    X_eval = pd.DataFrame(np.vstack([legit_ev, fraud_ev]), columns=["amount", "velocity"])
    y_eval = pd.Series([0] * 6 + [1] * 3, name="is_fraud")
    return X_train, y_train, X_eval, y_eval


def test_evaluate_models_metrics_and_confusion_matrix(
    sample_eval_split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    X_train, y_train, X_eval, y_eval = sample_eval_split
    models = train_models(X_train, y_train, config={"random_state": 42, "rf_n_estimators": 25})
    report = evaluate_models(models, X_eval, y_eval, threshold=0.5)

    assert set(report.keys()) == {"logistic_regression", "random_forest"}
    for metrics in report.values():
        for key in ("precision", "recall", "f1", "pr_auc", "roc_auc"):
            assert key in metrics
            if metrics[key] is not None:
                assert 0.0 <= metrics[key] <= 1.0
        cm = np.asarray(metrics["confusion_matrix"])
        assert cm.shape == (2, 2)
        assert int(cm.sum()) == len(y_eval)


def test_evaluate_models_threshold_changes_predictions(
    sample_eval_split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    X_train, y_train, X_eval, y_eval = sample_eval_split
    models = train_models(X_train, y_train, config={"random_state": 42, "rf_n_estimators": 25})

    low_thresh = evaluate_models(models, X_eval, y_eval, threshold=0.1)["logistic_regression"]
    high_thresh = evaluate_models(models, X_eval, y_eval, threshold=0.9)["logistic_regression"]

    assert low_thresh["recall"] >= high_thresh["recall"]


def test_evaluate_models_invalid_threshold_raises(
    sample_eval_split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    X_train, y_train, X_eval, y_eval = sample_eval_split
    models = train_models(X_train, y_train, config={"random_state": 42, "rf_n_estimators": 10})

    with pytest.raises(ValueError):
        evaluate_models(models, X_eval, y_eval, threshold=1.5)