from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Update 'models.supervised' to 'src.models.supervised' if your files are under src/
from models.supervised.train import train_models


@pytest.fixture()
def imbalanced_fraud_sample() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    legit = rng.normal(loc=[15.0, 1.0], scale=[3.0, 0.4], size=(16, 2))
    fraud = rng.normal(loc=[90.0, 7.5], scale=[10.0, 1.2], size=(4, 2))
    X = pd.DataFrame(np.vstack([legit, fraud]), columns=["amount", "tx_velocity"])
    y = pd.Series([0] * 16 + [1] * 4, name="is_fraud")
    return X, y


def test_train_models_returns_expected_estimators(
    imbalanced_fraud_sample: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = imbalanced_fraud_sample
    trained = train_models(X, y)

    assert isinstance(trained, dict)
    assert {"logistic_regression", "random_forest"}.issubset(trained.keys())
    for name, estimator in trained.items():
        assert hasattr(estimator, "predict_proba"), f"{name} missing predict_proba"


def test_train_models_is_deterministic_with_seed(
    imbalanced_fraud_sample: tuple[pd.DataFrame, pd.Series],
) -> None:
    X, y = imbalanced_fraud_sample
    run_one = train_models(X, y, config={"random_state": 42})
    run_two = train_models(X, y, config={"random_state": 42})

    proba_1 = run_one["random_forest"].predict_proba(X)[:, 1]
    proba_2 = run_two["random_forest"].predict_proba(X)[:, 1]
    np.testing.assert_allclose(proba_1, proba_2)


@pytest.mark.parametrize(
    ("X_bad", "y_bad"),
    [
        (None, np.array([0, 1])),
        (np.array([[1.0, 2.0]]), None),
        (np.empty((0, 2)), np.array([])),
        (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0])),
    ],
)
def test_train_models_rejects_invalid_inputs(
    X_bad: np.ndarray | None,
    y_bad: np.ndarray | None,
) -> None:
    with pytest.raises(ValueError):
        train_models(X_bad, y_bad)  # type: ignore[arg-type]