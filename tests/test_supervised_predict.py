from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.supervised.predict import load_model, predict_transactions, save_model
from models.supervised.train import train_models


@pytest.fixture()
def fitted_predictor_fixture() -> tuple[object, pd.DataFrame]:
    rng = np.random.default_rng(42)
    legit_tr = rng.normal(loc=[12.0, 1.0], scale=[2.5, 0.4], size=(16, 2))
    fraud_tr = rng.normal(loc=[85.0, 7.0], scale=[8.0, 1.2], size=(4, 2))
    X_train = pd.DataFrame(np.vstack([legit_tr, fraud_tr]), columns=["amount", "velocity"])
    y_train = pd.Series([0] * 16 + [1] * 4, name="is_fraud")

    X_infer = pd.DataFrame(
        [[11.5, 1.0], [88.0, 7.2]],
        columns=["amount", "velocity"],
    )
    models = train_models(X_train, y_train, config={"random_state": 42, "rf_n_estimators": 25})
    return models["random_forest"], X_infer


def test_predict_transactions_schema_and_threshold(
    fitted_predictor_fixture: tuple[object, pd.DataFrame],
) -> None:
    model, X_infer = fitted_predictor_fixture
    preds = predict_transactions(model, X_infer, threshold=0.5)

    assert len(preds) == len(X_infer)
    assert list(preds.columns) == ["fraud_probability", "predicted_label"]
    assert preds["fraud_probability"].between(0.0, 1.0).all()
    assert set(preds["predicted_label"].unique()).issubset({0, 1})


def test_save_and_load_model_roundtrip(
    fitted_predictor_fixture: tuple[object, pd.DataFrame],
    tmp_path: Path,
) -> None:
    model, X_infer = fitted_predictor_fixture
    artifact_path = save_model(model, tmp_path / "supervised_rf.joblib")
    loaded = load_model(artifact_path)

    before = predict_transactions(model, X_infer, threshold=0.5)
    after = predict_transactions(loaded, X_infer, threshold=0.5)
    pd.testing.assert_frame_equal(before, after)


def test_load_model_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "does_not_exist.joblib")