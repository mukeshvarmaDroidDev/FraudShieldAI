from __future__ import annotations

import numpy as np
import pandas as pd

from models.supervised.evaluate import evaluate_models
from models.supervised.predict import predict_transactions
from models.supervised.train import train_models


def test_supervised_end_to_end_sanity() -> None:
    rng = np.random.default_rng(123)
    X_train = pd.DataFrame(
        np.vstack([
            rng.normal(loc=[15.0, 1.0], scale=[2.0, 0.3], size=(20, 2)),
            rng.normal(loc=[95.0, 8.0], scale=[7.0, 1.0], size=(6, 2)),
        ]),
        columns=["amount", "velocity"],
    )
    y_train = pd.Series([0] * 20 + [1] * 6, name="is_fraud")

    X_eval = pd.DataFrame(
        [[14.0, 1.1], [92.0, 7.8]],
        columns=["amount", "velocity"],
    )
    y_eval = pd.Series([0, 1], name="is_fraud")

    models = train_models(X_train, y_train, config={"random_state": 42, "rf_n_estimators": 20})
    assert len(models) >= 1

    metrics = evaluate_models(models, X_eval, y_eval, threshold=0.5)
    assert isinstance(metrics, dict) and len(metrics) >= 1

    first_model = next(iter(models.values()))
    preds = predict_transactions(first_model, X_eval, threshold=0.5)
    assert len(preds) == len(X_eval)