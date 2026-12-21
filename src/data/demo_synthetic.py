"""Run a deterministic synthetic end-to-end check for the FraudShield AI data pipeline."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data import (
    preprocess_transactions,
    split_dataset,
    validate_transactions,
)


def build_synthetic_dataset(seed: int = 42, n_legit: int = 90, n_fraud: int = 10) -> pd.DataFrame:
    """Create a small imbalanced synthetic dataset matching the proposed schema."""
    rng = np.random.default_rng(seed)
    total = n_legit + n_fraud

    return pd.DataFrame(
        {
            "Time": np.linspace(0.0, 172800.0, total),
            "V1": rng.normal(0.0, 1.0, total),
            "V2": rng.normal(0.0, 1.0, total),
            "Amount": np.concatenate(
                [rng.exponential(50.0, n_legit), rng.exponential(250.0, n_fraud)]
            ),
            "Class": np.array([0] * n_legit + [1] * n_fraud),
        }
    )


def run_synthetic_demo(required_columns: Optional[List[str]] = None) -> Dict[str, object]:
    """Execute validation, stratified splitting, and leak-free preprocessing."""
    if required_columns is None:
        required_columns = ["Time", "V1", "V2", "Amount", "Class"]

    df = build_synthetic_dataset()
    report = validate_transactions(df, required_columns=required_columns, target_column="Class")
    if not report.is_valid:
        raise ValueError(f"Synthetic dataset failed validation: {report.errors}")

    splits = split_dataset(df, target_column="Class", random_state=42)

    X_train_proc, fitted_transformer = preprocess_transactions(splits.X_train, fit=True)
    X_val_proc, _ = preprocess_transactions(
        splits.X_val, fit=False, transformer=fitted_transformer
    )
    X_test_proc, _ = preprocess_transactions(
        splits.X_test, fit=False, transformer=fitted_transformer
    )

    summary = {
        "rows": report.row_count,
        "warnings": report.warnings,
        "class_counts": report.class_counts,
        "shapes": {
            "X_train": X_train_proc.shape,
            "X_val": X_val_proc.shape,
            "X_test": X_test_proc.shape,
        },
        "fraud_counts": {
            "y_train": int(splits.y_train.sum()),
            "y_val": int(splits.y_val.sum()),
            "y_test": int(splits.y_test.sum()),
        },
        "columns": list(X_train_proc.columns),
    }
    return summary


if __name__ == "__main__":
    result = run_synthetic_demo()
    for key, value in result.items():
        print(f"{key}: {value}")