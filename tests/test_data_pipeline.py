import numpy as np
import pandas as pd
import pytest

from src.data import (
    load_transactions,
    preprocess_transactions,
    split_dataset,
    validate_transactions,
)


@pytest.fixture
def synthetic_transactions() -> pd.DataFrame:
    """Create a small imbalanced synthetic dataset matching the credit-card schema."""
    rng = np.random.default_rng(42)
    n_legit = 90
    n_fraud = 10
    total = n_legit + n_fraud

    df = pd.DataFrame(
        {
            "Time": np.linspace(0, 172800, total),
            "V1": rng.normal(0.0, 1.0, total),
            "V2": rng.normal(0.0, 1.0, total),
            "Amount": np.concatenate(
                [rng.exponential(50.0, n_legit), rng.exponential(250.0, n_fraud)]
            ),
            "Class": np.array([0] * n_legit + [1] * n_fraud),
        }
    )
    return df


def test_load_transactions_preserves_rows_and_raises_on_bad_paths(tmp_path):
    csv_path = tmp_path / "sample.csv"
    raw_df = pd.DataFrame(
        {"Time": [0.0, 10.0], "V1": [0.1, np.nan], "Amount": [25.0, 100.0], "Class": [0, 1]}
    )
    raw_df.to_csv(csv_path, index=False)

    loaded = load_transactions(csv_path)
    assert len(loaded) == 2
    assert list(loaded.columns) == ["Time", "V1", "Amount", "Class"]
    assert pd.isna(loaded.loc[1, "V1"])

    with pytest.raises(FileNotFoundError):
        load_transactions(tmp_path / "does_not_exist.csv")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("")
    with pytest.raises(pd.errors.EmptyDataError):
        load_transactions(empty_csv)


def test_validate_transactions_reports_issues_without_dropping_rows(synthetic_transactions):
    df = pd.concat([synthetic_transactions, synthetic_transactions.iloc[[0]]], ignore_index=True)
    df.loc[1, "V1"] = np.nan

    report = validate_transactions(
        df, required_columns=["Time", "V1", "V2", "Amount", "Class"]
    )
    assert report.is_valid is True
    assert report.row_count == len(df)
    assert report.duplicate_count == 1
    assert report.missing_counts["V1"] == 1
    assert report.class_counts == {"0": 91, "1": 10}
    assert any("duplicate" in w.lower() for w in report.warnings)
    assert any("missing" in w.lower() for w in report.warnings)


def test_validate_transactions_flags_invalid_data():
    empty_report = validate_transactions(pd.DataFrame())
    assert empty_report.is_valid is False

    inf_df = pd.DataFrame({"Amount": [10.0, np.inf], "Class": [0, 1]})
    inf_report = validate_transactions(inf_df)
    assert inf_report.is_valid is False
    assert any("infinite" in err.lower() for err in inf_report.errors)


def test_split_dataset_is_deterministic_and_stratified(synthetic_transactions):
    splits_a = split_dataset(synthetic_transactions, target_column="Class", random_state=42)
    splits_b = split_dataset(synthetic_transactions, target_column="Class", random_state=42)

    pd.testing.assert_frame_equal(splits_a.X_train, splits_b.X_train)
    pd.testing.assert_series_equal(splits_a.y_test, splits_b.y_test)

    assert len(splits_a.X_train) == 70
    assert len(splits_a.X_val) == 15
    assert len(splits_a.X_test) == 15
    assert "Class" not in splits_a.X_train.columns

    # Original 10% fraud rate is preserved across splits
    assert splits_a.y_train.sum() == 7
    assert splits_a.y_val.sum() + splits_a.y_test.sum() == 3


def test_preprocess_transactions_prevents_leakage_and_preserves_labels(synthetic_transactions):
    splits = split_dataset(synthetic_transactions, target_column="Class", random_state=42)

    with pytest.raises(ValueError):
        preprocess_transactions(splits.X_val, fit=False, transformer=None)

    X_train_proc, fitted_transformer = preprocess_transactions(splits.X_train, fit=True)
    X_val_proc, _ = preprocess_transactions(
        splits.X_val, fit=False, transformer=fitted_transformer
    )

    assert "Amount_log1p" in X_train_proc.columns
    assert "Time_sin" in X_train_proc.columns
    assert "Time_cos" in X_train_proc.columns
    assert list(X_train_proc.columns) == list(X_val_proc.columns)
    assert len(X_train_proc) == len(splits.X_train)

    # Confirm validation statistics did not alter the scaler learned on X_train
    extreme_val = splits.X_val.copy()
    extreme_val.iloc[0, extreme_val.columns.get_loc("Amount")] = 1_000_000.0
    X_val_extreme, _ = preprocess_transactions(
        extreme_val, fit=False, transformer=fitted_transformer
    )
    pd.testing.assert_series_equal(
        X_val_proc.iloc[1:]["Amount"], X_val_extreme.iloc[1:]["Amount"]
    )