from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplits:
    """Container for reproducible train, validation, and test splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_dataset(
    data: pd.DataFrame,
    target_column: str = "Class",
    random_state: int = 42,
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> DatasetSplits:
    """Split transaction data into stratified train, validation, and test sets.

    Parameters
    ----------
    data : pd.DataFrame
        Validated transaction dataset containing features and ``target_column``.
    target_column : str, default="Class"
        Name of the target label column used for stratification.
    random_state : int, default=42
        Random seed for deterministic, reproducible splits.
    split_ratios : tuple of (float, float, float), default=(0.70, 0.15, 0.15)
        Proportions for (train, validation, test); must sum to 1.0.

    Returns
    -------
    DatasetSplits
        Stratified feature matrices and target vectors for train, validation, and test.

    Raises
    ------
    TypeError
        If ``data`` is not a pandas DataFrame.
    ValueError
        If ``target_column`` is missing, contains NaNs, split ratios are invalid,
        or any class has too few samples for two-stage stratification.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected 'data' to be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")

    train_ratio, val_ratio, test_ratio = split_ratios
    if any(r <= 0 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("All split ratios (train, val, test) must be strictly positive.")

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.6f}."
        )

    y = data[target_column].copy()
    if y.isna().any():
        raise ValueError(
            f"Target column '{target_column}' contains missing values; cannot stratify."
        )

    class_counts = y.value_counts()
    if len(class_counts) < 2:
        raise ValueError(
            f"Target column '{target_column}' must have at least 2 classes for stratified splitting."
        )

    if (class_counts < 3).any():
        raise ValueError(
            "Each class must have at least 3 samples to populate train, validation, and test splits."
        )

    X = data.drop(columns=[target_column]).copy()

    # Step 1: Separate out the training set (e.g., 70%) from temporary holdout (30%)
    holdout_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=holdout_ratio,
        stratify=y,
        random_state=random_state,
    )

    # Step 2: Split the temporary holdout into validation (15%) and test (15%)
    relative_test_size = test_ratio / holdout_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state,
    )

    return DatasetSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )