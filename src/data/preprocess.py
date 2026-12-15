from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create justified domain features without dropping rows or mutating labels."""
    engineered = df.copy()

    # Log1p stabilizes right-skewed transaction amounts while keeping zero amounts valid
    if "Amount" in engineered.columns:
        amount_non_negative = engineered["Amount"].clip(lower=0)
        engineered["Amount_log1p"] = np.log1p(amount_non_negative)

    # Convert relative elapsed seconds into cyclic 24-hour time-of-day signals
    if "Time" in engineered.columns:
        seconds_in_day = 24 * 60 * 60
        angle = 2.0 * np.pi * (engineered["Time"] % seconds_in_day) / seconds_in_day
        engineered["Time_sin"] = np.sin(angle)
        engineered["Time_cos"] = np.cos(angle)

    return engineered


def preprocess_transactions(
    data: pd.DataFrame,
    fit: bool = False,
    transformer: Optional[ColumnTransformer] = None,
    target_column: str = "Class",
) -> Tuple[pd.DataFrame, ColumnTransformer]:
    """Preprocess transaction features without data leakage or silent row drops.

    Parameters
    ----------
    data : pd.DataFrame
        Feature DataFrame (e.g., ``X_train``) or full DataFrame including ``target_column``.
    fit : bool, default=False
        If True, fit a new preprocessing transformer on ``data`` (use for training data only).
        If False, apply an existing fitted ``transformer`` (use for validation/test/inference).
    transformer : ColumnTransformer, optional
        Previously fitted transformer required when ``fit=False``.
    target_column : str, default="Class"
        Target label column name; if present in ``data``, it is preserved untouched.

    Returns
    -------
    tuple of (pd.DataFrame, ColumnTransformer)
        Transformed feature DataFrame (with ``target_column`` reattached if it was present)
        and the fitted ``ColumnTransformer``.

    Raises
    ------
    TypeError
        If ``data`` is not a pandas DataFrame.
    ValueError
        If ``data`` is empty, ``fit=False`` without a fitted ``transformer``,
        or no numeric feature columns are available.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected 'data' to be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")

    has_target = target_column in data.columns
    if has_target:
        target_series = data[target_column].copy()
        feature_df = data.drop(columns=[target_column]).copy()
    else:
        target_series = None
        feature_df = data.copy()

    feature_df = _engineer_features(feature_df)

    numeric_columns: List[str] = list(
        feature_df.select_dtypes(include=[np.number]).columns
    )
    if not numeric_columns:
        raise ValueError("No numeric feature columns found for preprocessing.")

    if fit:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        )
        fitted_transformer = ColumnTransformer(
            transformers=[("num", numeric_pipeline, numeric_columns)],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        fitted_transformer.set_output(transform="pandas")
        transformed_features = fitted_transformer.fit_transform(feature_df)
    else:
        if transformer is None:
            raise ValueError(
                "A fitted 'transformer' must be provided when fit=False to prevent data leakage."
            )
        fitted_transformer = transformer
        fitted_transformer.set_output(transform="pandas")
        transformed_features = fitted_transformer.transform(feature_df)

    transformed_features.index = data.index

    if has_target and target_series is not None:
        transformed_features[target_column] = target_series

    return transformed_features, fitted_transformer