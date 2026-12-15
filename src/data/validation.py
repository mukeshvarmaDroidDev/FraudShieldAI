from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    """Summary of schema, data-quality, imbalance, and outlier checks."""

    is_valid: bool
    row_count: int
    columns: List[str]
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing_counts: Dict[str, int] = field(default_factory=dict)
    duplicate_count: int = 0
    class_counts: Optional[Dict[str, int]] = None


def validate_transactions(
    data: pd.DataFrame,
    required_columns: Optional[List[str]] = None,
    target_column: str = "Class",
) -> ValidationReport:
    """Validate transaction data without dropping rows, altering labels, or removing outliers.

    Parameters
    ----------
    data : pd.DataFrame
        Transaction dataset to inspect.
    required_columns : list of str, optional
        Expected column names once verified for the active dataset.
    target_column : str, default="Class"
        Name of the target label column if present.

    Returns
    -------
    ValidationReport
        Structured report of validation errors, warnings, counts, and class distribution.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected 'data' to be a pandas DataFrame.")

    errors: List[str] = []
    warnings: List[str] = []
    row_count = int(len(data))
    columns = list(data.columns)

    if data.empty or row_count == 0:
        errors.append("Dataset contains zero rows.")

    if required_columns:
        missing_cols = [col for col in required_columns if col not in data.columns]
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")

    missing_series = data.isna().sum()
    missing_counts = {str(col): int(count) for col, count in missing_series.items()}
    total_missing = sum(missing_counts.values())
    if total_missing > 0:
        warnings.append(f"Found {total_missing} missing values across columns.")

    duplicate_count = int(data.duplicated().sum()) if row_count > 0 else 0
    if duplicate_count > 0:
        warnings.append(f"Found {duplicate_count} duplicate rows (kept intact).")

    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        series = data[col]
        if not series.dropna().empty and np.isinf(series.dropna().to_numpy()).any():
            errors.append(f"Column '{col}' contains infinite values.")

    class_counts: Optional[Dict[str, int]] = None
    if target_column in data.columns and row_count > 0:
        vc = data[target_column].value_counts(dropna=False)
        class_counts = {str(k): int(v) for k, v in vc.items()}
        if len(class_counts) < 2:
            warnings.append(
                f"Target column '{target_column}' has fewer than 2 distinct values: {class_counts}"
            )
        else:
            min_count = min(class_counts.values())
            max_count = max(class_counts.values())
            if max_count >= min_count * 10:
                warnings.append(
                    f"Severe class imbalance detected in '{target_column}': {class_counts}"
                )

    is_valid = len(errors) == 0
    return ValidationReport(
        is_valid=is_valid,
        row_count=row_count,
        columns=columns,
        errors=errors,
        warnings=warnings,
        missing_counts=missing_counts,
        duplicate_count=duplicate_count,
        class_counts=class_counts,
    )
