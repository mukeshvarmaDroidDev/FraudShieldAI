"""Read-only exploratory data analysis helpers for FraudShield AI."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

def summarize_transactions(
        data: pd.DataFrame,
        target_column: str = "Class",
        amount_column: str = "Amount",
) -> Dict[str, Any]:
    """Compute non-mutating EDA metrics for imbalance, missingness, and skew."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected 'data' to be a pandas DataFrame.")

    summary: Dict[str, Any] = {
        "rows": int(len(data)),
        "columns": int(data.shape[1]),
        "duplicate_rows": int(data.duplicated().sum()) if len(data) > 0 else 0,
        "missing_by_column": {
            str(col): int(count) for col, count in data.isna().sum().items() if count > 0
        },
    }

    if target_column in data.columns and len(data) >0:
        counts = data[target_column].value_counts(dropna=False)
        summary["class_counts"] = {str(k): int(v) for k, v in counts.items()}
        summary["class_proportions"] = {
            str(k): float(v / len(data)) for k, v in counts.items()
        }
    if amount_column in data.columns and len(data) > 0:
        series = pd.to_numeric(data[amount_column], errors="coerce").dropna()
        if not series.empty:
            q25, q50, q75 = np.percentile(series.to_numpy(), [25, 50, 75])
            summary["amount_summary"] = {
                "min": float(series.min()),
                "q25": float(q25),
                "median": float(q50),
                "q75": float(q75),
                "iqr": float(q75 - q25),
                "max": float(series.max()),
            }
    return summary

