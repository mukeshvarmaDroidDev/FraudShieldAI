"""Global feature importance utilities for FraudShield AI.

Important limitations:
- Feature importance reflects statistical reliance by a trained model on a given
  dataset, NOT causal relationships.
- Linear coefficients are directly comparable only when features share a similar scale.
- Tree impurity importances (`feature_importances_`) are unsigned and can favor
  continuous or high-cardinality features.
- Permutation importance can split credit between strongly correlated features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

DEFAULT_LIMITATIONS: list[str] = [
    "Importance describes model reliance in this dataset, not causal reasons for fraud.",
    "Anonymized features (e.g., PCA components) do not map directly to business concepts.",
]


@dataclass
class FeatureImportanceItem:
    """Importance entry for a single model input feature."""

    feature: str
    importance: float
    signed_value: float | None = None
    std: float | None = None
    direction: str = "unsigned"  # "toward_fraud" | "toward_legitimate" | "neutral" | "unsigned"


@dataclass
class FeatureImportanceReport:
    """Structured global feature importance output for downstream charts and reporting."""

    method: str  # "linear_coefficient" | "tree_impurity" | "permutation"
    items: list[FeatureImportanceItem]
    scoring: str | None = None
    is_causal: bool = False
    limitations: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert ranked feature importances to a DataFrame for plotting or inspection."""
        columns = ["feature", "importance", "signed_value", "std", "direction"]
        if not self.items:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([asdict(item) for item in self.items], columns=columns)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report fields as plain Python types for contract handoff."""
        return {
            "method": self.method,
            "scoring": self.scoring,
            "is_causal": self.is_causal,
            "limitations": list(self.limitations),
            "items": [asdict(item) for item in self.items],
        }


def _unwrap_estimator_and_names(
    model: Any,
    feature_names: Sequence[str] | None,
) -> tuple[Any, list[str] | None]:
    """Extract the final estimator and resolve post-transform feature names if pipelined."""
    if isinstance(model, Pipeline):
        if not model.steps:
            raise ValueError("Pipeline contains no steps.")
        estimator = model.steps[-1][1]
        base_names: list[str] | None
        if feature_names is not None:
            base_names = [str(name) for name in feature_names]
        elif hasattr(model, "feature_names_in_"):
            base_names = [str(name) for name in model.feature_names_in_]
        elif hasattr(estimator, "feature_names_in_"):
            base_names = [str(name) for name in estimator.feature_names_in_]
        else:
            base_names = None

        if len(model.steps) > 1:
            try:
                if base_names is not None:
                    resolved = model[:-1].get_feature_names_out(base_names)
                else:
                    resolved = model[:-1].get_feature_names_out()
                return estimator, [str(name) for name in resolved]
            except (AttributeError, NotFittedError, ValueError, TypeError):
                return estimator, base_names
        return estimator, base_names

    if feature_names is not None:
        return model, [str(name) for name in feature_names]
    if hasattr(model, "feature_names_in_"):
        return model, [str(name) for name in model.feature_names_in_]
    return model, None


def _finalize_feature_names(resolved: list[str] | None, n_features: int) -> list[str]:
    """Validate resolved feature names length or generate deterministic fallback names."""
    if resolved is None:
        return [f"feature_{i}" for i in range(n_features)]
    if len(resolved) != n_features:
        raise ValueError(
            f"Expected {n_features} feature names to match model outputs, got {len(resolved)}."
        )
    return list(resolved)


def extract_feature_importance(
    model: Any,
    feature_names: Sequence[str] | None = None,
    top_k: int | None = None,
) -> FeatureImportanceReport:
    """Extract intrinsic global feature importance from a linear or tree-based classifier.

    Supports Logistic Regression (`coef_`), Random Forest / XGBoost (`feature_importances_`),
    and scikit-learn `Pipeline` objects wrapping them.
    """
    if top_k is not None and top_k <= 0:
        raise ValueError("`top_k` must be a positive integer or None.")

    estimator, resolved_names = _unwrap_estimator_and_names(model, feature_names)

    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=np.float64)
        if coef.ndim == 2 and coef.shape[0] == 1:
            signed = coef[0]
        elif coef.ndim == 1:
            signed = coef
        else:
            raise ValueError(
                f"Expected binary linear model coef_ with 1 target row, got shape {coef.shape}."
            )
        names = _finalize_feature_names(resolved_names, len(signed))
        items: list[FeatureImportanceItem] = []
        for name, raw_val in zip(names, signed):
            val = float(raw_val)
            if val > 0.0:
                direction = "toward_fraud"
            elif val < 0.0:
                direction = "toward_legitimate"
            else:
                direction = "neutral"
            items.append(
                FeatureImportanceItem(
                    feature=name,
                    importance=abs(val),
                    signed_value=val,
                    std=None,
                    direction=direction,
                )
            )
        items.sort(key=lambda item: item.importance, reverse=True)
        if top_k is not None:
            items = items[:top_k]
        return FeatureImportanceReport(
            method="linear_coefficient",
            items=items,
            scoring=None,
            limitations=DEFAULT_LIMITATIONS
            + [
                "Raw linear coefficients are comparable only when input features share a similar scale."
            ],
        )

    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=np.float64)
        if raw_imp.ndim != 1:
            raise ValueError(
                f"Expected 1D feature_importances_, got shape {raw_imp.shape}."
            )
        names = _finalize_feature_names(resolved_names, len(raw_imp))
        items = [
            FeatureImportanceItem(
                feature=name,
                importance=float(val),
                signed_value=None,
                std=None,
                direction="unsigned",
            )
            for name, val in zip(names, raw_imp)
        ]
        items.sort(key=lambda item: item.importance, reverse=True)
        if top_k is not None:
            items = items[:top_k]
        return FeatureImportanceReport(
            method="tree_impurity",
            items=items,
            scoring=None,
            limitations=DEFAULT_LIMITATIONS
            + [
                "Tree impurity importances are unsigned and do not show whether higher values increase fraud risk.",
                "Impurity-based metrics are computed on training splits and can over-weight continuous features.",
            ],
        )

    raise TypeError(
        f"Model of type '{type(estimator).__name__}' does not expose `coef_` or "
        "`feature_importances_`. Use `compute_permutation_importance` instead."
    )


def compute_permutation_importance(
    model: Any,
    X_eval: pd.DataFrame | np.ndarray,
    y_eval: pd.Series | np.ndarray,
    feature_names: Sequence[str] | None = None,
    scoring: str = "average_precision",
    n_repeats: int = 5,
    random_state: int = 42,
    top_k: int | None = None,
    n_jobs: int = 1,
) -> FeatureImportanceReport:
    """Compute model-agnostic permutation importance on a held-out evaluation split.

    Defaults to `average_precision` (PR-AUC) because accuracy is misleading on heavily
    imbalanced fraud datasets.
    """
    if top_k is not None and top_k <= 0:
        raise ValueError("`top_k` must be a positive integer or None.")
    if n_repeats <= 0:
        raise ValueError("`n_repeats` must be a positive integer.")

    if isinstance(X_eval, pd.DataFrame):
        if X_eval.empty:
            raise ValueError("`X_eval` must not be empty.")
        n_rows, n_cols = X_eval.shape
        resolved_names = (
            [str(name) for name in feature_names]
            if feature_names is not None
            else [str(col) for col in X_eval.columns]
        )
    elif isinstance(X_eval, np.ndarray):
        if X_eval.ndim != 2 or X_eval.shape[0] == 0 or X_eval.shape[1] == 0:
            raise ValueError("`X_eval` must be a non-empty 2D numeric array.")
        n_rows, n_cols = X_eval.shape
        resolved_names = [str(name) for name in feature_names] if feature_names is not None else None
    else:
        raise TypeError(f"Expected pandas.DataFrame or numpy.ndarray, got {type(X_eval).__name__}.")

    y_array = np.asarray(y_eval, dtype=int)
    if y_array.ndim != 1 or len(y_array) != n_rows:
        raise ValueError("`y_eval` must be a 1D label array matching the row count of `X_eval`.")

    if scoring in {"average_precision", "roc_auc"} and len(np.unique(y_array)) < 2:
        raise ValueError(
            f"Scoring '{scoring}' is undefined because `y_eval` contains fewer than 2 classes."
        )

    names = _finalize_feature_names(resolved_names, n_cols)
    perm = permutation_importance(
        model,
        X_eval,
        y_array,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    items = [
        FeatureImportanceItem(
            feature=name,
            importance=float(mean_val),
            signed_value=None,
            std=float(std_val),
            direction="unsigned",
        )
        for name, mean_val, std_val in zip(names, perm.importances_mean, perm.importances_std)
    ]
    items.sort(key=lambda item: item.importance, reverse=True)
    if top_k is not None:
        items = items[:top_k]

    return FeatureImportanceReport(
        method="permutation",
        items=items,
        scoring=scoring,
        limitations=DEFAULT_LIMITATIONS
        + [
            "Permutation importance can underestimate correlated features that substitute for each other.",
            "Values reflect average score drop after shuffling; negative values indicate noise on small splits.",
        ],
    )
