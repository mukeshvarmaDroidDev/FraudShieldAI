"""Local prediction explanations (optional SHAP + transparent fallbacks) for FraudShield AI.

Important limitations:
- Explanations describe how a trained model produced its score for a single transaction.
  They do NOT establish causal reasons for fraud.
- Output spaces differ by explainer: LinearExplainer and linear fallbacks operate in
  log-odds space, whereas scikit-learn RandomForest TreeExplainer raw output operates
  in probability space. Always check `output_space` before interpreting magnitudes.
- Unsupervised anomaly scores are separate signals and are NOT explained here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.explainability.feature_importance import (
    DEFAULT_LIMITATIONS,
    _finalize_feature_names,
    _unwrap_estimator_and_names,
)

LOCAL_EXPLANATION_LIMITATIONS: list[str] = DEFAULT_LIMITATIONS + [
    "SHAP and fallback attributions are sensitive to the chosen background_data sample.",
    "Check `output_space` (`probability` vs `log_odds`) before interpreting contribution sizes.",
    "Correlated features can share attribution credit arbitrarily under independence assumptions.",
]


@dataclass
class FeatureContribution:
    """Single-feature local attribution or context entry for one transaction."""

    feature: str
    value: float
    contribution: float
    abs_contribution: float
    direction: str  # "toward_fraud" | "toward_legitimate" | "neutral" | "context_only"


@dataclass
class Explanation:
    """Structured local explanation output from `explain_prediction`."""

    method: str
    output_space: str
    predicted_fraud_probability: float | None
    base_value: float | None
    predicted_output_in_space: float | None
    additivity_error: float | None
    contributions: list[FeatureContribution]
    summary: str
    used_shap: bool
    is_causal: bool = False
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def top_contributions(self, top_k: int = 5) -> list[FeatureContribution]:
        """Return the top `top_k` contributions sorted by absolute magnitude."""
        if top_k <= 0:
            raise ValueError("`top_k` must be a positive integer.")
        return self.contributions[:top_k]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert per-feature contributions into a DataFrame for plotting or tables."""
        columns = ["feature", "value", "contribution", "abs_contribution", "direction"]
        if not self.contributions:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([asdict(item) for item in self.contributions], columns=columns)

    def to_dict(self) -> dict[str, Any]:
        """Serialize explanation fields as plain Python types for contract handoff."""
        return {
            "method": self.method,
            "output_space": self.output_space,
            "predicted_fraud_probability": self.predicted_fraud_probability,
            "base_value": self.base_value,
            "predicted_output_in_space": self.predicted_output_in_space,
            "additivity_error": self.additivity_error,
            "contributions": [asdict(item) for item in self.contributions],
            "summary": self.summary,
            "used_shap": self.used_shap,
            "is_causal": self.is_causal,
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
        }


def _try_import_shap() -> Any | None:
    """Import optional `shap` dependency cleanly; return None if unavailable."""
    try:
        import shap  # type: ignore[import-not-found]
    except Exception:
        return None
    return shap


def _coerce_numeric_dataframe(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Ensure every DataFrame column is numeric and finite."""
    try:
        numeric_df = df.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{name}` must contain numeric values only.") from exc
    if not np.all(np.isfinite(numeric_df.to_numpy(dtype=np.float64))):
        raise ValueError(f"`{name}` contains NaN or infinite values.")
    return numeric_df


def _prepare_row_input(
    row: pd.Series | pd.DataFrame | np.ndarray,
    feature_names: Sequence[str] | None,
) -> tuple[pd.DataFrame | np.ndarray, list[str] | None]:
    """Validate and normalize a single transaction row into a 1-row 2D structure."""
    if isinstance(row, pd.Series):
        if row.empty:
            raise ValueError("`row` Series must not be empty.")
        row_df = row.to_frame().T
        if feature_names is not None:
            names = [str(name) for name in feature_names]
            missing = [col for col in names if col not in row_df.columns]
            if missing:
                raise ValueError(f"Missing required feature columns in `row`: {missing}")
            row_df = row_df.loc[:, names]
        numeric_df = _coerce_numeric_dataframe(row_df, name="row")
        return numeric_df, [str(col) for col in numeric_df.columns]

    if isinstance(row, pd.DataFrame):
        if len(row) != 1 or row.shape[1] == 0:
            raise ValueError("`row` DataFrame must contain exactly 1 non-empty row.")
        row_df = row.copy()
        if feature_names is not None:
            names = [str(name) for name in feature_names]
            missing = [col for col in names if col not in row_df.columns]
            if missing:
                raise ValueError(f"Missing required feature columns in `row`: {missing}")
            row_df = row_df.loc[:, names]
        numeric_df = _coerce_numeric_dataframe(row_df, name="row")
        return numeric_df, [str(col) for col in numeric_df.columns]

    if isinstance(row, np.ndarray):
        arr = np.asarray(row, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size == 0:
                raise ValueError("`row` array must not be empty.")
            arr = arr.reshape(1, -1)
        elif arr.ndim == 2:
            if arr.shape[0] != 1 or arr.shape[1] == 0:
                raise ValueError("2D `row` array must have shape (1, n_features).")
        else:
            raise ValueError("`row` array must be 1D or 2D.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("`row` contains NaN or infinite values.")
        names = [str(name) for name in feature_names] if feature_names is not None else None
        return arr, names

    raise TypeError(
        f"Expected pandas.Series, pandas.DataFrame, or numpy.ndarray for `row`, got {type(row).__name__}."
    )


def _prepare_background_input(
    background_data: pd.DataFrame | np.ndarray,
    expected_columns: list[str] | None,
    max_samples: int,
    random_state: int,
) -> pd.DataFrame | np.ndarray:
    """Validate and deterministically subsample optional background_data."""
    if max_samples <= 0:
        raise ValueError("`max_background_samples` must be a positive integer.")

    if isinstance(background_data, pd.DataFrame):
        if background_data.empty or background_data.shape[1] == 0:
            raise ValueError("`background_data` DataFrame must not be empty.")
        bg_df = background_data.copy()
        if expected_columns is not None and all(col in bg_df.columns for col in expected_columns):
            bg_df = bg_df.loc[:, expected_columns]
        bg_df = _coerce_numeric_dataframe(bg_df, name="background_data")
        if len(bg_df) > max_samples:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(len(bg_df), size=max_samples, replace=False)
            bg_df = bg_df.iloc[idx].reset_index(drop=True)
        return bg_df

    if isinstance(background_data, np.ndarray):
        arr = np.asarray(background_data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("`background_data` array must be a non-empty 2D numeric array.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("`background_data` contains NaN or infinite values.")
        if len(arr) > max_samples:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(len(arr), size=max_samples, replace=False)
            arr = arr[idx]
        return arr

    raise TypeError(
        "Expected pandas.DataFrame or numpy.ndarray for `background_data`, "
        f"got {type(background_data).__name__}."
    )


def _to_dense_float_array(data: Any) -> np.ndarray:
    """Convert dense/sparse array-like or DataFrame output to a 2D float64 NumPy array."""
    if hasattr(data, "toarray"):
        data = data.toarray()
    elif isinstance(data, pd.DataFrame):
        data = data.to_numpy(dtype=np.float64)
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _transform_for_estimator(
    model: Any,
    row_input: pd.DataFrame | np.ndarray,
    bg_input: pd.DataFrame | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Apply Pipeline preprocessing steps if present; return arrays for the final estimator."""
    if isinstance(model, Pipeline) and len(model.steps) > 1:
        preprocessor = model[:-1]
        X_row = _to_dense_float_array(preprocessor.transform(row_input))
        X_bg = _to_dense_float_array(preprocessor.transform(bg_input)) if bg_input is not None else None
        return X_row, X_bg, True
    X_row = _to_dense_float_array(row_input)
    X_bg = _to_dense_float_array(bg_input) if bg_input is not None else None
    return X_row, X_bg, False


def _get_positive_class_index(estimator: Any) -> int:
    """Identify the column index representing fraud class `1` for binary classifiers."""
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        return 1
    classes_list = list(classes)
    if len(classes_list) != 2:
        raise ValueError(
            f"FraudShield AI local explanations expect binary classifiers (2 classes), got {len(classes_list)}."
        )
    if 1 in classes_list:
        return classes_list.index(1)
    return 1


def _is_linear_model(estimator: Any) -> bool:
    return hasattr(estimator, "coef_") and hasattr(estimator, "intercept_")


def _is_tree_model(estimator: Any) -> bool:
    cls_name = estimator.__class__.__name__.lower()
    tree_tokens = (
        "forest",
        "tree",
        "xgb",
        "lgbm",
        "lightgbm",
        "gradientboosting",
        "catboost",
    )
    return any(token in cls_name for token in tree_tokens)


def _tree_raw_output_space(estimator: Any) -> str:
    cls_name = estimator.__class__.__name__
    if cls_name in {"RandomForestClassifier", "ExtraTreesClassifier", "DecisionTreeClassifier"}:
        return "probability"
    return "log_odds"


def _extract_binary_linear_params(estimator: Any, pos_idx: int) -> tuple[np.ndarray, float]:
    """Return 1D (coef, intercept) oriented toward fraud class `pos_idx`."""
    coef = np.asarray(estimator.coef_, dtype=np.float64)
    if coef.ndim == 2 and coef.shape[0] == 1:
        w = coef[0].copy()
    elif coef.ndim == 1:
        w = coef.copy()
    else:
        raise ValueError(f"Expected binary linear coef_ with 1 row, got shape {coef.shape}.")
    intercept = float(np.ravel(estimator.intercept_)[0])
    if pos_idx == 0:
        w = -w
        intercept = -intercept
    return w, intercept


def _extract_tree_class_shap(
    raw_shap: Any,
    expected_value: Any,
    pos_idx: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP TreeExplainer outputs across SHAP >= 0.45 3D arrays, lists, and 2D margins."""
    if isinstance(raw_shap, list):
        if len(raw_shap) == 2:
            vals = np.asarray(raw_shap[pos_idx], dtype=np.float64)[0]
            base_arr = np.ravel(np.asarray(expected_value, dtype=np.float64))
            base = float(base_arr[pos_idx] if len(base_arr) == 2 else base_arr[0])
            return vals, base
        raise ValueError(f"Unexpected list length {len(raw_shap)} from TreeExplainer.")

    arr = raw_shap.values if hasattr(raw_shap, "values") else raw_shap
    arr = np.asarray(arr, dtype=np.float64)
    base_arr = np.ravel(np.asarray(expected_value, dtype=np.float64))

    if arr.ndim == 3:
        vals = arr[0, :, pos_idx]
        base = float(base_arr[pos_idx] if len(base_arr) >= 2 else base_arr[0])
        return vals, base
    if arr.ndim == 2:
        vals = arr[0, :]
        base = float(base_arr[0])
        if pos_idx == 0:
            vals = -vals
            base = -base
        return vals, base
    if arr.ndim == 1 and arr.shape[0] == n_features:
        vals = arr
        base = float(base_arr[0])
        if pos_idx == 0:
            vals = -vals
            base = -base
        return vals, base

    raise ValueError(f"Unsupported TreeExplainer output shape: {arr.shape}.")


def _build_contributions(
    names: list[str],
    row_values: np.ndarray,
    scores: np.ndarray,
    context_only: bool = False,
) -> list[FeatureContribution]:
    """Assemble FeatureContribution objects sorted descending by absolute magnitude."""
    items: list[FeatureContribution] = []
    for name, val, score in zip(names, row_values, scores):
        s_val = float(score)
        if context_only:
            direction = "context_only"
        elif s_val > 0.0:
            direction = "toward_fraud"
        elif s_val < 0.0:
            direction = "toward_legitimate"
        else:
            direction = "neutral"
        items.append(
            FeatureContribution(
                feature=name,
                value=float(val),
                contribution=s_val,
                abs_contribution=abs(s_val),
                direction=direction,
            )
        )
    items.sort(key=lambda item: item.abs_contribution, reverse=True)
    return items


def _build_summary(
    method: str,
    output_space: str,
    fraud_prob: float | None,
    contributions: list[FeatureContribution],
    top_k: int,
) -> str:
    """Create a concise, readable summary emphasizing non-causal model behavior."""
    prob_part = (
        f"Predicted fraud probability: {fraud_prob:.3f}."
        if fraud_prob is not None
        else "Predicted fraud probability: unavailable."
    )
    if not contributions:
        return (
            f"{prob_part} No local feature attributions available "
            "(install SHAP or supply background_data)."
        )

    top_items = contributions[:top_k]
    if method == "feature_deviation_fallback":
        parts = [f"{item.feature} (z={item.contribution:+.2f})" for item in top_items]
        return (
            f"{prob_part} SHAP unavailable; showing largest feature deviations vs background "
            f"(context only, not causal or additive): {', '.join(parts)}."
        )

    formatted = []
    for item in top_items:
        label = (
            "toward fraud"
            if item.direction == "toward_fraud"
            else ("toward legitimate" if item.direction == "toward_legitimate" else "neutral")
        )
        formatted.append(f"{item.feature} ({item.contribution:+.4f} {label})")
    return (
        f"{prob_part} Method: {method} (output space: {output_space}). "
        f"Top model drivers (not causal): {', '.join(formatted)}."
    )


def _compute_predicted_output_in_space(
    estimator: Any,
    X_row: np.ndarray,
    output_space: str,
    predicted_fraud_probability: float | None,
    pos_idx: int,
) -> float | None:
    """Return the model output in the same space as the explanation for additivity checks."""
    if output_space == "probability":
        return predicted_fraud_probability
    if output_space == "log_odds" and hasattr(estimator, "decision_function"):
        raw = float(np.ravel(estimator.decision_function(X_row))[0])
        return -raw if pos_idx == 0 else raw
    return None


def explain_prediction(
    model: Any,
    row: pd.Series | pd.DataFrame | np.ndarray,
    background_data: pd.DataFrame | np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    top_k: int = 5,
    use_shap: bool = True,
    max_background_samples: int = 100,
    random_state: int = 42,
) -> Explanation:
    """Explain a single supervised fraud prediction using optional SHAP or a clean fallback.

    Args:
        model: Fitted binary classifier or scikit-learn Pipeline ending in a classifier.
        row: Single transaction row (Series, 1-row DataFrame, or 1D/2D NumPy array).
        background_data: Optional training sample used to estimate baseline expectations.
        feature_names: Optional override for input feature names.
        top_k: Number of top contributions included in the readable text summary.
        use_shap: Set False to bypass SHAP and force the transparent fallback path.
        max_background_samples: Cap on background rows sampled deterministically for speed.
        random_state: Seed for deterministic background subsampling.

    Returns:
        Explanation bundle with fraud probability, normalized class-1 contributions,
        output space label, additivity check error, readable summary, and limitations.
    """
    if top_k <= 0:
        raise ValueError("`top_k` must be a positive integer.")

    expected_input_names: list[str] | None = None
    if feature_names is not None:
        expected_input_names = [str(name) for name in feature_names]
    elif hasattr(model, "feature_names_in_"):
        expected_input_names = [str(name) for name in model.feature_names_in_]

    row_input, row_names = _prepare_row_input(row, feature_names=expected_input_names)
    bg_input: pd.DataFrame | np.ndarray | None = None
    if background_data is not None:
        bg_input = _prepare_background_input(
            background_data,
            expected_columns=row_names,
            max_samples=max_background_samples,
            random_state=random_state,
        )

    estimator, resolved_names = _unwrap_estimator_and_names(model, feature_names or row_names)
    pos_idx = _get_positive_class_index(estimator)

    predicted_fraud_probability: float | None = None
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(row_input), dtype=np.float64)
        predicted_fraud_probability = float(proba[0, pos_idx])

    X_row, X_bg, was_transformed = _transform_for_estimator(model, row_input, bg_input)
    if X_bg is not None and X_bg.shape[1] != X_row.shape[1]:
        raise ValueError(
            f"`background_data` has {X_bg.shape[1]} transformed features, expected {X_row.shape[1]}."
        )

    names = _finalize_feature_names(resolved_names, X_row.shape[1])
    warnings: list[str] = []
    limitations = list(LOCAL_EXPLANATION_LIMITATIONS)
    if was_transformed:
        limitations.append(
            "Model is a Pipeline; `value` and attributions reflect transformed estimator inputs."
        )

    shap_mod = _try_import_shap() if use_shap else None
    if use_shap and shap_mod is None:
        warnings.append("Optional dependency `shap` is not installed; using non-SHAP fallback.")

    # 1. SHAP TreeExplainer path
    if shap_mod is not None and _is_tree_model(estimator):
        try:
            if X_bg is not None:
                explainer = shap_mod.TreeExplainer(
                    estimator,
                    data=X_bg,
                    feature_perturbation="interventional",
                    model_output="raw",
                )
            else:
                explainer = shap_mod.TreeExplainer(
                    estimator,
                    feature_perturbation="tree_path_dependent",
                    model_output="raw",
                )
            raw_shap = explainer.shap_values(X_row, check_additivity=False)
            vals, base_val = _extract_tree_class_shap(
                raw_shap, explainer.expected_value, pos_idx, X_row.shape[1]
            )
            output_space = _tree_raw_output_space(estimator)
            predicted_output = _compute_predicted_output_in_space(
                estimator, X_row, output_space, predicted_fraud_probability, pos_idx
            )
            add_err = (
                abs((base_val + float(np.sum(vals))) - predicted_output)
                if predicted_output is not None
                else None
            )
            contribs = _build_contributions(names, X_row[0], vals)
            return Explanation(
                method="shap_tree",
                output_space=output_space,
                predicted_fraud_probability=predicted_fraud_probability,
                base_value=base_val,
                predicted_output_in_space=predicted_output,
                additivity_error=add_err,
                contributions=contribs,
                summary=_build_summary(
                    "shap_tree", output_space, predicted_fraud_probability, contribs, top_k
                ),
                used_shap=True,
                warnings=warnings,
                limitations=limitations,
            )
        except Exception as exc:
            warnings.append(f"SHAP TreeExplainer failed ({type(exc).__name__}: {exc}); using fallback.")

    # 2. SHAP LinearExplainer path (requires background_data)
    if shap_mod is not None and _is_linear_model(estimator):
        if X_bg is None:
            warnings.append(
                "SHAP LinearExplainer requires `background_data`; using zero-baseline linear fallback."
            )
        else:
            try:
                masker = shap_mod.maskers.Independent(data=X_bg, max_samples=len(X_bg))
                explainer = shap_mod.LinearExplainer(estimator, masker=masker)
                shap_exp = explainer(X_row)
                vals_arr = np.asarray(shap_exp.values, dtype=np.float64)
                if vals_arr.ndim == 2:
                    vals = vals_arr[0, :]
                elif vals_arr.ndim == 3:
                    vals = vals_arr[0, :, pos_idx]
                else:
                    raise ValueError(f"Unsupported LinearExplainer output shape: {vals_arr.shape}.")
                base_arr = np.ravel(np.asarray(shap_exp.base_values, dtype=np.float64))
                base_val = float(base_arr[pos_idx] if len(base_arr) >= 2 else base_arr[0])
                if pos_idx == 0 and vals_arr.ndim == 2:
                    vals = -vals
                    base_val = -base_val
                output_space = "log_odds"
                predicted_output = _compute_predicted_output_in_space(
                    estimator, X_row, output_space, predicted_fraud_probability, pos_idx
                )
                add_err = (
                    abs((base_val + float(np.sum(vals))) - predicted_output)
                    if predicted_output is not None
                    else None
                )
                contribs = _build_contributions(names, X_row[0], vals)
                return Explanation(
                    method="shap_linear",
                    output_space=output_space,
                    predicted_fraud_probability=predicted_fraud_probability,
                    base_value=base_val,
                    predicted_output_in_space=predicted_output,
                    additivity_error=add_err,
                    contributions=contribs,
                    summary=_build_summary(
                        "shap_linear", output_space, predicted_fraud_probability, contribs, top_k
                    ),
                    used_shap=True,
                    warnings=warnings,
                    limitations=limitations,
                )
            except Exception as exc:
                warnings.append(
                    f"SHAP LinearExplainer failed ({type(exc).__name__}: {exc}); using fallback."
                )

    # 3. Transparent linear fallback: exact w_i * (x_i - mean_i) in log-odds space
    if _is_linear_model(estimator):
        w, intercept = _extract_binary_linear_params(estimator, pos_idx)
        if X_bg is not None:
            baseline = np.mean(X_bg, axis=0)
        else:
            baseline = np.zeros(X_row.shape[1], dtype=np.float64)
            if not any("zero-baseline" in msg for msg in warnings):
                warnings.append("No `background_data` supplied; linear fallback uses a zero baseline.")
        vals = w * (X_row[0] - baseline)
        base_val = float(intercept + np.dot(w, baseline))
        output_space = "log_odds"
        predicted_output = _compute_predicted_output_in_space(
            estimator, X_row, output_space, predicted_fraud_probability, pos_idx
        )
        add_err = (
            abs((base_val + float(np.sum(vals))) - predicted_output)
            if predicted_output is not None
            else None
        )
        contribs = _build_contributions(names, X_row[0], vals)
        return Explanation(
            method="linear_contribution_fallback",
            output_space=output_space,
            predicted_fraud_probability=predicted_fraud_probability,
            base_value=base_val,
            predicted_output_in_space=predicted_output,
            additivity_error=add_err,
            contributions=contribs,
            summary=_build_summary(
                "linear_contribution_fallback",
                output_space,
                predicted_fraud_probability,
                contribs,
                top_k,
            ),
            used_shap=False,
            warnings=warnings,
            limitations=limitations,
        )

    # 4. Non-linear fallback with background sample: standardized feature deviation context only
    if X_bg is not None:
        means = np.mean(X_bg, axis=0)
        stds = np.std(X_bg, axis=0)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        zscores = np.where(stds > 1e-12, (X_row[0] - means) / safe_stds, 0.0)
        warnings.append(
            "Returning background z-score deviations as context only (NOT additive model attributions)."
        )
        contribs = _build_contributions(names, X_row[0], zscores, context_only=True)
        return Explanation(
            method="feature_deviation_fallback",
            output_space="feature_zscore_context",
            predicted_fraud_probability=predicted_fraud_probability,
            base_value=None,
            predicted_output_in_space=None,
            additivity_error=None,
            contributions=contribs,
            summary=_build_summary(
                "feature_deviation_fallback",
                "feature_zscore_context",
                predicted_fraud_probability,
                contribs,
                top_k,
            ),
            used_shap=False,
            warnings=warnings,
            limitations=limitations,
        )

    # 5. Minimal fallback when neither SHAP nor background_data is usable
    warnings.append(
        "No compatible SHAP explainer or background_data available; returning prediction only."
    )
    return Explanation(
        method="unavailable_fallback",
        output_space="none",
        predicted_fraud_probability=predicted_fraud_probability,
        base_value=None,
        predicted_output_in_space=None,
        additivity_error=None,
        contributions=[],
        summary=_build_summary(
            "unavailable_fallback", "none", predicted_fraud_probability, [], top_k
        ),
        used_shap=False,
        warnings=warnings,
        limitations=limitations,
    )
