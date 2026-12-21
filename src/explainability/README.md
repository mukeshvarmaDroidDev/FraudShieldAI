# Explainability & Illustrative Risk Scoring (`src/explainability/`)

Owned by Member 3. Provides global feature importance, local single-transaction explanations (optional SHAP + transparent fallbacks), and an illustrative combined risk score.

## Public API
Import from `src.explainability`:
- `extract_feature_importance(model, feature_names=None, top_k=None) -> FeatureImportanceReport`
- `compute_permutation_importance(model, X_eval, y_eval, feature_names=None, scoring="average_precision", n_repeats=5, random_state=42, top_k=None, n_jobs=1) -> FeatureImportanceReport`
- `explain_prediction(model, row, background_data=None, feature_names=None, top_k=5, use_shap=True, max_background_samples=100, random_state=42) -> Explanation`
- `calculate_risk_score(fraud_probability, anomaly_score=None, config=None) -> RiskAssessment`

## End-to-End Integration Snippet for Member 4 (`src/app/services/`)
```python
from src.models.anomaly import train_anomaly_detector, detect_anomalies
from src.explainability import (
    extract_feature_importance,
    explain_prediction,
    calculate_risk_score,
)

# 1. Fit unsupervised detector on X_train (labels unused)
detector = train_anomaly_detector(X_train, config={"contamination": 0.01, "n_jobs": 1})

# 2. Score a batch or selected transaction
anomaly_res = detect_anomalies(detector, X_test)
global_imp = extract_feature_importance(supervised_model, top_k=10)

# 3. Inspect a single row (keep the three signals separate in the UI!)
idx = 0
row = X_test.iloc[[idx]]
fraud_prob = float(supervised_model.predict_proba(row)[0, 1])
norm_anomaly = float(anomaly_res.normalized_scores[idx])

explanation = explain_prediction(
    supervised_model,
    row=row,
    background_data=X_train,   # Sampled deterministically to max 100 rows
    top_k=5,
)
risk = calculate_risk_score(fraud_prob, anomaly_score=norm_anomaly)

# UI display fields:
# - Supervised Fraud Probability: risk.fraud_probability
# - Unsupervised Anomaly Score (normalized 0-1): risk.anomaly_score
# - Illustrative Combined Risk: risk.combined_risk_score (band: risk.risk_band)
# - Explanation chart DataFrame: explanation.to_dataframe()
# - Readable text: explanation.summary
```

## Dataclass Fields for `src/contracts/` Alignment
- `FeatureImportanceReport`: `method`, `items` (`FeatureImportanceItem`: `feature`, `importance`, `signed_value`, `std`, `direction`), `scoring`, `is_causal`, `limitations` (+ `.to_dataframe()`, `.to_dict()`).
- `Explanation`: `method`, `output_space`, `predicted_fraud_probability`, `base_value`, `predicted_output_in_space`, `additivity_error`, `contributions` (`FeatureContribution`: `feature`, `value`, `contribution`, `abs_contribution`, `direction`), `summary`, `used_shap`, `is_causal`, `warnings`, `limitations` (+ `.top_contributions()`, `.to_dataframe()`, `.to_dict()`).
- `RiskAssessment`: `fraud_probability`, `anomaly_score`, `combined_risk_score`, `combined_risk_score_100`, `risk_band`, `formula`, `weights_used`, `bands_used`, `is_illustrative`, `is_calibrated_probability`, `notes`, `limitations` (+ `.to_dict()`).

## Illustrative Risk Formula & Defaults
- Default weights: `0.75 * fraud_probability + 0.25 * anomaly_score` (or `fraud_probability` alone when `anomaly_score=None`).
- Default bands: `LOW < 0.25`, `MEDIUM < 0.50`, `HIGH < 0.75`, `CRITICAL >= 0.75`.
- **Input requirement:** `anomaly_score` must be in `[0.0, 1.0]` (`AnomalyDetectionResult.normalized_scores`), never raw `-decision_function` scores.

## Required UI Disclaimers & Known Limitations
- **Non-causality:** Explanations (`is_causal=False`) describe how the trained model produced its score, not real-world fraud causation.
- **Output space:** Display `explanation.output_space` alongside contribution values (`probability` for Random Forest / tree classifiers vs. `log_odds` for Logistic Regression / boosted trees).
- **Pipeline note:** For scikit-learn `Pipeline` models, local `value` and attributions correspond to transformed estimator inputs.
- **Background data:** Always pass a training sample (`X_train`) as `background_data`, never `X_test`.
- **SHAP optionality:** If `shap` is not installed or fails, `explain_prediction` falls back automatically (`linear_contribution_fallback`, `feature_deviation_fallback`, or `unavailable_fallback`) and records the reason in `explanation.warnings`.
- **Illustrative risk only:** Risk weights and bands are heuristic educational defaults (`is_illustrative=True`, `is_calibrated_probability=False`), never automated decision rules or proof of fraud.
