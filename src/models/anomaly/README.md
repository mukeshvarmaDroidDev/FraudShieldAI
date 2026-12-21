# Anomaly Detection Module (`src/models/anomaly/`)

Owned by Member 3. Implements unsupervised transaction anomaly detection using scikit-learn `IsolationForest`.

## Public API
Import from `src.models.anomaly`:
- `train_anomaly_detector(X_train, config=None) -> AnomalyDetectorArtifact`
- `detect_anomalies(detector, X) -> AnomalyDetectionResult`
- `evaluate_anomaly_detector(detector, X_eval, y_eval) -> AnomalyEvaluationReport`

## Score Direction & Semantics (Critical for UI Display)
- `anomaly_scores`: equals `-model.decision_function(X)`. **Higher values = more statistically unusual.**
- `normalized_scores`: `anomaly_scores` scaled to `[0.0, 1.0]` using training-set min/max bounds (clipped at inference). Pass **this field** to `calculate_risk_score(..., anomaly_score=...)`.
- `sklearn_decision_scores`: raw `IsolationForest.decision_function(X)` preserved for transparency (**lower = more unusual**).
- `is_anomaly`: boolean mask where `anomaly_scores > threshold`.
- **Non-probability rule:** `is_calibrated_probability` is always `False`. Never label anomaly scores as fraud probabilities or proof of fraud.

## Thresholding Modes (`config["threshold_method"]`)
All thresholds are derived strictly on `X_train` (no test leakage):
- `"contamination"` (default): flags rows with `-decision_function(X) > 0.0` (aligned to `contamination`, default `0.01`).
- `"quantile"`: flags rows above the `threshold_quantile` (default `0.99`) of training inverted scores.
- `"fixed"`: flags rows above an explicit `fixed_threshold` for sensitivity analysis.

## Dataclass Fields for `src/contracts/` Alignment
- `AnomalyDetectorArtifact`: `model`, `feature_names`, `threshold`, `threshold_method`, `train_score_min`, `train_score_max`, `config`, `score_direction`, `is_calibrated_probability` (+ `.to_metadata_dict()`).
- `AnomalyDetectionResult`: `anomaly_scores`, `normalized_scores`, `sklearn_decision_scores`, `is_anomaly`, `threshold`, `threshold_method`, `anomaly_rate`, `score_direction`, `is_calibrated_probability` (+ `.to_dataframe()`, `.to_dict()`).
- `AnomalyEvaluationReport`: `precision`, `recall`, `f1`, `pr_auc`, `roc_auc`, `confusion_matrix`, `threshold`, `flagged_rate`, `positive_label_rate`, `notes` (+ `.to_dict()`).

## Streamlit / Member 4 Integration Tips
- Pass preprocessed, finite numeric features only (NaN/Inf or non-numeric columns raise `ValueError`).
- For fast interactive scoring on small batches in Streamlit, pass `config={"n_jobs": 1}`.
- Report `precision`, `recall`, `f1`, `pr_auc`, `roc_auc` (handling `None` on single-class splits), and `confusion_matrix` rather than raw accuracy.

## Known Limitations
- Measures **statistical rarity**, not malicious intent; rare legitimate transactions can trigger false positives.
- Stealthy fraud mimicking normal transaction patterns can sit in dense regions and be missed.
