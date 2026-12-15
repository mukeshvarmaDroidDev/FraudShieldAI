# Module contracts

These are the initial integration targets. The implementing member must keep signatures and return structures stable; propose changes in a pull request before changing them.

## Data engineering
- `load_transactions(path) -> pandas.DataFrame`
- `validate_transactions(data) -> ValidationReport`
- `preprocess_transactions(data, fit=False, transformer=None) -> (features, transformer)`
- `split_dataset(data, target_column="Class", random_state=42) -> DatasetSplits`

Validation reports should include validity, errors, warnings, row count, and column information. Dataset splits should expose train, validation, and test features/labels without fitting transformations on held-out data.

## Supervised ML
- `train_models(X_train, y_train, config=None) -> dict[str, estimator]`
- `evaluate_models(models, X_eval, y_eval) -> dict[str, metrics]`
- `predict_transactions(model, X) -> prediction results`

Report precision, recall, F1, PR-AUC, ROC-AUC where defined, and confusion matrix. Handle undefined metrics explicitly.

## Anomaly detection
- `train_anomaly_detector(X_train, config=None) -> detector`
- `detect_anomalies(detector, X) -> anomaly results`

Document score direction and thresholding. Do not call anomaly scores fraud probabilities.

## Explainability
- `explain_prediction(model, row, background_data=None) -> Explanation`
- `calculate_risk_score(fraud_probability, anomaly_score=None, config=None) -> RiskAssessment`

SHAP is optional. Explanations describe model behavior, not causal reasons. Risk scoring must be labeled illustrative and its formula/configuration documented.

## Application
- `create_dashboard()`
- Each page module exports `render_page()`.
- Only `src/app/navigation.py` registers pages.
- Pages call app services; services orchestrate data/model APIs.
- Every Streamlit widget key must be unique and stable.

Concrete dataclass fields should be agreed and implemented in `src/contracts/` before cross-module integration.
