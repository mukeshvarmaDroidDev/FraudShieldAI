# Data Engineering Module — Member 1

Owns dataset loading, validation, leak-free preprocessing, feature engineering, and reproducible stratified splitting in `src/data/`.

## Public API
Import from `src.data`:
- `load_transactions(path) -> pd.DataFrame`
- `validate_transactions(data, required_columns=None, target_column="Class") -> ValidationReport`
- `split_dataset(data, target_column="Class", random_state=42, split_ratios=(0.70, 0.15, 0.15)) -> DatasetSplits`
- `preprocess_transactions(data, fit=False, transformer=None, target_column="Class") -> (pd.DataFrame, ColumnTransformer)`

## Pipeline Rules
- **No silent row drops or label edits:** Missing values, duplicates, and extreme values are reported in `ValidationReport` rather than deleted.
- **Leakage prevention:** Always call `split_dataset()` before `preprocess_transactions()`. Call `fit=True` on `X_train` only, then pass the returned `transformer` with `fit=False` for validation, test, and inference data.
- **Feature engineering:** Adds `Amount_log1p` (log1p-scaled non-negative `Amount`) and cyclic `Time_sin` / `Time_cos` when those columns exist. Numeric features are imputed with median and scaled with `RobustScaler`.
- **Stratified splitting:** Uses two-stage stratified splitting (`70%` train / `15%` validation / `15%` test) with `random_state=42` so the rare fraud class ratio is preserved in every split.

## Handoff Guide for Members 2 & 3
```python
from src.data import (
    load_transactions,
    validate_transactions,
    split_dataset,
    preprocess_transactions,
)

raw_df = load_transactions("data/raw/transactions.csv")
report = validate_transactions(raw_df)
if not report.is_valid:
    raise ValueError(f"Invalid dataset: {report.errors}")

splits = split_dataset(raw_df, target_column="Class", random_state=42)
X_train, transformer = preprocess_transactions(splits.X_train, fit=True)
X_val, _ = preprocess_transactions(splits.X_val, fit=False, transformer=transformer)
X_test, _ = preprocess_transactions(splits.X_test, fit=False, transformer=transformer)

# Member 2 (Supervised ML): train on (X_train, splits.y_train), evaluate on X_val/X_test
# Member 3 (Anomaly + Explainability): fit Isolation Forest on X_train; score X_val/X_test