# Data Engineering Module — Member 1

Owns dataset loading, validation, leak-free preprocessing, feature engineering, and reproducible stratified splitting in `src/data/`.

## Module Layout
- `src/data/__init__.py` — Re-exports the public API and dataclasses.
- `src/data/loader.py` — `load_transactions()` CSV loader with explicit path/format/parse validation.
- `src/data/validation.py` — `ValidationReport` dataclass and `validate_transactions()` quality checks.
- `src/data/split.py` — `DatasetSplits` dataclass and deterministic two-stage stratified `split_dataset()`.
- `src/data/preprocess.py` — Domain feature engineering (`Amount_log1p`, `Time_sin`, `Time_cos`) and leak-free `preprocess_transactions()`.
- `src/data/demo_synthetic.py` — Self-contained synthetic end-to-end smoke check (no raw dataset required).

## Public API
Import from `src.data`:
- `load_transactions(path) -> pd.DataFrame`
- `validate_transactions(data, required_columns=None, target_column="Class") -> ValidationReport`
- `split_dataset(data, target_column="Class", random_state=42, split_ratios=(0.70, 0.15, 0.15)) -> DatasetSplits`
- `preprocess_transactions(data, fit=False, transformer=None, target_column="Class") -> (pd.DataFrame, ColumnTransformer)`

Dataclasses currently exported from `src.data`:
- `ValidationReport`: `is_valid`, `row_count`, `columns`, `errors`, `warnings`, `missing_counts`, `duplicate_count`, `class_counts`
- `DatasetSplits`: `X_train`, `X_val`, `X_test`, `y_train`, `y_val`, `y_test`

> **Pending contract relocation:** Per `docs/MODULE_CONTRACTS.md` and `docs/FILE_OWNERSHIP.md`, shared dataclasses (`ValidationReport`, `DatasetSplits`) are planned to move into `src/contracts/` once coordinated and approved. Do not duplicate their definitions in downstream modules.

## Pipeline Rules
- **No silent row drops or label edits:** Missing values, duplicates, and target counts are reported in `ValidationReport` rather than deleted or mutated. `load_transactions()` returns a copy of the loaded CSV without dropping rows.
- **No blind outlier removal:** Extreme transaction amounts and anonymized feature values are retained intact, since legitimate or fraudulent outliers may carry critical signal. Right-skew and outliers are mitigated via `Amount_log1p` and `RobustScaler` instead of filtering rows.
- **Leak-free fit/transform:** Always call `split_dataset()` before `preprocess_transactions()`. Call `preprocess_transactions(splits.X_train, fit=True)` on training data only, then pass the returned `transformer` with `fit=False` for validation, test, and inference data. Calling `fit=False` with `transformer=None` raises a `ValueError`.
- **Stratified splitting:** Uses deterministic two-stage `train_test_split(..., stratify=..., random_state=42)` with default ratios `(0.70, 0.15, 0.15)` (train / validation / test) so the rare fraud class ratio is preserved in every split. Fails explicitly if the target column is missing, has NaNs, has fewer than 2 classes, or has fewer than 3 samples in any class.
- **Feature engineering:** Adds `Amount_log1p` (`np.log1p(Amount.clip(lower=0))`) when `Amount` is present, and cyclic `Time_sin` / `Time_cos` (24-hour period, 86,400 seconds) when `Time` is present. Numeric columns are imputed with `SimpleImputer(strategy="median")` and scaled with `RobustScaler()` inside a `ColumnTransformer` (`remainder="drop"`, `verbose_feature_names_out=False`, pandas output). Original row indices are preserved, and `target_column` is reattached untouched if present.
- **Data hygiene:** Never commit raw datasets (e.g., `data/raw/*.csv`), virtual environments, `__pycache__`, or `.pytest_cache`.

## Synthetic Demo Usage
Run the deterministic synthetic end-to-end check without downloading any external dataset:

```bash
PYTHONPATH=. python -m src.data.demo_synthetic
```

This builds a 100-row imbalanced synthetic dataset (`seed=42`, 90 legitimate / 10 fraud) matching the proposed schema (`Time`, `V1`, `V2`, `Amount`, `Class`), runs `validate_transactions()`, performs a stratified 70/15/15 split, fits preprocessing on `X_train` only, transforms `X_val` and `X_test`, and prints a summary of row counts, warnings, class counts, split shapes, fraud counts per split, and output columns.

## Running Unit Tests
```bash
PYTHONPATH=. pytest -v tests/test_data_pipeline.py
```

Tests use synthetic fixtures only and verify CSV loading and error handling (missing file, empty CSV, non-`.csv` path, malformed CSV), non-destructive validation reporting, invalid data flagging (empty DataFrame, infinite values), deterministic stratified splitting, and leak-free preprocessing.

## Handoff Guide for Members 2 & 3
```python
from src.data import (
    load_transactions,
    preprocess_transactions,
    split_dataset,
    validate_transactions,
)

raw_df = load_transactions("data/raw/transactions.csv")
report = validate_transactions(raw_df)
if not report.is_valid:
    raise ValueError(f"Invalid dataset: {report.errors}")

# Always split BEFORE preprocessing to avoid leakage
splits = split_dataset(raw_df, target_column="Class", random_state=42)

X_train, transformer = preprocess_transactions(splits.X_train, fit=True)
X_val, _ = preprocess_transactions(splits.X_val, fit=False, transformer=transformer)
X_test, _ = preprocess_transactions(splits.X_test, fit=False, transformer=transformer)
```

### Member 2 — Supervised ML (`src/models/supervised/`)
- Train classifiers on `(X_train, splits.y_train)` and evaluate on `(X_val, splits.y_val)` / `(X_test, splits.y_test)`.
- Note that the dataset is severely imbalanced; handle class imbalance explicitly and report precision, recall, F1, PR-AUC, ROC-AUC (where defined), and confusion matrices rather than accuracy alone.
- Reuse the `transformer` returned by `preprocess_transactions(splits.X_train, fit=True)` for any validation, test, or inference inputs — do not refit a separate scaler on held-out data.
- Keep supervised outputs labeled as **fraud probability** (not anomaly score or risk score).

### Member 3 — Anomaly + Explainability (`src/models/anomaly/`, `src/explainability/`)
- Fit unsupervised anomaly detectors (e.g., Isolation Forest) on `X_train` (using the same preprocessed feature representation produced by the training-fitted `transformer`) and score `X_val` / `X_test`.
- Do not fit preprocessing on `X_val` or `X_test`.
- Keep **anomaly score**, **fraud probability**, and any illustrative **risk score/band** distinct and clearly documented (including score direction and thresholding).
- When using `background_data` for explanations (e.g., SHAP), sample from `X_train` rather than held-out evaluation sets. Explanations describe model behavior, not causality.
