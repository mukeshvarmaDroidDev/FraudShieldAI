# Testing strategy

- Unit-test data validation, preprocessing, split behavior, model wrappers, anomaly score semantics, and explanation formatting.
- Use synthetic fixtures so tests run without downloading the full dataset.
- Verify deterministic behavior with fixed random seeds.
- Check class-imbalance metrics and explicitly handle undefined precision/recall/AUC cases.
- Add integration tests for the app service layer and one end-to-end smoke path.
- Run `pytest` before opening a pull request. Record commands and results in the PR.
