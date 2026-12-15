# Agent instructions

Before changing code, read:
1. `README.md`
2. `docs/PROJECT_OVERVIEW.md`
3. `docs/SYSTEM_ARCHITECTURE.md`
4. `docs/MODULE_CONTRACTS.md`
5. The README for the module you are assigned.

## Working rules
- Work only within your assigned ownership area unless the coordinator approves a change.
- Do not modify another member's files to make integration easier; propose a contract change first.
- Preserve the agreed public function names and return schemas.
- Use Python type hints, docstrings for public functions, deterministic random seeds, and clear error messages.
- Do not silently drop rows, alter labels, or fit preprocessing on evaluation/test data.
- Avoid data leakage. Split before fitting transformations; fit transformations on training data only.
- Handle class imbalance explicitly and never present accuracy as the sole metric.
- Keep fraud probability, anomaly score, and illustrative risk score separate.
- Add or update tests for changed behavior.
- Never commit raw datasets, secrets, tokens, local environment files, or large model artifacts.
- Do not claim a model is production-ready or that an explanation proves causality.

## Completion report
At the end of a task, report:
- Files created/changed
- Public APIs or contracts changed
- Tests and commands run, with results
- Dependencies added or changed
- Known limitations and follow-up work
