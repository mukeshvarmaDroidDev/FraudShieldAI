# FraudShield AI

An educational machine-learning prototype for exploring financial transaction fraud detection.

## Project goals
- Prepare and validate an anonymized transaction dataset.
- Compare supervised classifiers for fraud prediction.
- Explore anomaly detection with Isolation Forest.
- Explain model outputs using feature importance and SHAP where appropriate.
- Present results in an interactive Streamlit dashboard.

## Important limitations
This is an educational prototype, not a production fraud-prevention system or financial decision tool. Dataset labels, model scores, and illustrative risk bands must not be treated as proof of fraud. Accuracy alone is misleading for highly imbalanced data; report precision, recall, F1, PR-AUC, ROC-AUC, and confusion matrices.

Keep these outputs distinct:
- **Fraud probability:** supervised model output.
- **Anomaly score:** unsupervised detector output.
- **Risk score/band:** an explicitly documented illustrative combination, if implemented.

## Planned stack
Python, pandas, NumPy, scikit-learn, Streamlit, Plotly; XGBoost and SHAP are optional additions subject to environment compatibility and the team's schedule.

## Team ownership
| Member | Module | Main ownership |
|---|---|---|
| 1 | Data engineering | Loading, validation, preprocessing, feature engineering, splits |
| 2 | Supervised ML | Logistic Regression, Random Forest, optional XGBoost, evaluation |
| 3 | Anomaly + explainability | Isolation Forest, anomaly evaluation, explanations, optional SHAP |
| 4 | Application | Streamlit pages, charts, integration and user flow |

Shared interfaces and integration rules are in [docs/MODULE_CONTRACTS.md](docs/MODULE_CONTRACTS.md). File ownership is in [docs/FILE_OWNERSHIP.md](docs/FILE_OWNERSHIP.md).

## Quick start
1. Create and activate a Python 3.11 or 3.12 virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Obtain the approved public dataset and follow [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md). Do not commit raw datasets or private data.
4. Start the app after integration: `streamlit run src/app/dashboard.py`

## Repository workflow
- Each member works on their own feature branch.
- Never commit directly to `main`; open a pull request.
- Read [AGENTS.md](AGENTS.md) before using an AI coding agent.
- Run relevant tests before requesting review.
- Do not commit datasets, model binaries, credentials, virtual environments, or generated reports unless explicitly agreed.

## Current status
Repository bootstrap. Implementation and dataset provenance are still to be completed and verified.
