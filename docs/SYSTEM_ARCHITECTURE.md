# System architecture

```text
Public anonymized dataset
        |
        v
Data loading -> validation -> preprocessing -> reproducible splits
        |                                  |
        |                                  +--> supervised models
        |                                  |       |
        |                                  |       +--> evaluation metrics
        |                                  |
        |                                  +--> anomaly detector
        |                                          |
        +------------------------------------------+
                                                   v
                                      explanation / risk presentation
                                                   |
                                                   v
                                      Streamlit application
```

## Design rules
- Data preparation is owned by `src/data/`.
- Supervised estimators are owned by `src/models/supervised/`.
- Anomaly detection is owned by `src/models/anomaly/`.
- Explainability and optional illustrative risk scoring are owned by `src/explainability/`.
- Streamlit UI is owned by `src/app/`; it calls services and must not reimplement model logic.
- Shared schemas live in `src/contracts/`.

The app is a single Streamlit process for this prototype; a separate FastAPI backend is intentionally not part of the initial scope.
