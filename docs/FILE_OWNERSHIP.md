# File ownership

| Member | Owns | Avoid editing |
|---|---|---|
| 1 – Data | `src/data/**`, data pipeline tests, data docs | Model, explainability and app implementation |
| 2 – Supervised ML | `src/models/supervised/**`, supervised tests | Data, anomaly and app implementation |
| 3 – Anomaly + explainability | `src/models/anomaly/**`, `src/explainability/**`, related tests | Data, supervised and app implementation |
| 4 – Application | `src/app/**`, app integration tests | Data/model internals |

Shared files: `src/contracts/**`, root dependencies, architecture and integration docs. The coordinator proposes and reviews changes to shared files. Coordinate before editing them; do not let multiple branches independently redefine contracts.
