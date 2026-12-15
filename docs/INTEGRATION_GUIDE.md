# Integration guide

1. Member 1 delivers a validated dataset interface and split object.
2. Members 2 and 3 consume the agreed training feature representation; do not independently preprocess the same data differently without documenting it.
3. Members 2 and 3 expose prediction/anomaly results using shared contracts.
4. Member 3 exposes explanation/risk assessment outputs separately from raw model scores.
5. Member 4 calls app services that orchestrate these APIs.
6. Coordinator resolves contract changes and integrates feature branches through pull requests.

Start integration with small synthetic data before using the full dataset.
