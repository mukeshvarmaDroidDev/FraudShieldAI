# Project overview

## Problem
Fraud detection is a highly imbalanced classification problem: fraudulent examples are typically much rarer than legitimate transactions. A useful prototype should evaluate minority-class detection, not optimize accuracy alone.

## Scope for the eight-day prototype
- Inspect and validate one approved anonymized public dataset.
- Establish reproducible train/validation/test splits.
- Train baseline supervised models.
- Train an Isolation Forest anomaly detector.
- Compare models with appropriate metrics.
- Build a Streamlit dashboard to explore data and predictions.
- Document limitations and reproducibility.

## Out of scope
Real payment processing, live bank integrations, automated blocking of transactions, production deployment, causal explanations, and claims of real-world fraud prevention.

## Dataset gate
Before use, record the exact dataset source, version/date, license/terms, checksum if practical, and any preprocessing already applied. Do not assume a dataset's license or provenance. Keep raw data out of Git.
