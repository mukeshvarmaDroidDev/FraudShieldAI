"""Public interface for FraudShield AI model explainability and illustrative risk scoring."""

from src.explainability.feature_importance import (
    FeatureImportanceItem,
    FeatureImportanceReport,
    compute_permutation_importance,
    extract_feature_importance,
)
from src.explainability.local_explanations import (
    Explanation,
    FeatureContribution,
    explain_prediction,
)
from src.explainability.risk_scoring import (
    DEFAULT_RISK_CONFIG,
    RiskAssessment,
    calculate_risk_score,
)

__all__ = [
    "FeatureImportanceItem",
    "FeatureImportanceReport",
    "extract_feature_importance",
    "compute_permutation_importance",
    "FeatureContribution",
    "Explanation",
    "explain_prediction",
    "DEFAULT_RISK_CONFIG",
    "RiskAssessment",
    "calculate_risk_score",
]
