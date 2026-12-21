"""Illustrative combined risk scoring for FraudShield AI.

IMPORTANT SEMANTICS & LIMITATIONS:
- This module produces an EDUCATIONAL, ILLUSTRATIVE composite score for exploration.
- It keeps three values strictly separate:
  1. `fraud_probability`: supervised classifier probability in [0.0, 1.0].
  2. `anomaly_score`: optional unsupervised normalized anomaly score in [0.0, 1.0]
     (use `AnomalyDetectionResult.normalized_scores`, NOT raw `-decision_function` scores).
  3. `combined_risk_score`: weighted heuristic combination in [0.0, 1.0].
- Weights and risk bands are heuristic defaults, NOT learned parameters or calibrated
  fraud probabilities. Never use this output as proof of fraud or automated blocking.
"""

from __future__ import annotations

import math
import numbers

import numpy as np
from dataclasses import dataclass, field
from typing import Any, Mapping

DEFAULT_RISK_CONFIG: dict[str, Any] = {
    "fraud_weight": 0.75,
    "anomaly_weight": 0.25,
    "bands": {
        "low_max": 0.25,
        "medium_max": 0.50,
        "high_max": 0.75,
    },
}

DEFAULT_RISK_LIMITATIONS: list[str] = [
    "Illustrative heuristic only: weights and band cutoffs are not learned or empirically calibrated.",
    "Unusualness (`anomaly_score`) measures statistical rarity, not confirmed malicious intent.",
    "Combined risk scores are NOT calibrated probabilities and must not be used as proof of fraud.",
]


@dataclass
class RiskAssessment:
    """Structured output from `calculate_risk_score` keeping signals strictly separate."""

    fraud_probability: float
    anomaly_score: float | None
    combined_risk_score: float
    combined_risk_score_100: float
    risk_band: str  # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    formula: str
    weights_used: dict[str, float]
    bands_used: dict[str, float]
    is_illustrative: bool = True
    is_calibrated_probability: bool = False
    notes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize risk assessment fields as plain Python types for contract handoff."""
        return {
            "fraud_probability": self.fraud_probability,
            "anomaly_score": self.anomaly_score,
            "combined_risk_score": self.combined_risk_score,
            "combined_risk_score_100": self.combined_risk_score_100,
            "risk_band": self.risk_band,
            "formula": self.formula,
            "weights_used": dict(self.weights_used),
            "bands_used": dict(self.bands_used),
            "is_illustrative": self.is_illustrative,
            "is_calibrated_probability": self.is_calibrated_probability,
            "notes": list(self.notes),
            "limitations": list(self.limitations),
        }


def _validate_unit_float(value: Any, name: str) -> float:
    """Validate that `value` is a real finite number within [0.0, 1.0]."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"`{name}` must be a real number in [0.0, 1.0], got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"`{name}` must be finite, got {fval}.")
    if not 0.0 <= fval <= 1.0:
        raise ValueError(
            f"`{name}` must lie in [0.0, 1.0], got {fval}. "
            "Pass normalized anomaly scores (`normalized_scores`) rather than raw decision scores."
        )
    return fval


def _assign_risk_band(score: float, low_max: float, medium_max: float, high_max: float) -> str:
    if score < low_max:
        return "LOW"
    if score < medium_max:
        return "MEDIUM"
    if score < high_max:
        return "HIGH"
    return "CRITICAL"


def calculate_risk_score(
    fraud_probability: float,
    anomaly_score: float | None = None,
    config: Mapping[str, Any] | None = None,
) -> RiskAssessment:
    """Compute an illustrative risk score while preserving supervised and anomaly signals separately.

    Formula:
    - When `anomaly_score` is provided (normalized in [0.0, 1.0]):
      `combined_risk_score = fraud_weight * fraud_probability + anomaly_weight * anomaly_score`
    - When `anomaly_score` is None:
      `combined_risk_score = fraud_probability` (effective weights: 1.0 fraud, 0.0 anomaly)
    """
    prob = _validate_unit_float(fraud_probability, "fraud_probability")
    anom = (
        _validate_unit_float(anomaly_score, "anomaly_score")
        if anomaly_score is not None
        else None
    )

    fraud_weight = float(DEFAULT_RISK_CONFIG["fraud_weight"])
    anomaly_weight = float(DEFAULT_RISK_CONFIG["anomaly_weight"])
    bands = dict(DEFAULT_RISK_CONFIG["bands"])

    if config is not None:
        if "fraud_weight" in config:
            fraud_weight = float(config["fraud_weight"])
        if "anomaly_weight" in config:
            anomaly_weight = float(config["anomaly_weight"])
        if "bands" in config:
            bands.update({k: float(v) for k, v in dict(config["bands"]).items()})

    if not (math.isfinite(fraud_weight) and math.isfinite(anomaly_weight)):
        raise ValueError("Weights must be finite numbers.")
    if fraud_weight < 0.0 or anomaly_weight < 0.0:
        raise ValueError("Weights must be non-negative.")
    if not math.isclose(fraud_weight + anomaly_weight, 1.0, abs_tol=1e-6):
        raise ValueError(
            f"`fraud_weight` + `anomaly_weight` must equal 1.0, got {fraud_weight + anomaly_weight:.6f}."
        )

    low_max = float(bands["low_max"])
    medium_max = float(bands["medium_max"])
    high_max = float(bands["high_max"])
    if not (0.0 < low_max < medium_max < high_max < 1.0):
        raise ValueError(
            "Risk band thresholds must satisfy 0.0 < low_max < medium_max < high_max < 1.0."
        )

    notes: list[str] = []
    if anom is None:
        combined = prob
        weights_used = {"fraud_weight": 1.0, "anomaly_weight": 0.0}
        formula = "combined_risk_score = fraud_probability (anomaly_score not provided)"
        notes.append("Anomaly signal unavailable; illustrative score uses fraud_probability only.")
    else:
        combined = fraud_weight * prob + anomaly_weight * anom
        combined = float(min(max(combined, 0.0), 1.0))
        weights_used = {"fraud_weight": fraud_weight, "anomaly_weight": anomaly_weight}
        formula = (
            f"combined_risk_score = {fraud_weight:.2f} * fraud_probability "
            f"+ {anomaly_weight:.2f} * anomaly_score"
        )

    band = _assign_risk_band(combined, low_max, medium_max, high_max)
    return RiskAssessment(
        fraud_probability=prob,
        anomaly_score=anom,
        combined_risk_score=combined,
        combined_risk_score_100=round(combined * 100.0, 1),
        risk_band=band,
        formula=formula,
        weights_used=weights_used,
        bands_used={"low_max": low_max, "medium_max": medium_max, "high_max": high_max},
        notes=notes,
        limitations=list(DEFAULT_RISK_LIMITATIONS),
    )
