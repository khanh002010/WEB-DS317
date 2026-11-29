"""
risk_policy.py
Risk scoring and business action assignment for predictions.
Thresholds are loaded from config_demo.json (validation-derived, NOT from test set).
"""
import json
import os

DEFAULT_THRESHOLD_LOW = 0.60
DEFAULT_RISK_REVIEW = 0.60

LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}


def load_thresholds(config_path: str = None) -> dict:
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "config_demo.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg.get("thresholds", {})
    except Exception:
        return {}


def compute_risk_score(predicted_label: int, confidence: float, quality_status: str) -> float:
    """
    Triage proxy risk score (NOT a calibrated fraud probability).
    Higher = needs more attention.
    Formula:
      - Base: 1 - confidence
      - Human_Fake (1): add 0.3
      - AI_Generated (2): add 0.1
      - WARN quality: add 0.1
      Clamp to [0, 1].
    """
    base = 1.0 - confidence
    bonus = 0.0
    if predicted_label == 1:
        bonus += 0.30
    elif predicted_label == 2:
        bonus += 0.10
    if quality_status == "WARN":
        bonus += 0.10
    return min(1.0, max(0.0, base + bonus))


def assign_business_action(
    predicted_label: int,
    confidence: float,
    quality_status: str,
    risk_score: float,
    thresholds: dict = None,
) -> str:
    """
    Assign business action from prediction result.
    Logic order:
      1. BLOCK → reject_input_and_log
      2. confidence < threshold_low → human_review
      3. label == 1 → fraud_review
      4. label == 2 → content_review
      5. label == 0 → allow_with_sampling
    """
    if thresholds is None:
        thresholds = {}

    threshold_low = thresholds.get("confidence_low", DEFAULT_THRESHOLD_LOW)

    if quality_status == "BLOCK":
        return "reject_input_and_log"

    if confidence < threshold_low:
        return "human_review"

    if predicted_label == 1:
        return "fraud_review"

    if predicted_label == 2:
        return "content_review"

    return "allow_with_sampling"


def apply_policy(prediction: dict, thresholds: dict = None) -> dict:
    """
    Apply risk policy to a prediction dict.
    Adds: risk_score, business_action.
    Does NOT overwrite predicted_label or probabilities.
    """
    if thresholds is None:
        thresholds = load_thresholds()

    label = prediction.get("predicted_label", 0)
    confidence = prediction.get("confidence", 0.0)
    quality_status = prediction.get("quality_status", "PASS")

    risk_score = compute_risk_score(label, confidence, quality_status)
    business_action = assign_business_action(label, confidence, quality_status, risk_score, thresholds)

    prediction["risk_score"] = round(risk_score, 4)
    prediction["business_action"] = business_action
    return prediction


def should_human_review(prediction: dict, thresholds: dict = None) -> bool:
    """Return True if this prediction should go to human review queue."""
    if thresholds is None:
        thresholds = load_thresholds()
    threshold_low = thresholds.get("confidence_low", DEFAULT_THRESHOLD_LOW)
    risk_threshold = thresholds.get("risk_score_review", DEFAULT_RISK_REVIEW)

    return (
        prediction.get("quality_status") in ("WARN", "BLOCK")
        or prediction.get("confidence", 1.0) < threshold_low
        or prediction.get("predicted_label") in (1, 2)
        or prediction.get("risk_score", 0.0) >= risk_threshold
    )
