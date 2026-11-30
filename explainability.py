"""
explainability.py
Non-causal supporting evidence and heuristic inspection signals for 3-class review triage.
Does NOT implement or claim causal explainability (SHAP / Integrated Gradients are not active).
"""
import math
from typing import Optional

from preprocessing import normalize_text
from risk_policy import load_thresholds

DEFAULT_TRAIN_MEAN_CHARS = 343.44

DISCLAIMER = (
    "Evidence hỗ trợ (heuristic/triage), không phải causal explanation. "
    "Token-level attribution (SHAP / Integrated Gradients) chưa được kích hoạt vì chưa benchmark."
)


def _length_bucket(char_count: int) -> str:
    if char_count < 100:
        return "Ngắn (<100 ký tự)"
    if char_count < 500:
        return "Trung bình (100-499 ký tự)"
    if char_count < 1500:
        return "Dài (500-1,499 ký tự)"
    return "Rất dài (>=1,500 ký tự)"


def explain_prediction(text: str, prediction: dict, thresholds: Optional[dict] = None) -> dict:
    """
    Build structured non-causal supporting evidence from text statistics,
    quality flags, probability margin, and risk triage components.
    """
    if thresholds is None:
        thresholds = load_thresholds()

    normalized = normalize_text(text if isinstance(text, str) else "")
    char_count = len(normalized)
    words = normalized.split() if normalized else []
    word_count = len(words)

    upper_chars = sum(1 for c in normalized if c.isupper())
    alpha_chars = sum(1 for c in normalized if c.isalpha())
    digit_chars = sum(1 for c in normalized if c.isdigit())
    exclam_count = normalized.count("!")
    question_count = normalized.count("?")

    upper_ratio = round(upper_chars / alpha_chars, 4) if alpha_chars > 0 else 0.0
    digit_ratio = round(digit_chars / char_count, 4) if char_count > 0 else 0.0

    quality_status = prediction.get("quality_status", "UNKNOWN")
    quality_reasons = list(prediction.get("quality_reasons") or [])

    p_map = {
        "Human_Authentic": prediction.get("p_authentic"),
        "Human_Fake": prediction.get("p_fake"),
        "AI_Generated": prediction.get("p_ai"),
    }
    valid_probs = [(lbl, float(val)) for lbl, val in p_map.items() if val is not None]
    valid_probs.sort(key=lambda x: x[1], reverse=True)

    if len(valid_probs) >= 2:
        top_label, top_prob = valid_probs[0]
        second_label, second_prob = valid_probs[1]
        margin = round(top_prob - second_prob, 4)
        entropy = round(
            -sum(p * math.log(max(p, 1e-12)) for _, p in valid_probs if p > 0),
            4,
        ) + 0.0
    elif len(valid_probs) == 1:
        top_label, top_prob = valid_probs[0]
        second_label, second_prob = None, None
        margin = None
        entropy = 0.0
    else:
        top_label, top_prob = None, None
        second_label, second_prob = None, None
        margin = None
        entropy = None

    confidence = prediction.get("confidence")
    predicted_label = prediction.get("predicted_label")
    risk_score = prediction.get("risk_score")

    if quality_status == "BLOCK":
        risk_breakdown = {
            "base_uncertainty": None,
            "label_bonus": 0.0,
            "quality_warn_bonus": 0.0,
            "blocked_override": 1.0,
            "source": "quality_gate BLOCK override (no model inference)",
        }
    else:
        conf_val = float(confidence or 0.0)
        label_bonus = 0.30 if predicted_label == 1 else (0.10 if predicted_label == 2 else 0.0)
        warn_bonus = 0.10 if quality_status == "WARN" else 0.0
        risk_breakdown = {
            "base_uncertainty": round(1.0 - conf_val, 4),
            "label_bonus": label_bonus,
            "quality_warn_bonus": warn_bonus,
            "triage_risk_score": risk_score,
            "source": "risk_policy.py heuristic proxy (NOT calibrated probability)",
        }

    notes = []
    if quality_status == "BLOCK":
        notes.append(f"Input bị chặn tại Quality Gate ({', '.join(quality_reasons)}); không chạy inference.")
    else:
        if margin is not None and margin < 0.15:
            notes.append(
                f"Biên xác suất giữa {top_label} và {second_label} hẹp ({margin:.4f} < 0.15) — độ mơ hồ cao."
            )
        if confidence is not None and float(confidence) < thresholds.get("confidence_low", 0.60):
            notes.append(
                f"Confidence ({float(confidence):.4f}) thấp hơn ngưỡng {thresholds.get('confidence_low', 0.60):.2f} -> chuyển human_review."
            )
        if quality_status == "WARN":
            notes.append(f"Quality Gate cảnh báo: {', '.join(quality_reasons)}.")
        if char_count > 0:
            notes.append(
                f"Độ dài review {char_count} ký tự ({_length_bucket(char_count)}), so với trung bình tập train ({DEFAULT_TRAIN_MEAN_CHARS:.0f} ký tự)."
            )

    return {
        "request_id": prediction.get("request_id"),
        "input_text_hash": prediction.get("input_text_hash") or prediction.get("text_hash"),
        "evidence_type": "heuristic_supporting_signals_only",
        "is_causal_explanation": False,
        "disclaimer": DISCLAIMER,
        "text_stats": {
            "char_count": char_count,
            "word_count": word_count,
            "length_bucket": _length_bucket(char_count),
            "uppercase_ratio": upper_ratio,
            "digit_ratio": digit_ratio,
            "exclamation_count": exclam_count,
            "question_count": question_count,
        },
        "probability_evidence": {
            "top_label": top_label,
            "top_prob": top_prob,
            "second_label": second_label,
            "second_prob": second_prob,
            "confidence_margin": margin,
            "predictive_entropy": entropy,
            "high_ambiguity": bool(margin is not None and margin < 0.15),
        },
        "quality_evidence": {
            "quality_status": quality_status,
            "quality_reasons": quality_reasons,
            "flag_count": len(quality_reasons),
        },
        "risk_evidence": risk_breakdown,
        "summary_notes": notes,
    }
