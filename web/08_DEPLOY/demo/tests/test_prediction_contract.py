"""
tests/test_prediction_contract.py
Verify that predict_one and predict_batch return correct output schema.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from predictor import MockPredictor

REQUIRED_KEYS = [
    "predicted_label", "predicted_label_name", "p_authentic", "p_fake",
    "p_ai", "confidence", "risk_score", "quality_status", "business_action",
    "model_name", "model_version", "checkpoint_sha256", "latency_ms",
]
LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}


@pytest.fixture
def predictor():
    return MockPredictor()


def test_predict_one_returns_all_required_keys(predictor):
    result = predictor.predict_one("This is a great product!")
    for key in REQUIRED_KEYS:
        assert key in result, f"Missing key: {key}"


def test_predict_one_probabilities_sum_to_one(predictor):
    result = predictor.predict_one("Test review text for probability check.")
    p_a = result["p_authentic"]
    p_f = result["p_fake"]
    p_ai = result["p_ai"]
    assert abs(p_a + p_f + p_ai - 1.0) < 1e-4, f"Probs don't sum to 1: {p_a+p_f+p_ai}"


def test_predict_one_probabilities_in_range(predictor):
    result = predictor.predict_one("Another review text.")
    for key in ["p_authentic", "p_fake", "p_ai"]:
        v = result[key]
        assert 0.0 <= v <= 1.0, f"{key}={v} out of [0,1]"


def test_predict_one_confidence_is_max_prob(predictor):
    result = predictor.predict_one("Check confidence equals max prob.")
    expected = max(result["p_authentic"], result["p_fake"], result["p_ai"])
    assert abs(result["confidence"] - expected) < 1e-4


def test_predict_one_label_name_matches_label(predictor):
    result = predictor.predict_one("Label name should match label int.")
    assert result["predicted_label_name"] == LABEL_MAP[result["predicted_label"]]


def test_predict_one_valid_quality_status(predictor):
    result = predictor.predict_one("Valid text for quality check.")
    assert result["quality_status"] in ("PASS", "WARN", "BLOCK")


def test_predict_one_valid_business_action(predictor):
    result = predictor.predict_one("Valid text for action check.")
    valid_actions = {"reject_input_and_log", "human_review", "fraud_review",
                     "content_review", "allow_with_sampling"}
    assert result["business_action"] in valid_actions


def test_predict_batch_returns_list(predictor):
    texts = ["Review A", "Review B", "Review C"]
    results = predictor.predict_batch(texts)
    assert isinstance(results, list)
    assert len(results) == len(texts)


def test_predict_batch_each_has_schema(predictor):
    texts = ["Review text one.", "Review text two."]
    results = predictor.predict_batch(texts)
    for result in results:
        for key in REQUIRED_KEYS:
            assert key in result, f"Missing key: {key}"


def test_block_input_no_inference(predictor):
    """BLOCK inputs should not return model probabilities."""
    result = predictor.predict_one("")
    assert result["quality_status"] == "BLOCK"
    assert result["predicted_label"] is None
    assert result["p_authentic"] is None
    assert result["business_action"] == "reject_input_and_log"
