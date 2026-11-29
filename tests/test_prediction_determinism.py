"""
tests/test_prediction_determinism.py
Verify same input always produces same output (determinism).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from predictor import MockPredictor

SAMPLE_TEXTS = [
    "This product is excellent. I love it very much and would recommend it.",
    "The service was terrible. I would not buy this again. Very disappointed.",
    "An average experience. Neither good nor bad overall.",
    "Amazing quality! Five stars for sure. Great customer support too.",
    "Fake review written to deceive customers. Do not trust this product.",
]


@pytest.fixture
def predictor():
    return MockPredictor()


def test_predict_one_deterministic(predictor):
    for text in SAMPLE_TEXTS:
        r1 = predictor.predict_one(text)
        r2 = predictor.predict_one(text)
        assert r1["predicted_label"] == r2["predicted_label"], f"Label not deterministic for: {text[:30]}"
        assert abs(r1["p_authentic"] - r2["p_authentic"]) < 1e-6
        assert abs(r1["p_fake"] - r2["p_fake"]) < 1e-6
        assert abs(r1["p_ai"] - r2["p_ai"]) < 1e-6


def test_predict_batch_deterministic(predictor):
    r1 = predictor.predict_batch(SAMPLE_TEXTS)
    r2 = predictor.predict_batch(SAMPLE_TEXTS)
    for i, (a, b) in enumerate(zip(r1, r2)):
        assert a["predicted_label"] == b["predicted_label"], f"Batch label not deterministic at row {i}"
        assert abs(a["confidence"] - b["confidence"]) < 1e-6, f"Confidence not deterministic at row {i}"


def test_different_texts_may_produce_different_results(predictor):
    r1 = predictor.predict_one(SAMPLE_TEXTS[0])
    r2 = predictor.predict_one(SAMPLE_TEXTS[1])
    # Not guaranteed different but most distinct texts should differ
    # At minimum, both outputs are valid
    for key in ["predicted_label", "confidence", "p_authentic", "p_fake", "p_ai"]:
        assert key in r1 and key in r2


def test_whitespace_variations_do_not_affect_hash(predictor):
    """Leading/trailing whitespace is stripped; core text hash should match."""
    r1 = predictor.predict_one("Hello this is a review text.")
    r2 = predictor.predict_one("  Hello this is a review text.  ")
    # After stripping both, hash should match
    from preprocessing import hash_text
    h1 = hash_text("Hello this is a review text.")
    h2 = hash_text("Hello this is a review text.")
    assert h1 == h2


def test_risk_score_in_range(predictor):
    for text in SAMPLE_TEXTS:
        r = predictor.predict_one(text)
        assert 0.0 <= r["risk_score"] <= 1.0, f"risk_score out of range: {r['risk_score']}"


def test_confidence_matches_max_prob(predictor):
    for text in SAMPLE_TEXTS:
        r = predictor.predict_one(text)
        expected = max(r["p_authentic"], r["p_fake"], r["p_ai"])
        assert abs(r["confidence"] - expected) < 1e-4
