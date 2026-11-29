"""
tests/test_preprocessing_consistency.py
Verify preprocessing is deterministic and consistent.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
from preprocessing import (
    normalize_text, hash_text, preprocess_single,
    preprocess_batch, extract_text_column, has_text_column,
)


def test_normalize_text_strips_whitespace():
    assert normalize_text("  hello  ") == "hello"


def test_normalize_text_handles_none():
    result = normalize_text(None)
    assert result == ""


def test_hash_text_deterministic():
    h1 = hash_text("same text")
    h2 = hash_text("same text")
    assert h1 == h2


def test_hash_text_different_inputs():
    assert hash_text("text a") != hash_text("text b")


def test_preprocess_single_returns_required_keys():
    result = preprocess_single("Hello world")
    for key in ["normalized_text", "text_hash", "original_length", "was_truncated", "char_count"]:
        assert key in result


def test_preprocess_single_truncation():
    long_text = "a" * 5000
    result = preprocess_single(long_text, max_length=100)
    assert result["was_truncated"] is True
    assert len(result["normalized_text"]) <= 100


def test_preprocess_single_no_truncation():
    short_text = "Short text."
    result = preprocess_single(short_text, max_length=1000)
    assert result["was_truncated"] is False


def test_preprocess_batch_length():
    texts = ["text 1", "text 2", "text 3"]
    results = preprocess_batch(texts)
    assert len(results) == len(texts)


def test_extract_text_column_success():
    df = pd.DataFrame({"text": ["A", "B", "C"], "rating": [5, 4, 3]})
    texts = extract_text_column(df)
    assert texts == ["A", "B", "C"]


def test_extract_text_column_missing():
    df = pd.DataFrame({"rating": [5, 4, 3]})
    result = extract_text_column(df)
    assert result is None


def test_has_text_column_true():
    df = pd.DataFrame({"text": ["A"]})
    assert has_text_column(df) is True


def test_has_text_column_false():
    df = pd.DataFrame({"content": ["A"]})
    assert has_text_column(df) is False


def test_no_forbidden_columns_in_output():
    """Preprocessing output must NEVER contain rating, category, label_name."""
    result = preprocess_single("Some review text", max_length=100)
    for forbidden in ["rating", "category", "label_name", "label"]:
        assert forbidden not in result, f"Forbidden column '{forbidden}' found in preprocessing output"
