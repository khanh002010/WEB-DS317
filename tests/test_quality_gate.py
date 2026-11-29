"""
tests/test_quality_gate.py
Test quality gate logic for all edge cases.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
from quality_gate import (
    check_single, check_batch, check_dataframe_schema,
    summarize_batch_quality, QualityResult,
)


def test_valid_text_passes():
    result = check_single("This is a valid review with enough characters.")
    assert result.status == "PASS"


def test_null_input_blocked():
    result = check_single(None)
    assert result.status == "BLOCK"
    assert any("null" in r or "non_string" in r for r in result.reasons)


def test_empty_string_blocked():
    result = check_single("")
    assert result.status == "BLOCK"


def test_whitespace_only_blocked():
    result = check_single("   \t\n  ")
    assert result.status == "BLOCK"


def test_too_short_blocked():
    result = check_single("Hi")  # < 10 chars
    assert result.status == "BLOCK"
    assert any("short" in r for r in result.reasons)


def test_long_text_warns():
    long_text = "a" * 5000
    result = check_single(long_text, max_length=100)
    assert result.status == "WARN"
    assert any("max_length" in r or "truncat" in r for r in result.reasons)


def test_unicode_emoji_passes():
    result = check_single("Great product! 👍🎉 Very happy with it. Absolutely love it!")
    assert result.status in ("PASS", "WARN")


def test_check_batch_duplicate_detection():
    texts = ["Duplicate text here, good review!", "Duplicate text here, good review!"]
    results = check_batch(texts)
    assert results[1].status in ("WARN", "BLOCK")
    assert any("duplicate" in r for r in results[1].reasons)


def test_check_dataframe_missing_text_column():
    df = pd.DataFrame({"content": ["A", "B"], "rating": [5, 4]})
    result = check_dataframe_schema(df)
    assert not result["schema_ok"]
    assert "text" in result["missing_columns"]


def test_check_dataframe_valid():
    df = pd.DataFrame({"text": ["Review A", "Review B"]})
    result = check_dataframe_schema(df)
    assert result["schema_ok"]


def test_check_dataframe_warns_forbidden_columns():
    df = pd.DataFrame({"text": ["A"], "rating": [5], "label": [0]})
    result = check_dataframe_schema(df)
    assert result["schema_ok"]  # Still OK
    assert len(result["warnings"]) > 0  # Warns about forbidden cols


def test_summarize_batch_quality():
    texts = ["Good review here!", "", "   ", "Another valid review for testing!"]
    results = check_batch(texts)
    summary = summarize_batch_quality(results)
    assert summary["total"] == 4
    assert summary["pass_count"] + summary["warn_count"] + summary["block_count"] == 4


def test_quality_result_to_dict():
    qr = QualityResult("PASS", [], "abc123")
    d = qr.to_dict()
    assert d["quality_status"] == "PASS"
    assert d["text_hash"] == "abc123"
