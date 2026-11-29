"""
preprocessing.py
Text preprocessing for the 3-class review classification demo.
Only accepts 'text' column. Never uses rating, category, label_name, or label as features.
"""
import hashlib
import unicodedata
import re
from typing import Optional

LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}


def normalize_text(text: str) -> str:
    """Minimal normalization: NFC unicode, strip leading/trailing whitespace."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.strip()
    return text


def hash_text(text: str) -> str:
    """SHA-256 hash of text for audit logging. Never log raw text."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def truncate_text(text: str, max_length: int) -> str:
    """Truncate text to max_length characters (not tokens)."""
    return text[:max_length]


def preprocess_single(text: str, max_length: int = 4000) -> dict:
    """
    Preprocess a single text input.
    Returns dict with normalized_text, text_hash, original_length, was_truncated.
    Does NOT return label, rating, category, label_name.
    """
    raw_text = text if isinstance(text, str) else ""
    normalized = normalize_text(raw_text)
    original_length = len(normalized)
    was_truncated = False

    if len(normalized) > max_length:
        normalized = truncate_text(normalized, max_length)
        was_truncated = True

    text_hash = hash_text(normalized)

    return {
        "normalized_text": normalized,
        "text_hash": text_hash,
        "original_length": original_length,
        "was_truncated": was_truncated,
        "char_count": len(normalized),
    }


def preprocess_batch(texts: list, max_length: int = 4000) -> list:
    """Preprocess a batch of texts. Returns list of dicts."""
    return [preprocess_single(t, max_length) for t in texts]


def extract_text_column(df) -> Optional[list]:
    """
    Safely extract text column from DataFrame.
    Only reads 'text'. Ignores rating, category, label, label_name.
    Returns list of strings or None if 'text' column missing.
    """
    if "text" not in df.columns:
        return None
    return df["text"].fillna("").astype(str).tolist()


def has_text_column(df) -> bool:
    return "text" in df.columns
