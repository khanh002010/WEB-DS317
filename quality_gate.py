"""
quality_gate.py
Input quality validation before inference.
Statuses: PASS / WARN / BLOCK
BLOCK inputs must NOT be sent to the model.
"""
import hashlib
from typing import Optional
import pandas as pd

MIN_LENGTH = 10
MAX_LENGTH = 4000
REQUIRED_COLUMNS = ["text"]
FORBIDDEN_COLUMNS_AS_FEATURE = ["rating", "category", "label_name", "label"]


class QualityResult:
    def __init__(self, status: str, reasons: list, text_hash: Optional[str] = None):
        assert status in ("PASS", "WARN", "BLOCK")
        self.status = status
        self.reasons = reasons
        self.text_hash = text_hash

    def to_dict(self):
        return {
            "quality_status": self.status,
            "quality_reasons": self.reasons,
            "text_hash": self.text_hash,
        }


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def check_single(text, max_length: int = MAX_LENGTH, min_length: int = MIN_LENGTH) -> QualityResult:
    """Validate a single text input."""
    reasons = []

    if text is None or (not isinstance(text, str)):
        return QualityResult("BLOCK", ["null_or_non_string_input"])

    if len(text.strip()) == 0:
        return QualityResult("BLOCK", ["empty_or_whitespace_text"])

    # Try encoding
    try:
        encoded = text.encode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return QualityResult("BLOCK", ["encoding_error"])

    stripped = text.strip()

    if len(stripped) < min_length:
        return QualityResult("BLOCK", ["text_too_short", f"min={min_length} chars"])

    text_hash = _hash(stripped)

    if len(stripped) > max_length:
        reasons.append(f"text_exceeds_max_length (max={max_length}), will_be_truncated")
        return QualityResult("WARN", reasons, text_hash)

    return QualityResult("PASS", reasons, text_hash)


def check_batch(texts: list, max_length: int = MAX_LENGTH, min_length: int = MIN_LENGTH) -> list:
    """Validate a list of texts. Returns list of QualityResult."""
    results = []
    seen_hashes = {}

    for i, text in enumerate(texts):
        result = check_single(text, max_length, min_length)

        # Duplicate detection
        if result.text_hash and result.text_hash in seen_hashes:
            if result.status == "PASS":
                result.status = "WARN"
            result.reasons.append(f"duplicate_of_row_{seen_hashes[result.text_hash]}")
        elif result.text_hash:
            seen_hashes[result.text_hash] = i

        results.append(result)

    return results


def check_dataframe_schema(df: pd.DataFrame) -> dict:
    """
    Validate DataFrame has required columns and no forbidden columns used as features.
    Returns {'schema_ok': bool, 'missing_columns': list, 'warnings': list}
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    warnings = []

    # Warn about forbidden columns being present (not fatal, but log it)
    for col in FORBIDDEN_COLUMNS_AS_FEATURE:
        if col in df.columns:
            warnings.append(f"column '{col}' present but will NOT be used as model input")

    return {
        "schema_ok": len(missing) == 0,
        "missing_columns": missing,
        "warnings": warnings,
    }


def summarize_batch_quality(results: list) -> dict:
    """Aggregate quality stats for a batch."""
    total = len(results)
    counts = {"PASS": 0, "WARN": 0, "BLOCK": 0}
    for r in results:
        counts[r.status] += 1
    return {
        "total": total,
        "pass_count": counts["PASS"],
        "warn_count": counts["WARN"],
        "block_count": counts["BLOCK"],
        "pass_rate": counts["PASS"] / total if total > 0 else 0.0,
        "block_rate": counts["BLOCK"] / total if total > 0 else 0.0,
    }
