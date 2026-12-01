"""
audit_logger.py
Append-only JSONL audit log. Never stores raw review text.
Each entry stores SHA-256 input_hash/text_hash and metadata only.
Schema aligned with TIEN_DO_B8.md Section 2:
  request_id, timestamp, input_hash, quality_status, model_version,
  predicted_label, probabilities, risk_score, business_action, latency_ms, error_code
"""
import json
import os
import uuid
from datetime import datetime, timezone


DEFAULT_LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
DEFAULT_LOG_FILE = os.path.join(DEFAULT_LOG_DIR, "audit_log.jsonl")


def _ensure_log_dir(log_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)


def build_log_entry(
    text_hash: str,
    quality_status: str,
    prediction: dict,
    error_code: str = None,
    row_id: str = None,
    session_id: str = None,
    text_length: int = None,
) -> dict:
    """
    Build sanitized audit log entry. NEVER includes raw review text.
    """
    resolved_hash = text_hash or prediction.get("input_text_hash") or prediction.get("text_hash") or ""
    if error_code is None and quality_status == "BLOCK":
        reasons = prediction.get("quality_reasons") or []
        error_code = reasons[0] if reasons else "quality_gate_block"

    return {
        "request_id": prediction.get("request_id") or str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "row_id": row_id,
        "session_id": session_id,
        "input_hash": resolved_hash,
        "text_hash": resolved_hash,
        "text_length": int(text_length) if text_length is not None else prediction.get("text_length"),
        "quality_status": quality_status,
        "model_name": prediction.get("model_name", "unknown"),
        "model_version": prediction.get("model_version", "unknown"),
        "checkpoint_sha256": prediction.get("checkpoint_sha256", "unknown"),
        "predicted_label": prediction.get("predicted_label"),
        "predicted_label_name": prediction.get("predicted_label_name"),
        "probabilities": {
            "p_authentic": prediction.get("p_authentic"),
            "p_fake": prediction.get("p_fake"),
            "p_ai": prediction.get("p_ai"),
        },
        "confidence": prediction.get("confidence"),
        "risk_score": prediction.get("risk_score"),
        "business_action": prediction.get("business_action"),
        "latency_ms": prediction.get("latency_ms"),
        "device": prediction.get("device"),
        "vram_allocated_mb": prediction.get("vram_allocated_mb"),
        "vram_peak_mb": prediction.get("vram_peak_mb"),
        "ram_rss_mb": prediction.get("ram_rss_mb"),
        "error_code": error_code,
    }


def append_log(entry: dict, log_path: str = None):
    """Append a single entry to JSONL audit log."""
    if log_path is None:
        log_path = DEFAULT_LOG_FILE
    _ensure_log_dir(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def log_prediction(
    text_hash: str,
    quality_status: str,
    prediction: dict,
    error_code: str = None,
    row_id: str = None,
    session_id: str = None,
    log_path: str = None,
    text_length: int = None,
):
    """Build and append a prediction audit log entry."""
    entry = build_log_entry(
        text_hash=text_hash,
        quality_status=quality_status,
        prediction=prediction,
        error_code=error_code,
        row_id=row_id,
        session_id=session_id,
        text_length=text_length,
    )
    append_log(entry, log_path)
    return entry


def read_recent_logs(log_path: str = None, n: int = 100) -> list:
    """Read the last n entries from the audit log."""
    if log_path is None:
        log_path = DEFAULT_LOG_FILE
    if not os.path.exists(log_path):
        return []
    entries = []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except Exception:
        return []
    return entries[-n:]
