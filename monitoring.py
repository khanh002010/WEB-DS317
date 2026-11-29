"""
monitoring.py
Compute monitoring metrics from audit log and batch results.
Never computes Macro-F1 without real labels (delayed label pattern).
"""
import os
import json
import statistics
from collections import Counter
from typing import Optional

DEFAULT_LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "audit_log.jsonl")

LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}


def _read_all_logs(log_path: str = None) -> list:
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
    return entries


def get_monitoring_snapshot(log_path: str = None, batch_results: list = None) -> dict:
    """
    Returns monitoring metrics dict.
    If batch_results provided, uses them instead of log.
    Never computes Macro-F1 without real delayed labels.
    """
    if batch_results is not None:
        entries = batch_results
    else:
        entries = _read_all_logs(log_path)

    if not entries:
        return {
            "total_requests": 0,
            "status": "NO_DATA",
            "note": "No audit log entries found.",
        }

    total = len(entries)

    # Quality distribution
    quality_counts = Counter(e.get("quality_status", "UNKNOWN") for e in entries)
    missing_rate = quality_counts.get("BLOCK", 0) / total if total > 0 else 0.0

    # Label distribution (predictions only)
    label_counts = Counter()
    confidences = []
    risk_scores = []
    latencies = []
    human_review_count = 0

    for e in entries:
        label = e.get("predicted_label")
        if label is not None:
            label_counts[int(label)] += 1
        conf = e.get("confidence")
        if conf is not None:
            confidences.append(float(conf))
        risk = e.get("risk_score")
        if risk is not None:
            risk_scores.append(float(risk))
        lat = e.get("latency_ms")
        if lat is not None:
            latencies.append(float(lat))
        action = e.get("business_action", "")
        if action == "human_review":
            human_review_count += 1

    human_review_rate = human_review_count / total if total > 0 else 0.0

    label_dist = {LABEL_MAP.get(k, str(k)): v for k, v in label_counts.items()}

    # Latency percentiles
    latency_p50 = statistics.median(latencies) if latencies else None
    latency_p95 = sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) >= 20 else None

    # Confidence
    conf_mean = statistics.mean(confidences) if confidences else None

    # Overall health status
    warn_missing = 0.05
    warn_hr = 0.30
    warn_conf_low = 0.55
    health = "NORMAL"
    warnings = []
    if missing_rate > warn_missing:
        warnings.append(f"high_block_rate ({missing_rate:.1%})")
        health = "WARNING"
    if human_review_rate > warn_hr:
        warnings.append(f"high_human_review_rate ({human_review_rate:.1%})")
        health = "WARNING"
    if conf_mean is not None and conf_mean < warn_conf_low:
        warnings.append(f"low_mean_confidence ({conf_mean:.3f})")
        health = "WARNING"

    return {
        "total_requests": total,
        "quality_distribution": dict(quality_counts),
        "block_rate": round(missing_rate, 4),
        "label_distribution": label_dist,
        "human_review_rate": round(human_review_rate, 4),
        "confidence_mean": round(conf_mean, 4) if conf_mean is not None else None,
        "latency_p50_ms": round(latency_p50, 2) if latency_p50 is not None else None,
        "latency_p95_ms": round(latency_p95, 2) if latency_p95 is not None else None,
        "macro_f1_offline": "pending_delayed_labels",
        "health_status": health,
        "warnings": warnings,
        "note": "Macro-F1 not computed online — delayed label pattern. Health thresholds from config_demo.json.",
    }
