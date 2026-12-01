"""
monitoring.py
Compute monitoring metrics from audit log and batch results, plus live GPU VRAM / process RAM usage.
Metrics tracked:
- block / missing rate
- label distribution
- human-review rate
- confidence distribution
- text-length PSI vs train-only quantiles from config_demo.json
- latency p50 / p95
- GPU VRAM allocated / peak (when CUDA available) & process RAM RSS (MB)
- model version and health status (NORMAL / WARNING / RETRAIN_REVIEW)
Never computes Macro-F1 without real delayed labels.
"""
import json
import math
import os
import statistics
import sys
from collections import Counter
from typing import Optional

DEFAULT_LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "audit_log.jsonl")
DEFAULT_CONFIG_FILE = os.path.join(os.path.dirname(__file__), "config_demo.json")

LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}


def _get_process_ram_mb() -> Optional[float]:
    """Read current process working-set / RSS memory in MB using OS stdlib (no psutil required)."""
    try:
        if sys.platform == "win32":
            import ctypes
            import ctypes.wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            handle = k32.GetCurrentProcess()
            k32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                ctypes.wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 ** 2), 2)
        elif sys.platform != "emscripten":
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes; Linux reports kilobytes
            divisor = (1024 ** 2) if sys.platform == "darwin" else 1024.0
            return round(rss / divisor, 2)
    except Exception:
        pass
    return None


def get_resource_usage(device_str: Optional[str] = None) -> dict:
    """
    Sample current GPU VRAM (if PyTorch CUDA is active) and process RAM (MB).
    Safe on CPU-only, CI, and Pyodide/stlite environments.
    """
    ram_rss_mb = _get_process_ram_mb()

    vram_allocated_mb = None
    vram_reserved_mb = None
    vram_peak_mb = None
    vram_total_mb = None
    resolved_device = device_str or ("wasm/cpu" if sys.platform == "emscripten" else "cpu")
    vram_status = "WASM/Browser (không dùng VRAM)" if sys.platform == "emscripten" else "CPU mode (0 MB VRAM)"

    if "torch" in sys.modules or (device_str and "cuda" in str(device_str).lower()):
        try:
            import torch

            if torch.cuda.is_available():
                dev_idx = torch.cuda.current_device()
                resolved_device = f"cuda:{dev_idx}"
                vram_allocated_mb = round(torch.cuda.memory_allocated(dev_idx) / (1024 ** 2), 2)
                vram_reserved_mb = round(torch.cuda.memory_reserved(dev_idx) / (1024 ** 2), 2)
                vram_peak_mb = round(torch.cuda.max_memory_allocated(dev_idx) / (1024 ** 2), 2)
                props = torch.cuda.get_device_properties(dev_idx)
                vram_total_mb = round(props.total_memory / (1024 ** 2), 2)
                vram_status = f"CUDA active ({props.name})"
            else:
                vram_allocated_mb = 0.0
                vram_peak_mb = 0.0
                vram_status = "CPU mode (0.0 MB GPU VRAM)"
        except Exception:
            pass
    elif sys.platform != "emscripten":
        vram_allocated_mb = 0.0
        vram_peak_mb = 0.0

    return {
        "device": resolved_device,
        "vram_allocated_mb": vram_allocated_mb,
        "vram_reserved_mb": vram_reserved_mb,
        "vram_peak_mb": vram_peak_mb,
        "vram_total_mb": vram_total_mb,
        "vram_status": vram_status,
        "ram_rss_mb": ram_rss_mb,
    }


def _load_monitoring_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = DEFAULT_CONFIG_FILE
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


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


def compute_length_psi(lengths: list, psi_baseline: dict) -> dict:
    """
    Compute Population Stability Index (PSI) on character lengths against
    pre-computed train-only decile edges. Pure stdlib math (no numpy needed in stlite).
    """
    edges = psi_baseline.get("edges") or []
    expected_props = psi_baseline.get("proportions") or []
    eps = float(psi_baseline.get("epsilon", 1e-6))
    min_batch = int(psi_baseline.get("min_batch_size", 10))

    if len(edges) < 2 or len(expected_props) != len(edges) - 1:
        return {"psi": None, "psi_status": "BASELINE_MISSING", "n_lengths": len(lengths)}

    if len(lengths) < min_batch:
        return {
            "psi": None,
            "psi_status": f"PENDING_MIN_BATCH ({len(lengths)}/{min_batch})",
            "n_lengths": len(lengths),
        }

    num_bins = len(expected_props)
    counts = [0] * num_bins
    for val in lengths:
        placed = False
        for b in range(num_bins):
            lo, hi = edges[b], edges[b + 1]
            if b == num_bins - 1:
                if lo <= val <= hi:
                    counts[b] += 1
                    placed = True
                    break
            else:
                if lo <= val < hi:
                    counts[b] += 1
                    placed = True
                    break
        if not placed:
            counts[-1] += 1

    obs_raw = [c + eps for c in counts]
    obs_total = sum(obs_raw)
    obs_props = [x / obs_total for x in obs_raw]

    exp_raw = [float(p) + eps for p in expected_props]
    exp_total = sum(exp_raw)
    exp_props = [x / exp_total for x in exp_raw]

    psi = sum((p - q) * math.log(p / q) for q, p in zip(exp_props, obs_props))
    psi_round = round(psi, 4)

    if psi_round >= 0.25:
        psi_status = "SIGNIFICANT_SHIFT"
    elif psi_round >= 0.10:
        psi_status = "MODERATE_SHIFT"
    else:
        psi_status = "NORMAL"

    return {
        "psi": psi_round,
        "psi_status": psi_status,
        "n_lengths": len(lengths),
        "baseline_source": psi_baseline.get("source", "train-only baseline"),
    }


def get_monitoring_snapshot(
    log_path: str = None,
    batch_results: list = None,
    config_path: str = None,
) -> dict:
    """
    Returns monitoring metrics dict.
    If batch_results provided, inspects them; otherwise reads audit log.
    Never computes Macro-F1 without real delayed labels.
    """
    cfg = _load_monitoring_config(config_path)
    mon_cfg = cfg.get("monitoring", {})
    psi_baseline = cfg.get("psi_baseline", {})
    live_res = get_resource_usage()

    if batch_results is not None:
        entries = batch_results
    else:
        entries = _read_all_logs(log_path)

    if not entries:
        return {
            "total_requests": 0,
            "status": "NO_DATA",
            "health_status": "NO_DATA",
            "macro_f1_offline": "pending_delayed_labels",
            "psi_text_length": None,
            "psi_status": "NO_DATA",
            "resource_usage": live_res,
            "warnings": [],
            "note": "No audit log entries found.",
        }

    total = len(entries)

    quality_counts = Counter(e.get("quality_status", "UNKNOWN") for e in entries)
    missing_rate = quality_counts.get("BLOCK", 0) / total if total > 0 else 0.0

    label_counts = Counter()
    confidences = []
    risk_scores = []
    latencies = []
    lengths = []
    vram_peaks = []
    ram_samples = []
    versions = Counter()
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
        tlen = e.get("text_length")
        if tlen is not None:
            lengths.append(int(tlen))
        vp = e.get("vram_peak_mb")
        if vp is not None:
            vram_peaks.append(float(vp))
        rm = e.get("ram_rss_mb")
        if rm is not None:
            ram_samples.append(float(rm))
        ver = e.get("model_version")
        if ver:
            versions[str(ver)] += 1
        if e.get("business_action", "") == "human_review":
            human_review_count += 1

    human_review_rate = human_review_count / total if total > 0 else 0.0
    label_dist = {LABEL_MAP.get(k, str(k)): v for k, v in sorted(label_counts.items())}

    latency_p50 = statistics.median(latencies) if latencies else None
    latency_p95 = sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))] if len(latencies) >= 20 else None
    conf_mean = statistics.mean(confidences) if confidences else None

    vram_peak_max = round(max(vram_peaks), 2) if vram_peaks else live_res.get("vram_peak_mb")
    ram_rss_latest = round(ram_samples[-1], 2) if ram_samples else live_res.get("ram_rss_mb")

    psi_info = compute_length_psi(lengths, psi_baseline) if psi_baseline else {
        "psi": None, "psi_status": "NOT_CONFIGURED", "n_lengths": len(lengths)
    }

    warn_missing = float(mon_cfg.get("warn_missing_rate", 0.05))
    warn_hr = float(mon_cfg.get("warn_human_review_rate", 0.30))
    warn_conf_low = float(mon_cfg.get("warn_confidence_mean_low", 0.55))
    warn_psi_mod = float(mon_cfg.get("warn_psi_moderate", 0.10))
    warn_psi_retrain = float(mon_cfg.get("warn_psi_retrain", 0.25))

    warnings = []
    if missing_rate > warn_missing:
        warnings.append(f"high_block_rate ({missing_rate:.1%} > {warn_missing:.0%})")
    if human_review_rate > warn_hr:
        warnings.append(f"high_human_review_rate ({human_review_rate:.1%} > {warn_hr:.0%})")
    if conf_mean is not None and conf_mean < warn_conf_low:
        warnings.append(f"low_mean_confidence ({conf_mean:.3f} < {warn_conf_low:.2f})")

    psi_val = psi_info.get("psi")
    if psi_val is not None:
        if psi_val >= warn_psi_retrain:
            warnings.append(f"significant_length_psi ({psi_val:.4f} >= {warn_psi_retrain:.2f})")
        elif psi_val >= warn_psi_mod:
            warnings.append(f"moderate_length_psi ({psi_val:.4f} >= {warn_psi_mod:.2f})")

    if (psi_val is not None and psi_val >= warn_psi_retrain) or len(warnings) >= 3:
        health = "RETRAIN_REVIEW"
    elif warnings:
        health = "WARNING"
    else:
        health = "NORMAL"

    active_version = versions.most_common(1)[0][0] if versions else "unknown"

    return {
        "total_requests": total,
        "model_version": active_version,
        "quality_distribution": dict(quality_counts),
        "block_rate": round(missing_rate, 4),
        "label_distribution": label_dist,
        "human_review_rate": round(human_review_rate, 4),
        "confidence_mean": round(conf_mean, 4) if conf_mean is not None else None,
        "psi_text_length": psi_val,
        "psi_status": psi_info.get("psi_status"),
        "psi_baseline_source": psi_info.get("baseline_source"),
        "latency_p50_ms": round(latency_p50, 2) if latency_p50 is not None else None,
        "latency_p95_ms": round(latency_p95, 2) if latency_p95 is not None else None,
        "vram_peak_mb": vram_peak_max,
        "vram_allocated_mb": live_res.get("vram_allocated_mb"),
        "vram_total_mb": live_res.get("vram_total_mb"),
        "vram_status": live_res.get("vram_status"),
        "ram_rss_mb": ram_rss_latest,
        "resource_usage": live_res,
        "macro_f1_offline": "pending_delayed_labels",
        "health_status": health,
        "warnings": warnings,
        "note": "Macro-F1 not computed online — delayed label pattern. Health & PSI thresholds from config_demo.json.",
    }
