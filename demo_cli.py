"""
demo_cli.py
CLI interface for batch prediction.
Uses the EXACT SAME backend interface (predictor.run_batch_with_summary) as demo_app.py.
Cùng input + cùng config → output deterministic.

Usage:
  python demo_cli.py \\
    --input sample_data/demo_input_batch.csv \\
    --output outputs/demo_batch_results.csv \\
    --summary
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from model_loader import load_predictor
from monitoring import get_monitoring_snapshot, get_resource_usage
from predictor import OUTPUT_SCHEMA_COLUMNS, run_batch_with_summary  # noqa: F401


def run_batch_cli(
    input_path: str,
    output_path: str,
    log_path: str = None,
    session_id: str = None,
    strict: bool = False,
) -> dict:
    """Run batch prediction on CSV file using shared run_batch_with_summary pipeline."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path, encoding="utf-8")
    predictor = load_predictor(strict=strict)
    info = predictor.get_model_info()

    out_df, quality_summary, batch_log_entries, warnings = run_batch_with_summary(
        df=df,
        predictor=predictor,
        write_audit=True,
        log_path=log_path,
        session_id=session_id,
    )

    for w in warnings:
        print(f"[WARN] {w}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8")

    snap = get_monitoring_snapshot(batch_results=batch_log_entries)
    res_usage = get_resource_usage(info.get("device"))
    return {
        "input_file": input_path,
        "output_file": output_path,
        "total_rows": len(df),
        "quality_summary": quality_summary,
        "model_name": info.get("model_name", "unknown"),
        "model_version": info.get("model_version", "unknown"),
        "checkpoint_sha256": info.get("checkpoint_sha256", "unknown"),
        "demo_mode": bool(info.get("demo_mode", True)),
        "resource_usage": res_usage,
        "monitoring": snap,
    }


def main():
    parser = argparse.ArgumentParser(
        description="TV2 Review Classification Demo CLI — text-only, 3-class"
    )
    parser.add_argument("--input", required=True, help="Input CSV with 'text' column")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--log", default=None, help="Audit log JSONL path (optional)")
    parser.add_argument("--session-id", default=None, help="Session ID for audit log")
    parser.add_argument("--strict", action="store_true", help="Fail instead of falling back to mock if checkpoint missing")
    parser.add_argument("--summary", action="store_true", help="Print monitoring summary")

    args = parser.parse_args()

    print(f"[CLI] Input:  {args.input}", file=sys.stderr)
    print(f"[CLI] Output: {args.output}", file=sys.stderr)

    t0 = time.perf_counter()
    summary = run_batch_cli(
        args.input,
        args.output,
        log_path=args.log,
        session_id=args.session_id,
        strict=args.strict,
    )
    elapsed = time.perf_counter() - t0

    mode_banner = "DEMO MODE — MOCK PREDICTOR" if summary["demo_mode"] else f"REAL CHECKPOINT ({summary['model_version']})"
    print(f"[CLI] Mode:   {mode_banner}", file=sys.stderr)
    print(f"[CLI] Done in {elapsed:.2f}s", file=sys.stderr)
    print(f"[CLI] Total rows: {summary['total_rows']}", file=sys.stderr)
    print(
        f"[CLI] Quality: PASS={summary['quality_summary']['pass_count']}, "
        f"WARN={summary['quality_summary']['warn_count']}, "
        f"BLOCK={summary['quality_summary']['block_count']}",
        file=sys.stderr,
    )
    ru = summary.get("resource_usage", {})
    print(
        f"[CLI] Memory: device={ru.get('device')}, VRAM={ru.get('vram_allocated_mb')} MB "
        f"(peak={ru.get('vram_peak_mb')} MB), RAM={ru.get('ram_rss_mb')} MB",
        file=sys.stderr,
    )
    print(f"[CLI] Output written to: {summary['output_file']}", file=sys.stderr)

    if args.summary:
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
