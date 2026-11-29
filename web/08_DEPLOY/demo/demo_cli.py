"""
demo_cli.py
CLI interface for batch prediction.
Uses the SAME backend modules as demo_app.py (Streamlit).
Cùng input + cùng config → output deterministic.

Usage:
  python 08_DEPLOY/demo/demo_cli.py \\
    --input 08_DEPLOY/demo/sample_data/demo_input_batch.csv \\
    --output 08_DEPLOY/demo/outputs/demo_batch_results.csv
"""
import sys
import os
import argparse
import json
import time
import csv

# Allow running from project root or demo/ directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from preprocessing import extract_text_column, has_text_column
from quality_gate import check_dataframe_schema, check_batch, summarize_batch_quality
from model_loader import load_predictor, get_model_manifest
from audit_logger import log_prediction
from monitoring import get_monitoring_snapshot


LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}

OUTPUT_SCHEMA_COLUMNS = [
    "row_id", "text_hash", "predicted_label", "predicted_label_name",
    "p_authentic", "p_fake", "p_ai", "confidence", "risk_score",
    "quality_status", "business_action", "model_version", "latency_ms",
]


def run_batch(input_path: str, output_path: str, log_path: str = None,
              config_path: str = None, session_id: str = None) -> dict:
    """
    Run batch prediction on CSV file.
    Returns summary dict.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path, encoding="utf-8")

    # Schema validation
    schema_check = check_dataframe_schema(df)
    if not schema_check["schema_ok"]:
        raise ValueError(
            f"Input CSV missing required columns: {schema_check['missing_columns']}. "
            "File must have a 'text' column."
        )

    if schema_check["warnings"]:
        for w in schema_check["warnings"]:
            print(f"[WARN] {w}", file=sys.stderr)

    texts = extract_text_column(df)
    n = len(texts)

    # Quality checks
    quality_results = check_batch(texts)
    quality_summary = summarize_batch_quality(quality_results)

    # Load predictor
    predictor = load_predictor()
    manifest = get_model_manifest()
    model_version = manifest.get("current_model", {}).get("version", "unknown")

    # Inference
    output_rows = []
    batch_log_entries = []

    for i, (text, qr) in enumerate(zip(texts, quality_results)):
        row_id = str(df.index[i]) if "row_id" not in df.columns else str(df["row_id"].iloc[i])

        if qr.status == "BLOCK":
            pred = {
                "predicted_label": None, "predicted_label_name": None,
                "p_authentic": None, "p_fake": None, "p_ai": None,
                "confidence": None, "risk_score": 1.0,
                "business_action": "reject_input_and_log",
                "model_name": manifest.get("current_model", {}).get("model_name", "unknown"),
                "model_version": model_version,
                "checkpoint_sha256": manifest.get("current_model", {}).get("checkpoint_sha256", ""),
                "latency_ms": 0.0,
                "quality_status": "BLOCK",
                "text_hash": qr.text_hash,
            }
        else:
            pred = predictor.predict_one(text)
            pred["quality_status"] = qr.status

        # Audit log
        entry = log_prediction(
            text_hash=qr.text_hash or pred.get("text_hash", ""),
            quality_status=qr.status,
            prediction=pred,
            row_id=row_id,
            session_id=session_id,
            log_path=log_path,
        )
        batch_log_entries.append(entry)

        output_rows.append({
            "row_id": row_id,
            "text_hash": qr.text_hash or pred.get("text_hash", ""),
            "predicted_label": pred.get("predicted_label"),
            "predicted_label_name": pred.get("predicted_label_name"),
            "p_authentic": pred.get("p_authentic"),
            "p_fake": pred.get("p_fake"),
            "p_ai": pred.get("p_ai"),
            "confidence": pred.get("confidence"),
            "risk_score": pred.get("risk_score"),
            "quality_status": qr.status,
            "business_action": pred.get("business_action"),
            "model_version": model_version,
            "latency_ms": pred.get("latency_ms"),
        })

    # Write output CSV
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out_df = pd.DataFrame(output_rows, columns=OUTPUT_SCHEMA_COLUMNS)
    out_df.to_csv(output_path, index=False, encoding="utf-8")

    summary = {
        "input_file": input_path,
        "output_file": output_path,
        "total_rows": n,
        "quality_summary": quality_summary,
        "model_version": model_version,
        "monitoring": get_monitoring_snapshot(batch_results=batch_log_entries),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="TV2 Review Classification Demo CLI — text-only, 3-class"
    )
    parser.add_argument("--input", required=True, help="Input CSV with 'text' column")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--log", default=None, help="Audit log JSONL path (optional)")
    parser.add_argument("--session-id", default=None, help="Session ID for audit log")
    parser.add_argument("--summary", action="store_true", help="Print monitoring summary")

    args = parser.parse_args()

    print(f"[CLI] Input:  {args.input}", file=sys.stderr)
    print(f"[CLI] Output: {args.output}", file=sys.stderr)
    print("[CLI] DEMO MODE — NOT FOR EVALUATION", file=sys.stderr)

    t0 = time.perf_counter()
    summary = run_batch(args.input, args.output, log_path=args.log, session_id=args.session_id)
    elapsed = time.perf_counter() - t0

    print(f"[CLI] Done in {elapsed:.2f}s", file=sys.stderr)
    print(f"[CLI] Total rows: {summary['total_rows']}", file=sys.stderr)
    print(f"[CLI] Quality: PASS={summary['quality_summary']['pass_count']}, "
          f"WARN={summary['quality_summary']['warn_count']}, "
          f"BLOCK={summary['quality_summary']['block_count']}", file=sys.stderr)
    print(f"[CLI] Output written to: {summary['output_file']}", file=sys.stderr)

    if args.summary:
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
