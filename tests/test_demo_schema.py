"""
tests/test_demo_schema.py
Verification tests aligned with TIEN_DO_B8.md Sections 2, 3, 5, and 6:
  - run_single() 15+ contract keys
  - run_batch() exact 13-column DataFrame contract
  - BLOCK behavior & sanitized audit JSONL (no raw text)
  - Non-leakage: rating/category/label changes do not alter predictions
  - explain_prediction() non-causal heuristic evidence & disclaimer
  - model_loader SHA-256 integrity enforcement & probability fallback
  - Real TV2 checkpoint parity check (when local 738MB checkpoint is present)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from audit_logger import build_log_entry
from explainability import explain_prediction
from model_loader import load_manifest, load_predictor, resolve_artifact_path
from monitoring import compute_length_psi, get_monitoring_snapshot, get_resource_usage
from predictor import (
    MockPredictor,
    OUTPUT_SCHEMA_COLUMNS,
    _validate_probabilities,
    run_batch,
    run_single,
)

RUN_SINGLE_REQUIRED_KEYS = [
    "request_id",
    "predicted_label",
    "predicted_label_name",
    "p_authentic",
    "p_fake",
    "p_ai",
    "confidence",
    "risk_score",
    "quality_status",
    "quality_reasons",
    "business_action",
    "model_version",
    "checkpoint_sha256",
    "latency_ms",
    "input_text_hash",
]

AUDIT_REQUIRED_KEYS = [
    "request_id",
    "timestamp",
    "input_hash",
    "quality_status",
    "model_version",
    "predicted_label",
    "probabilities",
    "risk_score",
    "business_action",
    "latency_ms",
    "error_code",
]


def test_run_single_contract_keys(tmp_path):
    log_file = str(tmp_path / "audit.jsonl")
    mock = MockPredictor()
    res = run_single("This product arrived quickly and works great for daily tasks.", predictor=mock, log_path=log_file)
    for k in RUN_SINGLE_REQUIRED_KEYS:
        assert k in res, f"Missing key in run_single output: {k}"
    assert res["quality_status"] in ("PASS", "WARN", "BLOCK")
    assert os.path.exists(log_file)


def test_run_batch_exact_13_columns(tmp_path):
    log_file = str(tmp_path / "audit.jsonl")
    mock = MockPredictor()
    df = pd.DataFrame({
        "text": [
            "Great quality headphones, comfortable for hours!",
            "   ",
            "Terrible durability. Broke within two days.",
        ],
        "rating": [5, 1, 1],
        "category": ["Electronics", "Books", "Electronics"],
        "label": [0, 1, 0],
    })
    out_df = run_batch(df, predictor=mock, write_audit=True, log_path=log_file)
    assert list(out_df.columns) == OUTPUT_SCHEMA_COLUMNS
    assert len(out_df) == 3
    assert out_df.loc[1, "quality_status"] == "BLOCK"
    assert pd.isna(out_df.loc[1, "predicted_label"])
    assert out_df.loc[1, "business_action"] == "reject_input_and_log"


def test_run_batch_missing_text_column_rejected():
    df = pd.DataFrame({"review_body": ["Missing text column here"]})
    with pytest.raises(ValueError, match="text"):
        run_batch(df, predictor=MockPredictor(), write_audit=False)


def test_metadata_columns_do_not_affect_predictions():
    mock = MockPredictor()
    txt = "Solid wireless mouse with responsive tracking and long battery life."
    df1 = pd.DataFrame({"text": [txt], "rating": [5.0], "category": ["Tech"], "label": [0]})
    df2 = pd.DataFrame({"text": [txt], "rating": [1.0], "category": ["Books"], "label": [2]})
    o1 = run_batch(df1, predictor=mock, write_audit=False)
    o2 = run_batch(df2, predictor=mock, write_audit=False)
    assert o1.loc[0, "predicted_label"] == o2.loc[0, "predicted_label"]
    assert o1.loc[0, "p_authentic"] == o2.loc[0, "p_authentic"]
    assert o1.loc[0, "p_fake"] == o2.loc[0, "p_fake"]
    assert o1.loc[0, "p_ai"] == o2.loc[0, "p_ai"]


def test_audit_log_schema_and_no_raw_text(tmp_path):
    log_file = str(tmp_path / "audit.jsonl")
    mock = MockPredictor()
    secret_phrase = "CONFIDENTIAL_RAW_REVIEW_BODY_SHOULD_NEVER_APPEAR_IN_LOG"
    run_single(secret_phrase, predictor=mock, write_audit=True, log_path=log_file)
    run_single("   ", predictor=mock, write_audit=True, log_path=log_file)

    content = open(log_file, "r", encoding="utf-8").read()
    assert secret_phrase not in content
    lines = [json.loads(line) for line in content.strip().splitlines()]
    assert len(lines) == 2
    for entry in lines:
        for k in AUDIT_REQUIRED_KEYS:
            assert k in entry, f"Missing audit field: {k}"
    assert lines[1]["quality_status"] == "BLOCK"
    assert lines[1]["error_code"] is not None


def test_explainability_module_contract():
    mock = MockPredictor()
    txt = "Very well crafted coffee mug with sturdy handle!"
    pred = run_single(txt, predictor=mock, write_audit=False)
    ev = explain_prediction(txt, pred)
    assert ev["is_causal_explanation"] is False
    assert "không phải causal explanation" in ev["disclaimer"].lower()
    assert ev["text_stats"]["char_count"] == len(txt)
    assert "confidence_margin" in ev["probability_evidence"]


def test_probability_shape_fallback():
    probs, warnings = _validate_probabilities([0.4, 0.6])
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-6
    assert any("shape" in w for w in warnings)


def test_checkpoint_sha256_mismatch_raises(tmp_path):
    fake_ckpt = tmp_path / "bad.pt"
    fake_ckpt.write_bytes(b"corrupted weights")
    cfg = {"demo_mode": False, "allow_mock_fallback_when_checkpoint_missing": False}
    manifest = {
        "current_model": {
            "checkpoint_path": str(fake_ckpt),
            "checkpoint_sha256": "0" * 64,
        }
    }
    with pytest.raises(ValueError, match="SHA-256"):
        load_predictor(config=cfg, manifest=manifest, strict=True)


def test_psi_and_monitoring_pending_labels(tmp_path):
    log_file = str(tmp_path / "audit.jsonl")
    mock = MockPredictor()
    df = pd.DataFrame({"text": [f"Sample review sentence number {i} with decent detail." for i in range(12)]})
    run_batch(df, predictor=mock, write_audit=True, log_path=log_file)
    snap = get_monitoring_snapshot(log_path=log_file)
    assert snap["total_requests"] == 12
    assert snap["macro_f1_offline"] == "pending_delayed_labels"
    assert snap["psi_text_length"] is not None
    assert snap["health_status"] in ("NORMAL", "WARNING", "RETRAIN_REVIEW")
    assert "vram_allocated_mb" in snap and "vram_peak_mb" in snap and "ram_rss_mb" in snap


def test_resource_usage_vram_ram_fields():
    ru = get_resource_usage()
    for key in ("device", "vram_allocated_mb", "vram_peak_mb", "vram_status", "ram_rss_mb"):
        assert key in ru
    mock = MockPredictor()
    res = run_single("Good quality review with clear helpful details.", predictor=mock, write_audit=False)
    for key in ("device", "vram_allocated_mb", "vram_peak_mb", "vram_status", "ram_rss_mb"):
        assert key in res
    assert "vram_allocated_mb" in mock.get_model_info()


def test_demo_input_05_json_exists_and_valid():
    root = os.path.join(os.path.dirname(__file__), "..")
    p = os.path.join(root, "sample_data", "demo_input_05.json")
    assert os.path.isfile(p)
    payload = json.load(open(p, "r", encoding="utf-8"))
    assert len(payload.get("samples", [])) == 5


def test_real_tv2_checkpoint_when_present_locally():
    manifest = load_manifest()
    info = manifest["current_model"]
    ckpt = resolve_artifact_path(info.get("checkpoint_path"), info.get("checkpoint_search_paths"))
    if ckpt is None:
        pytest.skip("Large TV2 .pt checkpoint not present in CI/static environment.")
    predictor = load_predictor(strict=True)
    assert predictor.get_model_info()["demo_mode"] is False
    assert predictor.get_model_info()["checkpoint_sha256"] == "6d0e978f425cf11b00725f213c8fc8ef2583a530c3dfc7bf4064c75cc8949354"

    sample_txt = "This product works great and matches the photos accurately."
    r_single = run_single(sample_txt, predictor=predictor, write_audit=False)
    r_batch = run_batch(pd.DataFrame({"text": [sample_txt]}), predictor=predictor, write_audit=False)
    assert r_single["predicted_label"] == int(r_batch.loc[0, "predicted_label"])
    assert abs(r_single["p_authentic"] - float(r_batch.loc[0, "p_authentic"])) == 0.0
