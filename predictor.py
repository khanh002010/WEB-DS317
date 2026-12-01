"""
predictor.py
Predictor classes and unified A <-> B backend interface (run_single, run_batch)
for the 3-class review classification demo.

Input: ONLY text (str). Never uses rating, category, label_name, label.
"""
import hashlib
import json
import os
import time
import uuid
from typing import Optional

import pandas as pd

from audit_logger import log_prediction
from model_loader import load_manifest, load_predictor
from monitoring import get_resource_usage
from preprocessing import extract_text_column, hash_text
from quality_gate import QualityResult, check_batch, check_dataframe_schema, check_single, summarize_batch_quality
from risk_policy import apply_policy, load_thresholds

LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}

OUTPUT_SCHEMA_COLUMNS = [
    "row_id",
    "text_hash",
    "predicted_label",
    "predicted_label_name",
    "p_authentic",
    "p_fake",
    "p_ai",
    "confidence",
    "risk_score",
    "quality_status",
    "business_action",
    "model_version",
    "latency_ms",
]


def _default_deberta_v3_base_config():
    """Offline DebertaV2Config matching microsoft/deberta-v3-base (avoids HF Hub call)."""
    from transformers import DebertaV2Config
    return DebertaV2Config(
        vocab_size=128100,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=0,
        initializer_range=0.02,
        layer_norm_eps=1e-7,
        relative_attention=True,
        max_relative_positions=-1,
        pad_token_id=0,
        position_biased_input=False,
        pos_att_type=["p2c", "c2p"],
        pooler_dropout=0.0,
        pooler_hidden_act="gelu",
        pooler_hidden_size=768,
        norm_rel_ebd="layer_norm",
        position_buckets=256,
        share_att_key=True,
    )


def _validate_probabilities(probs) -> tuple[list[float], list[str]]:
    """Validate 3-class probabilities shape & sum; fallback cleanly per FAILURE_MODES.md."""
    warnings = []
    if not isinstance(probs, (list, tuple)) or len(probs) != 3:
        warnings.append("invalid_probability_shape_fallback")
        return [1 / 3, 1 / 3, 1 / 3], warnings
    try:
        vals = [float(x) for x in probs]
    except (TypeError, ValueError):
        warnings.append("non_numeric_probability_fallback")
        return [1 / 3, 1 / 3, 1 / 3], warnings
    total = sum(vals)
    if abs(total - 1.0) > 1e-2:
        warnings.append(f"probability_sum_deviation ({total:.4f})")
    return vals, warnings


def _attach_resource_metrics(result: dict, device_str: Optional[str] = None) -> dict:
    """Attach live GPU VRAM & process RAM metrics to a prediction dict."""
    res = get_resource_usage(device_str)
    result["device"] = res["device"]
    result["vram_allocated_mb"] = res["vram_allocated_mb"]
    result["vram_peak_mb"] = res["vram_peak_mb"]
    result["vram_total_mb"] = res["vram_total_mb"]
    result["vram_status"] = res["vram_status"]
    result["ram_rss_mb"] = res["ram_rss_mb"]
    return result


class Predictor:
    """Abstract base predictor. All predictors implement predict_one and predict_batch."""

    def predict_one(self, text: str) -> dict:
        raise NotImplementedError

    def predict_batch(self, texts: list) -> list:
        raise NotImplementedError

    def get_model_info(self) -> dict:
        raise NotImplementedError


class MockPredictor(Predictor):
    """
    Deterministic mock predictor for DEMO_MODE or static/CI fallback.
    Uses MD5 hash of text to produce deterministic pseudo-probabilities.
    DO NOT use mock output as official evaluation results.
    """

    def __init__(self, config: dict = None, manifest: dict = None, fallback_reason: str = None):
        self.config = config or {}
        self.manifest = manifest or {}
        self.fallback_reason = fallback_reason
        self.model_name = "DEMO_MODE (Mock Deterministic)"
        self.model_version = "demo-v1"
        self.checkpoint_sha256 = "DEMO_MODE_NO_CHECKPOINT"
        self.thresholds = load_thresholds()
        self.max_text_length = int(self.thresholds.get("max_text_length", 4000))
        self.min_text_length = int(self.thresholds.get("min_text_length", 10))
        self.max_token_length = int(self.config.get("max_token_length", self.config.get("max_length", 1024)))

    def _mock_probabilities(self, text: str) -> tuple:
        """Produce deterministic pseudo-probabilities from text hash. NOT a real model."""
        h = int(hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest(), 16)
        a = (h % 1000) / 1000.0
        b = ((h // 1000) % 1000) / 1000.0
        c = ((h // 1000000) % 1000) / 1000.0
        total = a + b + c
        if total < 1e-6:
            a, b, c = 0.5, 0.3, 0.2
            total = 1.0
        return a / total, b / total, c / total

    def predict_one(self, text: str, _quality_result: QualityResult = None) -> dict:
        t0 = time.perf_counter()
        request_id = str(uuid.uuid4())

        qr = _quality_result if _quality_result is not None else check_single(
            text, max_length=self.max_text_length, min_length=self.min_text_length
        )
        raw_str = text.strip() if isinstance(text, str) else ""
        text_hash = qr.text_hash or hash_text(raw_str)

        base = {
            "request_id": request_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "quality_status": qr.status,
            "quality_reasons": list(qr.reasons),
            "input_text_hash": text_hash,
            "text_hash": text_hash,
            "text_length": len(raw_str),
            "demo_mode": True,
            "fallback_reason": self.fallback_reason,
        }

        if qr.status == "BLOCK":
            elapsed = (time.perf_counter() - t0) * 1000
            base.update({
                "predicted_label": None,
                "predicted_label_name": None,
                "p_authentic": None,
                "p_fake": None,
                "p_ai": None,
                "confidence": None,
                "risk_score": 1.0,
                "business_action": "reject_input_and_log",
                "error_code": qr.reasons[0] if qr.reasons else "quality_gate_block",
                "latency_ms": round(elapsed, 2),
            })
            return _attach_resource_metrics(base)

        truncated_text = raw_str[: self.max_text_length]
        p0, p1, p2 = self._mock_probabilities(truncated_text)
        probs, _ = _validate_probabilities([p0, p1, p2])
        p0, p1, p2 = probs
        predicted_label = int(probs.index(max(probs)))
        confidence = round(max(probs), 4)
        elapsed = (time.perf_counter() - t0) * 1000

        result = {
            **base,
            "predicted_label": predicted_label,
            "predicted_label_name": LABEL_MAP[predicted_label],
            "p_authentic": round(p0, 4),
            "p_fake": round(p1, 4),
            "p_ai": round(p2, 4),
            "confidence": confidence,
            "error_code": None,
            "latency_ms": round(elapsed, 2),
        }
        return _attach_resource_metrics(apply_policy(result, self.thresholds))

    def predict_batch(self, texts: list) -> list:
        return [self.predict_one(t) for t in texts]

    def get_model_info(self) -> dict:
        res = get_resource_usage()
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "demo_mode": True,
            "fallback_reason": self.fallback_reason,
            **res,
        }


class CoCoDetCSMPredictor(Predictor):
    """
    Official TV2 Model Predictor:
      DeBERTa-v3-base + L2 Cosine Classifier + CoCoDet/CSM-Loss (P_RAW / text-only).
    Loads locked checkpoint weights (best_model.pt) offline with zero test leakage.
    """

    def __init__(
        self,
        config: dict,
        manifest: dict,
        checkpoint_path: str,
        tokenizer_path: Optional[str] = None,
        method_config_path: Optional[str] = None,
    ):
        import torch
        import torch.nn.functional as F
        from transformers import AutoTokenizer, DebertaV2Model

        self.config = config
        self.manifest = manifest
        model_info = manifest.get("current_model", {})
        self.model_name = model_info.get("model_name", "DeBERTa-v3-base + CoCoDet/CSM-Loss")
        self.model_version = model_info.get("version", "tv2-csm-raw-v1")
        self.checkpoint_sha256 = model_info.get("checkpoint_sha256", "unknown")
        self.thresholds = load_thresholds()
        self.max_text_length = int(self.thresholds.get("max_text_length", 4000))
        self.min_text_length = int(self.thresholds.get("min_text_length", 10))

        method_cfg = {}
        if method_config_path and os.path.exists(method_config_path):
            with open(method_config_path, "r", encoding="utf-8") as f:
                method_cfg = json.load(f)

        self.max_token_length = int(
            method_cfg.get("max_length", config.get("max_token_length", model_info.get("max_length", 1024)))
        )
        dropout = float(method_cfg.get("dropout", 0.2))
        scaling_factor = float(method_cfg.get("scaling_factor", 30.0))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        tok_dir = tokenizer_path or os.path.join(os.path.dirname(os.path.dirname(checkpoint_path)), "tokenizer")
        if not os.path.exists(tok_dir):
            raise FileNotFoundError(f"Tokenizer directory not found: {tok_dir}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_dir, use_fast=True, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_dir, use_fast=False, local_files_only=True)

        enc_cfg = _default_deberta_v3_base_config()

        class _CoCoDetMainCSM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = DebertaV2Model(enc_cfg)
                hs = enc_cfg.hidden_size
                self.dense = torch.nn.Linear(hs, hs)
                self.norm = torch.nn.LayerNorm(hs)
                self.drop = torch.nn.Dropout(dropout)
                self.head = torch.nn.Linear(hs, 3, bias=False)
                self.scaling_factor = scaling_factor

            def forward(self, input_ids, attention_mask, **kwargs):
                h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
                h = self.drop(torch.tanh(self.norm(self.dense(h))))
                cos_theta = F.linear(
                    F.normalize(h.float(), p=2, dim=-1),
                    F.normalize(self.head.weight.float(), p=2, dim=-1),
                )
                return self.scaling_factor * cos_theta

        self.model = _CoCoDetMainCSM()
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict_one(self, text: str, _quality_result: QualityResult = None) -> dict:
        import torch

        t0 = time.perf_counter()
        request_id = str(uuid.uuid4())

        qr = _quality_result if _quality_result is not None else check_single(
            text, max_length=self.max_text_length, min_length=self.min_text_length
        )
        raw_str = text.strip() if isinstance(text, str) else ""
        text_hash = qr.text_hash or hash_text(raw_str)

        base = {
            "request_id": request_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "quality_status": qr.status,
            "quality_reasons": list(qr.reasons),
            "input_text_hash": text_hash,
            "text_hash": text_hash,
            "text_length": len(raw_str),
            "demo_mode": False,
            "fallback_reason": None,
        }

        if qr.status == "BLOCK":
            elapsed = (time.perf_counter() - t0) * 1000
            base.update({
                "predicted_label": None,
                "predicted_label_name": None,
                "p_authentic": None,
                "p_fake": None,
                "p_ai": None,
                "confidence": None,
                "risk_score": 1.0,
                "business_action": "reject_input_and_log",
                "error_code": qr.reasons[0] if qr.reasons else "quality_gate_block",
                "latency_ms": round(elapsed, 2),
            })
            return _attach_resource_metrics(base, str(self.device))

        # Truncate oversized char input per quality gate policy before tokenizing to max_token_length
        cleaned = raw_str[: self.max_text_length]
        inputs = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_token_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        with torch.no_grad():
            logits = self.model(**inputs)
            raw_probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().tolist()

        probs, prob_warnings = _validate_probabilities(raw_probs)
        p0, p1, p2 = probs
        predicted_label = int(probs.index(max(probs)))
        confidence = round(max(probs), 6)
        elapsed = (time.perf_counter() - t0) * 1000

        if prob_warnings:
            base["quality_reasons"] = base["quality_reasons"] + prob_warnings

        result = {
            **base,
            "predicted_label": predicted_label,
            "predicted_label_name": LABEL_MAP[predicted_label],
            "p_authentic": round(p0, 6),
            "p_fake": round(p1, 6),
            "p_ai": round(p2, 6),
            "confidence": confidence,
            "error_code": prob_warnings[0] if prob_warnings else None,
            "latency_ms": round(elapsed, 2),
        }
        return _attach_resource_metrics(apply_policy(result, self.thresholds), str(self.device))

    def predict_batch(self, texts: list) -> list:
        return [self.predict_one(t) for t in texts]

    def get_model_info(self) -> dict:
        res = get_resource_usage(str(self.device))
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "demo_mode": False,
            "max_token_length": self.max_token_length,
            "fallback_reason": None,
            **res,
        }


class HuggingFacePredictor(Predictor):
    """
    Generic HuggingFace AutoModelForSequenceClassification predictor for standard
    saved HuggingFace directories (e.g., TV1 / TV3 challengers).
    """

    def __init__(self, config: dict, manifest: dict, checkpoint_path: str, tokenizer_path: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.config = config
        self.manifest = manifest
        model_info = manifest.get("current_model", {})
        self.model_name = model_info.get("model_name", "unknown")
        self.model_version = model_info.get("version", "unknown")
        self.checkpoint_sha256 = model_info.get("checkpoint_sha256", "unknown")
        self.thresholds = load_thresholds()
        self.max_text_length = int(self.thresholds.get("max_text_length", 4000))
        self.min_text_length = int(self.thresholds.get("min_text_length", 10))
        self.max_token_length = int(config.get("max_token_length", config.get("max_length", 512)))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok_path = tokenizer_path or checkpoint_path
        self.tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

    def predict_one(self, text: str, _quality_result: QualityResult = None) -> dict:
        import torch

        t0 = time.perf_counter()
        request_id = str(uuid.uuid4())
        qr = _quality_result if _quality_result is not None else check_single(
            text, max_length=self.max_text_length, min_length=self.min_text_length
        )
        raw_str = text.strip() if isinstance(text, str) else ""
        text_hash = qr.text_hash or hash_text(raw_str)

        base = {
            "request_id": request_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "quality_status": qr.status,
            "quality_reasons": list(qr.reasons),
            "input_text_hash": text_hash,
            "text_hash": text_hash,
            "text_length": len(raw_str),
            "demo_mode": False,
            "fallback_reason": None,
        }

        if qr.status == "BLOCK":
            elapsed = (time.perf_counter() - t0) * 1000
            base.update({
                "predicted_label": None, "predicted_label_name": None,
                "p_authentic": None, "p_fake": None, "p_ai": None,
                "confidence": None, "risk_score": 1.0,
                "business_action": "reject_input_and_log",
                "error_code": qr.reasons[0] if qr.reasons else "quality_gate_block",
                "latency_ms": round(elapsed, 2),
            })
            return _attach_resource_metrics(base, str(self.device))

        cleaned = raw_str[: self.max_text_length]
        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_token_length,
            padding=True,
        ).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            raw_probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().tolist()

        probs, prob_warnings = _validate_probabilities(raw_probs)
        p0, p1, p2 = probs
        predicted_label = int(probs.index(max(probs)))
        confidence = round(max(probs), 6)
        elapsed = (time.perf_counter() - t0) * 1000

        result = {
            **base,
            "predicted_label": predicted_label,
            "predicted_label_name": LABEL_MAP[predicted_label],
            "p_authentic": round(p0, 6),
            "p_fake": round(p1, 6),
            "p_ai": round(p2, 6),
            "confidence": confidence,
            "error_code": prob_warnings[0] if prob_warnings else None,
            "latency_ms": round(elapsed, 2),
        }
        return _attach_resource_metrics(apply_policy(result, self.thresholds), str(self.device))

    def predict_batch(self, texts: list) -> list:
        return [self.predict_one(t) for t in texts]

    def get_model_info(self) -> dict:
        res = get_resource_usage(str(self.device))
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "demo_mode": False,
            "fallback_reason": None,
            **res,
        }


# ─── Unified Backend Contract A <-> B (TIEN_DO_B8.md Section 1 & 2) ──────────

def run_single(
    text: str,
    predictor: Optional[Predictor] = None,
    write_audit: bool = True,
    log_path: Optional[str] = None,
    session_id: Optional[str] = None,
) -> dict:
    """
    Standard single-text interface for UI & CLI verification.
    Returns all required contract fields in TIEN_DO_B8.md Section 2.
    """
    if predictor is None:
        predictor = load_predictor()
    pred = predictor.predict_one(text)
    if write_audit:
        log_prediction(
            text_hash=pred.get("input_text_hash", ""),
            quality_status=pred.get("quality_status", "UNKNOWN"),
            prediction=pred,
            error_code=pred.get("error_code"),
            session_id=session_id,
            log_path=log_path,
            text_length=pred.get("text_length"),
        )
    return pred


def run_batch_with_summary(
    df: pd.DataFrame,
    predictor: Optional[Predictor] = None,
    write_audit: bool = True,
    log_path: Optional[str] = None,
    session_id: Optional[str] = None,
) -> tuple[pd.DataFrame, dict, list, list]:
    """
    Shared batch pipeline for UI and CLI:
      1. Validates DataFrame schema (requires 'text', warns on forbidden columns).
      2. Extracts ONLY 'text' column.
      3. Runs batch quality gate (detects empty/short/too-long/duplicates).
      4. Skips inference on BLOCK rows, scores PASS/WARN rows via predictor.
      5. Writes sanitized JSONL audit entries (hash + length only, no raw text).
      6. Returns (13-column out_df, quality_summary, batch_log_entries, schema_warnings).
    """
    schema_check = check_dataframe_schema(df)
    if not schema_check["schema_ok"]:
        raise ValueError(
            f"Input DataFrame missing required columns: {schema_check['missing_columns']}. "
            "File must contain a 'text' column."
        )

    texts = extract_text_column(df)
    if predictor is None:
        predictor = load_predictor()

    thresholds = getattr(predictor, "thresholds", None) or load_thresholds()
    max_text_len = int(thresholds.get("max_text_length", 4000))
    min_text_len = int(thresholds.get("min_text_length", 10))

    quality_results = check_batch(texts, max_length=max_text_len, min_length=min_text_len)
    quality_summary = summarize_batch_quality(quality_results)

    info = predictor.get_model_info()
    model_version = info.get("model_version", "unknown")

    output_rows = []
    batch_log_entries = []

    for i, (text, qr) in enumerate(zip(texts, quality_results)):
        row_id = str(df["row_id"].iloc[i]) if "row_id" in df.columns else str(i)

        pred = predictor.predict_one(text, _quality_result=qr)

        if write_audit:
            entry = log_prediction(
                text_hash=pred.get("input_text_hash", ""),
                quality_status=qr.status,
                prediction=pred,
                error_code=pred.get("error_code"),
                row_id=row_id,
                session_id=session_id,
                log_path=log_path,
                text_length=pred.get("text_length"),
            )
        else:
            from audit_logger import build_log_entry
            entry = build_log_entry(
                text_hash=pred.get("input_text_hash", ""),
                quality_status=qr.status,
                prediction=pred,
                error_code=pred.get("error_code"),
                row_id=row_id,
                session_id=session_id,
                text_length=pred.get("text_length"),
            )
        batch_log_entries.append(entry)

        output_rows.append({
            "row_id": row_id,
            "text_hash": pred.get("input_text_hash", ""),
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

    out_df = pd.DataFrame(output_rows, columns=OUTPUT_SCHEMA_COLUMNS)
    return out_df, quality_summary, batch_log_entries, schema_check["warnings"]


def run_batch(
    df: pd.DataFrame,
    predictor: Optional[Predictor] = None,
    write_audit: bool = True,
    log_path: Optional[str] = None,
    session_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Standard batch DataFrame interface returning exact 13-column DataFrame
    per TIEN_DO_B8.md Section 2.
    """
    out_df, _, _, _ = run_batch_with_summary(
        df=df,
        predictor=predictor,
        write_audit=write_audit,
        log_path=log_path,
        session_id=session_id,
    )
    return out_df
