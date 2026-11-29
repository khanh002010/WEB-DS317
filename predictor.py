"""
predictor.py
Predictor classes for the 3-class review classification demo.

Output schema (every predictor must return this):
{
  "predicted_label": int,            # 0, 1, or 2
  "predicted_label_name": str,       # Human_Authentic / Human_Fake / AI_Generated
  "p_authentic": float,              # [0, 1]
  "p_fake": float,                   # [0, 1]
  "p_ai": float,                     # [0, 1]
  "confidence": float,               # max(probabilities)
  "risk_score": float,               # triage proxy, set by risk_policy
  "quality_status": str,             # PASS / WARN / BLOCK
  "business_action": str,            # set by risk_policy
  "model_name": str,
  "model_version": str,
  "checkpoint_sha256": str,
  "latency_ms": float,
}

Input: ONLY text (str). Never uses rating, category, label_name, label.
"""
import hashlib
import time
import math
from typing import Optional
from preprocessing import preprocess_single, hash_text
from quality_gate import check_single, QualityResult
from risk_policy import apply_policy, load_thresholds

LABEL_MAP = {0: "Human_Authentic", 1: "Human_Fake", 2: "AI_Generated"}


class Predictor:
    """Abstract base predictor. All predictors must implement predict_one and predict_batch."""

    def predict_one(self, text: str) -> dict:
        raise NotImplementedError

    def predict_batch(self, texts: list) -> list:
        raise NotImplementedError

    def get_model_info(self) -> dict:
        raise NotImplementedError


class MockPredictor(Predictor):
    """
    Deterministic mock predictor for DEMO_MODE.
    Uses hash of text to produce deterministic fake probabilities.
    DO NOT use mock output as official evaluation results.
    """

    def __init__(self, config: dict = None, manifest: dict = None):
        self.config = config or {}
        self.manifest = manifest or {}
        self.model_name = "DEMO_MODE (Mock Deterministic)"
        self.model_version = "demo-v1"
        self.checkpoint_sha256 = "DEMO_MODE_NO_CHECKPOINT"
        self.max_length = self.config.get("max_length", 512)
        self.thresholds = load_thresholds()

    def _mock_probabilities(self, text: str) -> tuple:
        """Produce deterministic probabilities from text hash. NOT a real model."""
        h = int(hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest(), 16)
        # Three pseudo-random values derived from hash
        a = (h % 1000) / 1000.0
        b = ((h // 1000) % 1000) / 1000.0
        c = ((h // 1000000) % 1000) / 1000.0
        total = a + b + c
        if total < 1e-6:
            a, b, c = 0.5, 0.3, 0.2
            total = 1.0
        return a / total, b / total, c / total

    def predict_one(self, text: str) -> dict:
        t0 = time.perf_counter()

        # Quality check
        qr: QualityResult = check_single(text, self.max_length)
        text_hash = qr.text_hash or hash_text(text if isinstance(text, str) else "")

        base = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "quality_status": qr.status,
            "quality_reasons": qr.reasons,
            "text_hash": text_hash,
            "demo_mode": True,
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
                "latency_ms": round(elapsed, 2),
            })
            return base

        # Deterministic mock inference
        p0, p1, p2 = self._mock_probabilities(text.strip())
        predicted_label = int([p0, p1, p2].index(max(p0, p1, p2)))
        confidence = round(max(p0, p1, p2), 4)

        elapsed = (time.perf_counter() - t0) * 1000

        result = {
            **base,
            "predicted_label": predicted_label,
            "predicted_label_name": LABEL_MAP[predicted_label],
            "p_authentic": round(p0, 4),
            "p_fake": round(p1, 4),
            "p_ai": round(p2, 4),
            "confidence": confidence,
            "latency_ms": round(elapsed, 2),
        }

        # Apply risk policy
        result = apply_policy(result, self.thresholds)
        return result

    def predict_batch(self, texts: list) -> list:
        return [self.predict_one(t) for t in texts]

    def get_model_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "demo_mode": True,
        }


class HuggingFacePredictor(Predictor):
    """
    Real HuggingFace model predictor (Phase 5 — when official model is locked).
    Loads from checkpoint_path specified in model_manifest.json.
    """

    def __init__(self, config: dict, manifest: dict, checkpoint_path: str):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError:
            raise ImportError("torch and transformers required for HuggingFacePredictor.")

        self.config = config
        self.manifest = manifest
        model_info = manifest.get("current_model", {})
        self.model_name = model_info.get("model_name", "unknown")
        self.model_version = model_info.get("version", "unknown")
        self.checkpoint_sha256 = model_info.get("checkpoint_sha256", "unknown")
        self.max_length = config.get("max_length", 512)
        self.thresholds = load_thresholds()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer_path = model_info.get("tokenizer") or checkpoint_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

    def predict_one(self, text: str) -> dict:
        import torch
        t0 = time.perf_counter()

        qr = check_single(text, self.max_length)
        text_hash = qr.text_hash or hash_text(text if isinstance(text, str) else "")

        base = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "quality_status": qr.status,
            "quality_reasons": qr.reasons,
            "text_hash": text_hash,
            "demo_mode": False,
        }

        if qr.status == "BLOCK":
            elapsed = (time.perf_counter() - t0) * 1000
            base.update({
                "predicted_label": None, "predicted_label_name": None,
                "p_authentic": None, "p_fake": None, "p_ai": None,
                "confidence": None, "risk_score": 1.0,
                "business_action": "reject_input_and_log",
                "latency_ms": round(elapsed, 2),
            })
            return base

        normalized = text.strip()[:self.max_length * 4]  # rough char limit
        inputs = self.tokenizer(normalized, return_tensors="pt",
                                truncation=True, max_length=self.max_length,
                                padding=True).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()

        if len(probs) != 3:
            probs = [1/3, 1/3, 1/3]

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
            "latency_ms": round(elapsed, 2),
        }
        result = apply_policy(result, self.thresholds)
        return result

    def predict_batch(self, texts: list) -> list:
        return [self.predict_one(t) for t in texts]

    def get_model_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "demo_mode": False,
        }
