"""
model_loader.py
Loads model and tokenizer. Returns a predictor-compatible object.
Currently uses mock deterministic predictor in DEMO_MODE.
When official model is locked:
  1. Set demo_mode=false in config_demo.json
  2. Set checkpoint_path in model_manifest.json
  3. Update model_id and tokenizer
  4. Run all tests
"""
import json
import os
import hashlib
from typing import Optional

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config_demo.json")
MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "model_manifest.json")


def load_config(path: str = None) -> dict:
    if path is None:
        path = CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_manifest(path: str = None) -> dict:
    if path is None:
        path = MANIFEST_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_model_manifest() -> dict:
    """Return full model manifest for display."""
    return load_manifest()


def _verify_checkpoint(checkpoint_path: str, expected_sha256: str) -> bool:
    """Verify checkpoint file SHA-256 matches expected value."""
    if not os.path.exists(checkpoint_path):
        return False
    h = hashlib.sha256()
    with open(checkpoint_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest() == expected_sha256


def load_predictor(config: dict = None, manifest: dict = None):
    """
    Load and return a Predictor instance.
    In DEMO_MODE, returns MockPredictor.
    When demo_mode=False, loads real model checkpoint.
    """
    if config is None:
        config = load_config()
    if manifest is None:
        manifest = load_manifest()

    demo_mode = config.get("demo_mode", True)

    if demo_mode:
        from predictor import MockPredictor
        return MockPredictor(config=config, manifest=manifest)

    # Real model loading (Phase 5 — official model)
    checkpoint_path = manifest["current_model"].get("checkpoint_path")
    expected_sha256 = manifest["current_model"].get("checkpoint_sha256")

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Set demo_mode=true in config_demo.json to use mock predictor."
        )

    if expected_sha256 and expected_sha256 != "DEMO_MODE_NO_CHECKPOINT":
        if not _verify_checkpoint(checkpoint_path, expected_sha256):
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {checkpoint_path}. "
                "Artifact integrity check failed."
            )

    # Import real predictor (to be implemented when model is finalized)
    from predictor import HuggingFacePredictor
    return HuggingFacePredictor(config=config, manifest=manifest, checkpoint_path=checkpoint_path)
