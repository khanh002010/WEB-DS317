"""
model_loader.py
Loads model checkpoint and tokenizer with SHA-256 verification.
Supports:
  - CoCoDetCSMPredictor (TV2 DeBERTa-v3-base + CoCoDet/CSM-Loss .pt checkpoint)
  - HuggingFacePredictor (standard sequence classification HF checkpoint)
  - MockPredictor (when demo_mode=true OR static/CI environment lacks large .pt binary and fallback enabled)
"""
import hashlib
import json
import os
from typing import Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config_demo.json")
MANIFEST_PATH = os.path.join(BASE_DIR, "model_manifest.json")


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


def resolve_artifact_path(primary_path: Optional[str], search_paths: Optional[list] = None) -> Optional[str]:
    """
    Resolve an artifact path relative to BASE_DIR or cwd across candidate locations
    so both repo root and web/08_DEPLOY/demo/ layouts locate locked checkpoints cleanly.
    """
    candidates = []
    if primary_path:
        candidates.append(primary_path)
    if search_paths:
        candidates.extend(search_paths)

    for raw in candidates:
        if not raw:
            continue
        if os.path.isabs(raw) and os.path.exists(raw):
            return raw
        rel_from_base = os.path.normpath(os.path.join(BASE_DIR, raw))
        if os.path.exists(rel_from_base):
            return rel_from_base
        rel_from_cwd = os.path.normpath(raw)
        if os.path.exists(rel_from_cwd):
            return rel_from_cwd
    return None


def _verify_checkpoint(checkpoint_path: str, expected_sha256: str) -> bool:
    """Verify checkpoint file SHA-256 matches expected value."""
    if not os.path.exists(checkpoint_path):
        return False
    h = hashlib.sha256()
    with open(checkpoint_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.lower()


def load_predictor(config: dict = None, manifest: dict = None, strict: bool = False):
    """
    Load and return a Predictor instance.
    - When demo_mode=True -> MockPredictor.
    - When demo_mode=False -> resolves checkpoint, verifies SHA-256 (raises ValueError on mismatch),
      and loads CoCoDetCSMPredictor / HuggingFacePredictor.
    - If checkpoint binary or torch is unavailable in a non-strict static/CI environment and
      allow_mock_fallback_when_checkpoint_missing=True -> explicitly falls back to MockPredictor.
    """
    if config is None:
        config = load_config()
    if manifest is None:
        manifest = load_manifest()

    demo_mode = bool(config.get("demo_mode", True))
    allow_fallback = bool(config.get("allow_mock_fallback_when_checkpoint_missing", False)) and not strict

    if demo_mode:
        from predictor import MockPredictor
        return MockPredictor(config=config, manifest=manifest)

    model_info = manifest.get("current_model", {})
    checkpoint_path = resolve_artifact_path(
        model_info.get("checkpoint_path"),
        model_info.get("checkpoint_search_paths"),
    )
    expected_sha256 = model_info.get("checkpoint_sha256")

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        if allow_fallback:
            from predictor import MockPredictor
            return MockPredictor(
                config=config,
                manifest=manifest,
                fallback_reason=(
                    "Official checkpoint weight file not found in this environment "
                    "(fallback to DEMO_MODE mock predictor)."
                ),
            )
        raise FileNotFoundError(
            f"Checkpoint not found: {model_info.get('checkpoint_path')}. "
            "Provide the locked checkpoint or set demo_mode=true in config_demo.json."
        )

    if expected_sha256 and expected_sha256 != "DEMO_MODE_NO_CHECKPOINT":
        if os.path.isfile(checkpoint_path) and not _verify_checkpoint(checkpoint_path, expected_sha256):
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {checkpoint_path}. "
                "Artifact integrity check failed."
            )

    tokenizer_path = resolve_artifact_path(
        model_info.get("tokenizer"),
        model_info.get("tokenizer_search_paths"),
    )
    method_config_path = resolve_artifact_path(
        None,
        model_info.get("method_config_search_paths"),
    )

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        if allow_fallback:
            from predictor import MockPredictor
            return MockPredictor(
                config=config,
                manifest=manifest,
                fallback_reason=f"PyTorch/Transformers not available ({exc}); fallback to DEMO_MODE.",
            )
        raise ImportError("torch and transformers are required for real model inference.") from exc

    architecture = model_info.get("architecture", "")
    if architecture == "CoCoDetMainCSM" or checkpoint_path.endswith((".pt", ".pth", ".bin")):
        from predictor import CoCoDetCSMPredictor
        return CoCoDetCSMPredictor(
            config=config,
            manifest=manifest,
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            method_config_path=method_config_path,
        )

    from predictor import HuggingFacePredictor
    return HuggingFacePredictor(
        config=config,
        manifest=manifest,
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
    )
