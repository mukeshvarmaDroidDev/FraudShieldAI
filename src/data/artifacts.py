"""Save and load fitted preprocessing artifacts for FraudShield AI."""

import json
from pathlib import Path
from typing import Any, Dict, Union

import joblib

PathLike = Union[str, Path]


def save_transformer(transformer: Any, path: PathLike) -> Path:
    """Persist a fitted scikit-learn transformer to disk."""
    if transformer is None or not hasattr(transformer, "transform"):
        raise ValueError("Expected a fitted transformer exposing a 'transform' method.")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(transformer, target)
    return target


def load_transformer(path: PathLike) -> Any:
    """Load a previously fitted transformer from disk."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Transformer artifact not found at: {source}")
    if source.is_dir():
        raise ValueError(f"Expected a file path, got a directory: {source}")

    transformer = joblib.load(source)
    if not hasattr(transformer, "transform"):
        raise ValueError(f"Loaded artifact at {source} does not support 'transform'.")
    return transformer


def save_pipeline_metadata(metadata: Dict[str, Any], path: PathLike) -> Path:
    """Write non-sensitive pipeline metadata (shapes, counts, seeds) as JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return target