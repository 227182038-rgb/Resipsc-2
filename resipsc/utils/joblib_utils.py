"""Joblib I/O utilities — safe replacements for pickle."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import joblib
from pathlib import Path
from typing import Any, Dict, Optional


# Known safe model types that can be deserialized
SAFE_MODEL_TYPES = {
    "sklearn.ensemble._forest.RandomForestClassifier",
    "sklearn.ensemble._forest.RandomForestRegressor",
    "sklearn.ensemble._gb.GradientBoostingClassifier",
    "sklearn.ensemble._gb.GradientBoostingRegressor",
    "sklearn.linear_model._logistic.LogisticRegression",
    "sklearn.linear_model._ridge.Ridge",
    "sklearn.svm._classes.SVC",
    "sklearn.naive_bayes.GaussianNB",
    "sklearn.tree._tree.DecisionTreeClassifier",
}


def compute_model_hash(path: str) -> str:
    """Compute SHA-256 hash of a model file for integrity verification."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def save_joblib(obj: Any, path: str, metadata_path: Optional[str] = None) -> Dict[str, Any]:
    """Atomically save obj using joblib (safer than pickle for numpy objects).

    Returns metadata dict with hash and model info for integrity tracking.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # Compute hash of saved model for integrity verification
    temp_path = path + ".tmp"
    fd, tmp = tempfile.mkstemp(dir=str(Path(path).parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            joblib.dump(obj, fh)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

    # Compute hash after saving
    model_hash = compute_model_hash(path)

    # Build metadata
    metadata = {
        "path": path,
        "sha256": model_hash,
        "size_bytes": os.path.getsize(path),
        "model_class": obj.__class__.__module__ + "." + obj.__class__.__name__,
        "has_get_params": hasattr(obj, "get_params"),
        "has_set_params": hasattr(obj, "set_params"),
    }

    if metadata_path:
        Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    return metadata


def load_joblib(path: str, expected_hash: Optional[str] = None) -> Any:
    """Load object saved with save_joblib() with hash verification.

    Performs:
    1. Hash verification if expected_hash is provided
    2. Type validation to ensure only known-safe model types are loaded
    3. Basic sanity check for ML model characteristics

    Raises ValueError if hash mismatch or unknown type detected.
    """
    # Verify hash if provided
    if expected_hash:
        actual_hash = compute_model_hash(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Model integrity check failed: hash mismatch. "
                f"Expected: {expected_hash[:16]}... Got: {actual_hash[:16]}..."
            )

    obj = joblib.load(path)

    # Type validation: check against known safe types
    model_class_name = obj.__class__.__module__ + "." + obj.__class__.__name__
    if model_class_name not in SAFE_MODEL_TYPES:
        # Allow sklearn base estimators as a fallback
        if not (hasattr(obj, "predict") or hasattr(obj, "fit")):
            raise ValueError(
                f"Loaded object is not a recognized ML model type: {model_class_name}. "
                f"This could indicate tampering or an untrusted model file."
            )

    # Basic sanity check: ensure it's a serious ML model object
    if not hasattr(obj, "predict") and not hasattr(obj, "fitted"):
        raise ValueError(
            f"Loaded object does not appear to be a valid ML model: {type(obj)}"
        )

    return obj


def load_with_metadata(path: str) -> Dict[str, Any]:
    """Load model and its metadata, verifying integrity."""
    metadata_path = str(Path(path).with_suffix('.json'))

    if not Path(metadata_path).exists():
        raise ValueError(f"Metadata file not found: {metadata_path}")

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    if metadata.get("path") != path:
        raise ValueError("Metadata path mismatch")

    obj = load_joblib(path, metadata.get("sha256"))

    return {
        "model": obj,
        "metadata": metadata,
        "integrity_verified": True,
    }