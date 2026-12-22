"""Joblib I/O utilities — safe restricted-unpickler replacements for pickle."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
from joblib.numpy_pickle import NumpyUnpickler, _validate_fileobject_and_memmap


# Known safe top-level model types that can be deserialized
SAFE_MODEL_TYPES = {
    "resipsc.models.ensemble.ResipscEnsemble",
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

# Explicit class allowlist for pickle GLOBAL / STACK_GLOBAL resolution
_ALLOWED_EXACT_GLOBALS = {
    ("builtins", "bytearray"),
    ("collections", "OrderedDict"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy.random._mt19937", "MT19937"),
    ("numpy.random._pcg64", "PCG64"),
    ("numpy.random._pickle", "__bit_generator_ctor"),
    ("numpy.random._pickle", "__randomstate_ctor"),
    ("resipsc.config", "Config"),
    ("resipsc.features.embedding", "AutoencoderEmbedder"),
    ("resipsc.features.vae_encoder", "VAEEncoder"),
    ("resipsc.features.vae_encoder", "_VAEModule"),
    ("resipsc.models.bio_gate", "BiologicalPriorGate"),
    ("resipsc.models.classical", "ClassicalEnsemble"),
    ("resipsc.models.deep", "MLPClassifierModel"),
    ("resipsc.models.deep", "_EvidentialMLPNet"),
    ("resipsc.models.ensemble", "ResipscEnsemble"),
    ("resipsc.validation.adaptive_threshold", "AdaptiveDispositionClassifier"),
    ("resipsc.validation.evt", "EVTTailCalibrator"),
    ("resipsc.validation.ood", "FeatureSpaceOODDetector"),
    ("sklearn.cluster._kmeans", "MiniBatchKMeans"),
    ("sklearn.covariance._shrunk_covariance", "LedoitWolf"),
    ("sklearn.neighbors._ball_tree", "BallTree"),
    ("sklearn.neighbors._kd_tree", "KDTree"),
    ("sklearn.neighbors._unsupervised", "NearestNeighbors"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("xgboost.core", "Booster"),
    ("xgboost.sklearn", "XGBClassifier"),
    ("xgboost.sklearn", "XGBRegressor"),
}

_ALLOWED_MODULE_PREFIXES = (
    "sklearn.calibration",
    "sklearn.decomposition",
    "sklearn.ensemble",
    "sklearn.linear_model",
    "sklearn.model_selection",
    "sklearn.naive_bayes",
    "sklearn.neural_network",
    "sklearn.preprocessing",
    "sklearn.svm",
    "sklearn.tree",
    "torch.nn.modules.",
)


def _safe_torch_load_from_bytes(blob: bytes) -> Any:
    """Safely deserialize embedded PyTorch tensor storage with weights_only=True."""
    import torch

    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


class RestrictedNumpyUnpickler(NumpyUnpickler):
    """Joblib NumpyUnpickler restricted to an explicit ML class allowlist."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch.storage" and name == "_load_from_bytes":
            return _safe_torch_load_from_bytes
        if (module, name) in _ALLOWED_EXACT_GLOBALS:
            return super().find_class(module, name)
        if any(module == p or module.startswith(p + ".") or (p.endswith(".") and module.startswith(p)) for p in _ALLOWED_MODULE_PREFIXES):
            if not name.startswith("__") or name in ("__bit_generator_ctor", "__randomstate_ctor"):
                return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Disallowed pickle global '{module}.{name}' blocked by RestrictedNumpyUnpickler"
        )


def compute_model_hash(path: str) -> str:
    """Compute SHA-256 hash of a model file for integrity verification."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_joblib(obj: Any, path: str, metadata_path: Optional[str] = None) -> Dict[str, Any]:
    """Atomically save obj using joblib and return integrity metadata."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    fd, tmp = tempfile.mkstemp(dir=str(Path(path).parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            joblib.dump(obj, fh)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

    model_hash = compute_model_hash(path)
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
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    return metadata


def _resolve_sidecar_hash(path: str) -> Optional[str]:
    """Read expected SHA-256 digest from a sidecar .sha256.json file, if present.

    Checks ``<stem>.sha256.json`` first (e.g. ``final_model.sha256.json``), then
    ``<path>.sha256.json``. Fails closed (raises ValueError) if a sidecar file
    exists but cannot be parsed or lacks a valid 64-character hex digest.
    """
    p = Path(path)
    candidates = [p.with_suffix(".sha256.json"), Path(f"{path}.sha256.json")]
    for cand in candidates:
        if not cand.exists():
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Malformed SHA-256 sidecar '{cand}': {exc}") from exc
        digest = str(data.get("sha256", "")).strip().lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA-256 digest in sidecar '{cand}'")
        return digest
    return None


def load_joblib(
    path: str,
    expected_hash: Optional[str] = None,
    require_hash: bool = False,
) -> Any:
    """Load object saved with save_joblib() using RestrictedNumpyUnpickler and type checks.

    Performs:
    1. Hash verification against ``expected_hash`` or a sidecar ``.sha256.json``
       (raises ``ValueError`` if ``require_hash=True`` and neither is available;
       emits a ``RuntimeWarning`` when loading without a digest)
    2. Pre-instantiation class allowlisting via RestrictedNumpyUnpickler
    3. Top-level type validation against SAFE_MODEL_TYPES
    """
    if not path or "\x00" in str(path):
        raise ValueError("Invalid model path")

    target_hash = expected_hash.strip().lower() if expected_hash else _resolve_sidecar_hash(path)
    if target_hash:
        actual_hash = compute_model_hash(path).lower()
        if actual_hash != target_hash:
            raise ValueError(
                f"Model integrity check failed: hash mismatch. "
                f"Expected: {target_hash[:16]}... Got: {actual_hash[:16]}..."
            )
    elif require_hash:
        raise ValueError(f"Model integrity check required but no SHA-256 sidecar found for '{path}'")
    else:
        warnings.warn(
            f"Loading model '{path}' without SHA-256 verification (no expected_hash or sidecar .sha256.json found).",
            RuntimeWarning,
            stacklevel=2,
        )

    with open(path, "rb") as fh:
        with _validate_fileobject_and_memmap(fh, str(path), None) as (fobj, validated_mmap):
            if isinstance(fobj, str):
                raise ValueError("Legacy compatibility joblib files are not supported")
            unpickler = RestrictedNumpyUnpickler(
                str(path),
                fobj,
                ensure_native_byte_order=True,
                mmap_mode=validated_mmap,
            )
            obj = unpickler.load()

    model_class_name = obj.__class__.__module__ + "." + obj.__class__.__name__
    if model_class_name not in SAFE_MODEL_TYPES:
        raise ValueError(
            f"Loaded object is not an allowed ML model type: {model_class_name}"
        )

    if not hasattr(obj, "predict") and not hasattr(obj, "fitted"):
        raise ValueError(
            f"Loaded object does not appear to be a valid ML model: {type(obj)}"
        )

    return obj


def load_with_metadata(path: str) -> Dict[str, Any]:
    """Load model and its metadata, verifying integrity."""
    metadata_path = str(Path(path).with_suffix(".json"))

    if not Path(metadata_path).exists():
        raise ValueError(f"Metadata file not found: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if Path(metadata.get("path", "")).resolve() != Path(path).resolve():
        raise ValueError("Metadata path mismatch")

    obj = load_joblib(path, metadata.get("sha256"))

    return {
        "model": obj,
        "metadata": metadata,
        "integrity_verified": True,
    }
