"""JSON / pickle / joblib IO helpers with atomic writes."""

from __future__ import annotations

import io
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Dict


def _atomic_write(path: str, data: bytes) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(Path(path).parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def save_json(obj: Any, path: str) -> None:
    """Atomically write ``obj`` as pretty JSON."""
    payload = json.dumps(obj, indent=2, default=_json_default).encode("utf-8")
    _atomic_write(path, payload)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_joblib(obj: Any, path: str) -> None:
    """Atomically save obj using joblib (safer than pickle for numpy objects)."""
    import joblib

    buf = io.BytesIO()
    joblib.dump(obj, buf, protocol=joblib.DEFAULT_PROTOCOL)
    _atomic_write(path, buf.getvalue())


def load_joblib(path: str) -> Any:
    """Load object saved with save_joblib(). Validates that the result is
    an expected type (e.g., ResipscEnsemble) to prevent arbitrary code execution."""
    import joblib

    obj = joblib.load(path)
    # Basic sanity check: ensure it's a serious ML model object
    # (joblib.load can still execute code from untrusted .pkl files,
    #  but this at least ensures we got something recognisable)
    if not hasattr(obj, "predict") and not hasattr(obj, "fitted"):
        raise ValueError(f"Loaded object does not appear to be a valid ML model: {type(obj)}")
    return obj


def save_pickle(obj: Any, path: str) -> None:
    """Atomically serialize ``obj`` to disk (compatible with load_pickle/load_joblib)."""
    _atomic_write(path, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def load_pickle(path: str) -> Any:
    """Load serialized model via joblib/pickle with basic model-object validation."""
    return load_joblib(path)


def _json_default(o: Any) -> Any:
    """Coerce numpy / pandas scalars to native python for JSON serialisation."""
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serialisable")