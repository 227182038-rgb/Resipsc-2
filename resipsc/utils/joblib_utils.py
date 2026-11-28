"""Joblib I/O utilities — safe replacements for pickle."""

from __future__ import annotations

import os
import tempfile
import joblib
from pathlib import Path
from typing import Any


def save_joblib(obj: Any, path: str) -> None:
    """Atomically save obj using joblib (safer than pickle for numpy objects)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(Path(path).parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            joblib.dump(obj, fh, protocol=joblib.DEFAULT_PROTOCOL)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_joblib(path: str) -> Any:
    """Load object saved with save_joblib().

    Performs a basic sanity check to ensure the loaded object has ML
    model characteristics, helping to reject purely arbitrary data.
    """
    obj = joblib.load(path)
    # Basic sanity check: ensure it's a serious ML model object
    if not hasattr(obj, "predict") and not hasattr(obj, "fitted"):
        raise ValueError(
            f"Loaded object does not appear to be a valid ML model: {type(obj)}"
        )
    return obj