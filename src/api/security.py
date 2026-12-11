"""Shared security helpers (auth, path sanitization, headers) for FastAPI V3 services."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Dict, Optional

from fastapi import Header, HTTPException, Request

from src.config.v3_settings import settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_DATA_EXTENSIONS = {".h5ad", ".h5", ".zarr", ".csv", ".tsv", ".mtx", ".txt", ".parquet"}
VALID_ROLES = {"operator", "reviewer", "admin"}


def is_production_env() -> bool:
    return (
        os.environ.get("RESIPSC_ENV", "").strip().lower() == "production"
        or os.environ.get("NODE_ENV", "").strip().lower() == "production"
    )


def _resolve_dir_under_root(raw_dir: str) -> Path:
    p = Path(raw_dir)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def _verify_hmac_session_token(token: str) -> Optional[Dict[str, str]]:
    secret = (
        os.environ.get("AUTH_SECRET", "").strip()
        or os.environ.get("JWT_SECRET", "").strip()
        or os.environ.get("NEXTAUTH_SECRET", "").strip()
    )
    if not secret or "." not in token:
        return None
    payload_b64, sig = token.split(".", 1)
    if not payload_b64 or not sig:
        return None

    expected_sig = base64.urlsafe_b64encode(
        hmac.new(secret.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).digest()
    ).decode("ascii").rstrip("=")
    if not hmac.compare_digest(sig, expected_sig):
        return None

    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        parsed = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        return None

    role = parsed.get("role")
    sub = parsed.get("sub")
    exp = parsed.get("exp")
    if not isinstance(sub, str) or not sub or role not in VALID_ROLES:
        return None
    if not isinstance(exp, (int, float)) or exp <= time.time():
        return None
    return {"userId": sub, "role": role}


async def require_api_auth(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, str]:
    """Fail-closed authentication for V3 FastAPI endpoints."""
    configured_api_key = os.environ.get("RESIPSC_V3_API_KEY", "").strip()
    configured_hmac = (
        os.environ.get("AUTH_SECRET", "").strip()
        or os.environ.get("JWT_SECRET", "").strip()
        or os.environ.get("NEXTAUTH_SECRET", "").strip()
    )
    if not configured_api_key and not configured_hmac:
        raise HTTPException(status_code=503, detail="API authentication is not configured")

    if x_api_key and configured_api_key and hmac.compare_digest(x_api_key.strip(), configured_api_key):
        return {"userId": "v3-api-key", "role": "operator"}

    if authorization and authorization.strip().lower().startswith("bearer "):
        token = authorization.strip()[7:].strip()
        if configured_api_key and hmac.compare_digest(token, configured_api_key):
            return {"userId": "v3-api-key", "role": "operator"}
        session = _verify_hmac_session_token(token)
        if session:
            return session

    raise HTTPException(status_code=401, detail="Authentication required")


def resolve_safe_input_path(raw_path: str) -> Path:
    """Resolve user-supplied file_path strictly within DATA_DIR or RESULTS_DIR."""
    if not raw_path or any(ord(ch) < 32 for ch in raw_path) or ".." in raw_path:
        raise HTTPException(status_code=400, detail="Invalid file_path")

    candidate = Path(raw_path.strip())
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()

    allowed_roots = [
        _resolve_dir_under_root(settings.DATA_DIR),
        _resolve_dir_under_root(settings.RESULTS_DIR),
    ]
    if not any(resolved.is_relative_to(root) and resolved != root for root in allowed_roots):
        raise HTTPException(status_code=400, detail="file_path outside allowed data/results directories")

    ext = resolved.suffix.lower()
    if ext not in ALLOWED_DATA_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported input file extension")

    if ext == ".zarr":
        if not resolved.exists():
            raise HTTPException(status_code=404, detail="Input dataset not found")
    elif not resolved.is_file():
        raise HTTPException(status_code=404, detail="Input file not found")

    return resolved


async def security_headers_middleware(request: Request, call_next):
    """Attach standard security headers to every FastAPI response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    return response
