"""FastAPI entrypoint for Resipsc V3 inference service."""

from __future__ import annotations

from typing import Dict

from fastapi import BackgroundTasks, Depends, FastAPI
from pydantic import BaseModel, Field

from src.api.security import (
    is_production_env,
    require_api_auth,
    resolve_safe_input_path,
    security_headers_middleware,
)

_prod = is_production_env()
app = FastAPI(
    title="Resipsc V3 Inference Service",
    description="Decoupled inference microservice for residual PSC detection",
    version="3.0.0-alpha",
    docs_url=None if _prod else "/docs",
    redoc_url=None if _prod else "/redoc",
    openapi_url=None if _prod else "/openapi.json",
)

app.middleware("http")(security_headers_middleware)


class InferenceRequest(BaseModel):
    batch_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    file_path: str = Field(..., min_length=1, max_length=400)
    config_override: dict = {}


@app.get("/health")
async def health_check():
    """Return service health status."""
    return {"status": "healthy", "service": "resipsc-inference"}


@app.post("/predict")
async def predict(
    request: InferenceRequest,
    background_tasks: BackgroundTasks,
    _auth: Dict[str, str] = Depends(require_api_auth),
):
    """Accept validated inference request for processing."""
    resolve_safe_input_path(request.file_path)
    return {
        "status": "accepted",
        "batch_id": request.batch_id,
        "message": "Inference job submitted to worker queue",
    }
