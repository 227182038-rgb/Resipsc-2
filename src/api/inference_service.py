"""
Resipsc V3 Inference Service - Static Architecture Definition.
Defines the FastAPI endpoints, authentication, path validation, and security headers.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Path as FastApiPath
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
    config_override: Optional[Dict[str, Any]] = None


class InferenceResponse(BaseModel):
    status: str
    batch_id: str
    message: str
    job_id: Optional[str] = None


@app.get("/health")
async def health_check():
    """Return microservice health status."""
    return {"status": "healthy", "service": "resipsc-inference", "version": "3.0.0-alpha"}


@app.post("/predict", response_model=InferenceResponse)
async def predict(
    request: InferenceRequest,
    background_tasks: BackgroundTasks,
    _auth: Dict[str, str] = Depends(require_api_auth),
):
    """Validate request and queue inference job."""
    resolve_safe_input_path(request.file_path)
    return InferenceResponse(
        status="queued",
        batch_id=request.batch_id,
        message="Inference job accepted for processing",
        job_id=None,
    )


@app.get("/results/{job_id}")
async def get_results(
    job_id: str = FastApiPath(..., min_length=4, max_length=64, pattern=r"^[A-Za-z0-9_-]{4,64}$"),
    _auth: Dict[str, str] = Depends(require_api_auth),
):
    """Retrieve inference job status."""
    return {"job_id": job_id, "status": "pending"}
