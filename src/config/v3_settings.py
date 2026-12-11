"""Configuration settings for the V3 inference service and streaming workers."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class V3Settings:
    """Environment-driven settings for optional FastAPI/Celery V3 microservices."""

    SERVICE_HOST: str = os.environ.get("SERVICE_HOST", "0.0.0.0")
    SERVICE_PORT: int = int(os.environ.get("SERVICE_PORT", "8000"))
    WORKERS: int = int(os.environ.get("WORKERS", "4"))

    REDIS_URL: str = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    CELERY_BROKER_URL: str = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
    CELERY_RESULT_BACKEND: str = os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/0")

    DATA_DIR: str = os.environ.get("RESIPSC_DATA_DIR", "./data")
    MODEL_DIR: str = os.environ.get("RESIPSC_MODEL_DIR", "./models")
    RESULTS_DIR: str = os.environ.get("RESIPSC_RESULTS_DIR", "./results")
    ZARR_CACHE: str = os.environ.get("RESIPSC_ZARR_CACHE", "./cache/zarr")

    USE_GPU: bool = os.environ.get("USE_GPU", "false").lower() in ("1", "true", "yes")
    CHUNK_SIZE: int = int(os.environ.get("CHUNK_SIZE", "2000"))
    BATCH_SIZE: int = int(os.environ.get("BATCH_SIZE", "256"))
    DECISION_THRESHOLD: float = float(os.environ.get("DECISION_THRESHOLD", "0.5"))


settings = V3Settings()
