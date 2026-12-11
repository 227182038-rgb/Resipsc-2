"""Celery background tasks for V3 scVI + gating inference."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from celery import shared_task

from resipsc.utils.logging import get_logger
from src.config.v3_settings import settings

LOGGER = get_logger("v3.tasks")
_model_cache: Dict[str, Dict[str, Any]] = {}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ALLOWED_DATA_EXTS = {".h5ad", ".h5", ".zarr", ".csv", ".tsv", ".mtx", ".txt", ".parquet"}


def _validate_identifier(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or ".." in raw or not _SAFE_ID_RE.match(raw):
        raise ValueError(f"Invalid {label}")
    return raw


def _resolve_under_dir(raw_path: str, allowed_dirs: list[str], require_ext: bool = False) -> Path:
    if not raw_path or any(ord(ch) < 32 for ch in raw_path) or ".." in raw_path:
        raise ValueError("Invalid path")
    resolved = Path(raw_path).resolve()
    roots = [Path(d).resolve() for d in allowed_dirs]
    if not any(resolved.is_relative_to(r) and resolved != r for r in roots):
        raise ValueError("Path outside allowed directories")
    if require_ext and resolved.suffix.lower() not in _ALLOWED_DATA_EXTS:
        raise ValueError("Unsupported file extension")
    return resolved


def get_v3_model(model_dir: Optional[str] = None) -> Dict[str, Any]:
    """Load and cache the V3 scVI + hierarchical gating model bundle."""
    base_model_dir = Path(settings.MODEL_DIR).resolve()
    if model_dir:
        resolved_model_dir = Path(model_dir).resolve()
        if resolved_model_dir != base_model_dir and not resolved_model_dir.is_relative_to(base_model_dir):
            raise ValueError("model_dir outside configured MODEL_DIR")
        cache_key = str(resolved_model_dir)
    else:
        resolved_model_dir = base_model_dir
        cache_key = str(base_model_dir)

    if cache_key in _model_cache:
        return _model_cache[cache_key]

    import torch
    from resipsc.models.gating_layer import build_v3_gating_model
    from resipsc.models.scvi_trainer import ResipscSCVI

    model_path = resolved_model_dir / "v3_complete"
    scvi_model = ResipscSCVI.load(str(model_path / "scvi"))
    gating_checkpoint = torch.load(
        model_path / "gating_net.pt",
        map_location="cpu",
        weights_only=True,
    )
    gene_panel = gating_checkpoint["gene_panel"]
    gating_model = build_v3_gating_model(gene_panel)
    gating_model.load_state_dict(gating_checkpoint["model_state_dict"])
    gating_model.eval()
    device = "cuda" if torch.cuda.is_available() and settings.USE_GPU else "cpu"
    bundle = {
        "scvi": scvi_model,
        "gating": gating_model,
        "panel": gene_panel,
        "device": device,
    }
    _model_cache[cache_key] = bundle
    LOGGER.info("Loaded V3 model from %s on %s", model_path, bundle["device"])
    return bundle


@shared_task(bind=True, max_retries=3, default_retry_delay=60)
def run_inference_job(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a Celery inference task and persist prediction artifacts."""
    job_id = _validate_identifier(job_data.get("job_id"), "job_id")
    batch_id = _validate_identifier(job_data.get("batch_id"), "batch_id")
    safe_file_path = _resolve_under_dir(
        str(job_data.get("file_path", "")),
        [settings.DATA_DIR, settings.RESULTS_DIR],
        require_ext=True,
    )
    config = job_data.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Invalid job config")
    LOGGER.info("Starting inference job %s for batch %s", job_id, batch_id)
    start_time = time.time()
    try:
        self.update_state(state="PROGRESS", meta={"stage": "loading_data", "progress": 10})
        import anndata as ad

        adata = ad.read_h5ad(str(safe_file_path))
        self.update_state(state="PROGRESS", meta={"stage": "preprocessing", "progress": 30})
        model_bundle = get_v3_model(config.get("model_dir"))
        scvi_model = model_bundle["scvi"]
        gating_model = model_bundle["gating"]
        device = model_bundle["device"]
        self.update_state(state="PROGRESS", meta={"stage": "scvi_encoding", "progress": 50})
        import torch

        latent = scvi_model.get_latent(adata)
        latent_tensor = torch.tensor(latent, dtype=torch.float32).to(device)
        self.update_state(state="PROGRESS", meta={"stage": "gating_inference", "progress": 70})
        gating_model.to(device)
        gating_model.eval()
        with torch.no_grad():
            outputs = gating_model(latent_tensor)
        prob_psc = outputs["prob_psc"].cpu().numpy().flatten()
        aleatoric = outputs["aleatoric_uncertainty"].cpu().numpy().flatten()
        epistemic = outputs["epistemic_uncertainty"].cpu().numpy().flatten()
        alphas = outputs["alphas"].cpu().numpy()
        threshold = float(config.get("decision_threshold", settings.DECISION_THRESHOLD))
        is_psc = prob_psc >= threshold
        n_cells = len(prob_psc)
        psc_count = int(np.sum(is_psc))
        psc_fraction = float(psc_count / n_cells) if n_cells > 0 else 0.0
        self.update_state(state="PROGRESS", meta={"stage": "generating_report", "progress": 90})
        results_root = Path(settings.RESULTS_DIR).resolve()
        results_dir = (results_root / batch_id).resolve()
        if not results_dir.is_relative_to(results_root):
            raise ValueError("Invalid results_dir")
        results_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "schema_version": "3.0",
            "job_id": job_id,
            "batch_id": batch_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "input_file": str(safe_file_path),
            "model_version": "3.0.0",
            "summary": {
                "n_cells": n_cells,
                "psc_count": psc_count,
                "psc_fraction": psc_fraction,
                "decision_threshold": threshold,
            },
            "uncertainty": {
                "mean_aleatoric": float(np.mean(aleatoric)),
                "mean_epistemic": float(np.mean(epistemic)),
                "high_epistemic_fraction": float(np.mean(epistemic > 0.5)),
            },
            "predictions": {
                "prob_psc": prob_psc.tolist(),
                "is_psc": is_psc.astype(int).tolist(),
                "aleatoric": aleatoric.tolist(),
                "epistemic": epistemic.tolist(),
            },
            "processing_time_seconds": time.time() - start_time,
        }
        report_path = results_dir / f"report_{job_id}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        np.savez_compressed(
            results_dir / f"predictions_{job_id}.npz",
            prob_psc=prob_psc,
            is_psc=is_psc,
            aleatoric=aleatoric,
            epistemic=epistemic,
            alphas=alphas,
        )
        LOGGER.info("Job %s completed in %.1fs. PSC: %d/%d", job_id, time.time() - start_time, psc_count, n_cells)
        return {
            "status": "success",
            "job_id": job_id,
            "report_path": str(report_path),
            "psc_count": psc_count,
            "psc_fraction": psc_fraction,
            "n_cells": n_cells,
        }
    except Exception as exc:
        LOGGER.error("Job %s failed: %s", job_id, exc, exc_info=True)
        raise self.retry(exc=exc)


@shared_task
def health_check_task() -> Dict[str, Any]:
    """Verify V3 model loading and accelerator status."""
    try:
        import torch

        model_bundle = get_v3_model()
        return {
            "status": "healthy",
            "model_loaded": True,
            "device": model_bundle["device"],
            "gpu_available": torch.cuda.is_available(),
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}
