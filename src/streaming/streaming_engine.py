"""Chunked streaming inference and Zarr conversion utilities for V3 models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import zarr

from resipsc.utils.logging import get_logger
from src.config.v3_settings import settings

LOGGER = get_logger("v3.streaming.engine")
CHUNK_SIZE = settings.CHUNK_SIZE


class StreamingInferenceEngine:
    """Streaming inference wrapper for V3 scVI + gating models."""

    def __init__(self, model_bundle: dict, chunk_size: int = CHUNK_SIZE) -> None:
        self.scvi_model = model_bundle["scvi"]
        self.gating_model = model_bundle["gating"]
        self.device = model_bundle["device"]
        self.chunk_size = chunk_size
        self.gating_model.to(self.device)
        self.gating_model.eval()

    def predict_h5ad_streaming(self, h5ad_path: str) -> dict:
        """Stream an h5ad dataset in chunks and collect predictions and uncertainty."""
        import anndata as ad

        LOGGER.info("Streaming inference on %s", h5ad_path)
        adata = ad.read_h5ad(h5ad_path)
        n_cells = adata.n_obs
        if n_cells == 0:
            return {
                "prob_psc": np.empty(0, dtype=np.float32),
                "aleatoric": np.empty(0, dtype=np.float32),
                "epistemic": np.empty(0, dtype=np.float32),
                "alphas": np.empty((0, 0), dtype=np.float32),
                "n_cells": 0,
            }
        all_probs, all_aleatoric, all_epistemic, all_alphas = [], [], [], []
        for i in range(0, n_cells, self.chunk_size):
            end = min(i + self.chunk_size, n_cells)
            chunk = adata[i:end].copy()
            LOGGER.info("  Processing chunk %d: cells %d-%d", i // self.chunk_size + 1, i, end)
            latent = self.scvi_model.get_latent(chunk)
            latent_tensor = torch.tensor(latent, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                outputs = self.gating_model(latent_tensor)
            all_probs.append(outputs["prob_psc"].cpu().numpy().flatten())
            all_aleatoric.append(outputs["aleatoric_uncertainty"].cpu().numpy().flatten())
            all_epistemic.append(outputs["epistemic_uncertainty"].cpu().numpy().flatten())
            all_alphas.append(outputs["alphas"].cpu().numpy())
        return {
            "prob_psc": np.concatenate(all_probs),
            "aleatoric": np.concatenate(all_aleatoric),
            "epistemic": np.concatenate(all_epistemic),
            "alphas": np.vstack(all_alphas),
            "n_cells": n_cells,
        }

    def predict_zarr_streaming(self, zarr_path: str) -> dict:
        """Placeholder for direct Zarr streaming."""
        return {"status": "zarr_streaming_not_fully_implemented", "path": zarr_path}


def _to_unicode_array(values) -> np.ndarray:
    """Convert a pandas column or index to a fixed-width Unicode NumPy array (Zarr 2 & 3 safe)."""
    items = ["" if v is None else str(v) for v in values]
    if not items:
        return np.empty(0, dtype="U1")
    return np.asarray(items, dtype=str)


def _write_df_to_zarr_group(store, group_name: str, df) -> None:
    """Write a DataFrame's stringified index and columns into a Zarr group."""
    grp = store.create_group(group_name)
    idx_arr = _to_unicode_array(df.index)
    var_names_ds = grp.create_array("_index", shape=idx_arr.shape, dtype=idx_arr.dtype) if hasattr(grp, "create_array") else grp.create("_index", data=idx_arr)
    var_names_ds[:] = idx_arr
    for col in df.columns:
        arr = _to_unicode_array(df[col].astype(str).tolist())
        key = str(col)
        if hasattr(grp, "create_array"):
            ds = grp.create_array(key, shape=arr.shape, dtype=arr.dtype)
            ds[:] = arr
        else:
            grp[key] = arr


def convert_h5ad_to_zarr(h5ad_path: str, output_dir: str, chunk_size: int = CHUNK_SIZE) -> str:
    """Convert an H5AD file into a chunked Zarr store (compatible with Zarr v2 and v3)."""
    import anndata as ad

    LOGGER.info("Converting %s to Zarr at %s", h5ad_path, output_dir)
    adata = ad.read_h5ad(h5ad_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    zarr_path = str(output_path / "data.zarr")
    store = zarr.open(zarr_path, mode="w")
    n_cells, n_genes = adata.X.shape
    x_chunks = (min(chunk_size, max(1, n_cells)), max(1, n_genes))
    if hasattr(store, "create_array"):
        x_arr = store.create_array(
            "X",
            shape=(n_cells, n_genes),
            chunks=x_chunks,
            dtype="float32",
        )
    else:
        x_arr = store.create(
            "X",
            shape=(n_cells, n_genes),
            chunks=x_chunks,
            dtype="float32",
        )
    for i in range(0, n_cells, chunk_size):
        end = min(i + chunk_size, n_cells)
        chunk_x = adata.X[i:end]
        if hasattr(chunk_x, "toarray"):
            chunk_x = chunk_x.toarray()
        x_arr[i:end] = np.asarray(chunk_x, dtype=np.float32)
    _write_df_to_zarr_group(store, "obs", adata.obs)
    _write_df_to_zarr_group(store, "var", adata.var)
    uns_group = store.create_group("uns")
    for key, val in adata.uns.items():
        try:
            uns_group.attrs[str(key)] = json.loads(json.dumps(val, default=str))
        except Exception as exc:
            LOGGER.warning("Skipping unserializable uns key %s: %s", key, exc)
    LOGGER.info("Zarr conversion complete: %s", zarr_path)
    return zarr_path
