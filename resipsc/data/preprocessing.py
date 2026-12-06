"""Preprocessing: filtering, normalisation, HVG selection, per-gene scaling."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from resipsc.utils.logging import get_logger

LOGGER = get_logger("data.preprocessing")

MARKER_GENES = [
    "POU5F1", "NANOG", "SOX2", "LIN28A", "KLF4", "MYC", "ZFP42", "ESRG",
]

MIN_CELLS_PER_GENE = 3
MIN_GENES_PER_CELL = 10


def _to_dense(X) -> np.ndarray:
    if sparse.issparse(X):
        return np.asarray(X.todense(), dtype=np.float32)
    return np.asarray(X, dtype=np.float32)


def _map_gene_symbols(a: AnnData) -> AnnData:
    """Map Ensembl gene IDs in var_names to HGNC gene symbols when available."""
    if a.n_vars == 0:
        return a
    sample = [str(v) for v in a.var_names[: min(50, a.n_vars)]]
    looks_ensembl = sum(1 for v in sample if v.startswith("ENSG")) >= max(1, len(sample) // 2)
    if not looks_ensembl:
        return a
    for col in ("feature_name", "gene_symbol", "gene_symbols", "gene_name"):
        if col in a.var.columns:
            syms = a.var[col].astype(str).values
            a.var["feature_id"] = a.var_names.astype(str)
            a.var_names = syms
            a = a[:, ~a.var_names.duplicated(keep="first")].copy()
            break
    return a


def normalize_anndata(
    adata: AnnData,
    target_sum: float = 1e4,
    min_genes: int = MIN_GENES_PER_CELL,
    min_cells: int = MIN_CELLS_PER_GENE,
) -> AnnData:
    """QC-filter -> library-normalise -> log1p. No HVG / scaling.

    Sparse-safe canonical preprocessing shared by training and chunked
    streaming inference. Avoids dense matrices on high-gene-count CSR inputs.
    """
    a = _map_gene_symbols(adata.copy())

    try:
        from resipsc.models.bio_gate import MASTER_GENE_PANEL
        protected = set(MASTER_GENE_PANEL) | set(MARKER_GENES)
    except Exception:  # noqa: BLE001
        protected = set(MARKER_GENES)

    if sparse.issparse(a.X):
        X = a.X.tocsr().astype(np.float32)
        X.data = np.nan_to_num(X.data, nan=0.0, posinf=0.0, neginf=0.0)
        X.data = np.clip(X.data, 0.0, None)
        X.eliminate_zeros()

        already_log = False
        if X.nnz > 0:
            probe = X.data[: min(5000, X.nnz)]
            xmax = float(probe.max())
            is_int = bool(np.allclose(probe, np.round(probe)))
            if (not is_int) and (0.0 < xmax <= 16.0):
                X.data = np.expm1(np.clip(X.data, 0.0, 16.0)).astype(np.float32)
                already_log = True

        n_orig = int(X.shape[0])
        n_vars_orig = int(X.shape[1])
        genes_per_cell_raw = np.diff(X.indptr)
        raw_lib_all = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
        raw_zero_all = (1.0 - genes_per_cell_raw.astype(np.float32) / max(1, n_vars_orig)).astype(np.float32)

        keep_cells = genes_per_cell_raw >= min_genes
        if keep_cells.sum() < 20:
            keep_cells = np.ones(X.shape[0], dtype=bool)
        if keep_cells.sum() < X.shape[0]:
            X = X[keep_cells].tocsr()
            a = a[keep_cells].copy()
            a.obs["n_genes_by_counts"] = genes_per_cell_raw[keep_cells]
            a.obs["raw_n_genes"] = genes_per_cell_raw[keep_cells]
            a.obs["raw_library_size"] = raw_lib_all[keep_cells]
            a.obs["raw_zero_fraction"] = raw_zero_all[keep_cells]
        else:
            a.obs["n_genes_by_counts"] = genes_per_cell_raw
            a.obs["raw_n_genes"] = genes_per_cell_raw
            a.obs["raw_library_size"] = raw_lib_all
            a.obs["raw_zero_fraction"] = raw_zero_all
        a.uns["raw_input_stats"] = {
            "already_log_normalized": already_log,
            "n_input_genes": n_vars_orig,
            "n_input_cells_raw": n_orig,
        }

        cells_per_gene = np.bincount(X.indices, minlength=X.shape[1]) if X.shape[1] else np.zeros(0, dtype=int)
        keep_genes = cells_per_gene >= min_cells
        var_names = [str(v) for v in a.var_names]
        for idx_g, g in enumerate(var_names):
            if g in protected:
                keep_genes[idx_g] = True
        if keep_genes.sum() < 30:
            keep_genes = np.ones(X.shape[1], dtype=bool)
        if keep_genes.sum() < X.shape[1]:
            X = X[:, keep_genes].tocsr()
            a = a[:, keep_genes].copy()

        row_sums = np.asarray(X.sum(axis=1)).ravel()
        row_sums[row_sums == 0.0] = 1.0
        scale = (target_sum / row_sums).astype(np.float32)
        row_idx = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        if X.nnz > 0:
            X.data = np.log1p(X.data * scale[row_idx]).astype(np.float32)
        X.eliminate_zeros()
        a.X = X
        return a

    X = _to_dense(a.X)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, 0.0, None)

    already_log = False
    if X.size > 0:
        sample_vals = X[: min(50, X.shape[0]), : min(1000, X.shape[1])]
        xmax = float(sample_vals.max())
        is_int = bool(np.allclose(sample_vals, np.round(sample_vals)))
        if (not is_int) and (0.0 < xmax <= 16.0):
            X = np.expm1(np.clip(X, 0.0, 16.0))
            already_log = True

    n_orig = int(X.shape[0])
    n_vars_orig = int(X.shape[1])
    genes_per_cell = (X > 0).sum(axis=1)
    raw_lib_all = X.sum(axis=1).astype(np.float32)
    raw_zero_all = (1.0 - genes_per_cell.astype(np.float32) / max(1, n_vars_orig)).astype(np.float32)

    keep_cells = genes_per_cell >= min_genes
    if keep_cells.sum() < 20:
        keep_cells = np.ones(X.shape[0], dtype=bool)
    if keep_cells.sum() < X.shape[0]:
        X = X[keep_cells]
        a = a[keep_cells].copy()
        raw_lib_kept = raw_lib_all[keep_cells]
        raw_zero_kept = raw_zero_all[keep_cells]
        raw_g_kept = genes_per_cell[keep_cells]
    else:
        raw_lib_kept = raw_lib_all
        raw_zero_kept = raw_zero_all
        raw_g_kept = genes_per_cell
    a.obs["n_genes_by_counts"] = (X > 0).sum(axis=1)
    a.obs["raw_n_genes"] = raw_g_kept
    a.obs["raw_library_size"] = raw_lib_kept
    a.obs["raw_zero_fraction"] = raw_zero_kept
    a.uns["raw_input_stats"] = {
        "already_log_normalized": already_log,
        "n_input_genes": n_vars_orig,
        "n_input_cells_raw": n_orig,
    }

    cells_per_gene = (X > 0).sum(axis=0)
    keep_genes = cells_per_gene >= min_cells
    var_names = [str(v) for v in a.var_names]
    for idx_g, g in enumerate(var_names):
        if g in protected:
            keep_genes[idx_g] = True
    if keep_genes.sum() < 30:
        keep_genes = np.ones(X.shape[1], dtype=bool)
    if keep_genes.sum() < X.shape[1]:
        X = X[:, keep_genes]
        a = a[:, keep_genes].copy()

    lib = X.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    X = np.log1p(X / lib * target_sum)
    a.X = X.astype(np.float32)
    return a


def align_to_genes(a_norm: AnnData, gene_list: List[str]) -> np.ndarray:
    """Dense (n_cells, len(gene_list)) matrix from a log-normalised AnnData.

    Sparse-safe: slices only the columns present in ``gene_list`` before calling
    ``.toarray()``, avoiding multi-GB dense allocation on 30k-gene atlases.
    """
    import scipy.sparse as sp

    M = a_norm.X
    lookup = {str(g): i for i, g in enumerate(a_norm.var_names)}
    src_cols: List[int] = []
    dst_cols: List[int] = []
    for j, g in enumerate(gene_list):
        i = lookup.get(g)
        if i is not None:
            src_cols.append(i)
            dst_cols.append(j)

    out = np.zeros((a_norm.n_obs, len(gene_list)), dtype=np.float32)
    if src_cols:
        if sp.issparse(M):
            sub = np.asarray(M[:, src_cols].toarray(), dtype=np.float32)
        else:
            sub = np.asarray(M[:, src_cols], dtype=np.float32)
        out[:, dst_cols] = sub
    return out


def select_hvgs(a_norm: AnnData, n_hvg: int = 1500) -> List[str]:
    """Pick top-variance genes (always including core markers & 60-gene master panel)."""
    import scipy.sparse as sp

    try:
        from resipsc.models.bio_gate import MASTER_GENE_PANEL
        mandatory = list(dict.fromkeys(list(MARKER_GENES) + list(MASTER_GENE_PANEL)))
    except Exception:  # noqa: BLE001
        mandatory = list(MARKER_GENES)

    M = a_norm.X
    if sp.issparse(M):
        mean = np.asarray(M.mean(axis=0)).ravel()
        sq_mean = np.asarray(M.power(2).mean(axis=0)).ravel()
        disp = np.maximum(0.0, sq_mean - mean * mean)
    else:
        M_arr = np.asarray(M, dtype=np.float32)
        disp = M_arr.var(axis=0)
    order = np.argsort(-disp)
    var_names = [str(v) for v in a_norm.var_names]
    var_set = set(var_names)

    chosen: List[str] = []
    chosen_set = set()
    for g in mandatory:
        if g in var_set and g not in chosen_set:
            chosen.append(g)
            chosen_set.add(g)
    for i in order:
        if len(chosen) >= n_hvg:
            break
        g = var_names[i]
        if g not in chosen_set:
            chosen.append(g)
            chosen_set.add(g)
    return chosen


def scale_with(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Z-scale with external (training) statistics, clipped to +-10."""
    mu = np.asarray(mu, dtype=np.float32).reshape(1, -1)
    sd = np.asarray(sd, dtype=np.float32).reshape(1, -1)
    sd = np.where(sd == 0, 1.0, sd)
    return np.clip((X - mu) / sd, -10, 10).astype(np.float32)


def preprocess_anndata(
    adata: AnnData,
    n_hvg: int = 300,
    target_sum: float = 1e4,
) -> AnnData:
    """QC-filter -> normalise -> log1p -> HVG -> scale (per gene, clipped).

    Works fully in-memory on dense conversions of the stored matrix. The
    input is copied so the caller's object is never mutated.
    """
    a = adata.copy()
    X = _to_dense(a.X)

    # 1. cell QC: enough genes detected
    genes_per_cell = (X > 0).sum(axis=1)
    keep_cells = genes_per_cell >= MIN_GENES_PER_CELL
    if keep_cells.sum() < 20:  # degenerate file — keep everything
        keep_cells = np.ones(X.shape[0], dtype=bool)
    if keep_cells.sum() < X.shape[0]:
        LOGGER.info("filtering cells: %d -> %d", X.shape[0], int(keep_cells.sum()))
        X = X[keep_cells]
        a = a[keep_cells].copy()
        a.obs["n_genes_by_counts"] = genes_per_cell[keep_cells]
    else:
        a.obs["n_genes_by_counts"] = genes_per_cell

    # 2. gene QC
    cells_per_gene = (X > 0).sum(axis=0)
    keep_genes = cells_per_gene >= MIN_CELLS_PER_GENE
    # always keep known marker genes so the biomarker cross-check can run
    var_names = list(a.var_names)
    try:
        from resipsc.models.bio_gate import MASTER_GENE_PANEL
        protected = set(MASTER_GENE_PANEL) | set(MARKER_GENES)
    except Exception:  # noqa: BLE001
        protected = set(MARKER_GENES)
    for g in protected:
        if g in var_names:
            keep_genes[var_names.index(g)] = True
    if keep_genes.sum() < 30:
        keep_genes = np.ones(X.shape[1], dtype=bool)
    if keep_genes.sum() < X.shape[1]:
        X = X[:, keep_genes]
        a = a[:, keep_genes].copy()

    # 3. normalise per cell to target_sum then log1p
    lib = X.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1.0
    X = X / lib * target_sum
    X = np.log1p(X)
    a.X = X.astype(np.float32)

    # 4. HVG selection (dispersion proxy: variance of log data)
    disp = X.var(axis=0)
    order = np.argsort(-disp)
    n_hvg_eff = int(min(n_hvg, len(order)))
    hvg_mask = np.zeros(X.shape[1], dtype=bool)
    hvg_mask[order[:n_hvg_eff]] = True
    for g in MARKER_GENES:  # always keep the core pluripotency panel
        if g in list(a.var_names):
            hvg_mask[list(a.var_names).index(g)] = True
    a.var["highly_variable"] = hvg_mask

    # 5. per-gene scaling (z-score, clip to [-10, 10] like Scanpy)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    Xs = np.clip((X - mu) / sd, -10, 10)
    a.layers["scaled"] = Xs.astype(np.float32)
    a.uns["scale_mu"] = mu.ravel()
    a.uns["scale_sd"] = sd.ravel()

    return a


def matrix_from_anndata(a: AnnData) -> Tuple[np.ndarray, List[str], List[str]]:
    """Return (scaled feature matrix, gene names, cell ids).

    Uses the scaled layer on HVGs if present, else the log-normalised X.
    """
    if "scaled" in a.layers:
        X = _to_dense(a.layers["scaled"])
    else:
        X = _to_dense(a.X)
    if a.var["highly_variable"].dtype == bool:
        hvg = a.var["highly_variable"].values.astype(bool)
    else:
        hvg = np.asarray(a.var["highly_variable"], dtype=bool)
    if hvg.sum() > 0:
        X = X[:, hvg]
        genes = [g for g, h in zip(a.var_names, hvg) if h]
    else:
        genes = list(a.var_names)
    cells = list(a.obs_names)
    return X.astype(np.float32), genes, cells
