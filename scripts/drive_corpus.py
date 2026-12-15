#!/usr/bin/env python3
"""drive_corpus.py — memory-safe, resumable ingestion & normalization of all
229 biological datasets across Google Drive folders:
  1. G:\\My Drive\\Datasets P&N Inventory\\Positive
  2. G:\\My Drive\\Datasets P&N Inventory\\Negative
  3. G:\\My Drive\\Datasets Resipsc

Each extracted dataset unit is subsampled, mapped to HGNC gene symbols,
normalized to log1p(CP10k) (inverting pre-logged matrices without double-log1p),
and persisted as a compact float32 CSR .npz cache under data/drive_extracted/.
"""

from __future__ import annotations

import csv
import gzip
import os
import re
import tarfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import scipy.io as sio
from scipy import sparse

from resipsc.features.markers import ALL_MARKERS, LINEAGE_MARKERS
from resipsc.models.bio_gate import MASTER_GENE_PANEL
from resipsc.data.synthetic import (
    HOUSEKEEPING_GENES,
    KURODA_GENES,
    PLURIPOTENCY_GENES,
)

PN_POS_ROOT = r"G:\My Drive\Datasets P&N Inventory\Positive"
PN_NEG_ROOT = r"G:\My Drive\Datasets P&N Inventory\Negative"
RESIPSC_ROOT = r"G:\My Drive\Datasets Resipsc"
CACHE_DIR = os.path.join("data", "drive_extracted")

MANDATORY_GENES = list(
    dict.fromkeys(
        list(MASTER_GENE_PANEL)
        + list(ALL_MARKERS)
        + list(PLURIPOTENCY_GENES)
        + list(KURODA_GENES)
        + list(HOUSEKEEPING_GENES)
        + [g for gs in LINEAGE_MARKERS.values() for g in gs]
    )
)
MANDATORY_SET = set(MANDATORY_GENES)


@dataclass
class DatasetTask:
    unit_id: str
    kind: str  # h5ad | h5_10x | mtx_triplet | csv_gxc | tsv_cxg | tar_gse84133 | gse282451 | skip
    source_paths: List[str]
    study_id: str
    folder_group: str
    lineage: str
    protocol: str
    psc_mode: str  # pos | neg | mixed_celltype | mixed_timecourse | mixed_hesc | wellington_051 | exclude_germ | skip_*
    max_cells: int = 120
    extra: Dict[str, Any] = None


def _clean_symbol(s: str) -> str:
    s = str(s).strip().strip('"').strip("'")
    if s.startswith("b'") and s.endswith("'"):
        s = s[2:-1]
    return s


def _normalize_csr_rows_with_mask(
    X_csr: sparse.csr_matrix,
    genes: List[str],
    target_sum: float = 1e4,
) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    """Deduplicate gene symbols, filter empty cells, normalize to log1p(CP10k), and return kept row mask."""
    X_csr = X_csr.tocsr().astype(np.float32)
    X_csr.data = np.nan_to_num(X_csr.data, nan=0.0, posinf=0.0, neginf=0.0)
    X_csr.data = np.clip(X_csr.data, 0.0, None)
    X_csr.eliminate_zeros()

    # Deduplicate gene names (keep first occurrence cleanly)
    genes_clean = [_clean_symbol(g) for g in genes]
    seen = {}
    keep_cols = []
    out_genes = []
    for j, g in enumerate(genes_clean):
        if not g or g == "nan" or g in seen:
            continue
        seen[g] = True
        keep_cols.append(j)
        out_genes.append(g)

    if len(keep_cols) < len(genes_clean):
        X_csr = X_csr[:, keep_cols].tocsr()

    # Detect already-log1p data (non-integer floats in (0, 16]) and invert via expm1
    if X_csr.nnz > 0:
        probe = X_csr.data[: min(5000, X_csr.nnz)]
        xmax = float(probe.max())
        is_int = bool(np.allclose(probe, np.round(probe)))
        if (not is_int) and (0.0 < xmax <= 16.0):
            X_csr.data = np.expm1(np.clip(X_csr.data, 0.0, 16.0)).astype(np.float32)

    # Filter cells with >= 10 detected genes after gene dedup (unless < 20 cells or < 10 survivors)
    n_in = X_csr.shape[0]
    nnz_per_row = np.diff(X_csr.indptr)
    if n_in >= 20:
        cand = nnz_per_row >= 10
        if cand.sum() >= 10 and cand.sum() < n_in:
            applied_mask = cand
            X_csr = X_csr[applied_mask].tocsr()
        else:
            applied_mask = np.ones(n_in, dtype=bool)
    else:
        applied_mask = np.ones(n_in, dtype=bool)

    # Library-size normalization -> target_sum -> log1p on nonzero entries
    row_sums = np.asarray(X_csr.sum(axis=1)).ravel()
    row_sums[row_sums == 0.0] = 1.0
    scale = (target_sum / row_sums).astype(np.float32)
    row_idx = np.repeat(np.arange(X_csr.shape[0]), np.diff(X_csr.indptr))
    X_csr.data = np.log1p(X_csr.data * scale[row_idx]).astype(np.float32)
    X_csr.eliminate_zeros()
    return X_csr, out_genes, applied_mask


def _normalize_csr_rows(
    X_csr: sparse.csr_matrix,
    genes: List[str],
    target_sum: float = 1e4,
) -> Tuple[sparse.csr_matrix, List[str]]:
    """Deduplicate gene symbols, filter empty cells, normalize to log1p(CP10k)."""
    X_csr, out_genes, _ = _normalize_csr_rows_with_mask(X_csr, genes, target_sum=target_sum)
    return X_csr, out_genes


def _save_unit_npz(
    out_path: str,
    X_csr: sparse.csr_matrix,
    genes: List[str],
    y: np.ndarray,
    study_ids: np.ndarray,
    unit_id: str,
    lineage: str,
    protocol: str,
    source_files: List[str],
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        data=X_csr.data.astype(np.float32),
        indices=X_csr.indices.astype(np.int32),
        indptr=X_csr.indptr.astype(np.int64),
        shape=np.array(X_csr.shape, dtype=np.int64),
        genes=np.array(genes, dtype=object),
        y=y.astype(np.int8),
        study_ids=study_ids.astype(object),
        unit_id=np.array([unit_id], dtype=object),
        lineage=np.array([lineage], dtype=object),
        protocol=np.array([protocol], dtype=object),
        source_files=np.array(source_files, dtype=object),
    )
    os.replace(tmp, out_path)


def load_unit_npz(path: str) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=True)
    shape = tuple(int(x) for x in d["shape"])
    X = sparse.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=shape, dtype=np.float32)
    return {
        "X": X,
        "genes": [str(g) for g in d["genes"]],
        "y": d["y"].astype(int),
        "study_ids": np.array([str(s) for s in d["study_ids"]], dtype=object),
        "unit_id": str(d["unit_id"][0]),
        "lineage": str(d["lineage"][0]),
        "protocol": str(d["protocol"][0]),
        "source_files": [str(s) for s in d["source_files"]],
    }


def _read_h5_str_col(grp: h5py.Group, col: str) -> List[str]:
    node = grp[col]
    if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
        cats = [
            x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
            for x in node["categories"][:]
        ]
        codes = node["codes"][:]
        return [cats[c] if 0 <= c < len(cats) else "" for c in codes]
    arr = node[:]
    return [x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x) for x in arr]


def _read_h5_index(grp: h5py.Group) -> List[str]:
    idx_key = grp.attrs.get("_index", "_index")
    if isinstance(idx_key, bytes):
        idx_key = idx_key.decode("utf-8", "replace")
    if idx_key not in grp:
        for cand in ("_index", "index"):
            if cand in grp:
                idx_key = cand
                break
    arr = grp[idx_key][:]
    return [x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x) for x in arr]


def _extract_h5_rows(mat_node, rows_idx: np.ndarray, n_vars: int) -> sparse.csr_matrix:
    rows_idx = np.sort(rows_idx)
    n_sel = len(rows_idx)
    if isinstance(mat_node, h5py.Dataset):
        # Dense dataset
        sub = mat_node[rows_idx, :]
        return sparse.csr_matrix(np.asarray(sub, dtype=np.float32))

    enc = mat_node.attrs.get("encoding-type", "csr_matrix")
    if isinstance(enc, bytes):
        enc = enc.decode("utf-8", "replace")

    if "csr" in enc.lower():
        indptr = mat_node["indptr"][:]
        data_ds = mat_node["data"]
        idx_ds = mat_node["indices"]
        d_parts, i_parts = [], []
        new_indptr = np.zeros(n_sel + 1, dtype=np.int64)
        for k, r in enumerate(rows_idx):
            s, e = int(indptr[r]), int(indptr[r + 1])
            if e > s:
                d_parts.append(data_ds[s:e])
                i_parts.append(idx_ds[s:e])
            new_indptr[k + 1] = new_indptr[k] + (e - s)
        data = np.concatenate(d_parts).astype(np.float32) if d_parts else np.zeros(0, np.float32)
        indices = np.concatenate(i_parts).astype(np.int32) if i_parts else np.zeros(0, np.int32)
        return sparse.csr_matrix((data, indices, new_indptr), shape=(n_sel, n_vars), dtype=np.float32)

    # CSC fallback: iterate columns and match sorted rows_idx
    indptr = mat_node["indptr"][:]
    data_ds = mat_node["data"]
    idx_ds = mat_node["indices"]
    coo_r, coo_c, coo_v = [], [], []
    for col in range(n_vars):
        s, e = int(indptr[col]), int(indptr[col + 1])
        if e <= s:
            continue
        cr = idx_ds[s:e]
        pos = np.searchsorted(rows_idx, cr)
        valid = (pos < n_sel) & (rows_idx[np.minimum(pos, n_sel - 1)] == cr)
        if np.any(valid):
            cv = data_ds[s:e][valid]
            coo_r.append(pos[valid])
            coo_c.append(np.full(cv.shape[0], col, dtype=np.int32))
            coo_v.append(cv.astype(np.float32))
    if not coo_v:
        return sparse.csr_matrix((n_sel, n_vars), dtype=np.float32)
    return sparse.coo_matrix(
        (np.concatenate(coo_v), (np.concatenate(coo_r), np.concatenate(coo_c))),
        shape=(n_sel, n_vars),
        dtype=np.float32,
    ).tocsr()


_PSC_CELLTYPE_RE = re.compile(
    r"(?:pluripotent\s*stem\s*cell|embryonic\s*stem\s*cell|induced\s*pluripotent|\bhESC\b|\bhiPSC\b|\biPSC\b)",
    re.I,
)
_OBS_EXCLUDE_RE = re.compile(
    r"(?:primordial\s*germ|\bgerm\s*cell|\boocyte|\boogonial|\bunknown\b|\bunassigned\b|\bdoublet\b)",
    re.I,
)


def _download_https_asset(url: str, dest_path: str, timeout: int = 180) -> str:
    """Safely download an HTTPS single-cell dataset asset with atomic rename."""
    import urllib.request

    if not str(url).lower().startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS dataset URL: {url}")
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    tmp_path = dest_path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "ReSiPSC-DatasetAgent/3.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp_path, dest_path)
    return dest_path


def _resolve_h5ad_source(task: DatasetTask) -> Tuple[str, bool]:
    src = task.source_paths[0]
    if str(src).lower().startswith("https://"):
        dl_dir = (task.extra or {}).get("download_dir", os.path.join("data", "real_downloads"))
        dest = os.path.join(dl_dir, f"{task.unit_id}.h5ad")
        already_cached = os.path.exists(dest) and os.path.getsize(dest) > 0
        return _download_https_asset(src, dest), (not already_cached)
    return src, False


def _process_h5ad(task: DatasetTask, seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    path, downloaded_here = _resolve_h5ad_source(task)
    try:
        with h5py.File(path, "r", locking=False) as f:
            layers = list(f["layers"].keys()) if "layers" in f else []
            use_raw = False
            if "raw_counts" in layers:
                mat_node = f["layers"]["raw_counts"]
                var_grp = f["var"]
            elif "raw" in f and "X" in f["raw"]:
                mat_node = f["raw"]["X"]
                var_grp = f["raw"]["var"] if "var" in f["raw"] else f["var"]
                use_raw = True
            else:
                mat_node = f["X"]
                var_grp = f["var"]

            if isinstance(mat_node, h5py.Dataset):
                n_obs, n_vars = mat_node.shape
            else:
                shape = tuple(int(x) for x in mat_node.attrs["shape"])
                n_obs, n_vars = shape

            genes = None
            for cand in ("feature_name", "gene_symbol", "gene_symbols", "gene_name"):
                if cand in var_grp:
                    genes = _read_h5_str_col(var_grp, cand)
                    break
            if genes is None or len(genes) != n_vars:
                genes = _read_h5_index(var_grp)

            if task.psc_mode == "wellington_051":
                if "author_cell_type" in f["obs"]:
                    au = np.array(_read_h5_str_col(f["obs"], "author_cell_type"), dtype=object)
                    mask = ~np.isin(au, ["Unknown Mesoderm/Stroma", "Unknown"])
                    cand_idx = np.where(mask)[0]
                else:
                    ct = np.array(_read_h5_str_col(f["obs"], "cell_type"), dtype=object)
                    cand_idx = np.where(ct != "pluripotent stem cell")[0]
                rows_idx = np.sort(rng.choice(cand_idx, size=min(task.max_cells, len(cand_idx)), replace=False))
                y_sel = np.zeros(len(rows_idx), dtype=int)
            elif task.psc_mode == "exclude_germ" and "cell_type" in f["obs"]:
                ct = np.array(_read_h5_str_col(f["obs"], "cell_type"), dtype=object)
                mask = np.array([not bool(re.search(r"germ|oocyte|oogonial", str(c), re.I)) for c in ct])
                cand_idx = np.where(mask)[0]
                if len(cand_idx) == 0:
                    return sparse.csr_matrix((0, n_vars), dtype=np.float32), genes, np.zeros(0, dtype=int)
                rows_idx = np.sort(rng.choice(cand_idx, size=min(task.max_cells, len(cand_idx)), replace=False))
                y_sel = np.zeros(len(rows_idx), dtype=int)
            elif task.psc_mode == "obs_is_psc" and "is_psc" in f["obs"]:
                raw_y = np.asarray(f["obs"]["is_psc"][:], dtype=float)
                valid_idx = np.where(np.isfinite(raw_y) & ((raw_y == 0) | (raw_y == 1)))[0]
                if len(valid_idx) == 0:
                    return sparse.csr_matrix((0, n_vars), dtype=np.float32), genes, np.zeros(0, dtype=int)
                rows_idx = np.sort(rng.choice(valid_idx, size=min(task.max_cells, len(valid_idx)), replace=False))
                y_sel = raw_y[rows_idx].astype(int)
            elif task.psc_mode == "obs_cell_type":
                obs_grp = f["obs"]
                ct_col = next((c for c in ("cell_type", "author_cell_type", "celltype", "cell_ontology_class") if c in obs_grp), None)
                if ct_col is None:
                    rows_idx = np.sort(rng.choice(n_obs, size=min(task.max_cells, n_obs), replace=False))
                    y_sel = np.zeros(len(rows_idx), dtype=int)
                else:
                    ct_vals = np.array(_read_h5_str_col(obs_grp, ct_col), dtype=object)
                    excl_pat = (task.extra or {}).get("exclude_regex")
                    excl_re = re.compile(excl_pat, re.I) if excl_pat else _OBS_EXCLUDE_RE
                    keep_mask = np.array([not bool(excl_re.search(str(c))) for c in ct_vals], dtype=bool)
                    pos_mask = keep_mask & np.array([bool(_PSC_CELLTYPE_RE.search(str(c))) for c in ct_vals], dtype=bool)
                    neg_mask = keep_mask & (~pos_mask)
                    pos_idx = np.where(pos_mask)[0]
                    neg_idx = np.where(neg_mask)[0]
                    if len(pos_idx) == 0 and len(neg_idx) == 0:
                        return sparse.csr_matrix((0, n_vars), dtype=np.float32), genes, np.zeros(0, dtype=int)
                    if len(pos_idx) > 0 and len(neg_idx) > 0:
                        n_pos_take = min(len(pos_idx), max(1, task.max_cells // 2))
                        n_neg_take = min(len(neg_idx), max(0, task.max_cells - n_pos_take))
                        if n_pos_take + n_neg_take < task.max_cells and len(pos_idx) > n_pos_take:
                            n_pos_take = min(len(pos_idx), task.max_cells - n_neg_take)
                        sel_p = rng.choice(pos_idx, size=n_pos_take, replace=False) if n_pos_take else np.zeros(0, dtype=int)
                        sel_n = rng.choice(neg_idx, size=n_neg_take, replace=False) if n_neg_take else np.zeros(0, dtype=int)
                        rows_idx = np.sort(np.concatenate([sel_p, sel_n]).astype(int))
                        y_sel = pos_mask[rows_idx].astype(int)
                    elif len(pos_idx) > 0:
                        rows_idx = np.sort(rng.choice(pos_idx, size=min(task.max_cells, len(pos_idx)), replace=False))
                        y_sel = np.ones(len(rows_idx), dtype=int)
                    else:
                        rows_idx = np.sort(rng.choice(neg_idx, size=min(task.max_cells, len(neg_idx)), replace=False))
                        y_sel = np.zeros(len(rows_idx), dtype=int)
            else:
                rows_idx = np.sort(rng.choice(n_obs, size=min(task.max_cells, n_obs), replace=False))
                y_sel = np.ones(len(rows_idx), dtype=int) if task.psc_mode == "pos" else np.zeros(len(rows_idx), dtype=int)

            X_csr = _extract_h5_rows(mat_node, rows_idx, n_vars)
            X_norm, genes_out, keep_rows = _normalize_csr_rows_with_mask(X_csr, genes)
            y_sel = np.asarray(y_sel, dtype=int)[keep_rows]
            assert len(y_sel) == X_norm.shape[0], f"Label/row mismatch: {len(y_sel)} vs {X_norm.shape[0]}"
            return X_norm, genes_out, y_sel
    finally:
        if downloaded_here and (task.extra or {}).get("cleanup_download", True) and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass


def _process_10x_h5(task: DatasetTask, seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    path = task.source_paths[0]
    with h5py.File(path, "r", locking=False) as f:
        grp_name = next(iter(f.keys()))
        g = f[grp_name]
        genes = [x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x) for x in g["gene_names"][:]]
        indptr = g["indptr"][:]
        data_ds = g["data"]
        idx_ds = g["indices"]
        n_vars = len(genes)
        n_obs = len(indptr) - 1
        cols_idx = np.sort(rng.choice(n_obs, size=min(task.max_cells, n_obs), replace=False))
        d_parts, i_parts = [], []
        new_indptr = np.zeros(len(cols_idx) + 1, dtype=np.int64)
        for k, c in enumerate(cols_idx):
            s, e = int(indptr[c]), int(indptr[c + 1])
            if e > s:
                d_parts.append(data_ds[s:e])
                i_parts.append(idx_ds[s:e])
            new_indptr[k + 1] = new_indptr[k] + (e - s)
        data = np.concatenate(d_parts).astype(np.float32) if d_parts else np.zeros(0, np.float32)
        indices = np.concatenate(i_parts).astype(np.int32) if i_parts else np.zeros(0, np.int32)
        X_csr = sparse.csr_matrix((data, indices, new_indptr), shape=(len(cols_idx), n_vars), dtype=np.float32)
    X_norm, genes_out = _normalize_csr_rows(X_csr, genes)
    y = np.ones(X_norm.shape[0], dtype=int) if task.psc_mode == "pos" else np.zeros(X_norm.shape[0], dtype=int)
    return X_norm, genes_out, y


def _process_mtx_triplet(task: DatasetTask, seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    mtx_path, genes_path = task.source_paths[0], task.source_paths[1]
    with gzip.open(mtx_path, "rb") as fm:
        M = sio.mmread(fm).tocsr()

    genes = None
    cand_paths = [genes_path]
    parent_dir = os.path.dirname(genes_path)
    suffix = ".spliced.genes.txt.gz" if genes_path.endswith(".spliced.genes.txt.gz") else "genes.txt.gz"
    if os.path.isdir(parent_dir):
        for fn in sorted(os.listdir(parent_dir)):
            fp = os.path.join(parent_dir, fn)
            if fn.endswith(suffix) and fp != genes_path:
                cand_paths.append(fp)

    last_err = None
    for gp in cand_paths:
        try:
            with gzip.open(gp, "rt", encoding="utf-8", errors="replace") as fg:
                g_try = [line.strip().split("\t")[-1] for line in fg if line.strip()]
            if len(g_try) in M.shape:
                genes = g_try
                break
        except OSError as exc:
            last_err = exc
            continue
    if genes is None:
        if last_err is not None:
            raise last_err
        raise ValueError(f"No matching gene list length for {mtx_path} shape={M.shape}")

    if M.shape[0] == len(genes) and M.shape[1] != len(genes):
        M = M.T.tocsr()
    if M.shape[0] > task.max_cells:
        keep = np.sort(rng.choice(M.shape[0], size=task.max_cells, replace=False))
        M = M[keep].tocsr()
    X_norm, genes_out = _normalize_csr_rows(M, genes)
    y = np.ones(X_norm.shape[0], dtype=int) if task.psc_mode == "pos" else np.zeros(X_norm.shape[0], dtype=int)
    return X_norm, genes_out, y


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _process_csv_gxc(task: DatasetTask, seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    """Stream genes x cells CSV/TXT files selecting only sampled cell columns."""
    rng = np.random.default_rng(seed)
    path = task.source_paths[0]
    sep = (task.extra or {}).get("sep", "\t" if path.endswith(".txt") or ".tsv" in path else ",")
    with _open_text(path) as fh:
        hdr = fh.readline().rstrip("\r\n")
        raw_cols = [c.strip('"').strip("'") for c in hdr.split(sep)]
        # Check whether col 0 is an unnamed index header
        has_corner = (raw_cols[0] == "" or raw_cols[0].lower() in ("gene", "genes", "gene_symbol", "symbol"))
        cell_cols = raw_cols[1:] if has_corner else raw_cols
        col_offset = 1

        # Note: in E-MTAB-6268 or hESC_counts.txt, header line has N columns while data lines have N+1 fields (gene_name + N cells)
        pos_probe = fh.tell()
        first_data = fh.readline().rstrip("\r\n")
        fh.seek(pos_probe)
        n_data_fields = len(first_data.split(sep))
        if n_data_fields == len(raw_cols) + 1:
            cell_cols = raw_cols
            col_offset = 1
        elif n_data_fields == len(raw_cols):
            cell_cols = raw_cols[1:]
            col_offset = 1

        sel_idx: List[int] = []
        sel_y: List[int] = []

        if task.psc_mode == "mixed_celltype":
            pos_i = [i for i, c in enumerate(cell_cols) if re.match(r"^(H1|H9)[_\.]", c)]
            neg_i = [i for i, c in enumerate(cell_cols) if not re.match(r"^(H1|H9)[_\.]", c)]
            if len(neg_i) > 400:
                neg_i = list(np.sort(rng.choice(neg_i, size=400, replace=False)))
            sel_idx = pos_i + neg_i
            sel_y = [1] * len(pos_i) + [0] * len(neg_i)
        elif task.psc_mode == "mixed_timecourse":
            # Exclude H9.12h (99% EOMES+, 57% CER1+ primitive streak onset) and H9.24h as ambiguous early diff;
            # keep only clean Day-0 H9.00h (n=92) as POS and H9.36h/72h/96h endoderm (n=350) as NEG.
            pos_i = [i for i, c in enumerate(cell_cols) if re.match(r"^H9\.00h", c)]
            neg_i = [i for i, c in enumerate(cell_cols) if re.match(r"^H9\.(36h|72h|96h)", c)]
            if len(neg_i) > 350:
                neg_i = list(np.sort(rng.choice(neg_i, size=350, replace=False)))
            sel_idx = pos_i + neg_i
            sel_y = [1] * len(pos_i) + [0] * len(neg_i)
        elif task.psc_mode == "mixed_hesc":
            # SCI-04 fix: Exclude ESC-77h as ambiguous (77h late timepoint shows primed pluripotency
            # POU5F1=2.99/SOX2=0.91/SFRP2=0.65 alongside incipient SOX11/POU3F1/TNNT2/AFP noise,
            # so neither is_psc=0 nor unambiguous is_psc=1 is appropriate); retain clean ESC-0h only.
            pos_i = [i for i, c in enumerate(cell_cols) if c.startswith("ESC-0h_")]
            n_keep = min(int(task.max_cells), len(pos_i))
            if len(pos_i) > n_keep:
                pos_i = list(np.sort(rng.choice(pos_i, size=n_keep, replace=False)))
            sel_idx = pos_i
            sel_y = [1] * len(sel_idx)
        else:
            all_i = np.arange(len(cell_cols))
            if len(all_i) > task.max_cells:
                sel_idx = list(np.sort(rng.choice(all_i, size=task.max_cells, replace=False)))
            else:
                sel_idx = list(all_i)
            val_y = 1 if task.psc_mode == "pos" else 0
            sel_y = [val_y] * len(sel_idx)

        n_cells = len(sel_idx)
        target_fields = [i + col_offset for i in sel_idx]
        genes: List[str] = []
        coo_c, coo_g, coo_v = [], [], []
        g_idx = 0
        try:
            for line in fh:
                if not line.strip():
                    continue
                parts = line.rstrip("\r\n").split(sep)
                if len(parts) <= col_offset:
                    continue
                gname = parts[0].strip('"').strip("'")
                genes.append(gname)
                for c_pos, fld_idx in enumerate(target_fields):
                    if fld_idx < len(parts):
                        sval = parts[fld_idx]
                        if sval and sval != "0" and sval != "0.0":
                            try:
                                fv = float(sval)
                                if fv > 0.0:
                                    coo_c.append(c_pos)
                                    coo_g.append(g_idx)
                                    coo_v.append(fv)
                            except ValueError:
                                pass
                g_idx += 1
        except EOFError:
            if len(genes) < 1000:
                raise

    M = sparse.coo_matrix(
        (np.array(coo_v, dtype=np.float32), (np.array(coo_c, dtype=np.int32), np.array(coo_g, dtype=np.int32))),
        shape=(n_cells, len(genes)),
        dtype=np.float32,
    ).tocsr()

    y_arr = np.array(sel_y, dtype=int)
    X_norm, genes_out, keep_rows = _normalize_csr_rows_with_mask(M, genes)
    y_out = y_arr[keep_rows]
    assert len(y_out) == X_norm.shape[0], f"Label/row mismatch: {len(y_out)} vs {X_norm.shape[0]}"
    return X_norm, genes_out, y_out


def _process_cxg_stream(fh, max_cells: int, meta_cols: int, sep: Optional[str], seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    """Stream cells x genes text file (whitespace or comma separated)."""
    rng = np.random.default_rng(seed)
    hdr = fh.readline().rstrip("\r\n")
    if sep is None:
        raw_cols = [c.strip('"') for c in hdr.split()]
    else:
        raw_cols = [c.strip('"') for c in hdr.split(sep)]
    genes = raw_cols[meta_cols:]

    # Reservoir sample up to max_cells lines
    reservoir: List[str] = []
    for idx, line in enumerate(fh):
        if not line.strip():
            continue
        if idx < max_cells:
            reservoir.append(line)
        else:
            j = int(rng.integers(0, idx + 1))
            if j < max_cells:
                reservoir[j] = line

    n_cells = len(reservoir)
    n_genes = len(genes)
    coo_r, coo_c, coo_v = [], [], []
    for r_i, line in enumerate(reservoir):
        parts = line.split() if sep is None else line.rstrip("\r\n").split(sep)
        # Notice GSE135922 has row index token before barcode on data lines!
        offset = meta_cols + (1 if len(parts) == len(raw_cols) + 1 else 0)
        vals = parts[offset:]
        for c_i, sv in enumerate(vals[:n_genes]):
            if sv != "0" and sv != "0.0":
                try:
                    fv = float(sv)
                    if fv > 0.0:
                        coo_r.append(r_i)
                        coo_c.append(c_i)
                        coo_v.append(fv)
                except ValueError:
                    pass

    M = sparse.coo_matrix(
        (np.array(coo_v, dtype=np.float32), (np.array(coo_r, dtype=np.int32), np.array(coo_c, dtype=np.int32))),
        shape=(n_cells, n_genes),
        dtype=np.float32,
    ).tocsr()
    X_norm, genes_out = _normalize_csr_rows(M, genes)
    y = np.zeros(X_norm.shape[0], dtype=int)
    return X_norm, genes_out, y


def _process_tsv_cxg(task: DatasetTask, seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    with _open_text(task.source_paths[0]) as fh:
        return _process_cxg_stream(fh, task.max_cells, meta_cols=3, sep=None, seed=seed)


def _process_tar_gse84133_member(task: DatasetTask, seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    tar_path = task.source_paths[0]
    member_name = task.extra["member"]
    with tarfile.open(tar_path, "r") as tf:
        fobj = tf.extractfile(member_name)
        with gzip.open(fobj, "rt", encoding="utf-8", errors="replace") as gz:
            return _process_cxg_stream(gz, task.max_cells, meta_cols=3, sep=",", seed=seed)


def _process_gse282451(task: DatasetTask, seed: int = 42) -> Tuple[sparse.csr_matrix, List[str], np.ndarray]:
    sample_dicts = []
    common_genes = None
    for p in task.source_paths:
        d = {}
        try:
            with _open_text(p) as fh:
                _ = fh.readline()
                for line in fh:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) >= 2:
                        try:
                            d[parts[0].strip()] = float(parts[1])
                        except ValueError:
                            pass
        except OSError:
            continue
        if not d:
            continue
        sample_dicts.append(d)
        if common_genes is None:
            common_genes = list(d.keys())
        else:
            s = set(d.keys())
            common_genes = [g for g in common_genes if g in s]
    if not sample_dicts:
        raise FileNotFoundError("No readable files in GSE282451_n8")
    genes = common_genes or []
    M = np.zeros((len(sample_dicts), len(genes)), dtype=np.float32)
    for r, d in enumerate(sample_dicts):
        for c, g in enumerate(genes):
            M[r, c] = d.get(g, 0.0)
    X_norm, genes_out = _normalize_csr_rows(sparse.csr_matrix(M), genes)
    y = np.zeros(X_norm.shape[0], dtype=int)
    return X_norm, genes_out, y


def run_task(task: DatasetTask, cache_dir: str = CACHE_DIR, seed: int = 42) -> Dict[str, Any]:
    """Execute one extraction task (resumable via cache_dir/<unit_id>.npz)."""
    t0 = time.time()
    out_path = os.path.join(cache_dir, f"{task.unit_id}.npz")
    if os.path.exists(out_path):
        d = load_unit_npz(out_path)
        return {
            "unit_id": task.unit_id,
            "status": "CACHED",
            "n_cells": int(d["X"].shape[0]),
            "n_psc": int(d["y"].sum()),
            "n_genes": len(d["genes"]),
            "study_id": task.study_id,
            "seconds": round(time.time() - t0, 2),
        }

    try:
        if task.kind == "h5ad":
            X_norm, genes_out, y = _process_h5ad(task, seed=seed)
        elif task.kind == "h5_10x":
            X_norm, genes_out, y = _process_10x_h5(task, seed=seed)
        elif task.kind == "mtx_triplet":
            X_norm, genes_out, y = _process_mtx_triplet(task, seed=seed)
        elif task.kind == "csv_gxc":
            X_norm, genes_out, y = _process_csv_gxc(task, seed=seed)
        elif task.kind == "tsv_cxg":
            X_norm, genes_out, y = _process_tsv_cxg(task, seed=seed)
        elif task.kind == "tar_gse84133":
            X_norm, genes_out, y = _process_tar_gse84133_member(task, seed=seed)
        elif task.kind == "gse282451":
            X_norm, genes_out, y = _process_gse282451(task, seed=seed)
        else:
            return {"unit_id": task.unit_id, "status": "SKIPPED", "study_id": task.study_id}

        if X_norm.shape[0] == 0:
            return {
                "unit_id": task.unit_id,
                "status": "SKIPPED_PURE_GERMLINE",
                "n_cells": 0,
                "n_psc": 0,
                "n_genes": len(genes_out),
                "study_id": task.study_id,
                "seconds": round(time.time() - t0, 2),
            }

        study_arr = np.full(X_norm.shape[0], task.study_id, dtype=object)
        _save_unit_npz(
            out_path, X_norm, genes_out, y, study_arr,
            task.unit_id, task.lineage, task.protocol, task.source_paths
        )
        return {
            "unit_id": task.unit_id,
            "status": "EXTRACTED",
            "n_cells": int(X_norm.shape[0]),
            "n_psc": int(y.sum()),
            "n_genes": len(genes_out),
            "study_id": task.study_id,
            "seconds": round(time.time() - t0, 2),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "unit_id": task.unit_id,
            "status": f"ERROR: {exc}",
            "n_cells": 0,
            "n_psc": 0,
            "n_genes": 0,
            "study_id": task.study_id,
            "seconds": round(time.time() - t0, 2),
        }


def _drive_rel(path: str) -> str:
    try:
        return os.path.relpath(path, r"G:\My Drive")
    except ValueError:
        return path


def build_all_tasks() -> Tuple[List[DatasetTask], List[Dict[str, Any]]]:
    """Enumerate local Drive biological files into extraction tasks (safe when Drive is absent)."""
    tasks: List[DatasetTask] = []
    manifest: List[Dict[str, Any]] = []

    if not (os.path.isdir(PN_POS_ROOT) or os.path.isdir(PN_NEG_ROOT) or os.path.isdir(RESIPSC_ROOT)):
        return tasks, manifest

    # --- Load Catalog CSV for Datasets Resipsc ---
    cat_path = os.path.join(RESIPSC_ROOT, "Metadata", "RESPISC_100_Dataset_Catalogue_20261016_105122.csv")
    catalog_by_id: Dict[str, Dict[str, str]] = {}
    if os.path.exists(cat_path):
        with open(cat_path, "r", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                catalog_by_id[r["DatasetId"].strip()] = r

    # === 1. P&N POSITIVE (51 files) ===
    if os.path.isdir(PN_POS_ROOT):
        # 1a. H9 D0 h5
        h9_p = os.path.join(PN_POS_ROOT, "H9 human embryonic stem celsls D0.h5")
        if os.path.exists(h9_p):
            tasks.append(DatasetTask(
                unit_id="PN_POS_H9_D0",
                kind="h5_10x",
                source_paths=[h9_p],
                study_id="H9_D0_10x",
                folder_group="P&N Positive",
                lineage="pluripotent",
                protocol="10x Chromium",
                psc_mode="pos",
                max_cells=500,
            ))
            manifest.append({"file": _drive_rel(h9_p), "folder": "P&N Positive", "unit_id": "PN_POS_H9_D0", "disposition": "ACTIVE_POS", "reason": "H9 Day-0 hESC"})

        # 1b. GSE248497_RAW (45 files -> 15 triplets)
        raw_dir = os.path.join(PN_POS_ROOT, "GSE248497_RAW")
        if os.path.isdir(raw_dir):
            mtx_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".mtx.gz"))
            for mf in mtx_files:
                prefix = mf.replace(".spliced.mtx.gz", "")
                gp = os.path.join(raw_dir, prefix + ".spliced.genes.txt.gz")
                bp = os.path.join(raw_dir, prefix + ".spliced.barcodes.txt.gz")
                mp = os.path.join(raw_dir, mf)
                is_d0 = "_d0_" in prefix
                uid = f"PN_GSE248497_{prefix}"
                tasks.append(DatasetTask(
                    unit_id=uid,
                    kind="mtx_triplet",
                    source_paths=[mp, gp, bp],
                    study_id="GSE248497",
                    folder_group="P&N Positive",
                    lineage="pluripotent" if is_d0 else "ectoderm_limbal",
                    protocol="Smart-seq / plate",
                    psc_mode="pos" if is_d0 else "neg",
                    max_cells=384 if is_d0 else 150,
                ))
                for fp in (mp, gp, bp):
                    manifest.append({
                        "file": _drive_rel(fp),
                        "folder": "P&N Positive",
                        "unit_id": uid,
                        "disposition": "ACTIVE_POS" if is_d0 else "ACTIVE_NEG_DIFF_CTRL",
                        "reason": "GSE248497 d0 PSC" if is_d0 else "GSE248497 d11/d24 differentiation control",
                    })

        # 1c. GEO_GSE248496 (2 files -> verified duplicate of GSE248497 + barcode lookup)
        g248496_tar = os.path.join(PN_POS_ROOT, "GEO_GSE248496", "GSE248496_RAW.tar")
        g248496_bc = os.path.join(PN_POS_ROOT, "GEO_GSE248496", "GSE248496_scRNA_barcodes_384.tab.gz")
        if os.path.exists(g248496_tar):
            manifest.append({"file": _drive_rel(g248496_tar), "folder": "P&N Positive", "unit_id": "DEDUP_GSE248496", "disposition": "DEDUPLICATED", "reason": "Contains identical 45 GSM7915977-991 files as GSE248497_RAW (avoid CV leakage)"})
        if os.path.exists(g248496_bc):
            manifest.append({"file": _drive_rel(g248496_bc), "folder": "P&N Positive", "unit_id": "META_GSE248496_BC", "disposition": "METADATA_ONLY", "reason": "384-well plate barcode map"})

        # 1d. GSE75748 cell type & time course
        p_ct = os.path.join(PN_POS_ROOT, "GSE75748_sc_cell_type_ec.csv", "GSE75748_sc_cell_type_ec.csv")
        if os.path.exists(p_ct):
            tasks.append(DatasetTask(
                unit_id="PN_POS_GSE75748_celltype",
                kind="csv_gxc",
                source_paths=[p_ct],
                study_id="GSE75748_celltype",
                folder_group="P&N Positive",
                lineage="mixed",
                protocol="Fluidigm C1",
                psc_mode="mixed_celltype",
                max_cells=800,
                extra={"sep": ","},
            ))
            manifest.append({"file": _drive_rel(p_ct), "folder": "P&N Positive", "unit_id": "PN_POS_GSE75748_celltype", "disposition": "ACTIVE_MIXED", "reason": "H1/H9=POS (374), DEC/EC/HFF/NPC/TB=NEG"})

        p_tc = os.path.join(PN_POS_ROOT, "GSE75748_sc_time_course_ec.csv", "GSE75748_sc_time_course_ec.csv")
        if os.path.exists(p_tc):
            tasks.append(DatasetTask(
                unit_id="PN_POS_GSE75748_timecourse",
                kind="csv_gxc",
                source_paths=[p_tc],
                study_id="GSE75748_timecourse",
                folder_group="P&N Positive",
                lineage="endoderm",
                protocol="Fluidigm C1",
                psc_mode="mixed_timecourse",
                max_cells=600,
                extra={"sep": ","},
            ))
            manifest.append({"file": _drive_rel(p_tc), "folder": "P&N Positive", "unit_id": "PN_POS_GSE75748_timecourse", "disposition": "ACTIVE_MIXED", "reason": "H9.00h=POS (92); H9.12h/24h excluded as ambiguous early endoderm induction; H9.36h/72h/96h=NEG (350)"})

        # 1e. P7 GSE226228 HSC\hESC_counts.txt
        p_hesc = os.path.join(PN_POS_ROOT, "P7 GSE226228 HSC", "hESC_counts.txt")
        if os.path.exists(p_hesc):
            tasks.append(DatasetTask(
                unit_id="PN_POS_GSE226228_hESC",
                kind="csv_gxc",
                source_paths=[p_hesc],
                study_id="GSE226228_hESC",
                folder_group="P&N Positive",
                lineage="pluripotent",
                protocol="10x Chromium",
                psc_mode="mixed_hesc",
                max_cells=250,
                extra={"sep": "\t"},
            ))
            manifest.append({"file": _drive_rel(p_hesc), "folder": "P&N Positive", "unit_id": "PN_POS_GSE226228_hESC", "disposition": "ACTIVE_POS", "reason": "GSE226228 Day-0 naive hESC (ESC-0h=250 POS); ESC-77h excluded as ambiguous timecourse state [SCI-04]"})

    # === 2. P&N NEGATIVE (67 files) ===
    if os.path.isdir(PN_NEG_ROOT):
        # 2a. Adult Heart
        p_ah = os.path.join(PN_NEG_ROOT, "Adult_Heart", "49312f8c-a75a-4672-9c8a-9078acd35bdb.h5ad")
        if os.path.exists(p_ah):
            tasks.append(DatasetTask(
                unit_id="PN_NEG_Adult_Heart",
                kind="h5ad",
                source_paths=[p_ah],
                study_id="Adult_Heart_HCA",
                folder_group="P&N Negative",
                lineage="mesoderm",
                protocol="10x Chromium",
                psc_mode="neg",
                max_cells=200,
            ))
            manifest.append({"file": _drive_rel(p_ah), "folder": "P&N Negative", "unit_id": "PN_NEG_Adult_Heart", "disposition": "ACTIVE_NEG", "reason": "Adult human heart"})

        # 2b. Tabula Sapiens v2 (28 files)
        ts_dir = os.path.join(PN_NEG_ROOT, "Tabula_Sapiens_v2")
        if os.path.isdir(ts_dir):
            for f in sorted(os.listdir(ts_dir)):
                if not f.endswith(".h5ad"):
                    continue
                fp = os.path.join(ts_dir, f)
                organ = f.split("_TSP1")[0]
                uid = f"PN_NEG_TS_{organ}"
                tasks.append(DatasetTask(
                    unit_id=uid,
                    kind="h5ad",
                    source_paths=[fp],
                    study_id=f"TabulaSapiens_{organ}",
                    folder_group="P&N Negative",
                    lineage="somatic",
                    protocol="10x + Smart-seq2",
                    psc_mode="neg",
                    max_cells=120,
                ))
                manifest.append({"file": _drive_rel(fp), "folder": "P&N Negative", "unit_id": uid, "disposition": "ACTIVE_NEG", "reason": f"Tabula Sapiens v2 {organ}"})

        # 2c. EBI_E-MTAB-6268 (12 files)
        em_dir = os.path.join(PN_NEG_ROOT, "EBI_E-MTAB-6268")
        if os.path.isdir(em_dir):
            for f in sorted(os.listdir(em_dir)):
                fp = os.path.join(em_dir, f)
                if f.endswith(".ini"):
                    continue
                if f in ("E-MTAB-6268.sdrf.txt", "E-MTAB-6268.idf.txt"):
                    manifest.append({"file": _drive_rel(fp), "folder": "P&N Negative", "unit_id": "META_EMTAB6268", "disposition": "METADATA_USED", "reason": "SDRF/IDF annotation proves Day0=WTC11 iPSC, Day2-30=differentiation"})
                    continue
                is_d0 = f.startswith("Day0")
                uid = f"PN_EMTAB6268_{f.replace('_ReadMappedCount.txt', '')}"
                tasks.append(DatasetTask(
                    unit_id=uid,
                    kind="csv_gxc",
                    source_paths=[fp],
                    study_id="E_MTAB_6268",
                    folder_group="P&N Negative",
                    lineage="pluripotent" if is_d0 else "mesoderm",
                    protocol="10x Chromium v1",
                    psc_mode="pos" if is_d0 else "neg",
                    max_cells=350 if is_d0 else 120,
                    extra={"sep": "\t"},
                ))
                manifest.append({
                    "file": _drive_rel(fp),
                    "folder": "P&N Negative",
                    "unit_id": uid,
                    "disposition": "ACTIVE_POS_SDRF" if is_d0 else "ACTIVE_NEG",
                    "reason": "SDRF-verified WTC11 hiPSC Day0" if is_d0 else "Cardiac differentiation Day2-30",
                })

        # 2d. GEO_GSE84133_RAW.tar (1 tar with 4 human + 2 mouse)
        tar84133 = os.path.join(PN_NEG_ROOT, "GEO_GSE84133", "GSE84133_RAW.tar")
        if os.path.exists(tar84133):
            for hm in [
                "GSM2230757_human1_umifm_counts.csv.gz",
                "GSM2230758_human2_umifm_counts.csv.gz",
                "GSM2230759_human3_umifm_counts.csv.gz",
                "GSM2230760_human4_umifm_counts.csv.gz",
            ]:
                uid = f"PN_NEG_GSE84133_{hm[:17]}"
                tasks.append(DatasetTask(
                    unit_id=uid,
                    kind="tar_gse84133",
                    source_paths=[tar84133],
                    study_id="GSE84133",
                    folder_group="P&N Negative",
                    lineage="endoderm",
                    protocol="inDrop",
                    psc_mode="neg",
                    max_cells=150,
                    extra={"member": hm},
                ))
            manifest.append({"file": _drive_rel(tar84133), "folder": "P&N Negative", "unit_id": "PN_NEG_GSE84133_human1..4", "disposition": "ACTIVE_NEG", "reason": "4 human pancreas samples extracted (2 mouse samples skipped)"})

        # 2e. GSE135922_n7 (14 .tsv.gz)
        g135_dir = os.path.join(PN_NEG_ROOT, "GSE135922_n7")
        if os.path.isdir(g135_dir):
            for f in sorted(os.listdir(g135_dir)):
                if not f.endswith(".tsv.gz"):
                    continue
                fp = os.path.join(g135_dir, f)
                uid = f"PN_NEG_GSE135922_{f[:10]}"
                tasks.append(DatasetTask(
                    unit_id=uid,
                    kind="tsv_cxg",
                    source_paths=[fp],
                    study_id="GSE135922",
                    folder_group="P&N Negative",
                    lineage="ectoderm",
                    protocol="10x Chromium",
                    psc_mode="neg",
                    max_cells=120,
                ))
                manifest.append({"file": _drive_rel(fp), "folder": "P&N Negative", "unit_id": uid, "disposition": "ACTIVE_NEG", "reason": "Adult human retina macula/periphery"})

        # 2f. GSE282451_n8 (5 .txt.gz combined)
        g282_dir = os.path.join(PN_NEG_ROOT, "GSE282451_n8")
        if os.path.isdir(g282_dir):
            g282_files = sorted(os.path.join(g282_dir, f) for f in os.listdir(g282_dir) if f.endswith(".txt.gz"))
            if g282_files:
                tasks.append(DatasetTask(
                    unit_id="PN_NEG_GSE282451_PHH",
                    kind="gse282451",
                    source_paths=g282_files,
                    study_id="GSE282451",
                    folder_group="P&N Negative",
                    lineage="endoderm",
                    protocol="RNA-seq",
                    psc_mode="neg",
                    max_cells=5,
                ))
                for fp in g282_files:
                    manifest.append({"file": _drive_rel(fp), "folder": "P&N Negative", "unit_id": "PN_NEG_GSE282451_PHH", "disposition": "ACTIVE_NEG", "reason": "Primary human hepatocyte reference"})

        # 2g. GSE289636_ n6 (6 .csv.gz metadata-only)
        g289_dir = os.path.join(PN_NEG_ROOT, "GSE289636_ n6")
        if os.path.isdir(g289_dir):
            for f in sorted(os.listdir(g289_dir)):
                if f.endswith(".ini"):
                    continue
                fp = os.path.join(g289_dir, f)
                manifest.append({"file": _drive_rel(fp), "folder": "P&N Negative", "unit_id": f"META_{f[:10]}", "disposition": "METADATA_ONLY", "reason": "34-col tSNE/UMAP/cluster summary table (0 gene columns)"})

    # === 3. DATASETS RESIPSC (111 files: 100 .h5ad + 11 .csv.gz) ===
    if os.path.isdir(RESIPSC_ROOT):
        for dp, dirs, fs in os.walk(RESIPSC_ROOT):
            dirs[:] = sorted(d for d in dirs if d != "Metadata")
            folder = os.path.relpath(dp, RESIPSC_ROOT)
            for f in sorted(fs):
                if f.endswith(".ini"):
                    continue
                fp = os.path.join(dp, f)
                if f.endswith(".h5ad"):
                    m_uuid = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", f)
                    ds_id = m_uuid.group(1) if m_uuid else f[:24]
                    cat = catalog_by_id.get(ds_id, {})
                    study_key = cat.get("StudyKey") or ds_id
                    prefix_num = f[:3]
                    if prefix_num == "051" or ds_id == "bfd542a3-919c-4216-a314-322f2520d46c":
                        psc_mode = "wellington_051"
                        disp = "ACTIVE_NEG_SOMATIC"
                        reason = "Wellington Day-8 iPSC Embryoid Body (differentiated endothelium/hematopoietic/stroma=NEG; POU5F1-/NANOG- Unknown excluded)"
                    elif prefix_num in ("075", "097"):
                        psc_mode = "exclude_germ"
                        disp = "ACTIVE_NEG_SOMATIC"
                        reason = "Gonadal dataset (somatic cells=NEG; PGCs excluded)"
                    else:
                        psc_mode = "neg"
                        disp = "ACTIVE_NEG"
                        reason = f"CellxGene human atlas ({folder})"
                    uid = f"RESIPSC_{prefix_num}_{ds_id[:8]}"
                    tasks.append(DatasetTask(
                        unit_id=uid,
                        kind="h5ad",
                        source_paths=[fp],
                        study_id=f"Resipsc_{study_key}",
                        folder_group=f"Resipsc/{folder}",
                        lineage=folder,
                        protocol=cat.get("Assay", "scRNA-seq"),
                        psc_mode=psc_mode,
                        max_cells=110,
                    ))
                    manifest.append({"file": _drive_rel(fp), "folder": f"Resipsc/{folder}", "unit_id": uid, "disposition": disp, "reason": reason})
                elif f.endswith(".csv.gz"):
                    if "barcodes" in f.lower():
                        manifest.append({"file": _drive_rel(fp), "folder": f"Resipsc/{folder}", "unit_id": f"META_{f[:18]}", "disposition": "METADATA_ONLY", "reason": "CEL-seq barcode table only"})
                        continue
                    gse_id = f.split("_")[0]
                    uid = f"RESIPSC_CSV_{f.replace('.csv.gz', '')[:32]}"
                    tasks.append(DatasetTask(
                        unit_id=uid,
                        kind="csv_gxc",
                        source_paths=[fp],
                        study_id=f"Resipsc_{gse_id}",
                        folder_group=f"Resipsc/{folder}",
                        lineage=folder,
                        protocol="scRNA-seq CSV",
                        psc_mode="neg",
                        max_cells=120,
                        extra={"sep": ","},
                    ))
                    manifest.append({"file": _drive_rel(fp), "folder": f"Resipsc/{folder}", "unit_id": uid, "disposition": "ACTIVE_NEG", "reason": f"GEO UMI matrix ({folder})"})

    return tasks, manifest


def discover_datasets_from_catalog(
    catalog_path: str,
    config_max_cells: int = 120,
    real_only: bool = False,
    approved_only: bool = False,
    download_dir: str = os.path.join("data", "real_downloads"),
) -> List[DatasetTask]:
    """Discover real datasets from a curated catalog CSV file.

    Supports local files and HTTPS .h5ad assets, optional curation_status
    filtering, and strict real-only enforcement.
    """
    import pandas as pd

    tasks: List[DatasetTask] = []
    df = pd.read_csv(catalog_path)

    for _, row in df.iterrows():
        uid = str(row["dataset_id"])
        source_path = str(row["source_path"]).strip()
        folder_group = str(row.get("folder_group", "Catalog"))
        study_id = str(row.get("study_id", uid))

        if real_only and (
            uid.startswith("SYN_")
            or folder_group == "Virtual_Synthetic"
            or "synthetic" in source_path.lower()
            or "synthetic" in study_id.lower()
        ):
            raise ValueError(f"Synthetic dataset '{uid}' rejected under real_only=True policy")

        if approved_only and "curation_status" in df.columns:
            status = str(row.get("curation_status", "")).strip().upper()
            if status != "APPROVED":
                continue

        is_https = source_path.lower().startswith("https://")
        if not is_https and not os.path.exists(source_path):
            continue

        lineage = str(row.get("lineage", "unknown"))
        protocol = str(row.get("protocol", "scRNA-seq"))
        psc_mode = str(row.get("psc_mode", "obs_cell_type" if is_https else "neg"))
        raw_mc = row.get("max_cells", config_max_cells)
        max_cells = int(config_max_cells if raw_mc is None or (isinstance(raw_mc, float) and np.isnan(raw_mc)) else raw_mc)

        clean_path = source_path.split("?", 1)[0].lower()
        ext = os.path.splitext(clean_path)[1]
        if is_https or ext in [".h5", ".h5ad"] or ".ann" in clean_path:
            kind = "h5ad"
        elif ext in [".gz", ".mtx"] or ".mtx.gz" in clean_path:
            kind = "mtx_triplet"
        else:
            kind = "csv_gxc"

        extra: Dict[str, Any] = {"download_dir": download_dir}
        excl = row.get("exclude_regex")
        if excl is not None and not (isinstance(excl, float) and np.isnan(excl)) and str(excl).strip():
            extra["exclude_regex"] = str(excl).strip()

        tasks.append(DatasetTask(
            unit_id=uid,
            kind=kind,
            source_paths=[source_path],
            study_id=study_id,
            folder_group=folder_group,
            lineage=lineage,
            protocol=protocol,
            psc_mode=psc_mode,
            max_cells=max_cells,
            extra=extra,
        ))

    return tasks


def discover_datasets_from_cellxgene(
    output_dir: str = "data/cellxgene_catalog",
    max_datasets: int = 2000,
    sample_rate: float = 0.1
) -> str:
    """Download public human dataset metadata from official CZ CELLxGENE Discover Curation API."""
    import json
    import random
    import urllib.request

    os.makedirs(output_dir, exist_ok=True)
    catalog_path = os.path.join(output_dir, "cellxgene_catalog.csv")
    curation_url = "https://api.cellxgene.cziscience.com/curation/v1/collections?visibility=PUBLIC"

    try:
        req = urllib.request.Request(curation_url, headers={"User-Agent": "ReSiPSC-Discovery/3.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            collections = json.loads(resp.read().decode("utf-8"))
    except Exception:
        with open(catalog_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset_id", "source_path", "study_id", "folder_group", "lineage", "protocol", "psc_mode", "max_cells"])
        return catalog_path

    sampled = []
    for col in collections:
        col_id = col.get("collection_id", "")
        doi = col.get("doi", "") or col_id
        for ds in col.get("datasets", []):
            if len(sampled) >= max_datasets:
                break
            organisms = [str(o.get("label", "")) for o in (ds.get("organism") or [])]
            if organisms and not any("homo sapiens" in o.lower() for o in organisms):
                continue
            if random.random() > sample_rate:
                continue
            assets = ds.get("assets") or []
            h5ad_url = next((a.get("url", "") for a in assets if str(a.get("filetype", "")).upper() == "H5AD" and a.get("url")), "")
            if not h5ad_url and ds.get("dataset_version_id"):
                h5ad_url = f"https://datasets.cellxgene.cziscience.com/{ds['dataset_version_id']}.h5ad"
            if not h5ad_url:
                continue
            dataset_id = str(ds.get("dataset_id", "unknown"))
            tissues = [str(t.get("label", "")) for t in (ds.get("tissue") or [])]
            assays = [str(a.get("label", "")) for a in (ds.get("assay") or [])]
            sampled.append({
                "dataset_id": dataset_id,
                "source_path": h5ad_url,
                "study_id": f"CXG_{doi}" if doi else f"CXG_{dataset_id[:8]}",
                "folder_group": "CellxGene",
                "lineage": tissues[0] if tissues else "unknown",
                "protocol": assays[0] if assays else "scRNA-seq",
                "psc_mode": "obs_cell_type",
                "max_cells": 200,
            })

    with open(catalog_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset_id", "source_path", "study_id", "folder_group", "lineage", "protocol", "psc_mode", "max_cells"])
        writer.writeheader()
        writer.writerows(sampled)

    return catalog_path


def build_extended_task_list(
    config_max_cells: int = 120,
    catalog_files: list = None,
    cellxgene_sample_rate: float = 0.0,
    target_datasets: int = 2000,
    real_only: bool = True,
) -> Tuple[List[DatasetTask], List[Dict[str, Any]]]:
    """Build an extended task list from multiple sources.

    Combines:
    1. Hardcoded datasets from build_all_tasks() (when Drive is mounted)
    2. Dataset catalogs (CSV files)
    3. Live CellxGene Discover public API (when cellxgene_sample_rate > 0)
    """
    tasks: List[DatasetTask] = []
    manifest: List[Dict[str, Any]] = []

    hardcoded_tasks, hardcoded_manifest = build_all_tasks()
    tasks.extend(hardcoded_tasks)
    manifest.extend(hardcoded_manifest)

    if catalog_files:
        for catalog_path in catalog_files:
            if os.path.exists(catalog_path):
                catalog_tasks = discover_datasets_from_catalog(
                    catalog_path,
                    config_max_cells=config_max_cells,
                    real_only=real_only,
                )
                tasks.extend(catalog_tasks)
                for t in catalog_tasks:
                    manifest.append({
                        "file": t.source_paths[0] if t.source_paths else "unknown",
                        "folder": t.folder_group,
                        "unit_id": t.unit_id,
                        "disposition": "ACTIVE_CATALOG",
                        "reason": f"From catalog: {catalog_path}",
                    })

    if len(tasks) < target_datasets and cellxgene_sample_rate > 0:
        cx_catalog = discover_datasets_from_cellxgene(
            max_datasets=target_datasets - len(tasks) + 500,
            sample_rate=cellxgene_sample_rate,
        )
        cx_tasks = discover_datasets_from_catalog(
            cx_catalog,
            config_max_cells=config_max_cells,
            real_only=real_only,
        )
        for ct in cx_tasks:
            if len(tasks) >= target_datasets:
                break
            if not any(t.unit_id == ct.unit_id for t in tasks):
                tasks.append(ct)
                manifest.append({
                    "file": ct.source_paths[0] if ct.source_paths else "unknown",
                    "folder": ct.folder_group,
                    "unit_id": ct.unit_id,
                    "disposition": "ACTIVE_CELLXGENE",
                    "reason": "CellxGene public dataset",
                })

    return tasks[:target_datasets], manifest[:target_datasets]
