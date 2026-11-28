#!/usr/bin/env python3
"""qc_fast.py — universal streaming QC runner (V3.0 Phase 3).

Supports `.h5ad`, `.h5` (10x HDF5), `.zarr` (AnnData Zarr v2/v3), `.csv`, `.tsv`,
`.txt`, `.mtx`, and `.parquet` via bounded 2,000-cell chunk streaming up to
100,000 cells (override via RESIPSC_MAX_CELLS / --max-cells), keeping peak RAM
safe on laptops (< 1.8 GB).

Exit codes:
  0 success   2 insufficient RAM (memory guard)   3 input error
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resipsc.utils.memory import available_ram_mb, enforce_cpu_limits

enforce_cpu_limits(4)

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402

from resipsc.utils.logging import get_logger  # noqa: E402

LOGGER = get_logger("qc_fast")

MIN_FREE_MB = 300
MIN_LOOP_FREE_MB = 180
DEFAULT_MAX_CELLS = int(os.environ.get("RESIPSC_MAX_CELLS", "100000"))
DEFAULT_CHUNK_SIZE = int(os.environ.get("RESIPSC_CHUNK_SIZE", "2000"))
SUPPORTED = (".h5ad", ".csv", ".tsv", ".mtx", ".txt", ".h5", ".parquet", ".zarr")


def _available_mb() -> float:
    return available_ram_mb()


def _fail(code: int, message: str, **extra: Any) -> None:
    payload = {"status": "error", "code": code, "message": message, **extra}
    print(json.dumps(payload))
    raise SystemExit(code)


def _decode_arr(raw: Any) -> List[str]:
    out: List[str] = []
    for x in raw:
        if isinstance(x, (bytes, bytearray, np.bytes_)):
            out.append(x.decode("utf-8", "replace"))
        else:
            out.append(str(x))
    return out


def _prefer_raw(sub):
    """Use raw counts (layers['raw_counts'] or raw.X) when X is log-normalized."""
    try:
        if hasattr(sub, "layers") and "raw_counts" in sub.layers:
            sub.X = sub.layers["raw_counts"]
            return sub
        if getattr(sub, "raw", None) is not None and sub.raw.X is not None:
            raw_ad = sub.raw.to_adata()
            raw_ad.obs = sub.obs.copy()
            return raw_ad
    except Exception:  # noqa: BLE001
        pass
    return sub


def _choose_indices(total_cells: int, max_cells: int, seed: int = 0) -> Optional[np.ndarray]:
    if total_cells <= max_cells:
        return None
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(total_cells, size=max_cells, replace=False))


def _iter_dense_or_sparse_matrix_ad(a, indices: Optional[np.ndarray], chunk_size: int) -> Iterator[Any]:
    n_obs = int(a.n_obs)
    if indices is None:
        for start in range(0, n_obs, chunk_size):
            end = min(start + chunk_size, n_obs)
            yield _prefer_raw(a[start:end].copy())
    else:
        for start in range(0, len(indices), chunk_size):
            idx = indices[start : min(start + chunk_size, len(indices))]
            yield _prefer_raw(a[idx].copy())


def _load_tabular_sparse_ad(path: str, ext: str):
    import anndata as ad
    import pandas as pd

    if ext in (".csv", ".tsv", ".txt"):
        sep = "," if ext == ".csv" else "\t"
        try:
            df = pd.read_csv(path, sep=sep, index_col=0)
        except Exception as exc:  # noqa: BLE001
            _fail(3, f"cannot read csv/tsv: {exc}")
        if df.shape[0] < df.shape[1]:
            df = df.T
        obs_names = [str(i) for i in df.index]
        var_names = [str(c) for c in df.columns]
        X = sparse.csr_matrix(df.values.astype(np.float32))
        del df
        gc.collect()
        a = ad.AnnData(X=X)
        a.obs_names = obs_names
        a.var_names = var_names
        a.var_names_make_unique()
        a.obs["dataset_id"] = "csv_upload"
        a.obs["is_psc"] = 0
        return a

    if ext == ".mtx":
        try:
            M = sparse.csr_matrix(np.loadtxt(path))
        except Exception:  # noqa: BLE001
            import scipy.io as sio

            M = sparse.csr_matrix(sio.mmread(path))
        base = os.path.dirname(path)
        genes_path = next(
            (
                os.path.join(base, f)
                for f in os.listdir(base)
                if f.startswith("genes") or f.startswith("features")
            ),
            None,
        )
        var_names = None
        if genes_path and os.path.exists(genes_path):
            gdf = pd.read_csv(genes_path, sep="\t", header=None)
            col = 1 if gdf.shape[1] >= 2 else 0
            var_names = [str(v) for v in gdf.iloc[:, col].values]
        if var_names is not None and M.shape[0] == len(var_names) and M.shape[1] != len(var_names):
            M = M.T.tocsr()
        a = ad.AnnData(X=M.astype(np.float32))
        if var_names is not None and len(var_names) == a.n_vars:
            a.var_names = var_names
            a.var_names_make_unique()
        a.obs["dataset_id"] = "mtx_upload"
        a.obs["is_psc"] = 0
        return a

    # .parquet
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        _fail(3, f"cannot read parquet: {exc}")
    if df.shape[0] < df.shape[1]:
        df = df.T
    obs_names = [str(i) for i in df.index]
    var_names = [str(c) for c in df.columns]
    X = sparse.csr_matrix(df.values.astype(np.float32))
    del df
    gc.collect()
    a = ad.AnnData(X=X)
    a.obs_names = obs_names
    a.var_names = var_names
    a.var_names_make_unique()
    a.obs["dataset_id"] = "parquet_upload"
    a.obs["is_psc"] = 0
    return a


def _stream_h5ad(path: str, max_cells: int, chunk_size: int) -> Tuple[int, int, int, Iterator[Any]]:
    import anndata as ad

    try:
        a = ad.read_h5ad(path, backed="r")
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("backed h5ad open failed (%s); falling back to in-memory", exc)
        a = ad.read_h5ad(path)

    total_cells = int(a.n_obs)
    indices = _choose_indices(total_cells, max_cells)
    eff_cells = int(len(indices)) if indices is not None else total_cells
    n_chunks = max(1, int(np.ceil(eff_cells / chunk_size))) if eff_cells > 0 else 0

    def _gen() -> Iterator[Any]:
        try:
            if indices is None:
                for start in range(0, total_cells, chunk_size):
                    end = min(start + chunk_size, total_cells)
                    sub = a[start:end].to_memory() if a.isbacked else a[start:end].copy()
                    yield _prefer_raw(sub)
            else:
                for start in range(0, len(indices), chunk_size):
                    idx = indices[start : min(start + chunk_size, len(indices))]
                    sub = a[idx].to_memory() if a.isbacked else a[idx].copy()
                    yield _prefer_raw(sub)
        finally:
            try:
                if getattr(a, "isbacked", False) and getattr(a, "file", None) is not None:
                    a.file.close()
            except Exception:  # noqa: BLE001
                pass

    return total_cells, eff_cells, n_chunks, _gen()


def _stream_10x_h5(path: str, max_cells: int, chunk_size: int) -> Tuple[int, int, int, Iterator[Any]]:
    import anndata as ad
    import h5py

    f = h5py.File(path, "r", locking=False)
    try:
        grp_name = "matrix" if "matrix" in f else next(iter(f.keys()))
        g = f[grp_name]
        if "features" in g and "name" in g["features"]:
            genes = _decode_arr(g["features"]["name"][:])
        else:
            genes = _decode_arr(g["gene_names"][:])
        indptr = g["indptr"][:]
        n_genes = len(genes)
        n_cells = int(len(indptr) - 1)
        barcodes = _decode_arr(g["barcodes"][:]) if "barcodes" in g else [f"C_{i}" for i in range(n_cells)]
    except Exception as exc:  # noqa: BLE001
        f.close()
        _fail(3, f"cannot read 10x h5: {exc}")

    indices_keep = _choose_indices(n_cells, max_cells)
    eff_cells = int(len(indices_keep)) if indices_keep is not None else n_cells
    n_chunks = max(1, int(np.ceil(eff_cells / chunk_size))) if eff_cells > 0 else 0

    def _slice_contiguous(start: int, end: int):
        ptr0 = int(indptr[start])
        ptr1 = int(indptr[end])
        c_indptr = (indptr[start : end + 1] - ptr0).astype(np.int64, copy=False)
        c_indices = g["indices"][ptr0:ptr1]
        c_data = g["data"][ptr0:ptr1]
        M = sparse.csr_matrix((c_data, c_indices, c_indptr), shape=(end - start, n_genes), dtype=np.float32)
        chunk = ad.AnnData(X=M)
        chunk.var_names = genes
        chunk.var_names_make_unique()
        chunk.obs_names = barcodes[start:end]
        chunk.obs["dataset_id"] = "10x_upload"
        chunk.obs["is_psc"] = 0
        return chunk

    def _gen() -> Iterator[Any]:
        try:
            if indices_keep is None:
                for start in range(0, n_cells, chunk_size):
                    end = min(start + chunk_size, n_cells)
                    yield _slice_contiguous(start, end)
            else:
                # Stream in contiguous windows over underlying indptr, filter selected cells in-window
                win = max(chunk_size, 4000)
                for w_start in range(0, n_cells, win):
                    w_end = min(w_start + win, n_cells)
                    lo = int(np.searchsorted(indices_keep, w_start, side="left"))
                    hi = int(np.searchsorted(indices_keep, w_end, side="left"))
                    if hi <= lo:
                        continue
                    sub_full = _slice_contiguous(w_start, w_end)
                    local_idx = indices_keep[lo:hi] - w_start
                    for s0 in range(0, len(local_idx), chunk_size):
                        sel = local_idx[s0 : min(s0 + chunk_size, len(local_idx))]
                        yield sub_full[sel].copy()
        finally:
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass

    return n_cells, eff_cells, n_chunks, _gen()


def _stream_zarr(path: str, max_cells: int, chunk_size: int) -> Tuple[int, int, int, Iterator[Any]]:
    import anndata as ad
    import zarr

    try:
        z = zarr.open(path, mode="r")
        var_grp = z["var"]
        var_idx_key = var_grp.attrs.get("_index", "_index") if hasattr(var_grp, "attrs") else "_index"
        if var_idx_key not in var_grp:
            var_idx_key = next((k for k in ("index", "gene_symbols", "feature_name") if k in var_grp), next(iter(var_grp.keys())))
        genes = _decode_arr(var_grp[var_idx_key][:])

        obs_grp = z["obs"]
        obs_idx_key = obs_grp.attrs.get("_index", "_index") if hasattr(obs_grp, "attrs") else "_index"
        if obs_idx_key in obs_grp:
            barcodes = _decode_arr(obs_grp[obs_idx_key][:])
        else:
            barcodes = None

        X_node = z["X"]
        is_csr = (
            getattr(X_node, "attrs", {}).get("encoding-type") == "csr_matrix"
            or (hasattr(X_node, "keys") and "indptr" in X_node and "indices" in X_node and "data" in X_node)
        )
        if is_csr:
            indptr = X_node["indptr"][:]
            n_cells = int(len(indptr) - 1)
            if barcodes is None:
                barcodes = [f"C_{i}" for i in range(n_cells)]
            indices_keep = _choose_indices(n_cells, max_cells)
            eff_cells = int(len(indices_keep)) if indices_keep is not None else n_cells
            n_chunks = max(1, int(np.ceil(eff_cells / chunk_size))) if eff_cells > 0 else 0

            def _gen_zarr_csr() -> Iterator[Any]:
                def _slice_row_block(s0: int, s1: int):
                    p0, p1 = int(indptr[s0]), int(indptr[s1])
                    M = sparse.csr_matrix(
                        (X_node["data"][p0:p1], X_node["indices"][p0:p1], indptr[s0 : s1 + 1] - p0),
                        shape=(s1 - s0, len(genes)),
                        dtype=np.float32,
                    )
                    ch = ad.AnnData(X=M)
                    ch.var_names = genes
                    ch.var_names_make_unique()
                    ch.obs_names = barcodes[s0:s1]
                    ch.obs["dataset_id"] = "zarr_upload"
                    ch.obs["is_psc"] = 0
                    return ch

                if indices_keep is None:
                    for st in range(0, n_cells, chunk_size):
                        yield _slice_row_block(st, min(st + chunk_size, n_cells))
                else:
                    win = max(chunk_size, 4000)
                    for w0 in range(0, n_cells, win):
                        w1 = min(w0 + win, n_cells)
                        lo = int(np.searchsorted(indices_keep, w0, side="left"))
                        hi = int(np.searchsorted(indices_keep, w1, side="left"))
                        if hi <= lo:
                            continue
                        sub_w = _slice_row_block(w0, w1)
                        local = indices_keep[lo:hi] - w0
                        for s0 in range(0, len(local), chunk_size):
                            yield sub_w[local[s0 : min(s0 + chunk_size, len(local))]].copy()

            return n_cells, eff_cells, n_chunks, _gen_zarr_csr()

        if hasattr(X_node, "shape") and len(X_node.shape) == 2:
            n_cells = int(X_node.shape[0])
            if barcodes is None:
                barcodes = [f"C_{i}" for i in range(n_cells)]
            indices_keep = _choose_indices(n_cells, max_cells)
            eff_cells = int(len(indices_keep)) if indices_keep is not None else n_cells
            n_chunks = max(1, int(np.ceil(eff_cells / chunk_size))) if eff_cells > 0 else 0

            def _gen_zarr_dense() -> Iterator[Any]:
                if indices_keep is None:
                    for st in range(0, n_cells, chunk_size):
                        en = min(st + chunk_size, n_cells)
                        M = sparse.csr_matrix(np.asarray(X_node[st:en, :], dtype=np.float32))
                        ch = ad.AnnData(X=M)
                        ch.var_names = genes
                        ch.var_names_make_unique()
                        ch.obs_names = barcodes[st:en]
                        ch.obs["dataset_id"] = "zarr_upload"
                        ch.obs["is_psc"] = 0
                        yield ch
                else:
                    for st in range(0, len(indices_keep), chunk_size):
                        sel = indices_keep[st : min(st + chunk_size, len(indices_keep))]
                        M = sparse.csr_matrix(np.asarray(X_node[sel, :], dtype=np.float32))
                        ch = ad.AnnData(X=M)
                        ch.var_names = genes
                        ch.var_names_make_unique()
                        ch.obs_names = [barcodes[int(i)] for i in sel]
                        ch.obs["dataset_id"] = "zarr_upload"
                        ch.obs["is_psc"] = 0
                        yield ch

            return n_cells, eff_cells, n_chunks, _gen_zarr_dense()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("direct zarr streaming fallback (%s); trying ad.read_zarr", exc)

    try:
        a = ad.read_zarr(path)
    except Exception as exc2:  # noqa: BLE001
        _fail(3, f"cannot read zarr: {exc2}")
    n_cells = int(a.n_obs)
    indices_keep = _choose_indices(n_cells, max_cells)
    eff_cells = int(len(indices_keep)) if indices_keep is not None else n_cells
    n_chunks = max(1, int(np.ceil(eff_cells / chunk_size))) if eff_cells > 0 else 0
    return n_cells, eff_cells, n_chunks, _iter_dense_or_sparse_matrix_ad(a, indices_keep, chunk_size)


def open_chunk_stream(
    path: str,
    max_cells: int = DEFAULT_MAX_CELLS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Tuple[int, int, int, Iterator[Any], str]:
    """Validate path and open a format-appropriate bounded cell-chunk stream."""
    clean_path = path.rstrip("/\\")
    if not os.path.exists(clean_path):
        _fail(3, f"file not found: {path}")
    ext = os.path.splitext(clean_path)[1].lower()
    if ext not in SUPPORTED:
        _fail(3, f"unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED)}")

    if ext == ".h5ad":
        tc, ec, nc, it = _stream_h5ad(clean_path, max_cells, chunk_size)
        return tc, ec, nc, it, ext
    if ext == ".h5":
        tc, ec, nc, it = _stream_10x_h5(clean_path, max_cells, chunk_size)
        return tc, ec, nc, it, ext
    if ext == ".zarr":
        tc, ec, nc, it = _stream_zarr(clean_path, max_cells, chunk_size)
        return tc, ec, nc, it, ext

    a = _load_tabular_sparse_ad(clean_path, ext)
    tc = int(a.n_obs)
    indices_keep = _choose_indices(tc, max_cells)
    ec = int(len(indices_keep)) if indices_keep is not None else tc
    nc = max(1, int(np.ceil(ec / chunk_size))) if ec > 0 else 0
    return tc, ec, nc, _iter_dense_or_sparse_matrix_ad(a, indices_keep, chunk_size), ext


def _run_legacy_fallback(
    input_path: str,
    model: Any,
    batch_id: str,
    max_cells: int,
) -> Tuple[dict, np.ndarray]:
    """Graceful fallback if a v2.0 legacy pickle without score_chunk is loaded."""
    legacy_cap = min(max_cells, 2000)
    total_cells, eff_cells, _, it, _ = open_chunk_stream(
        input_path, max_cells=legacy_cap, chunk_size=legacy_cap
    )
    import anndata as ad

    parts = list(it)
    if not parts:
        _fail(3, "input file contains 0 cells")
    a_sub = parts[0] if len(parts) == 1 else ad.concat(parts, merge="same")
    Xs, _ = model.featurize(a_sub)
    p_sub = model.predict_proba(Xs)[:, 1]
    report = model.qc_report_dict(a_sub, batch_id=batch_id, input_file=input_path)
    report["input_total_cells"] = total_cells
    report["subsampled"] = bool(total_cells > legacy_cap)
    report["max_cells_cap"] = legacy_cap
    report["streaming_mode"] = "legacy_v2_fallback"
    return report, p_sub


def run_qc(
    input_path: str,
    model: Any,
    batch_id: str = "BATCH-000",
    max_cells: int = DEFAULT_MAX_CELLS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    record_calibration: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[dict, np.ndarray]:
    """Run streaming QC on any supported file with bounded RAM."""
    if not hasattr(model, "score_chunk") or not hasattr(model, "aggregate_streaming_chunks"):
        return _run_legacy_fallback(input_path, model, batch_id=batch_id, max_cells=max_cells)

    total_cells, eff_cells, n_chunks, chunk_iter, ext = open_chunk_stream(
        input_path, max_cells=max_cells, chunk_size=chunk_size
    )
    if eff_cells == 0:
        _fail(3, "input file contains 0 cells")

    LOGGER.info(
        "streaming %s (%s): total=%d, analyzed=%d, chunks=%d (chunk_size=%d)",
        os.path.basename(input_path),
        ext,
        total_cells,
        eff_cells,
        n_chunks,
        chunk_size,
    )

    chunk_outputs: List[Dict[str, Any]] = []
    probs_parts: List[np.ndarray] = []

    try:
        for idx, a_chunk in enumerate(chunk_iter, start=1):
            free_now = _available_mb()
            if free_now < MIN_LOOP_FREE_MB:
                _fail(2, f"memory guard triggered mid-stream at chunk {idx}/{n_chunks}: {free_now:.0f} MB free")

            out = model.score_chunk(a_chunk, max_pca_sample=max(20, min(80, int(np.ceil(250 / max(1, n_chunks))))))
            chunk_outputs.append(out)
            if "p" in out:
                probs_parts.append(out["p"])
            if progress_cb is not None:
                try:
                    progress_cb(idx, n_chunks, "scoring")
                except Exception:  # noqa: BLE001
                    pass
            del a_chunk
            gc.collect()
    finally:
        if hasattr(chunk_iter, "close"):
            try:
                chunk_iter.close()
            except Exception:  # noqa: BLE001
                pass

    p_all = np.concatenate(probs_parts) if probs_parts else np.zeros(0, dtype=np.float32)

    # Check calibration drift BEFORE AdaptiveDispositionClassifier aggregation
    kl_div = 0.0
    cal_status = "STABLE"
    if record_calibration:
        try:
            from resipsc.validation.calibration import CalibrationMonitor

            cm = CalibrationMonitor()
            drift = cm.check(p_all, batch_id=batch_id)
            kl_div = float(drift.get("kl_divergence", 0.0) or 0.0)
            cal_status = str(drift.get("status", "STABLE"))
        except Exception as exc:  # noqa: BLE001 - non-fatal
            LOGGER.warning("calibration drift check skipped: %s", exc)

    if progress_cb is not None:
        try:
            progress_cb(n_chunks, n_chunks, "aggregating")
        except Exception:  # noqa: BLE001
            pass

    report, p_final = model.aggregate_streaming_chunks(
        chunk_outputs,
        batch_id=batch_id,
        input_file=input_path,
        kl_divergence=kl_div,
        calibration_status=cal_status,
    )

    report["input_total_cells"] = total_cells
    report["analyzed_cells"] = eff_cells
    report["subsampled"] = bool(total_cells > max_cells)
    report["max_cells_cap"] = int(max_cells)
    report["chunk_size"] = int(chunk_size)
    report["chunks_processed"] = int(len(chunk_outputs))
    report["streaming_mode"] = "chunked_v3"
    report["calibration_drift"] = {"kl_divergence": round(kl_div, 5), "status": cal_status}

    if total_cells > max_cells:
        report["qc_flags"].insert(
            0,
            {
                "severity": "warning",
                "category": "subsample",
                "message": (
                    f"Input had {total_cells:,} cells; streaming analyzed a uniform sample of "
                    f"{eff_cells:,} cells (RESIPSC_MAX_CELLS={max_cells:,})."
                ),
                "action": "Pass --max-cells or RESIPSC_MAX_CELLS higher if needed.",
            },
        )
        order = {"critical": 0, "warning": 1, "info": 2}
        report["qc_flags"].sort(key=lambda f: order.get(f["severity"], 3))

    report["model_fitted"] = bool(getattr(model, "fitted", True))
    return report, p_final


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal streaming single-cell QC runner (v3.0)")
    parser.add_argument("--input", required=True)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--model", default="results/final_model.pkl")
    parser.add_argument("--save", default="1", help="save report JSON to results/qc_reports")
    parser.add_argument("--max-cells", type=int, default=DEFAULT_MAX_CELLS)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--no-cal", action="store_true", help="skip writing to db/calibration.db")
    args = parser.parse_args()

    free_mb = _available_mb()
    if free_mb < MIN_FREE_MB:
        _fail(2, f"insufficient RAM: {free_mb:.0f} MB available (< {MIN_FREE_MB} MB)")

    from resipsc.compliance.audit import AuditTrail
    from resipsc.utils.io import load_pickle, save_json

    trail = AuditTrail()
    clean_name = os.path.splitext(os.path.basename(args.input.rstrip("/\\")))[0]
    batch_id = args.batch_id or clean_name[:24].upper()

    try:
        model = load_pickle(args.model)
    except Exception as exc:  # noqa: BLE001
        _fail(3, f"cannot load model ({args.model}): {exc}")

    t0 = time.time()
    trail.log(
        "qc_run_started",
        "qc_report",
        batch_id,
        new_value={"input": args.input, "max_cells": args.max_cells, "chunk_size": args.chunk_size},
        user_id="api",
    )
    try:
        report, _ = run_qc(
            args.input,
            model,
            batch_id=batch_id,
            max_cells=args.max_cells,
            chunk_size=args.chunk_size,
            record_calibration=not args.no_cal,
        )
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        trail.log(
            "qc_run_failed",
            "qc_report",
            batch_id,
            old_value=None,
            new_value={"error": str(exc)[:500]},
            user_id="api",
        )
        _fail(3, f"QC failed: {exc}")
    dt = time.time() - t0

    report["runtime_seconds"] = round(dt, 2)
    report["status"] = "ok"

    if args.save == "1":
        os.makedirs("results/qc_reports", exist_ok=True)
        safe_batch = "".join(c if (c.isalnum() or c in "-_") else "_" for c in batch_id)
        out_path = os.path.join(
            "results", "qc_reports", f"{safe_batch}_{report['report_metadata']['report_id'][:12]}.json"
        )
        save_json(report, out_path)
        report["saved_report_path"] = out_path

    adap = report.get("adaptive_threshold") or {}
    trail.log(
        "qc_run_completed",
        "qc_report",
        batch_id,
        new_value={
            "decision": report.get("decision"),
            "rule_triggered": adap.get("rule_triggered"),
            "n_cells": report.get("n_cells"),
            "psc_fraction_pct": round(100.0 * (report.get("estimated_psc_fraction") or 0.0), 4),
            "adaptive_thresholds": adap.get("adaptive_thresholds"),
            "report_id": report["report_metadata"]["report_id"],
            "streaming_mode": report.get("streaming_mode"),
        },
        reason="automated streaming QC via API (v3.0)",
        user_id="api",
    )

    print(json.dumps(report, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
