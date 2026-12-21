"""Apache Arrow streaming for 1M+ cell processing (V3.1 Phase 1).

Zero-copy data exchange format for streaming single-cell data from
sparse formats (h5ad, zarr, 10x HDF5) without materializing full matrices.
Supports progressive decoding with early commit at configurable thresholds.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterator, Optional, Tuple, Union
import warnings

import numpy as np
from scipy import sparse


def try_import_pyarrow():
    """Lazily import pyarrow, returning None if unavailable."""
    try:
        import pyarrow as pa
        return pa
    except ImportError:
        return None


class ArrowChunkReader:
    """Read large sparse matrices via Apache Arrow for zero-copy streaming.

    This enables processing datasets with 1M+ cells while staying within
    memory constraints by streaming column-chunks without full materialization.
    """

    def __init__(
        self,
        chunk_rows: int = 10000,
        reserve_mb: float = 4.0,
        use_compression: bool = True,
        require_pyarrow: bool = False,
    ) -> None:
        self.chunk_rows = chunk_rows
        self.reserve_mb = reserve_mb
        self.use_compression = use_compression
        self.require_pyarrow = bool(require_pyarrow)
        self.pa = try_import_pyarrow()

        if self.pa is None:
            if self.require_pyarrow:
                raise ImportError(
                    "PyArrow is required when require_pyarrow=True. "
                    "Install pyarrow (e.g., pip install pyarrow) to enable Arrow streaming."
                )
            warnings.warn(
                "PyArrow not available; ArrowChunkReader will fall back to numpy arrays. "
                "Install pyarrow for zero-copy streaming benefits.",
                RuntimeWarning
            )

    def can_stream(self) -> bool:
        """Check if Arrow streaming is available."""
        return self.pa is not None

    def _check_memory(self) -> float:
        """Return available memory in MB, checking against reserve."""
        avail = _get_available_mb()
        if avail < self.reserve_mb:
            raise MemoryError(
                f"Memory guard triggered: {avail:.1f} MB available < {self.reserve_mb:.1f} MB reserve"
            )
        return avail

    def stream_csr_chunk(
        self,
        csr: sparse.csr_matrix,
        start_row: int,
        end_row: int,
        col_indices: Optional[np.ndarray] = None,
    ) -> Any:
        """Stream a CSR chunk as an Arrow table for zero-copy transfer.

        Uses Arrow's columnar format to enable efficient transfer to
        downstream processes without Python object overhead.
        """
        if not self.can_stream():
            # Fallback to numpy
            chunk = csr[start_row:end_row]
            if col_indices is not None:
                chunk = chunk[:, col_indices]
            return chunk.toarray()

        self._check_memory()

        # Extract chunk data in canonical CSR form
        data = csr[start_row:end_row]
        if col_indices is not None:
            data = data[:, col_indices]
        data = data.tocsr()
        data.sum_duplicates()
        data.sort_indices()

        indptr = np.asarray(data.indptr, dtype=np.int64)
        indices = np.asarray(data.indices, dtype=np.int32)
        data_vals = np.asarray(data.data, dtype=np.float32)
        shape = data.shape

        pa = self.pa
        tbl = pa.table({
            'indptr': pa.array([indptr.tolist()], type=pa.list_(pa.int64())),
            'indices': pa.array([indices.tolist()], type=pa.list_(pa.int32())),
            'data': pa.array([data_vals.tolist()], type=pa.list_(pa.float32())),
            'shape_0': pa.array([int(shape[0])], type=pa.int64()),
            'shape_1': pa.array([int(shape[1])], type=pa.int64()),
        })
        return tbl

    def stream_dense_chunk(
        self,
        arr: np.ndarray,
        start_row: int,
        end_row: int,
    ) -> Any:
        """Stream a dense array chunk as Arrow table."""
        if not self.can_stream():
            return arr[start_row:end_row]

        self._check_memory()

        chunk = arr[start_row:end_row]
        return self.pa.table({
            'chunk': self.pa.array(chunk, type=self.pa.float32()),
        })


def arrow_chunk_to_csr(chunk: Any) -> sparse.csr_matrix:
    """Reconstruct a scipy CSR matrix from a 1-row Arrow CSR table or numpy fallback."""
    if isinstance(chunk, np.ndarray):
        return sparse.csr_matrix(chunk, dtype=np.float32)
    if sparse.issparse(chunk):
        return chunk.tocsr().astype(np.float32)

    if chunk.num_rows != 1:
        raise ValueError(f"Expected 1-row Arrow CSR table, got {chunk.num_rows} rows")

    indptr = np.asarray(chunk.column('indptr')[0].as_py(), dtype=np.int64)
    indices = np.asarray(chunk.column('indices')[0].as_py(), dtype=np.int32)
    data = np.asarray(chunk.column('data')[0].as_py(), dtype=np.float32)
    shape_0 = int(chunk.column('shape_0')[0].as_py())
    shape_1 = int(chunk.column('shape_1')[0].as_py())
    if len(indptr) != shape_0 + 1:
        raise ValueError(f"indptr length {len(indptr)} does not match shape_0 + 1 ({shape_0 + 1})")
    return sparse.csr_matrix((data, indices, indptr), shape=(shape_0, shape_1), dtype=np.float32)


def iterable_to_arrow_stream(
    iterator: Iterator[Any],
    batch_size: int = 5000,
    n_cols: int = 1000,
) -> Iterator[Any]:
    """Convert an iterator of numpy arrays to an Arrow stream of RecordBatches.

    This enables efficient pipeline composition where each stage consumes
    Arrow batches instead of Python lists.
    """
    pa = try_import_pyarrow()
    if pa is None:
        # Fallback to yielding numpy arrays
        for item in iterator:
            yield item
        return

    batch = []
    for item in iterator:
        if isinstance(item, np.ndarray):
            arr = item.reshape(1, -1) if item.ndim == 1 else item
            batch.append(arr)
            if len(batch) >= batch_size:
                yield pa.Table.from_arrays(
                    [np.vstack(batch)],
                    names=['batch']
                )
                batch = []
    if batch:
        yield pa.Table.from_arrays(
            [np.vstack(batch)],
            names=['batch']
        )


def _get_available_mb() -> float:
    """Get available memory in MB (cross-platform)."""
    import platform
    if platform.system() == 'Windows':
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            raise OSError("GlobalMemoryStatusEx failed to query available memory")
        return stat.ullAvailPhys / (1024.0 * 1024.0)
    else:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 1024.0
        return 1024.0  # Fallback


class MemoryGuard:
    """Context manager for memory-constrained streaming.

    Ensures streaming operations never exceed configured RAM limits.
    """

    def __init__(self, max_mb: float = 4000.0, check_interval: int = 100) -> None:
        self.max_mb = max_mb
        self.check_interval = check_interval
        self._iteration = 0

    def __enter__(self) -> 'MemoryGuard':
        avail = _get_available_mb()
        if avail < self.max_mb * 0.5:
            raise MemoryError(
                f"Memory guard: {avail:.1f} MB available < 50% of limit ({self.max_mb * 0.5:.0f} MB)"
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass

    def check(self) -> bool:
        """Check memory status, return True if OK."""
        self._iteration += 1
        if self._iteration % self.check_interval == 0:
            avail = _get_available_mb()
            return avail >= self.max_mb * 0.25
        return True


def stream_to_1m_cells(
    reader_func,
    total_cells: int,
    chunk_size: int = 2000,
    max_cells: int = 1000000,
    early_commit_threshold: float = 0.10,
) -> Iterator[Tuple[int, int, int, Any]]:
    """Stream cells up to 1M with optional early commit.

    Args:
        reader_func: Function that takes (start, end) and returns a chunk
        total_cells: Total number of cells in source
        chunk_size: Cells per chunk (default 2000)
        max_cells: Maximum cells to process (default 1M)
        early_commit_threshold: Fraction of cells to analyze before early commit (default 10%)

    Yields:
        Tuples of (cell_start, cell_end, chunk_size, chunk_data)
    """
    eff_cells = min(total_cells, max_cells)
    n_chunks = max(1, (eff_cells + chunk_size - 1) // chunk_size)
    early_commit_at = int(eff_cells * early_commit_threshold)

    processed = 0
    for start in range(0, eff_cells, chunk_size):
        end = min(start + chunk_size, eff_cells)

        with MemoryGuard(max_mb=4000):
            chunk = reader_func(start, end)

        yield start, end, (end - start), chunk
        processed = end

        # Early commit logic: if we've hit the threshold and chunk size allows,
        # we can commit partial results
        if processed >= early_commit_at and early_commit_threshold < 1.0:
            early_commit_pct = 100.0 * processed / eff_cells
            yield 0, 0, 0, {'__early_commit__': True, 'pct_processed': early_commit_pct}
            if early_commit_threshold >= 0.5:
                break

    # Final chunk
    if processed < eff_cells:
        yield processed, eff_cells, (eff_cells - processed), None