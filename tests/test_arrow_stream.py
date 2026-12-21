"""Unit tests for ArrowChunkReader 1-row Arrow CSR table round-trip and model_version attribute."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from scipy import sparse

from resipsc.models.ensemble import MODEL_VERSION, ResipscEnsemble
from resipsc.streaming import arrow_stream
from resipsc.streaming.arrow_stream import ArrowChunkReader, arrow_chunk_to_csr


def test_csr_arrow_csr_roundtrip_with_empty_rows():
    # Rows 0, 2, 4 are entirely empty (all-zero)
    dense = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0, 2.25, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 4.5, 0.0, 0.75],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    csr = sparse.csr_matrix(dense)
    reader = ArrowChunkReader(require_pyarrow=True)
    tbl = reader.stream_csr_chunk(csr, 0, csr.shape[0])

    assert isinstance(tbl, pa.Table)
    assert tbl.num_rows == 1
    assert tbl.schema.field("indptr").type == pa.list_(pa.int64())
    assert tbl.schema.field("indices").type == pa.list_(pa.int32())
    assert tbl.schema.field("data").type == pa.list_(pa.float32())
    assert tbl.schema.field("shape_0").type == pa.int64()
    assert tbl.schema.field("shape_1").type == pa.int64()

    rebuilt = arrow_chunk_to_csr(tbl)
    assert rebuilt.shape == csr.shape
    assert np.array_equal(rebuilt.toarray(), dense)
    assert np.array_equal(rebuilt.indptr, csr.indptr)


def test_csr_arrow_csr_roundtrip_all_empty_matrix():
    csr = sparse.csr_matrix((4, 7), dtype=np.float32)
    reader = ArrowChunkReader(require_pyarrow=True)
    tbl = reader.stream_csr_chunk(csr, 0, 4)

    assert tbl.num_rows == 1
    rebuilt = arrow_chunk_to_csr(tbl)
    assert rebuilt.shape == (4, 7)
    assert rebuilt.nnz == 0
    assert np.array_equal(rebuilt.toarray(), csr.toarray())


def test_require_pyarrow_raises_when_missing(monkeypatch):
    monkeypatch.setattr(arrow_stream, "try_import_pyarrow", lambda: None)
    with pytest.raises(ImportError, match="PyArrow is required"):
        ArrowChunkReader(require_pyarrow=True)


def test_numpy_fallback_when_pyarrow_missing(monkeypatch):
    monkeypatch.setattr(arrow_stream, "try_import_pyarrow", lambda: None)
    csr = sparse.csr_matrix(np.array([[0.0, 2.0], [0.0, 0.0]], dtype=np.float32))
    with pytest.warns(RuntimeWarning, match="fall back to numpy"):
        reader = ArrowChunkReader()
    out = reader.stream_csr_chunk(csr, 0, 2)
    assert isinstance(out, np.ndarray)
    assert np.array_equal(arrow_chunk_to_csr(out).toarray(), csr.toarray())


def test_ensemble_sets_model_version_instance_attr():
    m = ResipscEnsemble()
    assert m.model_version == MODEL_VERSION
    assert m.model_version == "resipsc-v3.0.0"


def test_stream_dense_chunk_uses_instance_pyarrow():
    arr = np.array([1.0, 2.5, 0.0, 4.25], dtype=np.float32)
    reader = ArrowChunkReader(require_pyarrow=True)
    tbl = reader.stream_dense_chunk(arr, 1, 4)

    assert isinstance(tbl, pa.Table)
    assert tbl.column_names == ["chunk"]
    assert tbl.schema.field("chunk").type == pa.float32()
    assert np.array_equal(tbl.column("chunk").to_numpy(), arr[1:4])
