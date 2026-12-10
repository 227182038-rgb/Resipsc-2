"""Streaming module for 1M+ cell processing with Apache Arrow.

This module provides zero-copy streaming capabilities for large single-cell
datasets, enabling processing of 1M+ cells within memory constraints while
maintaining FDA 21 CFR Part 11 compliance.
"""

from resipsc.streaming.arrow_stream import (
    ArrowChunkReader,
    MemoryGuard,
    stream_to_1m_cells,
    try_import_pyarrow,
    iterable_to_arrow_stream,
    _get_available_mb,
)

__all__ = [
    "ArrowChunkReader",
    "MemoryGuard",
    "stream_to_1m_cells",
    "try_import_pyarrow",
    "iterable_to_arrow_stream",
    "_get_available_mb",
]

__version__ = "3.1.0"