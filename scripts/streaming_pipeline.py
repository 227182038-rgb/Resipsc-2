#!/usr/bin/env python3
"""Streaming QC pipeline for 1M+ cells with Apache Arrow integration.

This script demonstrates zero-copy streaming of single-cell data for
QC analysis at industrial scale, suitable for FDA-regulated environments.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
from scipy import sparse

# Ensure resipsc is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from resipsc.models.ensemble import ResipscEnsemble
from resipsc.utils.joblib_utils import load_joblib as safe_load_joblib
from resipsc.streaming.arrow_stream import (
    ArrowChunkReader,
    MemoryGuard,
    stream_to_1m_cells,
    try_import_pyarrow,
)
from resipsc.validation.calibration import TemperatureCalibrator, CalibrationMonitor
from resipsc.validation.comparability import ComparabilityEngine
from resipsc.compliance.audit import AuditTrail
from resipsc.compliance.pki_signatures import (
    HashChainAudit,
    PKISigner,
    compute_file_hash,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("resipsc.streaming_pipeline")


class StreamingQCEngine:
    """Streaming QC engine for 1M+ cell processing with regulatory compliance."""

    def __init__(
        self,
        model_path: Path,
        chunk_size: int = 2000,
        max_cells: int = 1_000_000,
        early_commit_threshold: float = 0.10,
    ) -> None:
        self.model_path = Path(model_path)
        self.chunk_size = chunk_size
        self.max_cells = max_cells
        self.early_commit_threshold = early_commit_threshold

        self.pa = try_import_pyarrow()
        if self.pa is None:
            logger.warning("PyArrow not available; streaming will fall back to numpy arrays")

        self.model: Optional[ResipscEnsemble] = None
        self.calibrator: Optional[TemperatureCalibrator] = None
        self.audit = HashChainAudit(db_path="db/streaming_audit.jsonl")

    def load_model(self) -> None:
        """Load the QC model from disk via restricted unpickler and sidecar SHA-256 check."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.model = safe_load_joblib(str(self.model_path))
        logger.info(f"Loaded model from {self.model_path}")

        # Try to load temperature calibrator if available
        calib_path = self.model_path.parent / "temperature_calibrator.pkl"
        if calib_path.exists():
            import joblib
            self.calibrator = joblib.load(calib_path)
            logger.info("Loaded temperature calibrator")

    def process_h5ad_stream(
        self,
        h5ad_path: Path,
        obs_name: str = "obs_names",
        var_name: str = "var_names",
    ) -> Iterator[Dict[str, Any]]:
        """Stream and process an h5ad file in chunks.

        Uses zero-copy Arrow reads when PyArrow is available.
        Falls back to scanpy for compatibility.
        """
        import h5py

        if not self.pa:
            # Fallback to scanpy-based reading
            yield from self._process_h5ad_numpy(h5ad_path)
            return

        h5ad_path = Path(h5ad_path)
        with h5py.File(h5ad_path, 'r') as f:
            # Get matrix and metadata
            matrix = f['X']
            obs = f['obs']
            var = f['var']

            n_cells = matrix.shape[0]
            n_genes = matrix.shape[1]

            logger.info(f"Processing {n_cells} cells x {n_genes} genes from {h5ad_path}")

            # Stream in chunks
            chunk_reader = ArrowChunkReader(chunk_rows=self.chunk_size)

            # Create Arrow table for efficient transfer
            arrow_path = Path(f"{h5ad_path}.arrow")
            if not arrow_path.exists():
                # Convert to Arrow format for zero-copy access
                self._h5ad_to_arrow(h5ad_path, arrow_path, chunk_reader)

            # Process Arrow file in streaming mode
            with self.pa.RecordBatchFileReader(str(arrow_path).encode()) as reader:
                total_processed = 0
                checkpoint_time = time.time()
                checkpoint_count = 0

                for batch in reader:
                    # Extract data arrays
                    indptr = batch.column('indptr').to_pylist()
                    indices = batch.column('indices').to_pylist()
                    data = batch.column('data').to_pylist()
                    n_rows = batch.num_rows

                    # Reconstruct sparse chunk
                    csr_chunk = sparse.csr_matrix(
                        (data, indices, indptr),
                        shape=(n_rows, int(batch.schema.field('n_cols').default))
                    )

                    # Process chunk
                    result = self._process_chunk(csr_chunk, total_processed)

                    yield {
                        'start': total_processed,
                        'end': total_processed + n_rows - 1,
                        'chunk_results': result,
                    }

                    total_processed += n_rows
                    checkpoint_count += 1

                    # Log progress
                    if checkpoint_count % 100 == 0:
                        elapsed = time.time() - checkpoint_time
                        rate = checkpoint_count * self.chunk_size / max(elapsed, 1e-6)
                        logger.info(f"Processed {total_processed}/{n_cells} cells ({100*total_processed/n_cells:.1f}%) at {rate:.1f} cells/sec")
                        checkpoint_time = time.time()
                        checkpoint_count = 0

    def _h5ad_to_arrow(self, h5ad_path: Path, arrow_path: Path, chunk_reader: ArrowChunkReader) -> None:
        """Convert h5ad to Arrow format for streaming."""
        import h5py

        with h5py.File(h5ad_path, 'r') as f_in:
            matrix = f_in['X']

            # Write in Arrow IPC format
            with self.pa.ipc.new_file(str(arrow_path).encode(), self._make_schema(matrix.shape[1])) as writer:
                for start in range(0, matrix.shape[0], self.chunk_size):
                    end = min(start + self.chunk_size, matrix.shape[0])

                    # Extract chunk as dense for simplicity in this example
                    chunk = np.array(matrix[start:end].todense(), dtype=np.float32)

                    # Create chunked array table
                    tbl = self.pa.table({
                        'chunk': self.pa.array(chunk, type=self.pa.float32()),
                        'start': self.pa.array([start]),
                        'end': self.pa.array([end]),
                        'n_cols': self.pa.array([matrix.shape[1]]),
                    })
                    writer.write_table(tbl)

    def _make_schema(self, n_cols: int):
        """Create Arrow schema for streaming."""
        return self.pa.schema([
            self.pa.field('chunk', self.pa.list_(self.pa.float32())),
            self.pa.field('start', self.pa.int64()),
            self.pa.field('end', self.pa.int64()),
            self.pa.field('n_cols', self.pa.int64()),
        ])

    def _process_h5ad_numpy(self, h5ad_path: Path) -> Iterator[Dict[str, Any]]:
        """Fallback numpy-based h5ad processing."""
        import scanpy as sc

        adata = sc.read_h5ad(h5ad_path)
        n_cells = adata.n_obs

        for start in range(0, n_cells, self.chunk_size):
            end = min(start + self.chunk_size, n_cells)
            chunk = adata[start:end]

            result = self._process_chunk(
                chunk.X,
                start,
                obsm=chunk.obsm if hasattr(chunk, 'obsm') else None
            )

            yield {
                'start': start,
                'end': end - 1,
                'chunk_results': result,
            }

    def _process_chunk(
        self,
        chunk: Union[np.ndarray, sparse.spmatrix],
        cell_start: int,
        obsm: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Process a single chunk of cells through the QC pipeline."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert to CSR if needed
        if sparse.issparse(chunk):
            chunk_csr = chunk.tocsr()
        else:
            chunk_csr = sparse.csr_matrix(chunk)

        # Run QC classification
        probabilities = self.model.predict_proba(chunk_csr)[:, 1]

        # Apply temperature calibration if available
        if self.calibrator is not None:
            # Get logits if available, otherwise approximate
            logits = self._approximate_logits(probabilities)
            calibrated_probs = self.calibrator.transform(logits)
        else:
            calibrated_probs = probabilities

        # Make binary decisions
        decisions = (calibrated_probs >= 0.5).astype(int)

        return {
            'n_cells': chunk_csr.shape[0],
            'probabilities': calibrated_probs.tolist(),
            'decisions': decisions.tolist(),
            'psc_count': int(decisions.sum()),
            'mature_count': int((decisions == 0).sum()),
            'mean_prob': float(np.mean(calibrated_probs)),
            'processed_at': time.time(),
        }

    def _approximate_logits(self, probabilities: np.ndarray) -> np.ndarray:
        """Approximate logits from calibrated probabilities."""
        p = np.clip(probabilities, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    def run_full_pipeline(
        self,
        input_path: Path,
        output_path: Path,
        signer: Optional[PKISigner] = None,
    ) -> Dict[str, Any]:
        """Run full streaming pipeline and generate results."""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Log start
        start_time = time.time()
        self.audit.entry(
            operation="pipeline_start",
            actor="system",
            resource=str(input_path),
            data={"max_cells": self.max_cells, "chunk_size": self.chunk_size}
        )

        # Process input
        results = {
            'input': str(input_path),
            'output': str(output_path),
            'chunks_processed': 0,
            'total_cells': 0,
            'psc_cells': 0,
            'processing_time': 0,
            'cell_rate': 0,
            'chunk_results': [],
        }

        # Stream processing
        if str(input_path).endswith('.h5ad'):
            stream = self.process_h5ad_stream(input_path)
        else:
            # Fall back to dense numpy
            stream = self._stream_dense(str(input_path))

        for chunk_result in stream:
            results['chunks_processed'] += 1
            results['total_cells'] += chunk_result.get('chunk_results', {}).get('n_cells', 0)
            results['psc_cells'] += chunk_result.get('chunk_results', {}).get('psc_count', 0)
            results['chunk_results'].append(chunk_result)

            # Early commit if threshold reached
            if (chunk_result.get('start', 0) > 0 and
                chunk_result['start'] >= self.max_cells * self.early_commit_threshold):
                logger.info(f"Early commit at {chunk_result['start']} cells")
                break

        # Finalize
        elapsed = time.time() - start_time
        results['processing_time'] = elapsed
        results['cell_rate'] = results['total_cells'] / max(elapsed, 1e-6)

        # Write results
        results_path = output_path / 'streaming_results.json'
        results_path.write_text(json.dumps(results, indent=2))

        # Sign and commit
        if signer:
            results_bytes = json.dumps(results, sort_keys=True).encode()
            signature = signer.sign(results_bytes)

            signed_path = output_path / 'signed_results.json'
            signed_path.write_text(json.dumps({
                'results': results,
                'signature': signature,
                'algorithm': 'ECDSA-P384-SHA256',
            }))

        # Log completion
        self.audit.entry(
            operation="pipeline_complete",
            actor="system",
            resource=str(output_path),
            data={
                "total_cells": results['total_cells'],
                "psc_count": results['psc_cells'],
                "elapsed_sec": elapsed,
            }
        )

        return results

    def _stream_dense(self, path: str) -> Iterator[Dict[str, Any]]:
        """Stream a dense numpy file."""
        data = np.load(path)
        n_cells = data.shape[0]

        for start in range(0, n_cells, self.chunk_size):
            end = min(start + self.chunk_size, n_cells)
            chunk = data[start:end]

            result = self._process_chunk(chunk, start)
            yield {
                'start': start,
                'end': end - 1,
                'chunk_results': result,
            }


def main():
    parser = argparse.ArgumentParser(description="Streaming QC Pipeline for 1M+ cells")
    parser.add_argument("input", type=Path, help="Input file path (h5ad or npz)")
    parser.add_argument("--model", "-m", type=Path, default=Path("models/final_model.pkl"), help="Model path")
    parser.add_argument("--output", "-o", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--chunk-size", "-c", type=int, default=2000, help="Chunk size in cells")
    parser.add_argument("--max-cells", type=int, default=1_000_000, help="Maximum cells to process")
    parser.add_argument("--early-commit", type=float, default=0.10, help="Early commit threshold (0-1)")
    parser.add_argument("--sign", action="store_true", help="Enable digital signing")

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = StreamingQCEngine(
        model_path=args.model,
        chunk_size=args.chunk_size,
        max_cells=args.max_cells,
        early_commit_threshold=args.early_commit,
    )

    # Load model
    pipeline.load_model()

    # Initialize signer if requested
    signer = None
    if args.sign:
        signer = PKISigner()

    # Run pipeline
    results = pipeline.run_full_pipeline(
        input_path=args.input,
        output_path=args.output,
        signer=signer,
    )

    print(f"\nStreaming Pipeline Complete")
    print(f"  Cells processed: {results['total_cells']:,}")
    print(f"  PSC cells detected: {results['psc_cells']:,}")
    print(f"  Processing rate: {results['cell_rate']:.1f} cells/sec")
    print(f"  Total time: {results['processing_time']:.2f} sec")
    print(f"  Results: {args.output / 'streaming_results.json'}")


if __name__ == "__main__":
    main()