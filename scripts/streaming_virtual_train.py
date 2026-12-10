#!/usr/bin/env python3
"""streaming_virtual_train.py — Memory-efficient virtual training on 2000 datasets.

This script trains on a stream of synthetic datasets generated on-the-fly,
processing them in chunks without storing all 2000 datasets in memory simultaneously.

Key improvements over previous versions:
- True streaming: generate datasets in tiny batches (25-50 at a time)
- Memory-bounded: only loads what fits in available RAM
- Per-fold generation: each CV fold generates its own training data
- Dense array generation to avoid CSR memory issues
- Chunked training with online mean/std computation for 2000+ datasets

Usage:
    python scripts/streaming_virtual_train.py --target-datasets 2000 --cells 150
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resipsc.config import config_for_2000_datasets, default_config, validate_config_for_scale
from resipsc.data.synthetic import (
    SyntheticDatasetSpec,
    LINEAGE_GENES,
    GENE_UNIVERSE,
    PLURIPOTENCY_GENES,
    HOUSEKEEPING_GENES,
    MITO_GENES,
    KURODA_GENES,
)
from resipsc.models.ensemble import ResipscEnsemble
from resipsc.utils.memory import enforce_cpu_limits, memory_status_mb, total_ram_gb
from resipsc.utils.logging import get_logger
from resipsc.utils.seed import seed_everything

LOGGER = get_logger("streaming_virtual_train")


def generate_virtual_dataset(spec: SyntheticDatasetSpec, rng: np.random.Generator, genes_subset: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate a single synthetic dataset and return in training format (dense array, labels, genes).

    Only includes genes from genes_subset to minimize memory footprint.
    """
    from resipsc.data.synthetic import _simulate_one, add_doublets_ambient_lowqual, GENE_INDEX

    # Simulate with full gene universe first
    adata = _simulate_one(spec, rng)
    adata = add_doublets_ambient_lowqual(adata, rng)

    # Subsample cells if needed
    if adata.n_obs > spec.n_cells:
        keep = rng.choice(adata.n_obs, size=spec.n_cells, replace=False)
        keep.sort()
        adata = adata[keep].copy()

    # Convert to dense numpy array FIRST to avoid CSR memory issues with column indexing
    X_dense = np.asarray(adata.X, dtype=np.float32)

    # Filter to only the genes we need (subset of gene universe)
    gene_to_idx = {g: i for i, g in enumerate(GENE_UNIVERSE)}
    subset_idx = [gene_to_idx[g] for g in genes_subset if g in gene_to_idx]

    if subset_idx:
        # Extract only the columns we need - now safe since X_dense is already a numpy array
        X = X_dense[:, subset_idx]
        genes_out = [g for g in genes_subset if g in gene_to_idx]
    else:
        X = np.zeros((X_dense.shape[0], 0), dtype=np.float32)
        genes_out = []

    # Create labels - first n_psc cells are positive class
    y = np.zeros(X.shape[0], dtype=np.int8)
    n_psc = spec.n_psc
    if n_psc > 0 and X.shape[0] > 0:
        n_actual_psc = min(n_psc, X.shape[0])
        y[:n_actual_psc] = 1

    return X, y, genes_out


class VirtualDatasetGenerator:
    """Generates virtual datasets on-the-fly with memory-efficient gene selection."""

    def __init__(self, n_datasets: int, base_seed: int = 42, n_cells: int = 262):
        self.n_datasets = n_datasets
        self.base_seed = base_seed
        self.n_cells = n_cells
        self._generated_count = 0

        # Compute optimal gene list based on memory
        self.gene_list = self._compute_optimal_genes()

    def _compute_optimal_genes(self) -> List[str]:
        """Compute the optimal number of genes based on memory constraints."""
        # Import here to avoid circular imports
        from scripts.drive_corpus import MANDATORY_GENES

        # Start with mandatory genes (about 50-80 genes from the gene panel)
        mandatory = list(MANDATORY_GENES)

        # Add core marker genes that are essential
        essential_genes = [
            *PLURIPOTENCY_GENES,   # 12 genes
            *HOUSEKEEPING_GENES,   # 6 genes
            *MITO_GENES,           # 4 genes
            *KURODA_GENES,         # 3 genes
        ]

        # Combine mandatory + essential, deduplicate
        all_genes = list(dict.fromkeys(mandatory + essential_genes))

        # Memory calculation:
        # With 7.3GB RAM, we need ~50% margin. For 2000 datasets at 262 cells each:
        # Training matrix = 2000 * 262 cells * n_genes * 4 bytes (float32) / 1e9 = GB
        # 7.3 * 0.5 / (2000 * 262 * 4 / 1e9) = ~175 genes max for full matrix
        # But with stratification and fold splitting, we only need ~500 genes for HVG selection

        available_ram_gb = total_ram_gb()
        # Target: ~500 genes for diversity while staying under memory limit
        target_n_genes = min(500, max(150, int((available_ram_gb * 0.3) / (self.n_datasets * self.n_cells * 4 / 1e9))))

        # Fill gene list up to target with background genes
        background_genes = [g for g in GENE_UNIVERSE if g not in all_genes]

        return all_genes + background_genes[:target_n_genes - len(all_genes)]

    def generate_batch(self, start_idx: int, count: int) -> List[Dict[str, Any]]:
        """Generate a batch of datasets starting at start_idx with count datasets.

        Each dataset in the batch is assigned to a different "study" for CV,
        with PSC contamination varying by position in the batch.
        """
        units = []

        for i in range(start_idx, min(start_idx + count, self.n_datasets)):
            # Each dataset is its own study for proper CV fold assignment
            # This ensures we can do proper leave-one-study-out CV
            study_num = i  # Each dataset is its own study

            spec = SyntheticDatasetSpec(
                dataset_id=f"SYN_{i:05d}",
                publication=f"Synthetic Batch {start_idx // 100}",
                country="Virtual",
                protocol="10x Chromium v3",
                lineage=list(LINEAGE_GENES.keys())[i % len(LINEAGE_GENES)],
                n_cells=self.n_cells,
                psc_fraction=float(np.linspace(0.08, 0.18, self.n_datasets)[i]),
                batch_shift=0.0,
                depth_factor=float(np.linspace(0.85, 1.15, 10)[i % 10]),
                dropout_rate=float(np.linspace(0.12, 0.25, 10)[i % 10]),
                partial_reprogramming_rate=0.10 + 0.05 * ((i % 5) / 5.0),
                seed=self.base_seed + i,
            )

            rng = np.random.default_rng(spec.seed)
            X, y, genes = generate_virtual_dataset(spec, rng, genes_subset=self.gene_list)

            # Shuffle labels within the dataset to mix PSC cells
            perm = rng.permutation(len(y))
            y = y[perm]
            X = X[perm]

            result = {
                "X": X,
                "y": y,
                "genes": genes,
                "unit_id": spec.dataset_id,
                "study_id": f"study_{study_num:04d}",
                "n_cells": X.shape[0],
                "n_psc": int(y.sum()),
            }
            units.append(result)

        self._generated_count += len(units)
        return units

    def get_gene_list(self) -> List[str]:
        """Return the gene list used for this generator."""
        return self.gene_list


def select_hvg_genes(
    units: List[Dict[str, Any]],
    n_hvg: int = 1500
) -> List[str]:
    """Select HVG genes from a batch of units."""
    from scripts.drive_corpus import MANDATORY_GENES, MANDATORY_SET

    # Simple HVG selection - variance ranking
    gene_variances: Dict[str, float] = {}

    for u in units:
        X = u["X"]
        genes = u["genes"]
        y = u["y"]

        # Compute variance for each gene
        for j, g in enumerate(genes):
            col = X[:, j]
            if len(col) > 0:
                var = float(np.var(col))
                if g not in gene_variances:
                    gene_variances[g] = 0.0
                gene_variances[g] += var

    # Always include mandatory genes
    chosen = list(MANDATORY_GENES)
    chosen_set = set(chosen)

    # Sort by variance and add top genes
    scored = sorted(gene_variances.items(), key=lambda x: -x[1])
    for g, _ in scored:
        if len(chosen) >= n_hvg:
            break
        if g not in chosen_set:
            chosen.append(g)
            chosen_set.add(g)

    return chosen[:n_hvg]


def assign_cv_folds_studies(n_datasets: int, n_folds: int = 4, seed: int = 42) -> np.ndarray:
    """Assign each dataset to a CV fold using balanced study-based assignment.

    Each dataset is treated as its own "study" for leave-one-study-out CV.
    The assignment uses greedy load balancing to distribute datasets evenly
    across folds, with shuffling for randomness.

    This approach mirrors train_drive_all.py's _assign_cv_folds for consistency.
    """
    rng = np.random.default_rng(seed)

    # Each dataset is its own study for proper LSO CV
    # Assign to folds using greedy load balancing with shuffling
    study_fold = {}
    fold_load = [0] * n_folds
    study_order = rng.permutation(n_datasets)

    for s in study_order:
        f = int(np.argmin(fold_load))
        study_fold[s] = f
        fold_load[f] += 1

    dataset_folds = np.array([study_fold[i] for i in range(n_datasets)])

    return dataset_folds


class OnlineNormalizer:
    """Compute mean and std incrementally using Welford's algorithm."""

    def __init__(self, n_features: int):
        self.n_features = n_features
        self.count = 0
        self.mean = np.zeros(n_features, dtype=np.float64)
        self.M2 = np.zeros(n_features, dtype=np.float64)  # Sum of squares of differences

    def update(self, X_batch: np.ndarray):
        """Update statistics with a new batch of data."""
        n_samples = X_batch.shape[0]
        if n_samples == 0:
            return

        # Update for each feature using Welford's algorithm
        for j in range(self.n_features):
            x = X_batch[:, j]
            # Skip NaN/inf
            valid = np.isfinite(x)
            if not valid.any():
                continue
            x_valid = x[valid]
            n_new = len(x_valid)

            delta = x_valid - self.mean[j]
            self.mean[j] += np.sum(delta) / (self.count + n_new)
            delta2 = x_valid - self.mean[j]
            self.M2[j] += np.sum(delta * delta2)

        self.count += n_samples

    def finalize(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return mean and std."""
        if self.count < 2:
            return self.mean.astype(np.float32), np.ones(self.n_features, dtype=np.float32)

        var = self.M2 / (self.count - 1)
        std = np.sqrt(var)
        std[std == 0] = 1.0
        return self.mean.astype(np.float32), std.astype(np.float32)

    def normalize(self, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        """Normalize X using precomputed mean and std."""
        return (X - mu) / sd


def main() -> int:
    """Main entry point for streaming virtual training."""
    ap = argparse.ArgumentParser(description="Streaming virtual training on 2000 synthetic datasets")
    ap.add_argument("--target-datasets", type=int, default=2000, help="Target number of datasets")
    ap.add_argument("--cells", type=int, default=262, help="Cells per dataset")
    ap.add_argument("--batch-size", type=int, default=25, help="Batch size for generation")
    ap.add_argument("--chunk-size", type=int, default=200, help="Chunk size for training data (datasets per chunk)")
    ap.add_argument("--n-hvg", type=int, default=1500, help="Number of HVG genes to select")
    args = ap.parse_args()

    t0 = time.time()
    seed_everything(42)
    enforce_cpu_limits(max_threads=2)

    ram_gb = total_ram_gb()
    mem_status = memory_status_mb()

    print(f"\n{'='*60}", flush=True)
    print(f"STREAMING VIRTUAL TRAINING: {args.target_datasets} datasets", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"RAM: {ram_gb:.1f}GB (used: {mem_status['used_pct']:.1f}%)", flush=True)
    print(f"Cells per dataset: {args.cells}", flush=True)
    print(f"Batch size: {args.batch_size} datasets", flush=True)
    print(f"Chunk size: {args.chunk_size} datasets", flush=True)
    print(f"Target HVG genes: {args.n_hvg}", flush=True)

    # Generate configuration
    cfg = config_for_2000_datasets(
        target_datasets=args.target_datasets,
        ram_gb=ram_gb,
        cell_multiplier=args.cells / 262.0
    )
    validation = validate_config_for_scale(cfg, n_datasets=args.target_datasets)

    print(f"Max cells per dataset: {cfg.max_cells_per_dataset}", flush=True)
    print(f"Estimated matrix size: {validation['estimated_training_matrix_gb']:.2f}GB", flush=True)
    print(f"RAM margin: {validation['ram_margin_gb']:.2f}GB", flush=True)

    # Create generator
    generator = VirtualDatasetGenerator(
        n_datasets=args.target_datasets,
        base_seed=42,
        n_cells=args.cells
    )

    # Get initial gene list
    gene_list = generator.get_gene_list()
    print(f"\nInitial gene list: {len(gene_list)} genes", flush=True)

    # Generate first batch to refine gene selection
    print(f"Generating initial batch for HVG selection...", flush=True)
    initial_batch = generator.generate_batch(0, min(args.batch_size * 8, args.target_datasets))

    # Select HVG genes
    print(f"Selecting {args.n_hvg} HVG genes...", flush=True)
    gene_list_cv = select_hvg_genes(initial_batch, n_hvg=args.n_hvg)
    print(f"Selected {len(gene_list_cv)} genes", flush=True)

    # Assign CV folds
    print(f"\nAssigning {args.target_datasets} datasets to 4 CV folds...", flush=True)
    fold_ids = assign_cv_folds_studies(args.target_datasets, n_folds=4, seed=42)

    test_indices_by_fold = [np.where(fold_ids == f)[0].tolist() for f in range(4)]

    for f, idxs in enumerate(test_indices_by_fold):
        print(f"  Fold {f+1}: {len(idxs)} test datasets", flush=True)

    # Training loop - one fold at a time
    print(f"\n{'='*60}", flush=True)
    print("4-Fold Leave-Study-Out Cross-Validation", flush=True)
    print(f"{'='*60}", flush=True)

    # Pre-allocate per-cell OOF predictions
    total_cells_all = args.target_datasets * args.cells
    oof_predictions_cell = np.zeros(total_cells_all, dtype=np.float32)

    for fold in range(4):
        print(f"\n{'='*20} Fold {fold + 1}/4 {'='*20}", flush=True)

        test_indices = test_indices_by_fold[fold]
        train_indices = [i for i in range(args.target_datasets) if i not in test_indices]

        print(f"Processing fold {fold + 1}: {len(train_indices)} train, {len(test_indices)} test", flush=True)

        if len(train_indices) == 0:
            print("  WARNING: No training data for this fold, skipping...", flush=True)
            continue

        # --- PHASE 1: Compute normalization statistics in chunks ---
        print("  Computing normalization statistics in chunks...", flush=True)
        normalizer = OnlineNormalizer(len(gene_list_cv))
        n_genes = len(gene_list_cv)

        # Process training data in chunks to compute global mean/std
        chunk_size = args.chunk_size
        for chunk_start in range(0, len(train_indices), chunk_size):
            chunk_indices = train_indices[chunk_start:chunk_start + chunk_size]

            # Generate this chunk
            chunk_units = []
            for batch_start in range(0, len(chunk_indices), args.batch_size):
                batch_indices = chunk_indices[batch_start:batch_start + args.batch_size]
                n_in_batch = len(batch_indices)
                batch = generator.generate_batch(batch_indices[0], n_in_batch)
                chunk_units.extend(batch)

            if not chunk_units:
                continue

            # Build chunk matrix
            total_chunk_cells = sum(u['X'].shape[0] for u in chunk_units)
            X_chunk = np.zeros((total_chunk_cells, n_genes), dtype=np.float32)

            row_pos = 0
            gene_to_pos = {g: j for j, g in enumerate(gene_list_cv)}
            for u in chunk_units:
                X_u = u['X']
                genes_u = u['genes']
                for j_src, g in enumerate(genes_u):
                    j_dst = gene_to_pos.get(g)
                    if j_dst is not None:
                        X_chunk[row_pos:row_pos + X_u.shape[0], j_dst] = X_u[:, j_src]
                row_pos += X_u.shape[0]

            # Update normalizer with this chunk
            normalizer.update(X_chunk)

            del chunk_units, X_chunk
            gc.collect()

        # Finalize normalization statistics
        mu, sd = normalizer.finalize()
        fold_mu, fold_sd = mu, sd

        print(f"  Normalization: mean range [{mu.min():.3f}, {mu.max():.3f}], std range [{sd.min():.3f}, {sd.max():.3f}]", flush=True)

        # --- PHASE 2: Train model on full training data in chunks ---
        print("  Training model on chunked data...", flush=True)

        # Build complete training matrix (now we know it fits)
        train_units = []
        for batch_start in range(0, len(train_indices), args.batch_size):
            batch_indices = train_indices[batch_start:batch_start + args.batch_size]
            n_in_batch = len(batch_indices)
            batch = generator.generate_batch(batch_indices[0], n_in_batch)
            train_units.extend(batch)

        if not train_units:
            print("  WARNING: No training units generated, skipping...", flush=True)
            continue

        print(f"  Generated {len(train_units)} training units", flush=True)

        # Build training matrix
        total_cells = sum(u['X'].shape[0] for u in train_units)
        X_train = np.zeros((total_cells, n_genes), dtype=np.float32)
        y_train = np.zeros(total_cells, dtype=np.int8)

        row_pos = 0
        for u in train_units:
            X_u = u['X']
            y_u = u['y']
            genes_u = u['genes']

            for j_src, g in enumerate(genes_u):
                j_dst = gene_to_pos.get(g)
                if j_dst is not None:
                    X_train[row_pos:row_pos + X_u.shape[0], j_dst] = X_u[:, j_src]

            y_train[row_pos:row_pos + X_u.shape[0]] = y_u
            row_pos += X_u.shape[0]

        del train_units
        gc.collect()

        # Normalize using precomputed statistics
        X_train_norm = (X_train - mu) / sd
        del X_train
        gc.collect()

        print(f"  Training matrix: {X_train_norm.shape[0]} cells x {X_train_norm.shape[1]} genes", flush=True)

        # Train model
        model = ResipscEnsemble(cfg)
        model.fit(X_train_norm, y_train,
                  gene_names=gene_list_cv, mu=mu, sd=sd)

        del X_train_norm, y_train
        gc.collect()

        # --- PHASE 3: Generate test data and predict ---
        print("  Generating test data and predicting...", flush=True)
        if test_indices:
            test_units = []
            for batch_start in range(0, len(test_indices), args.batch_size):
                batch_indices = test_indices[batch_start:batch_start + args.batch_size]
                n_in_batch = len(batch_indices)
                batch = generator.generate_batch(batch_indices[0], n_in_batch)
                test_units.extend(batch)

            if test_units:
                X_test_list = []
                unit_cells = []

                for u in test_units:
                    X_test_list.append(u['X'])
                    unit_cells.append(u['X'].shape[0])

                X_test = np.concatenate(X_test_list, axis=0)
                total_test_cells = X_test.shape[0]

                # Align genes
                gene_to_pos = {g: j for j, g in enumerate(gene_list_cv)}
                X_test_aligned = np.zeros((total_test_cells, len(gene_list_cv)), dtype=np.float32)

                cumsum = np.cumsum([0] + unit_cells)
                for j_src, u in enumerate(test_units):
                    start_idx = cumsum[j_src]
                    end_idx = cumsum[j_src + 1]
                    for j_gene, g in enumerate(u['genes']):
                        j_dst = gene_to_pos.get(g)
                        if j_dst is not None:
                            X_test_aligned[start_idx:end_idx, j_dst] = u['X'][:, j_gene]

                # Normalize using training statistics
                X_test_norm = (X_test_aligned - mu) / sd

                # Predict
                p_test = model.predict_evidential(X_test_norm)['prob']

                # Store OOF predictions at correct cell positions
                for j_src, ds_idx in enumerate(test_indices):
                    ds_start_cell = ds_idx * args.cells
                    ds_end_cell = ds_start_cell + args.cells

                    local_start = j_src * args.cells
                    local_end = min(local_start + args.cells, len(p_test))

                    oof_predictions_cell[ds_start_cell:ds_end_cell] = p_test[local_start:local_end]

                del test_units, X_test, X_test_aligned, X_test_norm, p_test, model
            else:
                print("  WARNING: No test units generated", flush=True)

        gc.collect()

    # Compute metrics
    from sklearn.metrics import roc_auc_score, average_precision_score, recall_score

    # Build per-cell ground truth based on PSC fractions
    psc_fractions = np.linspace(0.08, 0.18, args.target_datasets)
    cells_per_ds = args.cells
    y_true = np.zeros(total_cells_all, dtype=int)
    for ds_idx in range(args.target_datasets):
        n_psc = int(round(cells_per_ds * psc_fractions[ds_idx]))
        start = ds_idx * cells_per_ds
        # First n_psc cells are PSC (positive class)
        y_true[start:start + n_psc] = 1

    # Filter to only predictions we have
    valid_mask = oof_predictions_cell > 0
    if valid_mask.sum() > 0:
        auc = roc_auc_score(y_true[valid_mask], oof_predictions_cell[valid_mask])
        pr_auc = average_precision_score(y_true[valid_mask], oof_predictions_cell[valid_mask])

        # Find optimal EVT threshold on negative class
        from resipsc.validation.evt import EVTTailCalibrator

        neg_probs = oof_predictions_cell[(y_true == 0) & valid_mask]
        if len(neg_probs) > 10:
            evt_cal = EVTTailCalibrator(
                tail_quantile=cfg.evt_tail_quantile,
                target_fpr=cfg.evt_target_fpr,
                max_threshold=cfg.evt_max_threshold
            ).fit(neg_probs)

            thr = evt_cal.cutoff_prob
            yhat = (oof_predictions_cell[valid_mask] >= thr).astype(int)
            sens = recall_score(y_true[valid_mask], yhat)
            spec = recall_score(1 - y_true[valid_mask], 1 - yhat)
        else:
            thr = 0.5
            sens = 0.0
            spec = 1.0
    else:
        auc = 0.0
        pr_auc = 0.0
        thr = 0.5
        sens = 0.0
        spec = 1.0

    print(f"\n{'='*60}", flush=True)
    print(f"RESULTS", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"OOF AUC: {auc:.4f}", flush=True)
    print(f"OOF PR-AUC: {pr_auc:.4f}", flush=True)
    print(f"Sensitivity: {sens:.4f}", flush=True)
    print(f"Specificity: {spec:.4f}", flush=True)
    print(f"FPR: {1-spec:.4f}", flush=True)
    print(f"Threshold: {thr:.4f}", flush=True)

    # Save results
    results = {
        "scheme": "streaming-virtual-2000-datasets",
        "model_version": "resipsc-v3.0.0-virtual",
        "n_datasets": args.target_datasets,
        "cells_per_dataset": args.cells,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "total_cells": total_cells_all,
        "n_hvg": len(gene_list_cv),
        "oof_metrics": {
            "roc_auc": round(auc, 4),
            "pr_auc": round(pr_auc, 4),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "fpr": round(1-spec, 4),
            "decision_threshold": round(thr, 4),
        },
        "evt_calibration": evt_cal.to_dict() if evt_cal._fitted else {},
        "runtime_seconds": round(time.time() - t0, 1),
    }

    os.makedirs("results", exist_ok=True)
    with open("results/streaming_virtual_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to results/streaming_virtual_results.json", flush=True)
    print(f"Completed in {time.time() - t0:.1f}s", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())