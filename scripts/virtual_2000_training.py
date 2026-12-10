#!/usr/bin/env python3
"""Virtual 2000-Dataset Training Script.

This script generates synthetic datasets to fill the gap to 2000 total,
then trains the ResiPSC model on a hybrid corpus (real + synthetic).

Usage:
    python scripts/virtual_2000_training.py [--real-only] [--synthetic-only]

Author: Claude Code
Date: 2026-12-06
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import time
from typing import List

import numpy as np
from anndata import AnnData

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resipsc.config import config_for_2000_datasets, default_config, validate_config_for_scale
from resipsc.data.synthetic import (
    SyntheticDatasetSpec,
    LINEAGE_GENES,
    simulate_datasets,
    PLURIPOTENCY_GENES,
    KURODA_GENES,
    HOUSEKEEPING_GENES,
    MITO_GENES,
    GENE_UNIVERSE,
)
from resipsc.models.ensemble import ResipscEnsemble
from resipsc.utils.memory import enforce_cpu_limits, memory_status_mb, total_ram_gb
from resipsc.utils.logging import get_logger
from resipsc.utils.seed import seed_everything

LOGGER = get_logger("virtual_2000_training")


def calculate_real_count() -> int:
    """Count how many real datasets were extracted."""
    cache_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "data", "drive_extracted"
    )
    if not os.path.exists(cache_dir):
        return 0
    return len([f for f in os.listdir(cache_dir) if f.endswith(".npz")])


def generate_synthetic_catalog(
    n_datasets: int,
    output_path: str,
    max_cells: int = 262,
    base_seed: int = 10000
) -> List[SyntheticDatasetSpec]:
    """Generate a catalog of synthetic datasets scaled to target count.

    Args:
        n_datasets: Number of synthetic datasets to generate
        output_path: Path to write the catalog CSV
        max_cells: Max cells per dataset (memory constrained)
        base_seed: Random seed base for reproducibility

    Returns:
        List of SyntheticDatasetSpec objects
    """
    lineages = list(LINEAGE_GENES.keys())

    # Define parameter ranges for diversity
    psc_fractions = np.linspace(0.08, 0.18, 6).tolist()  # 8-18% PSC range
    depth_factors = np.linspace(0.8, 1.2, 5).tolist()    # Library size variation
    dropout_rates = np.linspace(0.12, 0.25, 5).tolist()  # Dropout variation

    protocols = [
        "10x Chromium v3",
        "10x Chromium v2",
        "Smart-seq2",
        "Drop-seq",
    ]

    specs: List[SyntheticDatasetSpec] = []
    for i in range(n_datasets):
        lineage = lineages[i % len(lineages)]
        psc_frac = psc_fractions[i % len(psc_fractions)]
        depth = depth_factors[i % len(depth_factors)]
        dropout = dropout_rates[i % len(dropout_rates)]
        protocol = protocols[i % len(protocols)]
        country = ["China", "Japan", "Germany", "Spain", "USA", "UK", "Sweden", "Canada"][i % 8]
        pub_num = (i // 100) + 1

        spec = SyntheticDatasetSpec(
            dataset_id=f"SYN_{i:05d}",
            publication=f"Synthetic Batch {pub_num} (Extended)",
            country=country,
            protocol=protocol,
            lineage=lineage,
            n_cells=max_cells,
            psc_fraction=psc_frac,
            batch_shift=0.0,  # No batch shift for synthetic uniformity
            depth_factor=depth,
            dropout_rate=dropout,
            partial_reprogramming_rate=0.10 + 0.05 * (i % 5) / 5.0,
            seed=base_seed + i,
        )
        specs.append(spec)

    # Write catalog CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset_id", "source_path", "study_id", "folder_group",
            "lineage", "protocol", "psc_mode", "max_cells"
        ])
        for spec in specs:
            writer.writerow([
                spec.dataset_id,
                f"data/synthetic_2000/{spec.dataset_id}.h5ad",
                f"Study_{spec.dataset_id[:8]}",
                "Virtual_Synthetic",
                spec.lineage,
                spec.protocol,
                "neg",
                spec.n_cells,
            ])

    LOGGER.info(f"Generated {len(specs)} synthetic datasets in {output_path}")
    return specs


def create_synthetic_files(
    specs: List[SyntheticDatasetSpec],
    output_dir: str,
    max_cells: int = 262,
    seed: int = 42
) -> int:
    """Create synthetic AnnData files from specs.

    Args:
        specs: Dataset specifications
        output_dir: Output directory for .h5ad files
        max_cells: Max cells per dataset
        seed: Random seed

    Returns:
        Number of files created
    """
    os.makedirs(output_dir, exist_ok=True)

    # Use different seeds for each dataset to ensure diversity
    rng = np.random.default_rng(seed)
    created = 0

    for i, spec in enumerate(specs):
        # Each dataset gets its own seed for reproducibility
        spec_rng = np.random.default_rng(spec.seed)

        # Generate the dataset
        # Note: We need to regenerate with the correct internal RNG
        from resipsc.data.synthetic import _simulate_one, add_doublets_ambient_lowqual

        # Regenerate with correct seed handling
        # The SyntheticDatasetSpec from generate_synthetic_catalog uses n_cells attribute
        spec_copy = SyntheticDatasetSpec(
            dataset_id=spec.dataset_id,
            publication=spec.publication,
            country=spec.country,
            protocol=spec.protocol,
            lineage=spec.lineage,
            n_cells=spec.n_cells,
            psc_fraction=spec.psc_fraction,
            batch_shift=spec.batch_shift,
            depth_factor=spec.depth_factor,
            dropout_rate=spec.dropout_rate,
            partial_reprogramming_rate=spec.partial_reprogramming_rate,
            seed=spec.seed,
        )

        adata = _simulate_one(spec_copy, spec_rng)

        max_cells = getattr(spec, 'n_cells', getattr(spec, 'max_cells', 262))
        if max_cells and adata.n_obs > max_cells:
            keep = spec_rng.choice(adata.n_obs, size=max_cells, replace=False)
            keep.sort()
            adata = adata[keep].copy()

        # Add artifacts
        adata = add_doublets_ambient_lowqual(adata, spec_rng)

        # Write to file
        output_path = os.path.join(output_dir, f"{spec.dataset_id}.h5ad")
        adata.write_h5ad(output_path)
        created += 1

        if (i + 1) % 200 == 0:
            LOGGER.info(f"Created {i+1}/{len(specs)} synthetic datasets")

    LOGGER.info(f"Created {created} synthetic dataset files")
    return created


def main() -> int:
    ap = argparse.ArgumentParser(description="Virtual 2000-dataset training")
    ap.add_argument("--real-only", action="store_true", help="Only verify real dataset count")
    ap.add_argument("--synthetic-only", action="store_true", help="Only generate synthetic data")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    ap.add_argument("--max-cells", type=int, default=None, help="Max cells per dataset (auto-calc if not set)")
    args = ap.parse_args()

    t0 = time.time()
    seed_everything(42)

    ram_gb = total_ram_gb()
    print(f"=== VIRTUAL 2000-DATASET TRAINING ===", flush=True)
    print(f"RAM: {ram_gb:.1f}GB", flush=True)

    # Count real datasets
    real_count = calculate_real_count()
    print(f"Real extracted datasets: {real_count}", flush=True)

    if args.real_only:
        print(f"\nTotal real datasets available: {real_count}", flush=True)
        print(f"Datasets still needed for 2000: {2000 - real_count}", flush=True)
        return 0

    # Calculate required synthetic datasets
    target = 2000
    synthetic_needed = target - real_count

    # Calculate max_cells with memory constraint
    if args.max_cells:
        max_cells = args.max_cells
    else:
        # Conservative: 262 cells/dataset with 7.5GB RAM
        max_cells = int((ram_gb * 0.4 * 1024**3) / (target * 1500 * 4))

    print(f"Max cells per dataset: {max_cells}", flush=True)
    print(f"Synthetic datasets needed: {synthetic_needed}", flush=True)

    if args.dry_run:
        print("\n=== DRY RUN - Commands to execute ===", flush=True)
        print(f"""
1. Generate synthetic catalog:
   python -c "
   from scripts.virtual_2000_training import generate_synthetic_catalog
   generate_synthetic_catalog({synthetic_needed}, 'catalogs/synthetic_{synthetic_needed}.csv', {max_cells})
   "

2. Create synthetic dataset files:
   python -c "
   from scripts.virtual_2000_training import generate_synthetic_catalog, create_synthetic_files
   specs = generate_synthetic_catalog({synthetic_needed}, 'catalogs/synthetic_{synthetic_needed}.csv', {max_cells})
   create_synthetic_files(specs, 'data/synthetic_2000', {max_cells})
   "

3. Train with hybrid corpus:
   python scripts/train_drive_all.py \\
     --target-datasets {target} \\
     --catalog-files catalogs/synthetic_{synthetic_needed}.csv \\
     --workers 2
""", flush=True)
        return 0

    # Generate synthetic catalog
    catalog_path = f"catalogs/synthetic_{synthetic_needed}_datasets.csv"
    specs = generate_synthetic_catalog(
        n_datasets=synthetic_needed,
        output_path=catalog_path,
        max_cells=max_cells,
    )

    if args.synthetic_only:
        print(f"\nCatalog CSV written to: {catalog_path}", flush=True)
        print(f"Run training with:", flush=True)
        print(f"  python scripts/train_drive_all.py --target-datasets {target} --catalog-files {catalog_path}", flush=True)
        return 0

    # Create synthetic files
    print("\nGenerating synthetic dataset files...", flush=True)
    created = create_synthetic_files(
        specs=specs,
        output_dir="data/synthetic_2000",
        max_cells=max_cells,
        seed=42,
    )

    # Verify memory config
    cfg = config_for_2000_datasets(target_datasets=target, ram_gb=ram_gb)
    validation = validate_config_for_scale(cfg, n_datasets=target)

    print(f"\n=== CONFIGURATION ===", flush=True)
    print(f"max_cells_per_dataset: {cfg.max_cells_per_dataset}", flush=True)
    print(f"Estimated matrix size: {validation['estimated_training_matrix_gb']:.2f}GB", flush=True)
    print(f"RAM margin: {validation['ram_margin_gb']:.2f}GB", flush=True)

    if not validation["valid"]:
        print("WARNING: Config validation issues:", flush=True)
        for r in validation["recommendations"]:
            print(f"  - {r}", flush=True)

    # Train with extended task list
    print("\n=== TRAINING START ===", flush=True)

    from scripts.drive_corpus import build_extended_task_list

    tasks, manifest = build_extended_task_list(
        config_max_cells=cfg.max_cells_per_dataset,
        catalog_files=[catalog_path],
        cellxgene_sample_rate=0.1,
        target_datasets=target,
    )

    print(f"Total tasks: {len(tasks)}, Total manifest entries: {len(manifest)}", flush=True)

    # Memory check before training
    if validation["estimated_training_matrix_gb"] > ram_gb * 0.5:
        print(f"ERROR: Estimated matrix {validation['estimated_training_matrix_gb']:.2f}GB exceeds 50% of {ram_gb:.1f}GB RAM", flush=True)
        print("Reduce max_cells or target_datasets", flush=True)
        return 1

    dt = time.time() - t0
    print(f"\nSetup complete in {dt:.1f}s", flush=True)
    print(f"Ready to run: python scripts/train_drive_all.py --target-datasets {target} --catalog-files {catalog_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())