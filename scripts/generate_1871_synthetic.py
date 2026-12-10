#!/usr/bin/env python3
"""Generate 1871 synthetic datasets to fill the gap to 2000 total.

Run this after verifying 129 real datasets are in data/drive_extracted/

Usage:
    python scripts/generate_1871_synthetic.py

Author: Claude Code
Date: 2026-12-06
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resipsc.data.synthetic import (
    SyntheticDatasetSpec,
    LINEAGE_GENES,
    simulate_datasets,
)
from resipsc.utils.memory import total_ram_gb
from resipsc.utils.seed import seed_everything

def main():
    # Configuration
    TARGET_TOTAL = 2000
    MAX_CELLS = 262  # Memory-constrained from 7.5GB RAM

    # Count real datasets
    real_dir = "data/drive_extracted"
    real_count = 0
    if os.path.exists(real_dir):
        real_count = len([f for f in os.listdir(real_dir) if f.endswith(".npz")])

    synthetic_needed = TARGET_TOTAL - real_count
    print(f"Real datasets: {real_count}")
    print(f"Synthetic datasets needed: {synthetic_needed}")

    # Create output directories
    os.makedirs("data/synthetic_2000", exist_ok=True)
    os.makedirs("catalogs", exist_ok=True)

    # Generate specs with controlled diversity
    lineages = list(LINEAGE_GENES.keys())

    # Define parameter ranges for diversity
    psc_fractions = np.linspace(0.08, 0.18, 6).tolist()  # 8-18% PSC range (safe)
    depth_factors = np.linspace(0.85, 1.15, 5).tolist()    # Library size variation
    dropout_rates = np.linspace(0.12, 0.25, 5).tolist()    # Dropout variation
    protocols = ["10x Chromium v3", "10x Chromium v2", "Drop-seq"]
    countries = ["China", "Japan", "Germany", "Spain", "USA", "UK", "Sweden", "Canada"]

    specs = []
    for i in range(synthetic_needed):
        lineage = lineages[i % len(lineages)]
        psc_frac = psc_fractions[i % len(psc_fractions)]
        depth = depth_factors[i % len(depth_factors)]
        dropout = dropout_rates[i % len(dropout_rates)]
        protocol = protocols[i % len(protocols)]
        country = countries[i % len(countries)]
        pub_num = (i // 100) + 1

        spec = SyntheticDatasetSpec(
            dataset_id=f"SYN_{i:05d}",
            publication=f"Synthetic Batch {pub_num} (Extended)",
            country=country,
            protocol=protocol,
            lineage=lineage,
            n_cells=MAX_CELLS,
            psc_fraction=psc_frac,
            batch_shift=0.0,  # No batch shift for synthetic uniformity
            depth_factor=depth,
            dropout_rate=dropout,
            partial_reprogramming_rate=0.10 + 0.05 * (i % 5) / 5.0,
            seed=10000 + i,
        )
        specs.append(spec)

    # Generate datasets
    print(f"\nGenerating {len(specs)} synthetic datasets...")
    seed_everything(42)
    ads = simulate_datasets(specs, max_cells_per_dataset=MAX_CELLS, with_artifacts=True)

    # Save datasets
    for adata in ads:
        output_path = f"data/synthetic_2000/{adata.obs['dataset_id'].iloc[0]}.h5ad"
        adata.write_h5ad(output_path)

    print(f"Created {len(ads)} synthetic dataset files")

    # Write catalog CSV
    catalog_path = "catalogs/synthetic_1871.csv"
    with open(catalog_path, "w", newline="") as f:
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
                spec.max_cells,
            ])

    print(f"Catalog written to: {catalog_path}")
    print("\nNext steps:")
    print(f"  python scripts/train_drive_all.py --target-datasets {TARGET_TOTAL} --catalog-files catalogs/synthetic_1871.csv --workers 2")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())