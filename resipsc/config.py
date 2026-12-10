"""Configuration for the resipsc pipeline (v3.0)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List

from resipsc.utils.memory import total_ram_gb


@dataclass
class Config:
    """Training / inference configuration.

    Profiles are auto-sized via Win32 GlobalMemoryStatusEx / /proc/meminfo
    while strictly bounding CPU threads and memory footprint.
    Decision thresholds anchor to FDA 21 CFR 1271 guidance:
    nominal release <= 0.001% residual PSC, nominal quarantine > 1.0%,
    plus AdaptiveDispositionClassifier sample-power / OOD / site bounds.
    """

    # --- feature engineering -------------------------------------------------
    n_hvg: int = 1500
    master_gene_panel: List[str] = field(default_factory=list)
    max_cells_per_dataset: int = 800
    random_state: int = 42

    # --- model hyperparameters -------------------------------------------------
    xgb_n_estimators: int = 80
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.1
    rf_n_estimators: int = 80
    svm_kernel: str = "linear"
    mlp_hidden: tuple = (64, 32)
    mlp_epochs: int = 60
    ae_epochs: int = 10
    ae_latent: int = 32
    transformer_epochs: int = 2
    transformer_dim: int = 32
    skip_transformer: bool = True

    # --- v3.0 architecture & safety controls ----------------------------------
    use_vae: bool = True
    use_bio_gate: bool = True
    use_evidential: bool = True
    use_evt: bool = True
    use_adaptive_threshold: bool = True
    evt_tail_quantile: float = 0.95
    evt_target_fpr: float = 0.008
    evt_max_threshold: float = 0.65

    # adaptive percentage classifier boundaries (PCCP-bounded)
    decision_threshold: float = 0.5
    release_max_pct: float = 0.001         # nominal anchor (%)
    hold_min_pct: float = 1.0              # nominal anchor (%)
    adaptive_min_cells: int = 1500         # min N for full statistical power
    adaptive_release_floor_pct: float = 0.0002
    adaptive_quarantine_floor_pct: float = 0.35
    adaptive_epistemic_crit: float = 0.45
    adaptive_unc_max_pct: float = 2.0

    # streaming QC defaults
    stream_chunk_size: int = 2000
    stream_max_cells: int = 100000

    # --- ensemble -------------------------------------------------------------
    classical_weight: float = 0.6
    deep_weight: float = 0.4
    # intra-classical weights: XGBoost + RandomForest + SVM
    xgb_weight: float = 0.5
    rf_weight: float = 0.25
    svm_weight: float = 0.25

    # --- spike-in evaluation ----------------------------------------------------
    spikein_ratios: tuple = (0.001, 0.01, 0.1)  # PSC cell fractions
    spikein_replicates: int = 2

    # --- misc -------------------------------------------------------------------
    n_jobs: int = min(4, max(1, (os.cpu_count() or 2) - 1))
    results_dir: str = "results"
    db_dir: str = "db"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # tuples -> lists for JSON serialisation
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        return d


def default_config() -> Config:
    """Return a Config sized for the current machine."""
    total_gb = total_ram_gb()
    if total_gb < 8.0:
        return Config(
            n_hvg=1500,
            max_cells_per_dataset=800,
            ae_epochs=10,
            transformer_epochs=2,
            xgb_n_estimators=80,
            rf_n_estimators=80,
            svm_kernel="linear",
            skip_transformer=True,
            spikein_replicates=2,
            n_jobs=min(4, max(1, (os.cpu_count() or 2) - 1)),
        )
    return Config(
        n_hvg=1500,
        max_cells_per_dataset=1200,
        ae_epochs=15,
        transformer_epochs=3,
        xgb_n_estimators=100,
        rf_n_estimators=100,
        svm_kernel="linear",
        skip_transformer=True,
        spikein_replicates=3,
        n_jobs=min(4, max(1, (os.cpu_count() or 2) - 1)),
    )


def config_for_2000_datasets(
    target_datasets: int = 2000,
    ram_gb: float = None,
    cell_multiplier: float = 1.0,
) -> Config:
    """Generate a Config optimized for 2000+ datasets.

    This config scales max_cells_per_dataset based on available RAM to ensure
    the training matrix fits within memory constraints. Memory formula:
    total_cells * n_features * 4 bytes (float32) / 1024^3 = GB

    Args:
        target_datasets: Target number of datasets (default 2000)
        ram_gb: RAM in GB (auto-detected if None)
        cell_multiplier: Cell count multiplier for tuning (1.0 = baseline)

    Returns:
        Config optimized for 2000-dataset scale
    """
    if ram_gb is None:
        ram_gb = total_ram_gb()

    # Memory budgeting: use at most 40% of RAM for training matrix
    # with 1500 genes and float32 = 4 bytes per value
    # max_cells = (ram_gb * 0.4 * 1024^3) / (target_datasets * 1500 * 4)
    # Leave 40% headroom for model training overhead
    max_cells = int((ram_gb * 0.4 * 1024 * 1024 * 1024) / (target_datasets * 1500 * 4))

    # Ensure reasonable bounds based on typical biology
    max_cells = min(max_cells, 2000)  # Cap at 2000 cells per dataset
    max_cells = max(max_cells, 100)   # Minimum 100 cells per dataset

    # Apply cell_multiplier if specified
    max_cells = int(max_cells * cell_multiplier)

    # Scale n_jobs for parallelization (respect CPU limits)
    n_jobs = min(8, max(4, (os.cpu_count() or 4) - 2))

    # Adjust training parameters based on RAM
    ae_epochs = 15 if ram_gb >= 16 else 10
    transformer_epochs = 3 if ram_gb >= 16 else 2
    xgb_n_estimators = 100 if ram_gb >= 16 else 80
    rf_n_estimators = 100 if ram_gb >= 16 else 80

    # For 2000 datasets, we keep transformer disabled due to scale
    # (can be enabled if memory permits and needed)
    skip_transformer = True

    return Config(
        n_hvg=1500,
        max_cells_per_dataset=max_cells,
        random_state=42,
        xgb_n_estimators=xgb_n_estimators,
        xgb_max_depth=4,
        xgb_learning_rate=0.1,
        rf_n_estimators=rf_n_estimators,
        svm_kernel="linear",
        mlp_hidden=(64, 32) if ram_gb < 16 else (128, 64),
        mlp_epochs=60 if ram_gb < 16 else 80,
        ae_epochs=ae_epochs,
        ae_latent=32,
        transformer_epochs=transformer_epochs,
        transformer_dim=32,
        skip_transformer=skip_transformer,
    )


def validate_config_for_scale(config: Config, n_datasets: int) -> Dict[str, Any]:
    """Validate that config can handle the specified number of datasets.

    Returns a dict with validation results and recommendations.
    """
    ram_gb = total_ram_gb()
    n_jobs = config.n_jobs or 4

    # Estimate memory usage (conservative)
    cells_per_dataset = config.max_cells_per_dataset
    total_cells_est = cells_per_dataset * n_datasets
    training_matrix_mb = total_cells_est * 1500 * 4 / 1024 / 1024  # float32

    results = {
        "valid": True,
        "ram_gb": ram_gb,
        "estimated_total_cells": total_cells_est,
        "estimated_training_matrix_mb": training_matrix_mb,
        "estimated_training_matrix_gb": training_matrix_mb / 1024,
        "ram_margin_gb": ram_gb - training_matrix_mb / 1024,
        "recommendations": [],
    }

    # Check if RAM is sufficient (need 3x for safety margin)
    if training_matrix_mb / 1024 > ram_gb * 0.5:
        results["valid"] = False
        results["recommendations"].append(
            f"RAM insufficient: training matrix ~{training_matrix_mb/1024:.1f}GB exceeds 50% of {ram_gb:.1f}GB RAM"
        )

    if n_datasets > 500:
        results["recommendations"].append(
            "Consider streaming/chunked matrix assembly for 500+ datasets"
        )

    if n_jobs < 4:
        results["recommendations"].append(
            f"Increase n_jobs (currently {n_jobs}) for better parallelization"
        )

    return results
