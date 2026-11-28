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
