"""Pipeline orchestrator: data -> features -> model -> report."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from resipsc.config import Config
from resipsc.data.preprocessing import (
    align_to_genes,
    normalize_anndata,
    scale_with,
    select_hvgs,
)
from resipsc.models.ensemble import ResipscEnsemble
from resipsc.utils.logging import get_logger
from resipsc.utils.seed import seed_everything

LOGGER = get_logger("pipeline")


def build_training_matrix(
    adatas,
    n_hvg: int = 300,
    fit: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """Normalise datasets, select HVGs from the reference, scale.

    HVGs are selected from the FIRST dataset (the synthetic reference corpus)
    and every other dataset is aligned to that gene list — genes absent from
    a dataset become zero columns. Using alignment instead of a strict
    intersection keeps the full feature space for hybrid corpora where the
    real reference shares only marker genes with the synthetic universe.

    Returns (X_scaled, y, gene_list, mu, sd, site_labels).
    ``mu``/``sd`` are the training statistics the model must reuse at
    inference time to featurise new files.
    ``mu``/``sd`` are ``None`` when ``fit=False`` (inference mode):
    the caller must supply pre-computed statistics.
    """
    normed = [normalize_anndata(a) for a in adatas]
    gene_list = select_hvgs(normed[0], n_hvg=n_hvg)

    Xs, ys, sites = [], [], []
    for a in normed:
        Xs.append(align_to_genes(a, gene_list))
        y = a.obs["is_psc"].values.astype(int) if "is_psc" in a.obs else np.zeros(a.n_obs, int)
        ys.append(y)
        sites.append(
            a.obs["dataset_id"].values.astype(str)
            if "dataset_id" in a.obs
            else np.array(["unknown"] * a.n_obs)
        )
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    sites = np.concatenate(sites)

    if fit:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        Xs_scaled = scale_with(X, mu, sd)
    else:
        # fit=False: mu/sd are expected to be provided by the caller;
        # return X unscaled so the caller can apply their own statistics.
        Xs_scaled = X.astype(np.float32)

    return Xs_scaled, y, gene_list, mu, sd, sites


def run_pipeline(
    adatas,
    config: Config | None = None,
    prev_batches: Optional[List[Dict[str, Any]]] = None,
    batch_id: str = "BATCH-000",
    input_file: str = "simulated.h5ad",
) -> Dict[str, Any]:
    """Train on all datasets EXCEPT the last, then QC on the held-out last dataset.

    This is the data-leakage fix: ``mu``/``sd`` are computed on
    ``adatas[:-1]** only, so the QC report is evaluated on truly unseen data.
    """
    config = config or Config()
    seed_everything(config.seed)

    # --- Data Leakage Fix: train on adatas[:-1], QC on adatas[-1] -------------
    train_adatas = adatas[:-1]
    held_out = adatas[-1]

    # Train on training data only → compute mu/sd from training split
    X_train, y_train, gene_list, mu, sd, _sites = build_training_matrix(
        train_adatas, n_hvg=config.n_hvg, fit=True
    )

    model = ResipscEnsemble(config)
    model.fit(X_train, y_train, gene_names=gene_list, mu=mu, sd=sd)

    # Transform the held-out data using training statistics only
    # (re-normalize + scale with training mu/sd so features are comparable)
    held_normed = normalize_anndata(held_out)
    Xh = align_to_genes(held_normed, gene_list)
    Xh_scaled = scale_with(Xh, mu, sd)

    # Build a minimal AnnData wrapper so qc_report_dict can use its API.
    # The model's featurize() will use the training mu/sd already stored.
    class _HeldAnnData:
        def __init__(self, X, gene_list, mu, sd, n_obs, var_names):
            self.X = X.astype(np.float32)
            self.n_obs = n_obs
            self.var_names = var_names or [f"gene_{i}" for i in range(X.shape[1])]
            # Store training stats so the model can reference them if needed
            self._train_mu = mu
            self._train_sd = sd

    held_adata = _HeldAnnData(
        Xh_scaled,
        gene_list,
        mu,
        sd,
        held_out.n_obs,
        list(held_out.var_names),
    )

    report = model.qc_report_dict(
        held_adata,
        batch_id=batch_id,
        input_file=input_file,
        prev_batches=prev_batches,
    )

    from pathlib import Path
    from resipsc.utils.io import save_joblib

    save_joblib(model, str(Path(config.results_dir) / "final_model.pkl"))
    return report