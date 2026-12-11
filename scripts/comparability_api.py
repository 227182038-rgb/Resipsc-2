#!/usr/bin/env python3
"""comparability_api.py — ICH Q5E comparability run for the API route.

Compares the current production model (results/final_model.pkl) against a
candidate model. If --old/--new paths are given they are used; otherwise the
candidate is freshly trained with seed 123 (a realistic promotion-gate demo).

Usage:
  python scripts/comparability_api.py [--old PATH] [--new PATH] [--train-candidate]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics import roc_auc_score

from resipsc.compliance.audit import AuditTrail
from resipsc.compliance.comparability_report import build_comparability_report
from resipsc.config import default_config
from resipsc.data.synthetic import simulate_datasets
from resipsc.models.ensemble import ResipscEnsemble
from resipsc.pipeline import build_training_matrix
from resipsc.utils.io import load_pickle, save_pickle
from resipsc.utils.logging import get_logger
from resipsc.utils.seed import seed_everything

LOGGER = get_logger("comparability_api")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _validate_model_path(raw_path: str) -> str:
    if not raw_path or "\x00" in raw_path or ".." in raw_path:
        raise ValueError("Invalid model path")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = Path(PROJECT_ROOT) / candidate
    resolved = candidate.resolve()
    allowed_roots = [
        (Path(PROJECT_ROOT) / "results").resolve(),
        (Path(PROJECT_ROOT) / "models").resolve(),
    ]
    if not any(resolved.is_relative_to(r) for r in allowed_roots):
        raise ValueError("Model path must reside under results/ or models/")
    if resolved.suffix.lower() not in (".pkl", ".joblib"):
        raise ValueError("Model path must have .pkl or .joblib extension")
    if not resolved.is_file():
        raise FileNotFoundError(f"Model file not found: {resolved}")
    return str(resolved)



def golden_dataset():
    """Frozen golden evaluation corpus (same seeds every time)."""
    seed_everything(42)
    cfg = default_config()
    ads = simulate_datasets(max_cells_per_dataset=cfg.max_cells_per_dataset, seed=42)
    return ads, cfg


def featurize_all(model, ads):
    Xs, ys = [], []
    for a in ads:
        X, _ = model.featurize(a)
        Xs.append(X)
        ys.append(a.obs["is_psc"].values.astype(int))
    return np.vstack(Xs), np.concatenate(ys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="results/final_model.pkl")
    ap.add_argument("--new", default=None)
    ap.add_argument("--train-candidate", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ads, cfg = golden_dataset()

    old_path = _validate_model_path(args.old)
    old_model = load_pickle(old_path)
    new_path = _validate_model_path(args.new) if args.new else None
    if new_path:
        new_model = load_pickle(new_path)
    else:
        # train a realistic candidate with a different seed
        LOGGER.info("training candidate model (seed 123) for comparability")
        X, y, genes, mu, sd, sites = build_training_matrix(ads, n_hvg=cfg.n_hvg)
        cand_cfg = default_config()
        cand_cfg.random_state = 123
        seed_everything(123)
        new_model = ResipscEnsemble(cand_cfg)
        new_model.fit(X, y, gene_names=genes, mu=mu, sd=sd)
        new_model.quantification = dict(getattr(old_model, "quantification") or {})
        os.makedirs("results/candidates", exist_ok=True)
        new_path = "results/candidates/candidate_seed123.pkl"
        save_pickle(new_model, new_path)

    X_old, yg = featurize_all(old_model, ads)
    p_old = old_model.predict_proba(X_old)[:, 1]

    if hasattr(new_model, "score_chunk"):
        p_new = np.concatenate(
            [np.asarray(new_model.score_chunk(a)["p"], dtype=np.float32) for a in ads]
        )
    else:
        X_new, _ = featurize_all(new_model, ads)
        p_new = new_model.predict_proba(X_new)[:, 1]

    if len(p_new) != len(p_old):
        n_cmp = min(len(p_old), len(p_new), len(yg))
        p_old = p_old[:n_cmp]
        p_new = p_new[:n_cmp]
        yg = yg[:n_cmp]

    from resipsc.validation.comparability import ComparabilityEngine

    ce = ComparabilityEngine()
    comparison = ce.compare(
        yg, p_old, p_new,
        old_version=f"resipsc@{os.path.getmtime(old_path):.0f}",
        new_version=f"candidate@{os.path.getmtime(new_path):.0f}",
    )
    comparison["old_model_path"] = old_path
    comparison["new_model_path"] = new_path
    comparison["old_auc"] = round(float(roc_auc_score(yg, p_old)), 4)
    comparison["new_auc"] = round(float(roc_auc_score(yg, p_new)), 4)
    comparison["golden_n"] = int(len(yg))
    comparison["runtime_seconds"] = round(time.time() - t0, 1)
    report = build_comparability_report(comparison, out_dir="results")

    trail = AuditTrail()
    trail.log("comparability_study", "model", os.path.basename(new_path),
              new_value={"verdict": comparison["verdict"],
                         "kappa": comparison["cohens_kappa"],
                         "sens_delta": comparison["sensitivity_delta"]},
              reason="ICH Q5E promotion gate", user_id="qa_officer")

    print(json.dumps({"status": "ok", "comparison": comparison, "report": report}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
