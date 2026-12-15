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


def load_eval_anndatas_from_npz(cache_dir: str, real_only: bool = True, max_units: int = 40):
    """Load extracted .npz corpus units as lightweight AnnData objects for ICH Q5E evaluation."""
    import anndata as ad
    from scripts.drive_corpus import load_unit_npz
    from scripts.train_drive_all import _is_synthetic_unit

    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(f"Evaluation NPZ directory not found: {cache_dir}")

    ads = []
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith(".npz"):
            continue
        u = load_unit_npz(os.path.join(cache_dir, fname))
        if u["X"].shape[0] == 0:
            continue
        if real_only and _is_synthetic_unit(u):
            continue
        a = ad.AnnData(X=u["X"])
        a.var_names = list(u["genes"])
        a.obs_names = [f"{u['unit_id']}_{i}" for i in range(u["X"].shape[0])]
        a.obs["is_psc"] = np.asarray(u["y"], dtype=int)
        a.obs["study_id"] = np.asarray(u["study_ids"], dtype=str)
        ads.append(a)
        if len(ads) >= max_units:
            break
    if not ads:
        raise ValueError(f"No valid evaluation units found in {cache_dir}")
    return ads


def score_model_symmetrically(model, ads) -> np.ndarray:
    """Score an AnnData corpus consistently using score_chunk when supported."""
    if hasattr(model, "score_chunk"):
        return np.concatenate([np.asarray(model.score_chunk(a)["p"], dtype=np.float32) for a in ads])
    X_m, _ = featurize_all(model, ads)
    return np.asarray(model.predict_proba(X_m)[:, 1], dtype=np.float32)


def _resolve_model_threshold(model, override: float | None = None) -> float:
    if override is not None:
        return float(override)
    if hasattr(model, "effective_threshold"):
        return float(model.effective_threshold())
    return 0.5


def run_comparability(
    old_model,
    new_model,
    old_path: str,
    new_path: str,
    eval_cache_dir: str | None = None,
    threshold: float | None = None,
    out_dir: str = "results",
    audit_db_path: str = "db/audit.db",
    log_audit: bool = True,
) -> tuple[dict, str]:
    """Run symmetric ICH Q5E comparability on real NPZ units (when given) or golden corpus."""
    from resipsc.validation.comparability import ComparabilityEngine

    t0 = time.time()
    if eval_cache_dir:
        ads = load_eval_anndatas_from_npz(eval_cache_dir, real_only=True)
        eval_source = f"real_npz:{eval_cache_dir}"
    else:
        ads, _ = golden_dataset()
        eval_source = "golden_dataset"

    yg = np.concatenate([a.obs["is_psc"].values.astype(int) for a in ads])
    p_old = score_model_symmetrically(old_model, ads)
    p_new = score_model_symmetrically(new_model, ads)

    n_cmp = min(len(p_old), len(p_new), len(yg))
    p_old = p_old[:n_cmp]
    p_new = p_new[:n_cmp]
    yg = yg[:n_cmp]

    thr_old = _resolve_model_threshold(old_model, threshold)
    thr_new = _resolve_model_threshold(new_model, threshold)
    ce = ComparabilityEngine(
        decision_threshold=thr_new,
        old_threshold=thr_old,
        new_threshold=thr_new,
    )
    comparison = ce.compare(
        yg,
        p_old,
        p_new,
        old_version=f"resipsc@{os.path.getmtime(old_path):.0f}",
        new_version=f"candidate@{os.path.getmtime(new_path):.0f}",
    )
    comparison["old_model_path"] = old_path
    comparison["new_model_path"] = new_path
    comparison["eval_source"] = eval_source
    comparison["old_auc"] = round(float(roc_auc_score(yg, p_old)), 4) if len(np.unique(yg)) == 2 else None
    comparison["new_auc"] = round(float(roc_auc_score(yg, p_new)), 4) if len(np.unique(yg)) == 2 else None
    comparison["golden_n"] = int(len(yg))
    comparison["runtime_seconds"] = round(time.time() - t0, 1)

    report = build_comparability_report(comparison, out_dir=out_dir)

    if log_audit:
        trail = AuditTrail(db_path=audit_db_path)
        trail.log(
            "comparability_study",
            "model",
            os.path.basename(new_path),
            new_value={
                "verdict": comparison["verdict"],
                "kappa": comparison["cohens_kappa"],
                "sens_delta": comparison["sensitivity_delta"],
                "eval_source": eval_source,
            },
            reason="ICH Q5E promotion gate",
            user_id="qa_officer",
        )
    return comparison, report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="results/final_model.pkl")
    ap.add_argument("--new", default=None)
    ap.add_argument("--train-candidate", action="store_true")
    ap.add_argument("--eval-npz-dir", default=None, help="Optional real extracted .npz directory for evaluation")
    ap.add_argument("--threshold", type=float, default=None, help="Override decision threshold (defaults to model EVT cutoff)")
    args = ap.parse_args()

    ads, cfg = golden_dataset() if not args.eval_npz_dir else (None, default_config())

    old_path = _validate_model_path(args.old)
    old_model = load_pickle(old_path)
    new_path = _validate_model_path(args.new) if args.new else None
    if new_path:
        new_model = load_pickle(new_path)
    else:
        LOGGER.info("training candidate model (seed 123) for comparability")
        if ads is None:
            ads = load_eval_anndatas_from_npz(args.eval_npz_dir, real_only=True)
        X, y, genes, mu, sd, _sites = build_training_matrix(ads, n_hvg=cfg.n_hvg)
        cand_cfg = default_config()
        cand_cfg.random_state = 123
        seed_everything(123)
        new_model = ResipscEnsemble(cand_cfg)
        new_model.fit(X, y, gene_names=genes, mu=mu, sd=sd)
        new_model.quantification = dict(getattr(old_model, "quantification") or {})
        os.makedirs("results/candidates", exist_ok=True)
        new_path = "results/candidates/candidate_seed123.pkl"
        save_pickle(new_model, new_path)

    comparison, report = run_comparability(
        old_model=old_model,
        new_model=new_model,
        old_path=old_path,
        new_path=new_path,
        eval_cache_dir=args.eval_npz_dir,
        threshold=args.threshold,
        out_dir="results",
        audit_db_path="db/audit.db",
        log_audit=True,
    )
    print(json.dumps({"status": "ok", "comparison": comparison, "report": report}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
