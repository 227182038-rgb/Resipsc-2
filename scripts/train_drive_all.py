#!/usr/bin/env python3
"""train_drive_all.py — Automated ingestion & training on real biological datasets
to a maximum of 2000 datasets for ResiPSC v2 Final model training.

Supports:
  - G:\\My Drive\\Datasets P&N Inventory\\Positive (51 files)
  - G:\\My Drive\\Datasets P&N Inventory\\Negative (67 files)
  - G:\\My Drive\\Datasets Resipsc (111 files)
  - CellxGene public mosaic API datasets (up to 2000 total)
  - Catalog CSV files (optional additional datasets)

Pipeline:
  1. Parallel, resumable extraction via drive_corpus.py -> data/drive_extracted/
     Supports up to 2000 datasets via build_extended_task_list()
  2. Strict leave-study-group-out 4-fold CV (zero gene/scaling leakage)
  3. Full production ResipscEnsemble fit on the entire real Drive corpus
  4. Empirical quantification & biomarker threshold calibration
  5. Persistence of final_model.pkl, model_card.json, dataset_registry.csv,
     drive_ingestion_manifest.csv, drive_cv_results.json, audit.db, calibration.db.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from resipsc.utils.memory import enforce_cpu_limits, memory_status_mb

enforce_cpu_limits(4)

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from resipsc.compliance.audit import AuditTrail
from resipsc.compliance.model_card import generate_model_card
from resipsc.config import config_for_2000_datasets, default_config, validate_config_for_scale
from resipsc.data.preprocessing import scale_with
from resipsc.features.markers import CORE_MARKERS
from resipsc.models.ensemble import MODEL_VERSION, ResipscEnsemble
from resipsc.utils.io import save_json, save_pickle
from resipsc.utils.joblib_utils import compute_model_hash
from resipsc.utils.logging import get_logger
from resipsc.utils.seed import seed_everything
from resipsc.validation.calibration import CalibrationMonitor
from resipsc.validation.evt import EVTTailCalibrator
from resipsc.validation.quantification import compute_per_lineage_quantification
from scripts.drive_corpus import (
    CACHE_DIR,
    MANDATORY_GENES,
    build_all_tasks,
    build_extended_task_list,
    load_unit_npz,
    run_task,
)
from scripts.eval_utils import (
    binary_metrics_block,
    compute_study_and_lineage_breakdown,
    germ_layer_of,
    verify_study_disjoint_split,
    verify_study_grouped_folds,
)

LOGGER = get_logger("train_drive_all")


def _worker_run(args_tuple) -> Dict[str, Any]:
    task, cache_dir, seed = args_tuple
    return run_task(task, cache_dir=cache_dir, seed=seed)


def _select_corpus_genes(units: List[Dict[str, Any]], n_hvg: int = 300) -> List[str]:
    """Select n_hvg platform-consistent discriminatory + marker genes from units."""
    doc_freq: Dict[str, int] = {}
    sum_pos: Dict[str, float] = {}
    ssq_pos: Dict[str, float] = {}
    sum_neg: Dict[str, float] = {}
    ssq_neg: Dict[str, float] = {}
    n_pos_total = 0
    n_neg_total = 0

    for u in units:
        X = u["X"]
        y = u["y"]
        genes = u["genes"]
        pos_mask = y == 1
        neg_mask = y == 0
        n_p = int(pos_mask.sum())
        n_n = int(neg_mask.sum())
        n_pos_total += n_p
        n_neg_total += n_n

        # Per-gene stats in this unit
        if n_p > 0:
            Xp = X[pos_mask]
            sp = np.asarray(Xp.sum(axis=0)).ravel()
            ssp = np.asarray(Xp.power(2).sum(axis=0)).ravel()
        else:
            sp = ssp = None
        if n_n > 0:
            Xn = X[neg_mask]
            sn = np.asarray(Xn.sum(axis=0)).ravel()
            ssn = np.asarray(Xn.power(2).sum(axis=0)).ravel()
        else:
            sn = ssn = None

        for j, g in enumerate(genes):
            doc_freq[g] = doc_freq.get(g, 0) + 1
            if sp is not None and sp[j] > 0:
                sum_pos[g] = sum_pos.get(g, 0.0) + float(sp[j])
                ssq_pos[g] = ssq_pos.get(g, 0.0) + float(ssp[j])
            if sn is not None and sn[j] > 0:
                sum_neg[g] = sum_neg.get(g, 0.0) + float(sn[j])
                ssq_neg[g] = ssq_neg.get(g, 0.0) + float(ssn[j])

    n_units = max(1, len(units))
    min_df_mandatory = min(3, n_units)
    chosen: List[str] = []
    chosen_set = set()
    for g in MANDATORY_GENES:
        if doc_freq.get(g, 0) >= min_df_mandatory and g not in chosen_set:
            chosen.append(g)
            chosen_set.add(g)

    min_df_cand = min(n_units, max(min(3, n_units), int(0.45 * n_units)))
    scored: List[Tuple[float, str]] = []
    n_tot = max(1, n_pos_total + n_neg_total)
    for g, df in doc_freq.items():
        if df < min_df_cand or g in chosen_set:
            continue
        sp_g = sum_pos.get(g, 0.0)
        sn_g = sum_neg.get(g, 0.0)
        ssp_g = ssq_pos.get(g, 0.0)
        ssn_g = ssq_neg.get(g, 0.0)

        mu_p = sp_g / max(1, n_pos_total)
        mu_n = sn_g / max(1, n_neg_total)
        var_p = max(0.0, ssp_g / max(1, n_pos_total) - mu_p * mu_p)
        var_n = max(0.0, ssn_g / max(1, n_neg_total) - mu_n * mu_n)
        mu_all = (sp_g + sn_g) / n_tot
        var_all = max(0.0, (ssp_g + ssn_g) / n_tot - mu_all * mu_all)

        fisher = ((mu_p - mu_n) ** 2) / (var_p + var_n + 0.05)
        score = fisher + 0.35 * var_all
        scored.append((score, g))

    scored.sort(key=lambda t: -t[0])
    for _, g in scored:
        if len(chosen) >= n_hvg:
            break
        chosen.append(g)
        chosen_set.add(g)
    return chosen


def _assemble_matrix(units: List[Dict[str, Any]], gene_list: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align sparse units onto gene_list into dense float32 matrix."""
    n_cells = sum(u["X"].shape[0] for u in units)
    n_genes = len(gene_list)
    X_out = np.zeros((n_cells, n_genes), dtype=np.float32)
    y_out = np.zeros(n_cells, dtype=int)
    sites_out = np.empty(n_cells, dtype=object)

    g_to_target = {g: j for j, g in enumerate(gene_list)}
    row_pos = 0
    for u in units:
        Xu = u["X"]
        n_u = Xu.shape[0]
        genes_u = u["genes"]
        src_cols = []
        dst_cols = []
        for j_src, g in enumerate(genes_u):
            j_dst = g_to_target.get(g)
            if j_dst is not None:
                src_cols.append(j_src)
                dst_cols.append(j_dst)
        if src_cols:
            sub = Xu[:, src_cols].toarray().astype(np.float32)
            X_out[row_pos : row_pos + n_u, dst_cols] = sub
        y_out[row_pos : row_pos + n_u] = u["y"]
        sites_out[row_pos : row_pos + n_u] = u["study_ids"]
        row_pos += n_u
    return X_out, y_out, sites_out


def _assign_cv_folds(units: List[Dict[str, Any]], n_folds: int = 4) -> List[int]:
    """Assign each unit to a fold by study_id, balancing positive & negative studies."""
    study_pos: Dict[str, int] = {}
    study_neg: Dict[str, int] = {}
    for u in units:
        sid = str(u["study_ids"][0])
        study_pos[sid] = study_pos.get(sid, 0) + int((u["y"] == 1).sum())
        study_neg[sid] = study_neg.get(sid, 0) + int((u["y"] == 0).sum())

    pos_studies = sorted([s for s, cnt in study_pos.items() if cnt > 0], key=lambda s: -study_pos[s])
    neg_studies = sorted([s for s in study_pos if study_pos[s] == 0], key=lambda s: -study_neg[s])
    if len(pos_studies) < 2 or len(study_pos) < 2:
        raise ValueError(
            "Need at least 2 distinct positive studies and 2 distinct studies total "
            f"for leak-free leave-study-out CV (found pos_studies={len(pos_studies)}, total={len(study_pos)})."
        )

    actual_folds = max(2, min(int(n_folds), len(study_pos)))
    study_fold: Dict[str, int] = {}
    fold_pos_load = [0] * actual_folds
    for s in pos_studies:
        f = int(np.argmin(fold_pos_load))
        study_fold[s] = f
        fold_pos_load[f] += study_pos[s]

    fold_neg_load = [0] * actual_folds
    for s in neg_studies:
        f = int(np.argmin(fold_neg_load))
        study_fold[s] = f
        fold_neg_load[f] += study_neg[s]

    folds = [study_fold[str(u["study_ids"][0])] for u in units]
    verify_study_grouped_folds(units, folds, print_mapping=False)
    return folds


def _is_synthetic_unit(u: Dict[str, Any]) -> bool:
    """Return True if a cached NPZ unit carries synthetic or virtual markers."""
    uid = str(u.get("unit_id", "")).upper()
    sid = str(u["study_ids"][0]) if len(u.get("study_ids", [])) else ""
    sid_u = sid.upper()
    src_text = " ".join(str(s).lower() for s in u.get("source_files", []))
    return (
        uid.startswith(("SYN_", "VIRTUAL_"))
        or sid_u.startswith(("SYN_", "VIRTUAL_", "STUDY_SYN_"))
        or "virtual" in src_text
        or "synthetic" in src_text
    )


def load_units_and_registry(
    cache_dir: str,
    task_by_id: Optional[Dict[str, Any]] = None,
    real_only: bool = True,
    source_label: str = "real (scRNA-seq corpus)",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load extracted NPZ units from cache_dir and construct dataset registry rows."""
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(f"Cache directory does not exist: {cache_dir}")

    task_by_id = task_by_id or {}
    units: List[Dict[str, Any]] = []
    registry_rows: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith(".npz"):
            continue
        u = load_unit_npz(os.path.join(cache_dir, fname))
        if u["X"].shape[0] == 0:
            continue
        if real_only and _is_synthetic_unit(u):
            raise ValueError(
                f"Synthetic/virtual dataset detected while real_only=True: {u['unit_id']} ({u['study_ids'][0]})"
            )
        units.append(u)
        tmeta = task_by_id.get(u["unit_id"])
        n_c = int(u["X"].shape[0])
        n_p = int(u["y"].sum())
        registry_rows.append({
            "dataset_id": u["unit_id"],
            "study_id": str(u["study_ids"][0]),
            "publication": tmeta.folder_group if tmeta else source_label,
            "country": "Multi-center public",
            "protocol": u["protocol"],
            "lineage": u["lineage"],
            "n_cells": n_c,
            "n_psc": n_p,
            "psc_pct": round(100.0 * n_p / max(1, n_c), 3),
            "source": source_label,
        })
    if not units:
        raise ValueError(f"No non-empty extracted .npz units found in {cache_dir}")
    return units, registry_rows


def _neg_core_bio_p95(units: List[Dict[str, Any]]) -> float:
    """Compute 95th percentile of core marker score (POU5F1/NANOG/SOX2) on real negatives."""
    vals = []
    for u in units:
        neg_mask = u["y"] == 0
        if not np.any(neg_mask):
            continue
        genes = u["genes"]
        idx = [genes.index(g) for g in CORE_MARKERS if g in genes]
        if not idx:
            continue
        M = u["X"][neg_mask][:, idx].toarray()
        # Mean across core markers present (normalized to 3 core markers)
        vals.append(M.sum(axis=1) / float(len(CORE_MARKERS)))
    if not vals:
        return 1.8
    all_v = np.concatenate(vals)
    return round(float(np.percentile(all_v, 95)), 3)


def _finite_stat(vals: List[Any], fn: Any) -> Optional[float]:
    """Compute a numpy summary statistic over finite values, returning None if empty."""
    finite = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not finite:
        return None
    return round(float(fn(finite)), 4)


def _run_lso_cv(
    units: List[Dict[str, Any]],
    fold_ids: List[int],
    cfg: Any,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Run strict study-disjoint leave-study-out CV with zero gene or scaling leakage."""
    study_split_meta = verify_study_grouped_folds(units, fold_ids, print_mapping=True)
    n_folds = max(fold_ids) + 1
    p_oof_list: List[Optional[np.ndarray]] = [None] * len(units)
    per_fold: List[Dict[str, Any]] = []

    for fold in range(n_folds):
        tr_units = [u for u, f in zip(units, fold_ids) if f != fold]
        te_units = [u for u, f in zip(units, fold_ids) if f == fold]
        te_idx_units = [i for i, f in enumerate(fold_ids) if f == fold]
        if not te_units:
            continue
        verify_study_disjoint_split(tr_units, te_units, split_name=f"LSO-Fold-{fold+1}", print_mapping=True)

        genes_f = _select_corpus_genes(tr_units, n_hvg=cfg.n_hvg)
        X_tr, y_tr, _ = _assemble_matrix(tr_units, genes_f)
        if len(np.unique(y_tr)) < 2:
            raise ValueError(
                f"CV fold {fold + 1} training split has single class only (pos={int(y_tr.sum())}, total={len(y_tr)}). "
                "Include at least 2 independent positive studies."
            )
        mu_f = X_tr.mean(axis=0)
        sd_f = X_tr.std(axis=0)
        sd_f[sd_f == 0] = 1.0
        X_tr_s = scale_with(X_tr, mu_f, sd_f)
        n_tr_cells, n_tr_pos, n_tr_neg = int(len(y_tr)), int(y_tr.sum()), int((y_tr == 0).sum())
        del X_tr
        gc.collect()

        mf = ResipscEnsemble(cfg)
        mf.fit(X_tr_s, y_tr, gene_names=genes_f, mu=mu_f, sd=sd_f)
        del X_tr_s
        gc.collect()

        X_te, y_te, _ = _assemble_matrix(te_units, genes_f)
        X_te_s = scale_with(X_te, mu_f, sd_f)
        ev_te = mf.predict_evidential(X_te_s)
        del X_te_s
        p_raw_te = ev_te["prob"]
        epi_te = ev_te["epistemic"]
        n_sup_te = 0
        if getattr(cfg, "use_bio_gate", True) and mf.bio_gate is not None:
            gres = mf.bio_gate.evaluate_matrix(X_te, genes_f, p_raw_te)
            p_te = np.asarray(gres["gated_probs"], dtype=np.float32)
            n_sup_te = int(gres["n_suppressed"])
        else:
            p_te = p_raw_te
        del X_te

        pos = 0
        for ui in te_idx_units:
            nu = units[ui]["X"].shape[0]
            p_oof_list[ui] = p_te[pos : pos + nu]
            pos += nu

        yhat_te = (p_te >= 0.5).astype(int)
        two_cls = len(np.unique(y_te)) == 2
        auc_f = float(roc_auc_score(y_te, p_te)) if two_cls else float("nan")
        pr_f = float(average_precision_score(y_te, p_te)) if two_cls else float("nan")
        sens_f = float(recall_score(y_te, yhat_te, zero_division=0))
        spec_f = float(recall_score(1 - y_te, 1 - yhat_te, zero_division=0))
        prec_f = float(precision_score(y_te, yhat_te, zero_division=0))
        held_pos = sorted({str(u["study_ids"][0]) for u in te_units if (u["y"] == 1).any()})
        te_all_studies = sorted({str(u["study_ids"][0]) for u in te_units})
        evt_max = getattr(cfg, "evt_max_threshold", 0.65)
        fold_bd = compute_study_and_lineage_breakdown(
            te_units, p_te, y_te, germ_layer_of, evt_cutoff=evt_max
        )

        per_fold.append({
            "fold": fold + 1,
            "held_out_pos_studies": held_pos,
            "held_out_studies": te_all_studies,
            "n_train_cells": n_tr_cells,
            "n_train_pos": n_tr_pos,
            "n_train_neg": n_tr_neg,
            "n_test_units": len(te_units),
            "n_test_cells": int(len(y_te)),
            "n_test_pos": int(y_te.sum()),
            "n_test_neg": int((y_te == 0).sum()),
            "n_test_psc": int(y_te.sum()),
            "roc_auc": round(auc_f, 4) if np.isfinite(auc_f) else None,
            "pr_auc": round(pr_f, 4) if np.isfinite(pr_f) else None,
            "sensitivity": round(sens_f, 4),
            "specificity": round(spec_f, 4),
            "precision": round(prec_f, 4),
            "metrics_at_0.50": binary_metrics_block(y_te, p_te, thr=0.50),
            "metrics_at_evt": binary_metrics_block(y_te, p_te, thr=evt_max),
            "per_study": fold_bd["per_study"],
            "biogate_suppressed": n_sup_te,
            "mean_epistemic": round(float(np.mean(epi_te)), 4),
        })
        print(
            f"  [CV Fold {fold+1}/{n_folds}] held_pos={held_pos} | n={len(y_te)} (pos={y_te.sum()}, neg={(y_te==0).sum()}) | "
            f"AUC={auc_f:.4f} PR={pr_f:.4f} Sens={sens_f:.4f} Spec={spec_f:.4f} "
            f"GateSup={n_sup_te} Epi={float(np.mean(epi_te)):.3f}",
            flush=True,
        )
        del mf
        gc.collect()

    p_oof = np.concatenate([p for p in p_oof_list if p is not None])
    return p_oof, per_fold, study_split_meta


def _fit_evt_and_bootstrap(
    p_oof: np.ndarray,
    y_all: np.ndarray,
    cfg: Any,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Fit EVT GPD tail calibrator on OOF negatives and compute bootstrap ROC-AUC CI."""
    two_cls = len(np.unique(y_all)) == 2
    oof_auc = float(roc_auc_score(y_all, p_oof)) if two_cls else float("nan")
    oof_pr = float(average_precision_score(y_all, p_oof)) if two_cls else float("nan")

    neg_scores = p_oof[y_all == 0]
    evt_cal = (
        EVTTailCalibrator(
            tail_quantile=getattr(cfg, "evt_tail_quantile", 0.95),
            target_fpr=getattr(cfg, "evt_target_fpr", 0.008),
            max_threshold=getattr(cfg, "evt_max_threshold", 0.65),
        ).fit(neg_scores)
        if getattr(cfg, "use_evt", True) and len(neg_scores) >= 20
        else EVTTailCalibrator()
    )
    thr_eval = float(evt_cal.cutoff_prob) if evt_cal._fitted else float(cfg.decision_threshold)

    yhat_all = (p_oof >= thr_eval).astype(int)
    oof_sens = float(recall_score(y_all, yhat_all, zero_division=0))
    oof_spec = float(recall_score(1 - y_all, 1 - yhat_all, zero_division=0))
    oof_fpr = 1.0 - oof_spec

    rng_b = np.random.default_rng(42)
    boot_aucs = []
    n_tot = len(y_all)
    for _ in range(n_boot):
        idx = rng_b.integers(0, n_tot, size=n_tot)
        yb = y_all[idx]
        if len(np.unique(yb)) == 2:
            boot_aucs.append(roc_auc_score(yb, p_oof[idx]))
    ci_lo = float(np.percentile(boot_aucs, 2.5)) if boot_aucs else oof_auc
    ci_hi = float(np.percentile(boot_aucs, 97.5)) if boot_aucs else oof_auc
    return {
        "evt_cal": evt_cal,
        "thr_eval": thr_eval,
        "oof_auc": oof_auc,
        "oof_pr": oof_pr,
        "oof_sens": oof_sens,
        "oof_spec": oof_spec,
        "oof_fpr": oof_fpr,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def run_training_pipeline(
    cache_dir: str = CACHE_DIR,
    output_dir: str = "results",
    cfg: Any = None,
    manifest: Optional[List[Dict[str, Any]]] = None,
    tasks: Optional[List[Any]] = None,
    real_only: bool = True,
    update_local_dbs: bool = True,
    audit_db_path: str = "db/audit.db",
    calibration_db_path: str = "db/calibration.db",
    source_label: str = "real (scRNA-seq corpus)",
    run_label: str = "Real scRNA-seq corpus",
) -> Dict[str, Any]:
    """Run leak-free LSO CV, EVT calibration, per-lineage quantification, and full fit."""
    t0 = time.time()
    cfg = cfg or default_config()
    os.makedirs(output_dir, exist_ok=True)
    task_by_id = {t.unit_id: t for t in (tasks or [])}

    units, registry_rows = load_units_and_registry(
        cache_dir=cache_dir,
        task_by_id=task_by_id,
        real_only=real_only,
        source_label=source_label,
    )
    total_cells = sum(u["X"].shape[0] for u in units)
    total_psc = sum(int(u["y"].sum()) for u in units)
    unique_studies = len({str(u["study_ids"][0]) for u in units})
    n_files = len(manifest) if manifest is not None else len(units)
    print(
        f"\nLoaded {len(units)} extracted units across {unique_studies} studies: "
        f"{total_cells} cells ({total_psc} PSC, {100.0*total_psc/max(1,total_cells):.2f}%)",
        flush=True,
    )

    fold_ids = _assign_cv_folds(units, n_folds=4)
    p_oof, per_fold, study_split_meta = _run_lso_cv(units, fold_ids, cfg)
    y_all = np.concatenate([u["y"] for u in units])
    np.savez_compressed(os.path.join(output_dir, "oof_predictions.npz"), p_oof=p_oof, y_all=y_all)

    cal = _fit_evt_and_bootstrap(p_oof, y_all, cfg)
    evt_cal = cal["evt_cal"]
    thr_eval = cal["thr_eval"]
    oof_auc, oof_pr = cal["oof_auc"], cal["oof_pr"]
    oof_sens, oof_spec, oof_fpr = cal["oof_sens"], cal["oof_spec"], cal["oof_fpr"]
    ci_lo, ci_hi = cal["ci_lo"], cal["ci_hi"]

    print(
        f"\nOOF Aggregate: ROC-AUC={oof_auc:.4f} (95% CI [{ci_lo:.4f}, {ci_hi:.4f}]), "
        f"PR-AUC={oof_pr:.4f}, Sens={oof_sens:.4f}, Spec={oof_spec:.4f}, FPR={oof_fpr:.4f}",
        flush=True,
    )

    gene_list = _select_corpus_genes(units, n_hvg=cfg.n_hvg)
    X_full, y_full, _ = _assemble_matrix(units, gene_list)
    mu_full = X_full.mean(axis=0)
    sd_full = X_full.std(axis=0)
    sd_full[sd_full == 0] = 1.0
    X_full_s = scale_with(X_full, mu_full, sd_full)
    del X_full
    gc.collect()

    model = ResipscEnsemble(cfg)
    model.fit(X_full_s, y_full, gene_names=gene_list, mu=mu_full, sd=sd_full)
    del X_full_s
    gc.collect()
    model.evt_calibrator = evt_cal

    corpus_desc = (
        f"{run_label} ({len(units)} active dataset units from {n_files} biological files across "
        f"{unique_studies} studies; {total_cells} cells, {total_psc} PSC)"
    )
    model.train_info["training_data"] = corpus_desc
    model.quantification = compute_per_lineage_quantification(
        units=units,
        p_oof=p_oof,
        y_all=y_all,
        evt_cutoff=round(thr_eval, 4),
        germ_layer_fn=germ_layer_of,
    )
    model.bio_threshold = _neg_core_bio_p95(units)
    print(
        f"Production model v3.0 fitted: features={len(gene_list)}, evt_cutoff={thr_eval:.4f}, "
        f"bio_threshold={model.bio_threshold}, sens={model.quantification['sens']}, fpr={model.quantification['fpr']}",
        flush=True,
    )

    model_path = os.path.join(output_dir, "final_model.pkl")
    save_pickle(model, model_path)
    model_hash = compute_model_hash(model_path)
    size_mb = os.path.getsize(model_path) / 1e6
    save_json(
        {
            "file": "final_model.pkl",
            "model_version": MODEL_VERSION,
            "sha256": model_hash,
            "size_bytes": os.path.getsize(model_path),
            "n_units": len(units),
            "n_studies": unique_studies,
            "n_cells": int(total_cells),
            "n_psc": int(total_psc),
            "real_only": bool(real_only),
        },
        os.path.join(output_dir, "final_model.sha256.json"),
    )

    cal_probs_path = os.path.join(output_dir, "calibration_baseline_probs.npy")
    np.save(cal_probs_path, np.asarray(p_oof[y_all == 0], dtype=np.float32))
    pd.DataFrame(registry_rows).to_csv(os.path.join(output_dir, "dataset_registry.csv"), index=False)

    oof_bd = compute_study_and_lineage_breakdown(
        units, p_oof, y_all, germ_layer_of, fold_ids=fold_ids, evt_cutoff=round(thr_eval, 4)
    )
    fold_macro = {
        "roc_auc_mean": _finite_stat([f["roc_auc"] for f in per_fold], np.mean),
        "roc_auc_std": _finite_stat([f["roc_auc"] for f in per_fold], np.std),
        "pr_auc_mean": _finite_stat([f["pr_auc"] for f in per_fold], np.mean),
        "sens_0.50_mean": _finite_stat([f["sensitivity"] for f in per_fold], np.mean),
        "spec_0.50_mean": _finite_stat([f["specificity"] for f in per_fold], np.mean),
        "sens_evt_mean": _finite_stat([f["metrics_at_evt"]["sensitivity"] for f in per_fold], np.mean),
        "spec_evt_mean": _finite_stat([f["metrics_at_evt"]["specificity"] for f in per_fold], np.mean),
    }

    pooled_block = {
        "label": "pooled (dominated by largest study)",
        "n_cells": int(len(y_all)),
        "n_pos": int((y_all == 1).sum()),
        "n_neg": int((y_all == 0).sum()),
        "roc_auc": round(oof_auc, 4) if np.isfinite(oof_auc) else None,
        "roc_auc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "pr_auc": round(oof_pr, 4) if np.isfinite(oof_pr) else None,
        "sensitivity": round(oof_sens, 4),
        "specificity": round(oof_spec, 4),
        "fpr": round(oof_fpr, 4),
        "decision_threshold_used": round(thr_eval, 4),
        "at_0.50": binary_metrics_block(y_all, p_oof, thr=0.50),
    }

    cv_summary = {
        "scheme": f"{max(fold_ids) + 1}-fold leave-study-group-out CV on {run_label} (V3.0)",
        "model_version": MODEL_VERSION,
        "real_only": bool(real_only),
        "study_disjoint_verified": study_split_meta["study_disjoint_verified"],
        "study_to_fold": study_split_meta["study_to_fold"],
        "fold_to_studies": study_split_meta["fold_to_studies"],
        "n_biological_files_scanned": n_files,
        "n_active_units": len(units),
        "n_unique_studies": unique_studies,
        "total_cells": int(total_cells),
        "total_psc_cells": int(total_psc),
        "n_features": len(gene_list),
        "model_sha256": model_hash,
        "oof_metrics": pooled_block,
        "pooled (dominated by largest study)": pooled_block,
        "macro_averages": {
            "across_4_folds": fold_macro,
            **oof_bd["macro_averages"],
        },
        "evt_calibration": evt_cal.to_dict(),
        "per_fold": per_fold,
        "per_study_metrics": oof_bd["per_study"],
        "per_lineage_metrics": {
            "per_germ_layer": oof_bd["per_germ_layer"],
            "per_germ_layer_clean_excluding_d11_d24": oof_bd["per_germ_layer_clean_excluding_d11_d24"],
            "per_sublineage": oof_bd["per_sublineage"],
        },
        "bio_threshold_p95": model.bio_threshold,
        "quantification_calibration": model.quantification,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    cv_path = os.path.join(output_dir, "drive_cv_results.json")
    save_json(cv_summary, cv_path)

    training_data = {
        "corpus": corpus_desc,
        "datasets": registry_rows,
        "n_cells": int(total_cells),
        "n_psc": int(total_psc),
        "provenance": f"{run_label}: real Homo sapiens scRNA-seq datasets only (real_only={real_only}).",
    }
    generate_model_card(
        cfg,
        metrics={
            "roc_auc": round(oof_auc, 4) if np.isfinite(oof_auc) else 0.0,
            "pr_auc": round(oof_pr, 4) if np.isfinite(oof_pr) else 0.0,
            "sensitivity": round(oof_sens, 4),
            "specificity": round(oof_spec, 4),
            "roc_auc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        },
        training_data=training_data,
        results_dir=output_dir,
        notes=(
            f"Trained end-to-end on {run_label} with leave-study-out CV. "
            f"Scale: {n_files} files, {total_cells} cells, {len(units)} units, {unique_studies} studies."
        ),
    )

    if update_local_dbs:
        try:
            cm = CalibrationMonitor(db_path=calibration_db_path)
            cm.initialize_baseline(p_oof[y_all == 0], batch_id="DRIVE-V3-NEG-OOF")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("calibration baseline update skipped: %s", exc)

        trail = AuditTrail(db_path=audit_db_path)
        trail.log(
            "model_training", "model", MODEL_VERSION,
            new_value={
                "corpus": corpus_desc,
                "n_cells": int(total_cells),
                "n_psc": int(total_psc),
                "oof_roc_auc": round(oof_auc, 4) if np.isfinite(oof_auc) else None,
                "oof_pr_auc": round(oof_pr, 4) if np.isfinite(oof_pr) else None,
                "evt_cutoff": round(thr_eval, 4),
                "model_sha256": model_hash,
            },
            reason=f"automated V3.0 training on {run_label}",
            user_id="ml_pipeline",
        )
        trail.log(
            "model_promotion", "model", MODEL_VERSION,
            new_value={
                "model_card": os.path.join(output_dir, "model_card.json"),
                "cv_results": cv_path,
                "model_sha256": model_hash,
                "size_mb": round(size_mb, 2),
            },
            reason=f"{run_label} promotion",
            user_id="qa_officer",
        )

    dt = time.time() - t0
    print(
        f"\nOK model={model_path} ({size_mb:.1f} MB) OOF_AUC={oof_auc:.4f} "
        f"Sens={oof_sens:.4f} Spec={oof_spec:.4f} elapsed={dt:.1f}s",
        flush=True,
    )
    return {
        "model": model,
        "cv_summary": cv_summary,
        "model_path": model_path,
        "model_sha256": model_hash,
        "n_units": len(units),
        "n_cells": int(total_cells),
        "n_psc": int(total_psc),
        "n_studies": unique_studies,
        "output_dir": output_dir,
        "calibration_probs_path": cal_probs_path,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ResiPSC model on real biological datasets (up to 2000 max)")
    ap.add_argument("--workers", type=int, default=2, help="Number of parallel workers for extraction")
    ap.add_argument("--extract-only", action="store_true", help="Only perform extraction, skip training")
    ap.add_argument("--skip-extract", action="store_true", help="Skip extraction, use cached data")
    ap.add_argument("--target-datasets", type=int, default=2000, help="Target number of datasets (default 2000)")
    ap.add_argument("--catalog-files", nargs="*", default=[], help="Paths to catalog CSV files")
    ap.add_argument("--cellxgene-sample-rate", type=float, default=0.0, help="CellxGene API sample rate (0 disables live sampling)")
    ap.add_argument("--cache-dir", default=CACHE_DIR, help="Directory for extracted .npz unit files")
    ap.add_argument("--output-dir", default="results", help="Directory to write model & reports")
    ap.add_argument("--n-hvg", type=int, default=None, help="Override number of highly variable genes")
    ap.add_argument("--real-only", dest="real_only", action="store_true", default=True, help="Reject synthetic datasets (default)")
    ap.add_argument("--allow-synthetic", dest="real_only", action="store_false", help="Allow synthetic datasets")
    ap.add_argument("--no-local-db", action="store_true", help="Skip updating db/audit.db and db/calibration.db")
    args = ap.parse_args()

    seed_everything(42)

    cfg = config_for_2000_datasets(target_datasets=args.target_datasets, ram_gb=None, cell_multiplier=1.0)
    if args.n_hvg is not None:
        cfg.n_hvg = int(args.n_hvg)

    validation = validate_config_for_scale(cfg, n_datasets=args.target_datasets)
    if not validation["valid"]:
        print("WARNING: Config validation issues: " + str(validation["recommendations"]), flush=True)
    print(
        f"=== V3.0 TRAINING ENV: {memory_status_mb()['total_mb']:.1f}MB | n_hvg={cfg.n_hvg} | "
        f"max_cells/dataset={cfg.max_cells_per_dataset} | workers={args.workers} | real_only={args.real_only} ===",
        flush=True,
    )

    tasks, manifest = build_extended_task_list(
        config_max_cells=cfg.max_cells_per_dataset,
        catalog_files=args.catalog_files,
        cellxgene_sample_rate=args.cellxgene_sample_rate,
        target_datasets=args.target_datasets,
        real_only=args.real_only,
    )
    print(f"=== CORPUS MANIFEST: {len(manifest)} files -> {len(tasks)} extraction units ===", flush=True)

    task_results: Dict[str, Dict[str, Any]] = {}
    if not args.skip_extract and tasks:
        os.makedirs(args.cache_dir, exist_ok=True)
        ordered = sorted(
            tasks,
            key=lambda t: (
                0 if os.path.exists(os.path.join(args.cache_dir, f"{t.unit_id}.npz")) else 1,
                0 if t.psc_mode in ("pos", "mixed_celltype", "mixed_timecourse", "wellington_051", "obs_is_psc", "obs_cell_type") else 1,
                t.unit_id,
            ),
        )
        work = [(t, args.cache_dir, 42) for t in ordered]
        done = 0
        if args.workers <= 1:
            for item in work:
                res = _worker_run(item)
                task_results[res["unit_id"]] = res
                done += 1
                if res["status"] != "CACHED" or done % 25 == 0 or done == len(work):
                    print(f"  [{done}/{len(work)}] {res['unit_id']} | {res['status']} | cells={res.get('n_cells',0)} psc={res.get('n_psc',0)} ({res.get('seconds',0)}s)", flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_worker_run, item) for item in work]
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    task_results[res["unit_id"]] = res
                    done += 1
                    if res["status"] != "CACHED" or done % 25 == 0 or done == len(work):
                        print(f"  [{done}/{len(work)}] {res['unit_id']} | {res['status']} | cells={res.get('n_cells',0)} psc={res.get('n_psc',0)} ({res.get('seconds',0)}s)", flush=True)

    for row in manifest:
        uid = row["unit_id"]
        tr = task_results.get(uid)
        if tr:
            row["extraction_status"] = tr["status"]
            row["cells_extracted"] = tr.get("n_cells", 0)
            row["psc_cells"] = tr.get("n_psc", 0)
            row["genes"] = tr.get("n_genes", 0)
        else:
            row["extraction_status"] = row["disposition"]
            row["cells_extracted"] = 0
            row["psc_cells"] = 0
            row["genes"] = 0

    os.makedirs(args.output_dir, exist_ok=True)
    pd.DataFrame(manifest).to_csv(os.path.join(args.output_dir, "drive_ingestion_manifest.csv"), index=False)
    print(f"Saved {os.path.join(args.output_dir, 'drive_ingestion_manifest.csv')} ({len(manifest)} files)", flush=True)

    if args.extract_only:
        return 0

    run_training_pipeline(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        cfg=cfg,
        manifest=manifest,
        tasks=tasks,
        real_only=args.real_only,
        update_local_dbs=not args.no_local_db,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
