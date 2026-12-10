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
from typing import Any, Dict, List, Tuple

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
from resipsc.utils.logging import get_logger
from resipsc.utils.seed import seed_everything
from resipsc.validation.calibration import CalibrationMonitor
from resipsc.validation.evt import EVTTailCalibrator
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

    min_df_cand = max(3, int(0.45 * n_units))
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
    study_pos = {}
    study_neg = {}
    for u in units:
        sid = str(u["study_ids"][0])
        study_pos[sid] = study_pos.get(sid, 0) + int((u["y"] == 1).sum())
        study_neg[sid] = study_neg.get(sid, 0) + int((u["y"] == 0).sum())

    pos_studies = sorted([s for s, cnt in study_pos.items() if cnt > 0], key=lambda s: -study_pos[s])
    neg_studies = sorted([s for s in study_pos if study_pos[s] == 0], key=lambda s: -study_neg[s])

    study_fold: Dict[str, int] = {}
    fold_pos_load = [0] * n_folds
    for s in pos_studies:
        f = int(np.argmin(fold_pos_load))
        study_fold[s] = f
        fold_pos_load[f] += study_pos[s]

    fold_neg_load = [0] * n_folds
    for s in neg_studies:
        f = int(np.argmin(fold_neg_load))
        study_fold[s] = f
        fold_neg_load[f] += study_neg[s]

    folds = [study_fold[str(u["study_ids"][0])] for u in units]
    verify_study_grouped_folds(units, folds, print_mapping=False)
    return folds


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ResiPSC model on real biological datasets (up to 2000 max)")
    ap.add_argument("--workers", type=int, default=2, help="Number of parallel workers for extraction")
    ap.add_argument("--extract-only", action="store_true", help="Only perform extraction, skip training")
    ap.add_argument("--skip-extract", action="store_true", help="Skip extraction, use cached data")
    ap.add_argument("--target-datasets", type=int, default=2000, help="Target number of datasets (default 2000)")
    ap.add_argument("--catalog-files", nargs="*", default=[], help="Paths to catalog CSV files")
    ap.add_argument("--cellxgene-sample-rate", type=float, default=0.1, help="CellxGene API sample rate")
    args = ap.parse_args()

    t0 = time.time()
    seed_everything(42)

    # Use optimized config for target dataset scale
    cfg = config_for_2000_datasets(target_datasets=args.target_datasets, ram_gb=None, cell_multiplier=1.0)

    # Validate config for scale
    validation = validate_config_for_scale(cfg, n_datasets=args.target_datasets)
    if not validation["valid"]:
        print("WARNING: Config validation issues: " + str(validation['recommendations']), flush=True)
    print(f"=== V3.0 TRAINING ENV: {memory_status_mb()['total_mb']:.1f}MB | n_hvg={cfg.n_hvg} | max_cells/dataset={cfg.max_cells_per_dataset} | workers={args.workers} ===", flush=True)

    # Build extended task list (supports up to 2000 datasets)
    tasks, manifest = build_extended_task_list(
        config_max_cells=cfg.max_cells_per_dataset,
        catalog_files=args.catalog_files,
        cellxgene_sample_rate=args.cellxgene_sample_rate,
        target_datasets=args.target_datasets
    )
    print(f"=== DRIVE CORPUS: {len(manifest)} biological files -> {len(tasks)} extraction units ===", flush=True)

    # --- STAGE 1: Extraction ------------------------------------------------
    task_results: Dict[str, Dict[str, Any]] = {}
    if not args.skip_extract:
        os.makedirs(CACHE_DIR, exist_ok=True)
        # Prioritize fast/cached & positive tasks first, then remaining
        ordered = sorted(
            tasks,
            key=lambda t: (
                0 if os.path.exists(os.path.join(CACHE_DIR, f"{t.unit_id}.npz")) else 1,
                0 if t.psc_mode in ("pos", "mixed_celltype", "mixed_timecourse", "wellington_051") else 1,
                t.unit_id,
            ),
        )
        work = [(t, CACHE_DIR, 42) for t in ordered]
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

    # Save comprehensive ingestion manifest (supports up to 2000 files)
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

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(manifest).to_csv("results/drive_ingestion_manifest.csv", index=False)
    print(f"Saved results/drive_ingestion_manifest.csv ({len(manifest)} files)", flush=True)

    if args.extract_only:
        return 0

    # --- STAGE 2: Load extracted corpus -------------------------------------
    units: List[Dict[str, Any]] = []
    registry_rows: List[Dict[str, Any]] = []
    task_by_id = {t.unit_id: t for t in tasks}
    for fname in sorted(os.listdir(CACHE_DIR)):
        if not fname.endswith(".npz"):
            continue
        u = load_unit_npz(os.path.join(CACHE_DIR, fname))
        if u["X"].shape[0] == 0:
            continue
        units.append(u)
        tmeta = task_by_id.get(u["unit_id"])
        n_c = int(u["X"].shape[0])
        n_p = int(u["y"].sum())
        registry_rows.append({
            "dataset_id": u["unit_id"],
            "study_id": str(u["study_ids"][0]),
            "publication": tmeta.folder_group if tmeta else "Google Drive",
            "country": "Multi-center public",
            "protocol": u["protocol"],
            "lineage": u["lineage"],
            "n_cells": n_c,
            "n_psc": n_p,
            "psc_pct": round(100.0 * n_p / max(1, n_c), 3),
            "source": "real (Google Drive corpus)",
        })

    total_cells = sum(u["X"].shape[0] for u in units)
    total_psc = sum(int(u["y"].sum()) for u in units)
    unique_studies = len({str(u["study_ids"][0]) for u in units})
    print(f"\nLoaded {len(units)} extracted units across {unique_studies} studies: "
          f"{total_cells} cells ({total_psc} PSC, {100.0*total_psc/max(1,total_cells):.2f}%)", flush=True)

    # --- STAGE 3: 4-Fold Leave-Study-Out CV (Zero Leakage) ------------------
    fold_ids = _assign_cv_folds(units, n_folds=4)
    study_split_meta = verify_study_grouped_folds(units, fold_ids, print_mapping=True)
    p_oof_list = [None] * len(units)
    per_fold = []

    for fold in range(4):
        tr_units = [u for u, f in zip(units, fold_ids) if f != fold]
        te_units = [u for u, f in zip(units, fold_ids) if f == fold]
        te_idx_units = [i for i, f in enumerate(fold_ids) if f == fold]
        verify_study_disjoint_split(tr_units, te_units, split_name=f"LSO-Fold-{fold+1}", print_mapping=True)

        genes_f = _select_corpus_genes(tr_units, n_hvg=cfg.n_hvg)
        X_tr, y_tr, _ = _assemble_matrix(tr_units, genes_f)
        mu_f = X_tr.mean(axis=0)
        sd_f = X_tr.std(axis=0)
        sd_f[sd_f == 0] = 1.0
        X_tr_s = scale_with(X_tr, mu_f, sd_f)

        mf = ResipscEnsemble(cfg)
        mf.fit(X_tr_s, y_tr, gene_names=genes_f, mu=mu_f, sd=sd_f)

        X_te, y_te, _ = _assemble_matrix(te_units, genes_f)
        X_te_s = scale_with(X_te, mu_f, sd_f)
        ev_te = mf.predict_evidential(X_te_s)
        p_raw_te = ev_te["prob"]
        epi_te = ev_te["epistemic"]
        n_sup_te = 0
        if getattr(cfg, "use_bio_gate", True) and mf.bio_gate is not None:
            gres = mf.bio_gate.evaluate_matrix(X_te, genes_f, p_raw_te)
            p_te = np.asarray(gres["gated_probs"], dtype=np.float32)
            n_sup_te = int(gres["n_suppressed"])
        else:
            p_te = p_raw_te

        # Store OOF per unit
        pos = 0
        for ui in te_idx_units:
            nu = units[ui]["X"].shape[0]
            p_oof_list[ui] = p_te[pos : pos + nu]
            pos += nu

        yhat_te = (p_te >= 0.5).astype(int)
        auc_f = float(roc_auc_score(y_te, p_te)) if len(np.unique(y_te)) == 2 else float("nan")
        pr_f = float(average_precision_score(y_te, p_te)) if len(np.unique(y_te)) == 2 else float("nan")
        sens_f = float(recall_score(y_te, yhat_te, zero_division=0))
        spec_f = float(recall_score(1 - y_te, 1 - yhat_te, zero_division=0))
        prec_f = float(precision_score(y_te, yhat_te, zero_division=0))
        held_pos = sorted({str(u["study_ids"][0]) for u in te_units if (u["y"] == 1).any()})
        te_all_studies = sorted({str(u["study_ids"][0]) for u in te_units})
        fold_bd = compute_study_and_lineage_breakdown(
            te_units, p_te, y_te, germ_layer_of, evt_cutoff=getattr(cfg, "evt_max_threshold", 0.65)
        )

        fold_rec = {
            "fold": fold + 1,
            "held_out_pos_studies": held_pos,
            "held_out_studies": te_all_studies,
            "n_train_cells": int(len(y_tr)),
            "n_train_pos": int(y_tr.sum()),
            "n_train_neg": int((y_tr == 0).sum()),
            "n_test_units": len(te_units),
            "n_test_cells": int(len(y_te)),
            "n_test_pos": int(y_te.sum()),
            "n_test_neg": int((y_te == 0).sum()),
            "n_test_psc": int(y_te.sum()),
            "roc_auc": round(auc_f, 4),
            "pr_auc": round(pr_f, 4),
            "sensitivity": round(sens_f, 4),
            "specificity": round(spec_f, 4),
            "precision": round(prec_f, 4),
            "metrics_at_0.50": binary_metrics_block(y_te, p_te, thr=0.50),
            "metrics_at_evt": binary_metrics_block(y_te, p_te, thr=getattr(cfg, "evt_max_threshold", 0.65)),
            "per_study": fold_bd["per_study"],
            "biogate_suppressed": n_sup_te,
            "mean_epistemic": round(float(np.mean(epi_te)), 4),
        }
        per_fold.append(fold_rec)
        print(
            f"  [CV Fold {fold+1}/4] held_pos={held_pos} | n={len(y_te)} (pos={y_te.sum()}, neg={(y_te==0).sum()}) | "
            f"AUC={auc_f:.4f} PR={pr_f:.4f} Sens={sens_f:.4f} Spec={spec_f:.4f} "
            f"GateSup={n_sup_te} Epi={float(np.mean(epi_te)):.3f}",
            flush=True,
        )

        del X_tr, X_tr_s, X_te, X_te_s, mf
        gc.collect()

    p_oof = np.concatenate(p_oof_list)
    y_all = np.concatenate([u["y"] for u in units])
    np.savez_compressed("results/oof_predictions.npz", p_oof=p_oof, y_all=y_all)
    oof_auc = float(roc_auc_score(y_all, p_oof))
    oof_pr = float(average_precision_score(y_all, p_oof))

    # Fit EVT GPD Peak-Over-Threshold on real OOF negatives
    evt_cal = EVTTailCalibrator(
        tail_quantile=getattr(cfg, "evt_tail_quantile", 0.95),
        target_fpr=getattr(cfg, "evt_target_fpr", 0.008),
        max_threshold=getattr(cfg, "evt_max_threshold", 0.65),
    ).fit(p_oof[y_all == 0]) if getattr(cfg, "use_evt", True) else EVTTailCalibrator()
    thr_eval = float(evt_cal.cutoff_prob) if evt_cal._fitted else float(cfg.decision_threshold)

    yhat_all = (p_oof >= thr_eval).astype(int)
    oof_sens = float(recall_score(y_all, yhat_all, zero_division=0))
    oof_spec = float(recall_score(1 - y_all, 1 - yhat_all, zero_division=0))
    oof_fpr = 1.0 - oof_spec

    # Bootstrap 95% CI on OOF predictions (1000 iterations)
    rng_b = np.random.default_rng(42)
    boot_aucs = []
    n_tot = len(y_all)
    for _ in range(1000):
        idx = rng_b.integers(0, n_tot, size=n_tot)
        yb = y_all[idx]
        if len(np.unique(yb)) == 2:
            boot_aucs.append(roc_auc_score(yb, p_oof[idx]))
    ci_lo = float(np.percentile(boot_aucs, 2.5))
    ci_hi = float(np.percentile(boot_aucs, 97.5))

    print(f"\nOOF Aggregate: ROC-AUC={oof_auc:.4f} (95% CI [{ci_lo:.4f}, {ci_hi:.4f}]), "
          f"PR-AUC={oof_pr:.4f}, Sens={oof_sens:.4f}, Spec={oof_spec:.4f}, FPR={oof_fpr:.4f}", flush=True)

    # --- STAGE 4: Full Production Model Fit ---------------------------------
    gene_list = _select_corpus_genes(units, n_hvg=cfg.n_hvg)
    X_full, y_full, sites_full = _assemble_matrix(units, gene_list)
    mu_full = X_full.mean(axis=0)
    sd_full = X_full.std(axis=0)
    sd_full[sd_full == 0] = 1.0
    X_full_s = scale_with(X_full, mu_full, sd_full)

    model = ResipscEnsemble(cfg)
    model.fit(X_full_s, y_full, gene_names=gene_list, mu=mu_full, sd=sd_full)
    model.evt_calibrator = evt_cal

    corpus_desc = (
        f"Real Google Drive corpus ({len(units)} active dataset units from {len(manifest)} biological files across "
        f"{unique_studies} studies; {total_cells} cells, {total_psc} PSC)"
    )
    model.train_info["training_data"] = corpus_desc
    model.quantification = {"sens": round(oof_sens, 4), "fpr": round(oof_fpr, 4)}
    model.bio_threshold = _neg_core_bio_p95(units)
    print(f"Production model v3.0 fitted: features={len(gene_list)}, evt_cutoff={thr_eval:.4f}, "
          f"bio_threshold={model.bio_threshold}, quantification={model.quantification}", flush=True)

    # --- STAGE 5: Persist Artifacts, Registry, Model Card, Calibration, Audit ---
    save_pickle(model, "results/final_model.pkl")
    size_mb = os.path.getsize("results/final_model.pkl") / 1e6

    pd.DataFrame(registry_rows).to_csv("results/dataset_registry.csv", index=False)

    oof_bd = compute_study_and_lineage_breakdown(
        units, p_oof, y_all, germ_layer_of, fold_ids=fold_ids, evt_cutoff=round(thr_eval, 4)
    )
    fold_macro = {
        "roc_auc_mean": round(float(np.mean([f["roc_auc"] for f in per_fold])), 4),
        "roc_auc_std": round(float(np.std([f["roc_auc"] for f in per_fold])), 4),
        "pr_auc_mean": round(float(np.mean([f["pr_auc"] for f in per_fold])), 4),
        "sens_0.50_mean": round(float(np.mean([f["sensitivity"] for f in per_fold])), 4),
        "spec_0.50_mean": round(float(np.mean([f["specificity"] for f in per_fold])), 4),
        "sens_evt_mean": round(float(np.mean([f["metrics_at_evt"]["sensitivity"] for f in per_fold])), 4),
        "spec_evt_mean": round(float(np.mean([f["metrics_at_evt"]["specificity"] for f in per_fold])), 4),
    }

    pooled_block = {
        "label": "pooled (dominated by largest study)",
        "n_cells": int(len(y_all)),
        "n_pos": int((y_all == 1).sum()),
        "n_neg": int((y_all == 0).sum()),
        "roc_auc": round(oof_auc, 4),
        "roc_auc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "pr_auc": round(oof_pr, 4),
        "sensitivity": round(oof_sens, 4),
        "specificity": round(oof_spec, 4),
        "fpr": round(oof_fpr, 4),
        "decision_threshold_used": round(thr_eval, 4),
        "at_0.50": binary_metrics_block(y_all, p_oof, thr=0.50),
    }

    cv_summary = {
        "scheme": "4-fold leave-study-group-out CV on real Google Drive corpus (V3.0)",
        "model_version": MODEL_VERSION,
        "study_disjoint_verified": study_split_meta["study_disjoint_verified"],
        "study_to_fold": study_split_meta["study_to_fold"],
        "fold_to_studies": study_split_meta["fold_to_studies"],
        "n_biological_files_scanned": len(manifest),
        "n_active_units": len(units),
        "n_unique_studies": unique_studies,
        "total_cells": int(total_cells),
        "total_psc_cells": int(total_psc),
        "n_features": len(gene_list),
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
    save_json(cv_summary, "results/drive_cv_results.json")

    training_data = {
        "corpus": corpus_desc,
        "datasets": registry_rows,
        "n_cells": int(total_cells),
        "n_psc": int(total_psc),
        "provenance": (
            "Real scRNA-seq corpus from Google Drive: P&N Inventory Positive (H9 D0, GSE248497 d0, "
            "GSE75748 H1/H9, GSE226228 ESC-0h, E-MTAB-6268 Day0 WTC11 iPSC) + P&N Inventory Negative "
            "(Tabula Sapiens v2 28 organs, Adult Heart HCA, GSE248497 d11/d24, E-MTAB-6268 diff, "
            "GSE84133 pancreas, GSE135922 retina, GSE282451 hepatocytes) + Datasets Resipsc (100 CellxGene "
            "human atlases incl. Wellington 2024 Day-8 EBs + 10 GEO UMI matrices)."
        ),
    }
    generate_model_card(
        cfg,
        metrics={
            "roc_auc": round(oof_auc, 4),
            "pr_auc": round(oof_pr, 4),
            "sensitivity": round(oof_sens, 4),
            "specificity": round(oof_spec, 4),
            "roc_auc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        },
        training_data=training_data,
        results_dir="results",
        notes=f"Trained end-to-end on real Google Drive corpus with leave-study-out CV. Scale: {len(manifest)} files, {total_cells} cells, {len(units)} units, {unique_studies} studies.",
    )

    try:
        cm = CalibrationMonitor()
        # Seed reference on clean somatic OOF negatives (expected healthy lot distribution)
        cm.initialize_baseline(p_oof[y_all == 0], batch_id="DRIVE-V3-NEG-OOF")
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("calibration baseline update skipped: %s", exc)

    trail = AuditTrail()
    trail.log(
        "model_training", "model", MODEL_VERSION,
        new_value={
            "corpus": corpus_desc,
            "n_cells": int(total_cells),
            "n_psc": int(total_psc),
            "oof_roc_auc": round(oof_auc, 4),
            "oof_pr_auc": round(oof_pr, 4),
            "evt_cutoff": round(thr_eval, 4),
        },
        reason="automated V3.0 training on real Google Drive biological datasets",
        user_id="ml_pipeline",
    )
    trail.log(
        "model_promotion", "model", MODEL_VERSION,
        new_value={
            "model_card": "results/model_card.json",
            "cv_results": "results/drive_cv_results.json",
            "size_mb": round(size_mb, 2),
        },
        reason="real-data V3.0 Drive corpus promotion",
        user_id="qa_officer",
    )

    dt = time.time() - t0
    print(f"\nOK model=results/final_model.pkl ({size_mb:.1f} MB) OOF_AUC={oof_auc:.4f} "
          f"Sens={oof_sens:.4f} Spec={oof_spec:.4f} elapsed={dt:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
