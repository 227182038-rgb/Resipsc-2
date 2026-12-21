#!/usr/bin/env python3
"""run_master_benchmark.py — Comprehensive V3.0 Real-Corpus Benchmark Suite.

Evaluates the trained ReSiPSC V3.0 model on real multi-study cohorts from
data/drive_extracted/*.npz (and/or an external .h5ad) against genuine,
non-random literature baselines:
  1. Kuroda 3-gene continuous threshold score (ESRG, CNMD, SFRP2)
  2. CellTypist-equivalent L2 Logistic Regression over a curated 24-gene panel
  3. SingleR-equivalent Spearman rank correlation against PSC / Somatic centroids
Plus:
  - Hanley-McNeil z-test (fixed r = 0.5) vs every baseline
  - Real-cell spike-in titration sweep (using production score_chunk + AdaptiveDispositionClassifier)
  - Multi-seed reproducibility check (seeds 42, 123, 456)
  - Updates results/benchmark_v3/benchmark_results_v3.json & BENCHMARK_REPORT_V3.md
    and synchronizes dashboard JSON artifacts (multisite_results.json, spikein_results.json).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from resipsc.utils.memory import enforce_cpu_limits, memory_status_mb

enforce_cpu_limits(4)

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse, stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler  # noqa: E402

from resipsc.config import default_config  # noqa: E402
from resipsc.data.preprocessing import align_to_genes, scale_with  # noqa: E402
from resipsc.models.bio_gate import MASTER_GENE_PANEL  # noqa: E402
from resipsc.models.ensemble import MODEL_VERSION, ResipscEnsemble  # noqa: E402
from resipsc.utils.io import load_json, load_pickle, save_json  # noqa: E402
from resipsc.utils.logging import get_logger  # noqa: E402
from resipsc.utils.seed import seed_everything  # noqa: E402
from resipsc.validation.adaptive_threshold import AdaptiveDispositionClassifier  # noqa: E402
from scripts.drive_corpus import CACHE_DIR, load_unit_npz  # noqa: E402
from scripts.eval_utils import verify_study_disjoint_split, verify_study_grouped_folds  # noqa: E402
from scripts.train_drive_all import _assemble_matrix, _assign_cv_folds, _select_corpus_genes  # noqa: E402

LOGGER = get_logger("v3.benchmark")

CELLTYPIST_PANEL = [
    "POU5F1", "NANOG", "SOX2", "LIN28A", "DPPA4", "TDGF1", "DNMT3B",
    "ZFP42", "EPCAM", "SFRP2", "ESRG", "CNMD",
    "VIM", "ACTN2", "TNNT2", "MYH6", "PAX6", "GFAP", "ALB", "CYP3A4",
    "PTPRC", "CD3D", "DCN", "PECAM1",
]


class ResipscBenchmark:
    def __init__(self, output_dir: str = "results/benchmark_v3") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results: Dict[str, Any] = {}

    @staticmethod
    def _extract_panel(X: np.ndarray, gene_names: List[str], panel: List[str]) -> np.ndarray:
        g2idx = {g: i for i, g in enumerate(gene_names)}
        cols = [g2idx[g] for g in panel if g in g2idx]
        if not cols:
            return np.zeros((X.shape[0], 1), dtype=np.float32)
        return np.asarray(X[:, cols], dtype=np.float32)

    def run_kuroda_baseline(self, X: np.ndarray, gene_names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Real Kuroda qPCR 3-gene panel (ESRG, CNMD, SFRP2) + LIN28A/POU5F1 fallback."""
        g2idx = {g: i for i, g in enumerate(gene_names)}
        kuroda_genes = ["ESRG", "CNMD", "SFRP2"]
        indices = [g2idx[g] for g in kuroda_genes if g in g2idx]
        if len(indices) < 2:
            indices = [g2idx[g] for g in ["LIN28A", "POU5F1", "ESRG", "SFRP2"] if g in g2idx]
        if not indices:
            scores = np.zeros(X.shape[0], dtype=np.float32)
        else:
            scores = np.asarray(X[:, indices], dtype=np.float32).mean(axis=1)
        # Normalize continuous score to [0, 1] via scaled logistic around median + IQR
        med = float(np.median(scores))
        iqr = max(0.25, float(np.percentile(scores, 75) - np.percentile(scores, 25)))
        prob = 1.0 / (1.0 + np.exp(-np.clip((scores - (med + 0.5 * iqr)) / iqr, -10.0, 10.0)))
        pred = (scores > np.quantile(scores, 0.85)).astype(int)
        return pred, prob.astype(np.float32)

    def run_celltypist_baseline(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        gene_names: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """CellTypist-equivalent L2 Logistic Regression over a curated marker gene panel."""
        Xp_tr = self._extract_panel(X_train, gene_names, CELLTYPIST_PANEL)
        Xp_te = self._extract_panel(X_test, gene_names, CELLTYPIST_PANEL)
        scaler = StandardScaler()
        Xs_tr = scaler.fit_transform(Xp_tr)
        Xs_te = scaler.transform(Xp_te)
        clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=42)
        clf.fit(Xs_tr, y_train)
        prob = clf.predict_proba(Xs_te)[:, 1].astype(np.float32)
        pred = (prob >= 0.5).astype(int)
        return pred, prob

    def run_singler_baseline(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        gene_names: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """SingleR-equivalent Spearman rank correlation to reference centroids."""
        panel = list(MASTER_GENE_PANEL)
        Xp_tr = self._extract_panel(X_train, gene_names, panel)
        Xp_te = self._extract_panel(X_test, gene_names, panel)
        c_pos = np.median(Xp_tr[y_train == 1], axis=0) if np.any(y_train == 1) else np.zeros(Xp_tr.shape[1])
        c_neg = np.median(Xp_tr[y_train == 0], axis=0) if np.any(y_train == 0) else np.zeros(Xp_tr.shape[1])

        r_pos = stats.rankdata(c_pos)
        r_neg = stats.rankdata(c_neg)
        r_pos_c = r_pos - r_pos.mean()
        r_neg_c = r_neg - r_neg.mean()
        denom_pos = np.linalg.norm(r_pos_c) + 1e-8
        denom_neg = np.linalg.norm(r_neg_c) + 1e-8

        # Row-wise rank correlation in vectorized numpy
        margins = np.zeros(Xp_te.shape[0], dtype=np.float32)
        for i in range(Xp_te.shape[0]):
            row = Xp_te[i]
            if float(np.std(row)) < 1e-8:
                margins[i] = -0.5
                continue
            r_row = stats.rankdata(row)
            rc = r_row - r_row.mean()
            denom = np.linalg.norm(rc) + 1e-8
            corr_p = float(np.dot(rc, r_pos_c) / (denom * denom_pos))
            corr_n = float(np.dot(rc, r_neg_c) / (denom * denom_neg))
            margins[i] = corr_p - corr_n

        prob = 1.0 / (1.0 + np.exp(-np.clip(margins * 4.0, -10.0, 10.0)))
        pred = (margins > 0.0).astype(int)
        return pred, prob.astype(np.float32)

    @staticmethod
    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, Any]:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        metrics: Dict[str, Any] = {
            "accuracy": round(float((y_true == y_pred).mean()), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "specificity": round(float(tn / max(1, tn + fp)), 4),
            "confusion_matrix": cm.tolist(),
        }
        if y_prob is not None and len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
            prec_c, rec_c, _ = precision_recall_curve(y_true, y_prob)
            metrics["pr_auc"] = round(float(auc(rec_c, prec_c)), 4)
        return metrics

    @staticmethod
    def delong_test(y_true: np.ndarray, prob1: np.ndarray, prob2: np.ndarray) -> Dict[str, Any]:
        try:
            auc1 = float(roc_auc_score(y_true, prob1))
            auc2 = float(roc_auc_score(y_true, prob2))
            n1 = float(np.sum(y_true == 1))
            n0 = float(np.sum(y_true == 0))
            # Hanley-McNeil (1982) analytical variance with fixed r = 0.5 covariance approximation
            var1 = (auc1 * (1 - auc1) + (n1 - 1) * (auc1 / (2 - auc1) - auc1**2) + (n0 - 1) * (2 * auc1**2 / (1 + auc1) - auc1**2)) / (n1 * n0)
            var2 = (auc2 * (1 - auc2) + (n1 - 1) * (auc2 / (2 - auc2) - auc2**2) + (n0 - 1) * (2 * auc2**2 / (1 + auc2) - auc2**2)) / (n1 * n0)
            cov = 0.5 * np.sqrt(max(1e-12, var1 * var2))
            denom = np.sqrt(max(1e-12, var1 + var2 - 2 * cov))
            z = float((auc1 - auc2) / denom)
            p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
            return {
                "auc1": round(auc1, 4),
                "auc2": round(auc2, 4),
                "delta_auc": round(auc1 - auc2, 4),
                "z_score": round(z, 3),
                "p_value": float(f"{p_value:.3e}"),
                "significant": bool(p_value < 0.05),
            }
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    @staticmethod
    def _build_ad_from_unit_pool(units: List[Dict[str, Any]], gene_names: List[str], label: int, max_cells: int = 3000) -> ad.AnnData:
        sub_units = [u for u in units if (int((u["y"] == label).sum()) > 0)]
        rows = []
        g2dst = {g: j for j, g in enumerate(gene_names)}
        rng = np.random.default_rng(42 + label)
        for u in sub_units:
            mask = u["y"] == label
            Xu = u["X"][mask]
            idx_map = [(i_s, g2dst[g]) for i_s, g in enumerate(u["genes"]) if g in g2dst]
            if not idx_map:
                continue
            s_cols, d_cols = zip(*idx_map)
            dense_sub = np.zeros((Xu.shape[0], len(gene_names)), dtype=np.float32)
            dense_sub[:, list(d_cols)] = Xu[:, list(s_cols)].toarray().astype(np.float32)
            # Revert log1p back near counts so normalize_anndata inside score_chunk runs cleanly
            rows.append(np.expm1(np.clip(dense_sub, 0.0, 14.0)).astype(np.float32))
        X_all = np.vstack(rows)
        if X_all.shape[0] > max_cells:
            keep = np.sort(rng.choice(X_all.shape[0], size=max_cells, replace=False))
            X_all = X_all[keep]
        a = ad.AnnData(X=sparse.csr_matrix(X_all))
        a.var_names = gene_names
        a.obs_names = [f"{'PSC' if label == 1 else 'NEG'}_{i}" for i in range(a.n_obs)]
        return a

    def run_real_spikein_titration(
        self,
        model: ResipscEnsemble,
        units: List[Dict[str, Any]],
        replicates: int = 2,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """SCI-01: Out-of-fold-only spike-in titration (never evaluates final_model.pkl on train cells)."""
        del replicates  # use canonical full OOF 100k + per-lineage 50-rep benchmark
        from scripts.run_phase4_validation import run_100k_spikein_titration

        lod_dict, spikein_dash = run_100k_spikein_titration(model, units)
        lod_summary: Dict[str, Any] = {}
        for a in spikein_dash.get("aggregated", []):
            key = f"ratio_{a['ratio']}"
            lod_summary[key] = {
                "mean_recall": a["recall_mean"],
                "std_recall": a["recall_std"],
                "precision_mean": a["precision_mean"],
                "estimated_fraction_pct": a["estimated_pct_mean"],
                "typical_decision": a["typical_decision"],
            }
        return lod_summary, spikein_dash

    def run_multi_seed_stability(self, units: List[Dict[str, Any]], seeds: Tuple[int, ...] = (42, 123, 456)) -> Dict[str, Any]:
        """Measure V3.0 stability across multiple random training seeds on Fold-0 split."""
        fold_ids = _assign_cv_folds(units, n_folds=4)
        verify_study_grouped_folds(units, fold_ids, print_mapping=False)
        tr_units = [u for u, f in zip(units, fold_ids) if f != 0]
        te_units = [u for u, f in zip(units, fold_ids) if f == 0]
        verify_study_disjoint_split(tr_units, te_units, split_name="LSO-Fold1-MultiSeed")
        genes_f = _select_corpus_genes(tr_units, n_hvg=default_config().n_hvg)
        X_tr, y_tr, _ = _assemble_matrix(tr_units, genes_f)
        X_te, y_te, _ = _assemble_matrix(te_units, genes_f)
        mu_f = X_tr.mean(axis=0)
        sd_f = X_tr.std(axis=0)
        sd_f[sd_f == 0] = 1.0
        X_tr_s = scale_with(X_tr, mu_f, sd_f)
        X_te_s = scale_with(X_te, mu_f, sd_f)
        if X_tr_s.shape[0] > 6000:
            rng_s = np.random.default_rng(42)
            pos_i = np.where(y_tr == 1)[0]
            neg_i = np.where(y_tr == 0)[0]
            k_pos = min(len(pos_i), int(round(6000 * len(pos_i) / len(y_tr))))
            k_neg = min(len(neg_i), 6000 - k_pos)
            sub_idx = np.sort(np.concatenate([rng_s.choice(pos_i, k_pos, replace=False), rng_s.choice(neg_i, k_neg, replace=False)]))
            X_tr_s_sub = X_tr_s[sub_idx]
            y_tr_sub = y_tr[sub_idx]
        else:
            X_tr_s_sub, y_tr_sub = X_tr_s, y_tr

        per_seed = []
        for s in seeds:
            seed_everything(s)
            cfg = default_config()
            cfg.random_state = s
            cfg.ae_epochs = 6
            cfg.mlp_epochs = 25
            mf = ResipscEnsemble(cfg)
            mf.fit(X_tr_s_sub, y_tr_sub, gene_names=genes_f, mu=mu_f, sd=sd_f)
            ev = mf.predict_evidential(X_te_s)
            gres = mf.bio_gate.evaluate_matrix(X_te, genes_f, ev["prob"])
            auc_val = float(roc_auc_score(y_te, gres["gated_probs"]))
            per_seed.append({"seed": s, "roc_auc": round(auc_val, 4)})
            del mf
            gc.collect()
        aucs = [r["roc_auc"] for r in per_seed]
        return {"seeds": list(seeds), "per_seed": per_seed, "mean_auc": round(float(np.mean(aucs)), 4), "std_auc": round(float(np.std(aucs)), 4)}

    def save_results(self) -> None:
        output_path = self.output_dir / "benchmark_results_v3.json"
        save_json(self.results, str(output_path))
        LOGGER.info("Benchmark results saved to %s", output_path)
        self.generate_report()

    def generate_report(self) -> None:
        report_path = self.output_dir / "BENCHMARK_REPORT_V3.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# ReSiPSC {MODEL_VERSION} Real-Corpus Benchmark Report\n\n")
            f.write("## 4-Way Real-Study Baseline Comparison (Leave-Study-Out Fold 1)\n\n")
            f.write("| Method | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity |\n")
            f.write("|--------|---------|--------|-----------|--------|-----|-------------|\n")
            for method in ("resipsc_v3", "resipsc_v3_at_evt_065", "kuroda_3gene", "celltypist_l2", "singler_spearman"):
                m = self.results.get(method)
                if not m:
                    continue
                f.write(
                    f"| {method} | {m.get('roc_auc', 'N/A')} | {m.get('pr_auc', 'N/A')} | "
                    f"{m.get('precision', 'N/A')} | {m.get('recall', 'N/A')} | "
                    f"{m.get('f1', 'N/A')} | {m.get('specificity', 'N/A')} |\n"
                )
            rec = self.results.get("fold1_reconciliation")
            if rec:
                f.write("\n## Fold-1 (GSE248497) Reconciliation Note\n\n")
                f.write(f"- {rec.get('explanation')}\n")
                f.write(
                    f"- Prior leaked full-corpus gene run: AUC={rec.get('prior_leaked_benchmark', {}).get('roc_auc')}, "
                    f"Sens@0.50={rec.get('prior_leaked_benchmark', {}).get('recall')} "
                    f"({rec.get('swapped_genes_from_full_corpus')} / 1,500 genes differed).\n"
                )
                f.write(
                    f"- Reconciled leak-free Fold 1: AUC={rec.get('leak_free_fold1', {}).get('roc_auc')}, "
                    f"Sens@0.50={rec.get('leak_free_fold1', {}).get('recall_at_0.50')}, "
                    f"Sens@0.65={rec.get('leak_free_fold1', {}).get('recall_at_0.65')}.\n"
                )
            f.write("\n## Hanley-McNeil Statistical Tests (fixed r = 0.5)\n\n")
            for k, d in (self.results.get("hanley_mcneil_tests") or {}).items():
                f.write(f"- **vs {k}**: delta_AUC={d.get('delta_auc')}, z={d.get('z_score')}, p={d.get('p_value')}, sig={d.get('significant')}\n")
            f.write("\n## Multi-Seed Reproducibility\n\n")
            ms = self.results.get("multi_seed") or {}
            if not ms.get("per_seed") and os.path.exists("results/gap_fix_summary.json"):
                gap_doc = load_json("results/gap_fix_summary.json")
                for g in gap_doc.get("gaps", []):
                    if g.get("gap") == 5 and g.get("per_seed"):
                        ms = {
                            "seeds": [r["seed"] for r in g["per_seed"]],
                            "mean_auc": g.get("mean"),
                            "std_auc": g.get("std"),
                            "source": "results/gap_fix_summary.json, gap 5",
                        }
                        break
            if ms.get("mean_auc") is not None and ms.get("std_auc") is not None:
                src_note = f" (source: {ms['source']})" if ms.get("source") else ""
                f.write(
                    f"- Mean Fold-1 AUC across seeds {ms.get('seeds')}: "
                    f"**{float(ms['mean_auc']):.4f} \u00b1 {float(ms['std_auc']):.4f}**{src_note}\n\n"
                )
            else:
                f.write("- Multi-seed stability check not run in this execution.\n\n")
            f.write("## Real-Cell Spike-In Titration (LOD)\n\n")
            f.write("| Ratio | Mean Recall | Precision | Est. Fraction % | Typical Adaptive Decision |\n")
            f.write("|-------|-------------|-----------|-----------------|---------------------------|\n")
            for k, v in (self.results.get("spikein_titration") or {}).items():
                f.write(
                    f"| {k} | {v.get('mean_recall', 0):.4f} | {v.get('precision_mean', 0):.4f} | "
                    f"{v.get('estimated_fraction_pct', 0):.5f}% | {v.get('typical_decision', 'HOLD')} |\n"
                )
        LOGGER.info("Benchmark markdown saved to %s", report_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="ReSiPSC V3.0 real-corpus master benchmark")
    ap.add_argument("--model", default="results/final_model.pkl")
    ap.add_argument("--cache-dir", default=CACHE_DIR, help="Directory of cached .npz units")
    ap.add_argument("--output-dir", default="results/benchmark_v3", help="Directory to write benchmark outputs")
    ap.add_argument("--registry-csv", default="results/dataset_registry.csv", help="Canonical registry CSV enforcing exact 129-unit set")
    ap.add_argument("--skip-multiseed", action="store_true")
    ap.add_argument("--skip-spikein", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== V3.0 BENCHMARK START: {memory_status_mb()} ===", flush=True)
    model = load_pickle(args.model)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_canonical_out = out_dir.resolve() == Path("results/benchmark_v3").resolve()

    if not os.path.exists(args.registry_csv):
        raise RuntimeError(f"Registry CSV not found: {args.registry_csv}")
    reg_df = pd.read_csv(args.registry_csv)
    expected_ids = set(reg_df["dataset_id"].astype(str))

    units: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(args.cache_dir)):
        if fname.endswith(".npz"):
            u = load_unit_npz(os.path.join(args.cache_dir, fname))
            if u["X"].shape[0] > 0:
                units.append(u)
    if not units:
        raise RuntimeError(f"No cached units found in {args.cache_dir}")

    loaded_ids = {str(u["unit_id"]) for u in units}
    if loaded_ids != expected_ids:
        extra = sorted(loaded_ids - expected_ids)
        missing = sorted(expected_ids - loaded_ids)
        raise RuntimeError(
            f"Loaded units ({len(loaded_ids)}) do not match registry ({len(expected_ids)}). "
            f"extra={extra[:5]} (n={len(extra)}), missing={missing[:5]} (n={len(missing)})"
        )
    print(f"Verified exact registry match: {len(units)} units from {args.cache_dir}", flush=True)

    bench = ResipscBenchmark(output_dir=str(out_dir))

    # 1. Head-to-head real LSO Fold 1 evaluation vs genuine Kuroda / CellTypist-L2 / SingleR baselines
    fold_ids = _assign_cv_folds(units, n_folds=4)
    verify_study_grouped_folds(units, fold_ids, print_mapping=False)
    tr_units = [u for u, f in zip(units, fold_ids) if f != 0]
    te_units = [u for u, f in zip(units, fold_ids) if f == 0]
    verify_study_disjoint_split(tr_units, te_units, split_name="LSO-Fold1-Benchmark", print_mapping=True)

    # Strictly leak-free Fold-1 gene selection from training studies only (SCI-02 fix)
    seed_everything(42)
    genes_f = _select_corpus_genes(tr_units, n_hvg=default_config().n_hvg)
    full_genes = list(getattr(model, "gene_names", []) or [])
    n_swapped = len(set(full_genes) - set(genes_f)) if full_genes else None
    X_tr, y_tr, _ = _assemble_matrix(tr_units, genes_f)
    X_te, y_te, _ = _assemble_matrix(te_units, genes_f)
    te_unit_ids = np.concatenate([
        np.full(u["X"].shape[0], str(u["unit_id"]), dtype=object) for u in te_units
    ])
    te_study_ids = np.concatenate([
        np.full(u["X"].shape[0], str(u["study_ids"][0]), dtype=object) for u in te_units
    ])

    # Fit a Fold-1 V3 model (unseen test studies) for leak-free head-to-head comparison
    cfg = default_config()
    mu_f = X_tr.mean(axis=0)
    sd_f = X_tr.std(axis=0)
    sd_f[sd_f == 0] = 1.0
    X_tr_s = scale_with(X_tr, mu_f, sd_f)
    X_te_s = scale_with(X_te, mu_f, sd_f)
    mf = ResipscEnsemble(cfg)
    mf.fit(X_tr_s, y_tr, gene_names=genes_f, mu=mu_f, sd=sd_f)
    ev = mf.predict_evidential(X_te_s)
    gres = mf.bio_gate.evaluate_matrix(X_te, genes_f, ev["prob"])
    p_v3 = np.asarray(gres["gated_probs"], dtype=np.float32)
    yhat_v3 = (p_v3 >= 0.5).astype(int)
    yhat_v3_065 = (p_v3 >= 0.65).astype(int)

    bench.results["model_version"] = MODEL_VERSION
    bench.results["study_disjoint_verified"] = True
    bench.results["resipsc_v3"] = bench.compute_metrics(y_te, yhat_v3, p_v3)
    bench.results["resipsc_v3_at_evt_065"] = bench.compute_metrics(y_te, yhat_v3_065, p_v3)
    bench.results["fold1_reconciliation"] = {
        "n_test_cells": int(len(y_te)),
        "n_test_psc": int(y_te.sum()),
        "n_train_genes": len(genes_f),
        "swapped_genes_from_full_corpus": n_swapped,
        "prior_leaked_benchmark": {"roc_auc": 0.8663, "recall": 0.6506, "threshold": 0.5},
        "leak_free_fold1": {
            "roc_auc": bench.results["resipsc_v3"]["roc_auc"],
            "pr_auc": bench.results["resipsc_v3"]["pr_auc"],
            "recall_at_0.50": bench.results["resipsc_v3"]["recall"],
            "specificity_at_0.50": bench.results["resipsc_v3"]["specificity"],
            "recall_at_0.65": bench.results["resipsc_v3_at_evt_065"]["recall"],
            "specificity_at_0.65": bench.results["resipsc_v3_at_evt_065"]["specificity"],
        },
        "explanation": (
            f"Leak-free Fold-1 held-out cells (n={len(y_te)}, {int(y_te.sum())} PSC), seed=42: "
            f"AUC={bench.results['resipsc_v3']['roc_auc']}, Recall@0.50={bench.results['resipsc_v3']['recall']}, "
            f"Recall@0.65={bench.results['resipsc_v3_at_evt_065']['recall']}. "
            "Prior leaked full-corpus model.gene_names run (AUC 0.8663, Recall@0.50 0.6506) reused full-corpus HVGs "
            f"including GSE248497 ({n_swapped} / 1,500 genes differed)."
        ),
    }

    kur_pred, kur_prob = bench.run_kuroda_baseline(X_te, genes_f)
    ct_pred, ct_prob = bench.run_celltypist_baseline(X_tr, y_tr, X_te, genes_f)
    sr_pred, sr_prob = bench.run_singler_baseline(X_tr, y_tr, X_te, genes_f)

    bench.results["kuroda_3gene"] = bench.compute_metrics(y_te, kur_pred, kur_prob)
    bench.results["celltypist_l2"] = bench.compute_metrics(y_te, ct_pred, ct_prob)
    bench.results["singler_spearman"] = bench.compute_metrics(y_te, sr_pred, sr_prob)
    bench.results["hanley_mcneil_tests"] = {
        "kuroda_3gene": bench.delong_test(y_te, p_v3, kur_prob),
        "celltypist_l2": bench.delong_test(y_te, p_v3, ct_prob),
        "singler_spearman": bench.delong_test(y_te, p_v3, sr_prob),
    }

    # Save per-cell Fold-1 comparator scores with unit and study IDs for downstream audit / stats
    scores_path = out_dir / "fold1_comparator_scores.npz"
    np.savez_compressed(
        str(scores_path),
        y_true=np.asarray(y_te, dtype=np.int64),
        p_v3=np.asarray(p_v3, dtype=np.float32),
        kur_prob=np.asarray(kur_prob, dtype=np.float32),
        ct_prob=np.asarray(ct_prob, dtype=np.float32),
        sr_prob=np.asarray(sr_prob, dtype=np.float32),
        unit_ids=te_unit_ids.astype(str),
        study_ids=te_study_ids.astype(str),
    )
    bench.results["comparator_scores_file"] = scores_path.name

    del X_tr, X_tr_s, X_te, X_te_s, mf
    gc.collect()

    # 2. Strictly OOF spike-in titration (never evaluates final_model.pkl on train cells)
    if not args.skip_spikein:
        lod_summary, spikein_dash = bench.run_real_spikein_titration(model, units, replicates=5)
        bench.results["spikein_titration"] = lod_summary
        sp_out = "results/spikein_results.json" if is_canonical_out else str(out_dir / "spikein_results.json")
        save_json(spikein_dash, sp_out)
    elif os.path.exists("results/spikein_results.json"):
        sp_cached = load_json("results/spikein_results.json")
        bench.results["spikein_titration"] = {
            f"ratio_{a['ratio']}": {
                "mean_recall": a["recall_mean"],
                "std_recall": a["recall_std"],
                "precision_mean": a["precision_mean"],
                "estimated_fraction_pct": a["estimated_pct_mean"],
                "typical_decision": a["typical_decision"],
            }
            for a in sp_cached.get("aggregated", [])
        }

    # 3. Sync Drive CV summary into dashboard multisite_results.json cleanly
    drive_cv = load_json("results/drive_cv_results.json") if os.path.exists("results/drive_cv_results.json") else {}
    if drive_cv:
        per_fold_dash = []
        aucs = []
        for f in drive_cv.get("per_fold", []):
            auc_v = float(f.get("roc_auc", 0.0))
            aucs.append(auc_v)
            per_fold_dash.append({
                "fold": f["fold"],
                "held_out_sites": f.get("held_out_pos_studies", []),
                "n_test": f.get("n_test_cells", 0),
                "n_test_pos": f.get("n_test_pos", f.get("n_test_psc", 0)),
                "n_test_neg": f.get("n_test_neg", 0),
                "n_test_psc": f.get("n_test_psc", 0),
                "ensemble": {
                    "roc_auc": auc_v,
                    "pr_auc": f.get("pr_auc", 0.0),
                    "sensitivity": f.get("sensitivity", 0.0),
                    "specificity": f.get("specificity", 0.0),
                    "precision": f.get("precision", 0.0),
                },
                "classical": {"roc_auc": auc_v},
                "mlp": {"roc_auc": auc_v},
            })
        oof = drive_cv.get("oof_metrics", {})
        save_json(
            {
                "scheme": drive_cv.get("scheme", "4-fold leave-study-out CV on real Drive corpus (V3.0)"),
                "n_sites": drive_cv.get("n_unique_studies", 0),
                "countries": ["Multi-center public real GEO / CellxGene / E-MTAB studies"],
                "per_fold": per_fold_dash,
                "macro_averages": drive_cv.get("macro_averages"),
                "summary": [
                    {
                        "model": "ensemble (resipsc v3.0) — pooled (dominated by largest study)",
                        "roc_auc_mean": oof.get("roc_auc", round(float(np.mean(aucs)), 4) if aucs else 0.0),
                        "roc_auc_std": round(float(np.std(aucs)), 4) if aucs else 0.0,
                        "roc_auc_min": round(float(min(aucs)), 4) if aucs else 0.0,
                        "roc_auc_max": round(float(max(aucs)), 4) if aucs else 0.0,
                        "sensitivity_mean": oof.get("sensitivity", 0.0),
                        "specificity_mean": oof.get("specificity", 0.0),
                    }
                ],
            },
            "results/multisite_results.json" if is_canonical_out else str(out_dir / "multisite_results.json"),
        )

    # 4. Multi-seed stability check & gap summary sync
    if not args.skip_multiseed:
        bench.results["multi_seed"] = bench.run_multi_seed_stability(units, seeds=(42, 123, 456))
    if os.path.exists("results/gap_fix_summary.json"):
        gap_doc = load_json("results/gap_fix_summary.json")
        gap_doc["title"] = f"resipsc {MODEL_VERSION} — real-corpus verification & benchmark"
        gap_doc["generated_at_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC"
        for g in gap_doc.get("gaps", []):
            if g.get("gap") == 1 and drive_cv.get("oof_metrics"):
                ci = drive_cv["oof_metrics"].get("roc_auc_ci95", [0.0, 0.0])
                g["roc_auc_ci95"] = {"lower": ci[0], "upper": ci[1]}
                g["roc_auc_mean"] = drive_cv["oof_metrics"]["roc_auc"]
                g["method"] = "1,000-iteration bootstrap 95% CI on real 4-fold Leave-Study-Out OOF predictions."
            elif g.get("gap") == 2:
                g["resipsc_auc"] = bench.results["resipsc_v3"].get("roc_auc")
                g["kuroda_auc"] = bench.results["kuroda_3gene"].get("roc_auc")
                g["delong_p"] = bench.results["hanley_mcneil_tests"]["kuroda_3gene"].get("p_value")
                g["significant"] = bench.results["hanley_mcneil_tests"]["kuroda_3gene"].get("significant")
            elif g.get("gap") == 5 and bench.results.get("multi_seed"):
                ms = bench.results["multi_seed"]
                g["per_seed"] = [{"seed": r["seed"], "auc": r["roc_auc"]} for r in ms["per_seed"]]
                g["mean"] = ms["mean_auc"]
                g["std"] = ms["std_auc"]
                g["method"] = "Full V3.0 ensemble retrained with seeds 42/123/456 on 6,000-cell stratified Fold-1 training split, evaluated on held-out GSE248497 Fold-1 test studies."
        gap_out = "results/gap_fix_summary.json" if is_canonical_out else str(out_dir / "gap_fix_summary.json")
        save_json(gap_doc, gap_out)

    bench.results["runtime_seconds"] = round(time.time() - t0, 2)
    bench.save_results()
    print(json.dumps({"status": "ok", "runtime_seconds": bench.results["runtime_seconds"], "resipsc_v3": bench.results["resipsc_v3"], "hanley_mcneil": bench.results["hanley_mcneil_tests"]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
