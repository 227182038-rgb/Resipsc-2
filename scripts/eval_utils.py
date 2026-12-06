"""Shared leak-free evaluation, study-grouping verification, and OOF benchmark helpers."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from resipsc.validation.adaptive_threshold import AdaptiveDispositionClassifier
from resipsc.validation.quantification import (
    DEFAULT_PER_LINEAGE_FPR,
    quantify_psc_burden,
    resolve_background_quantification,
)


ECTODERM_LABELS = {
    "ectoderm", "ectoderm_limbal", "Neural Stem Cells",
    "Retinal Differentiation", "Retina", "Neurons", "Brain", "Skin",
}
MESODERM_LABELS = {
    "mesoderm", "Hematopoietic Stem Cells", "Cardiac Differentiation",
    "Heart", "Smooth Muscle", "Blood Vessels", "Renal Differentiation",
    "Kidney", "Immune Cells",
}
ENDODERM_LABELS = {
    "endoderm", "Liver", "Pancreas", "Lungs",
}


def germ_layer_of(u: Dict[str, Any]) -> str:
    """Map unit lineage metadata to coarse germ-layer / biological bucket."""
    lin = str(u.get("lineage", ""))
    if lin in ECTODERM_LABELS:
        return "ectoderm"
    if lin in MESODERM_LABELS:
        return "mesoderm"
    if lin in ENDODERM_LABELS:
        return "endoderm"
    if lin in ("pluripotent", "mixed"):
        return "pluripotent"
    return "other_somatic"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return exact Wilson 95% confidence interval for proportion k / n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def rule_of_three_fpr(n_neg: int) -> Optional[float]:
    """Upper 95% confidence bound (3 / n) on FPR when 0 false positives occur in n negatives."""
    if n_neg <= 0:
        return None
    return round(min(1.0, 3.0 / float(n_neg)), 6)


def verify_study_grouped_folds(
    units: List[Dict[str, Any]],
    fold_ids: Sequence[int],
    print_mapping: bool = False,
) -> Dict[str, Any]:
    """Assert that every CV fold split groups strictly by study_id (zero leakage across folds)."""
    if len(units) != len(fold_ids):
        raise ValueError(f"units ({len(units)}) and fold_ids ({len(fold_ids)}) length mismatch")

    study_to_folds: Dict[str, set] = defaultdict(set)
    fold_to_studies: Dict[int, set] = defaultdict(set)
    study_counts: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"n_units": 0, "n_cells": 0, "n_pos": 0, "n_neg": 0}
    )

    for u, f in zip(units, fold_ids):
        unit_studies = {str(s) for s in u["study_ids"]}
        if len(unit_studies) != 1:
            raise AssertionError(f"Unit {u['unit_id']} spans multiple study IDs: {sorted(unit_studies)}")
        sid = next(iter(unit_studies))
        f1 = int(f) + 1
        study_to_folds[sid].add(f1)
        fold_to_studies[f1].add(sid)
        study_counts[sid]["n_units"] += 1
        study_counts[sid]["n_cells"] += int(u["X"].shape[0])
        study_counts[sid]["n_pos"] += int(u["y"].sum())
        study_counts[sid]["n_neg"] += int((u["y"] == 0).sum())

    cross_fold = {s: sorted(fs) for s, fs in study_to_folds.items() if len(fs) > 1}
    assert len(cross_fold) == 0, f"CV leakage detected: studies appear in multiple folds: {cross_fold}"

    study_map = {
        s: {
            "fold": next(iter(fs)),
            **study_counts[s],
        }
        for s, fs in sorted(study_to_folds.items())
    }
    folds_summary = {
        f"fold_{f}": sorted(sts)
        for f, sts in sorted(fold_to_studies.items())
    }

    if print_mapping:
        print("=== STUDY -> FOLD VERIFICATION (study_disjoint=True) ===", flush=True)
        for f in sorted(fold_to_studies):
            sts = sorted(fold_to_studies[f])
            pos_s = [s for s in sts if study_counts[s]["n_pos"] > 0]
            print(f"  Fold {f}: {len(sts)} studies | pos_studies={pos_s}", flush=True)
        for sid, info in study_map.items():
            print(
                f"    study={sid:32s} -> fold={info['fold']} "
                f"(units={info['n_units']}, cells={info['n_cells']}, pos={info['n_pos']}, neg={info['n_neg']})",
                flush=True,
            )

    return {
        "study_disjoint_verified": True,
        "n_studies": len(study_map),
        "cross_fold_studies": [],
        "study_to_fold": study_map,
        "fold_to_studies": folds_summary,
    }


def verify_study_disjoint_split(
    tr_units: List[Dict[str, Any]],
    te_units: List[Dict[str, Any]],
    split_name: str = "split",
    print_mapping: bool = False,
) -> Dict[str, Any]:
    """Assert zero study_id overlap between training units and test units."""
    tr_studies = {str(s) for u in tr_units for s in u["study_ids"]}
    te_studies = {str(s) for u in te_units for s in u["study_ids"]}
    overlap = sorted(tr_studies & te_studies)
    assert not overlap, f"Study leakage in {split_name}: overlap={overlap}"
    if print_mapping:
        print(
            f"=== {split_name} study split verified (overlap=0): "
            f"train={len(tr_studies)} studies, test={len(te_studies)} studies ===",
            flush=True,
        )
    return {
        "study_disjoint_verified": True,
        "overlap": [],
        "n_train_studies": len(tr_studies),
        "n_test_studies": len(te_studies),
        "test_studies": sorted(te_studies),
    }


def binary_metrics_block(
    y_true: np.ndarray,
    probs: np.ndarray,
    thr: float = 0.5,
) -> Dict[str, Any]:
    """Compute binary metrics safely, handling single-class subsets cleanly."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    yhat = (p >= thr).astype(int)
    n = int(len(y))
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    tp = int(((y == 1) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())

    two_cls = (n_pos > 0) and (n_neg > 0)
    auc_v = round(float(roc_auc_score(y, p)), 4) if two_cls else None
    pr_v = round(float(average_precision_score(y, p)), 4) if two_cls else None
    sens = round(float(tp / n_pos), 4) if n_pos > 0 else None
    spec = round(float(tn / n_neg), 4) if n_neg > 0 else None
    fpr = round(float(fp / n_neg), 4) if n_neg > 0 else None
    prec = round(float(precision_score(y, yhat, zero_division=0)), 4) if int(yhat.sum()) > 0 else (0.0 if n_pos > 0 else None)

    return {
        "threshold": float(thr),
        "n_cells": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "roc_auc": auc_v,
        "pr_auc": pr_v,
        "sensitivity": sens,
        "specificity": spec,
        "fpr": fpr,
        "precision": prec,
    }


def _macro_summary(items: List[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_groups": len(items)}
    for k in keys:
        vals = [float(it[k]) for it in items if it.get(k) is not None]
        if vals:
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals)), 4)
            out[f"{k}_n"] = len(vals)
        else:
            out[f"{k}_mean"] = None
            out[f"{k}_n"] = 0
    return out


def compute_study_and_lineage_breakdown(
    units: List[Dict[str, Any]],
    p_all: np.ndarray,
    y_all: np.ndarray,
    germ_layer_fn,
    fold_ids: Optional[Sequence[int]] = None,
    evt_cutoff: float = 0.65,
) -> Dict[str, Any]:
    """Compute per-study, per-lineage, and macro-average metrics from aligned predictions."""
    by_study: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"p": [], "y": [], "lineages": set(), "folds": set(), "n_units": 0}
    )
    by_germ: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"p": [], "y": [], "studies": set()})
    by_germ_clean: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"p": [], "y": [], "studies": set()})
    by_lineage: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"p": [], "y": [], "studies": set()})

    pos = 0
    for idx_u, u in enumerate(units):
        nu = int(u["X"].shape[0])
        pu = np.asarray(p_all[pos : pos + nu], dtype=np.float32)
        yu = np.asarray(y_all[pos : pos + nu], dtype=int)
        pos += nu

        sid = str(u["study_ids"][0])
        lin = str(u.get("lineage", "unknown"))
        gl = str(germ_layer_fn(u))
        f1 = (int(fold_ids[idx_u]) + 1) if fold_ids is not None else None
        is_ambig = ("d11" in str(u["unit_id"])) or ("d24" in str(u["unit_id"]))

        by_study[sid]["p"].append(pu)
        by_study[sid]["y"].append(yu)
        by_study[sid]["lineages"].add(gl)
        if f1 is not None:
            by_study[sid]["folds"].add(f1)
        by_study[sid]["n_units"] += 1

        by_germ[gl]["p"].append(pu)
        by_germ[gl]["y"].append(yu)
        by_germ[gl]["studies"].add(sid)

        if not is_ambig:
            by_germ_clean[gl]["p"].append(pu)
            by_germ_clean[gl]["y"].append(yu)
            by_germ_clean[gl]["studies"].add(sid)

        by_lineage[lin]["p"].append(pu)
        by_lineage[lin]["y"].append(yu)
        by_lineage[lin]["studies"].add(sid)

    per_study: List[Dict[str, Any]] = []
    for sid in sorted(by_study):
        rec = by_study[sid]
        ps = np.concatenate(rec["p"])
        ys = np.concatenate(rec["y"])
        m50 = binary_metrics_block(ys, ps, thr=0.50)
        m_evt = binary_metrics_block(ys, ps, thr=evt_cutoff)
        per_study.append({
            "study_id": sid,
            "fold": sorted(rec["folds"])[0] if len(rec["folds"]) == 1 else sorted(rec["folds"]),
            "n_units": rec["n_units"],
            "germ_layers": sorted(rec["lineages"]),
            "n_cells": m_evt["n_cells"],
            "n_pos": m_evt["n_pos"],
            "n_neg": m_evt["n_neg"],
            "rule_of_three_fpr_bound": rule_of_three_fpr(m_evt["n_neg"]),
            "mean_prob_pos": round(float(ps[ys == 1].mean()), 4) if (ys == 1).any() else None,
            "mean_prob_neg": round(float(ps[ys == 0].mean()), 4) if (ys == 0).any() else None,
            "metrics_at_0.50": m50,
            f"metrics_at_{evt_cutoff}": m_evt,
        })

    def _lineage_rows(bucket: Dict[str, Dict[str, Any]], label_key: str) -> List[Dict[str, Any]]:
        rows = []
        for k in sorted(bucket):
            ps = np.concatenate(bucket[k]["p"])
            ys = np.concatenate(bucket[k]["y"])
            m50 = binary_metrics_block(ys, ps, thr=0.50)
            m_evt = binary_metrics_block(ys, ps, thr=evt_cutoff)
            rows.append({
                label_key: k,
                "n_studies": len(bucket[k]["studies"]),
                "n_cells": m_evt["n_cells"],
                "n_pos": m_evt["n_pos"],
                "n_neg": m_evt["n_neg"],
                "rule_of_three_fpr_bound": rule_of_three_fpr(m_evt["n_neg"]),
                "metrics_at_0.50": m50,
                f"metrics_at_{evt_cutoff}": m_evt,
            })
        return rows

    per_germ = _lineage_rows(by_germ, "germ_layer")
    per_germ_clean = _lineage_rows(by_germ_clean, "germ_layer")
    per_sublineage = _lineage_rows(by_lineage, "lineage")

    study_m50 = [r["metrics_at_0.50"] for r in per_study]
    study_mevt = [r[f"metrics_at_{evt_cutoff}"] for r in per_study]
    germ_m50 = [r["metrics_at_0.50"] for r in per_germ]
    germ_mevt = [r[f"metrics_at_{evt_cutoff}"] for r in per_germ]

    macro_averages = {
        "across_studies_at_0.50": _macro_summary(
            study_m50, ["roc_auc", "pr_auc", "sensitivity", "specificity", "fpr", "precision"]
        ),
        f"across_studies_at_{evt_cutoff}": _macro_summary(
            study_mevt, ["roc_auc", "pr_auc", "sensitivity", "specificity", "fpr", "precision"]
        ),
        "across_germ_layers_at_0.50": _macro_summary(
            germ_m50, ["roc_auc", "pr_auc", "sensitivity", "specificity", "fpr"]
        ),
        f"across_germ_layers_at_{evt_cutoff}": _macro_summary(
            germ_mevt, ["roc_auc", "pr_auc", "sensitivity", "specificity", "fpr"]
        ),
    }

    return {
        "per_study": per_study,
        "per_germ_layer": per_germ,
        "per_germ_layer_clean_excluding_d11_d24": per_germ_clean,
        "per_sublineage": per_sublineage,
        "macro_averages": macro_averages,
    }


def run_held_out_sample_benchmark(
    units: List[Dict[str, Any]],
    p_oof: np.ndarray,
    epi_oof: np.ndarray,
    y_all: np.ndarray,
    germ_layer_fn,
    evt_cutoff: float = 0.65,
    qcal: Optional[Dict[str, Any]] = None,
    n_sample: int = 10_000,
    levels_pct: Sequence[float] = (0.0, 10.0, 1.0, 0.1, 0.01),
    n_replicates: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sample-level held-out OOF benchmark across lineages & dilutions (>=50 reps each) with BUG-01."""
    rng = np.random.default_rng(seed)
    adc = AdaptiveDispositionClassifier(min_release_cells=1500)
    qcal = dict(qcal or {"sens": 0.6152, "fpr": 0.017987, "per_lineage_fpr": DEFAULT_PER_LINEAGE_FPR})

    neg_pools: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"p": [], "e": [], "studies": set()})
    psc_p_list: List[np.ndarray] = []
    psc_e_list: List[np.ndarray] = []
    psc_studies: set = set()

    pos = 0
    for u in units:
        nu = int(u["X"].shape[0])
        pu = np.asarray(p_oof[pos : pos + nu], dtype=np.float32)
        eu = np.asarray(epi_oof[pos : pos + nu], dtype=np.float32)
        yu = np.asarray(y_all[pos : pos + nu], dtype=int)
        pos += nu

        sid = str(u["study_ids"][0])
        uid = str(u["unit_id"])
        gl = str(germ_layer_fn(u))
        is_d1124 = ("d11" in uid) or ("d24" in uid)
        is_day25 = ("Day2" in uid) or ("Day5" in uid)

        neg_mask = yu == 0
        if np.any(neg_mask):
            if gl in ("ectoderm", "mesoderm", "endoderm", "other_somatic"):
                neg_pools[gl]["p"].append(pu[neg_mask])
                neg_pools[gl]["e"].append(eu[neg_mask])
                neg_pools[gl]["studies"].add(sid)
                neg_pools["all_non_psc_somatic"]["p"].append(pu[neg_mask])
                neg_pools["all_non_psc_somatic"]["e"].append(eu[neg_mask])
                neg_pools["all_non_psc_somatic"]["studies"].add(sid)
            if gl == "ectoderm" and not is_d1124:
                neg_pools["ectoderm_clean"]["p"].append(pu[neg_mask])
                neg_pools["ectoderm_clean"]["e"].append(eu[neg_mask])
                neg_pools["ectoderm_clean"]["studies"].add(sid)
            if gl == "mesoderm" and not is_day25:
                neg_pools["mesoderm_clean"]["p"].append(pu[neg_mask])
                neg_pools["mesoderm_clean"]["e"].append(eu[neg_mask])
                neg_pools["mesoderm_clean"]["studies"].add(sid)

        pos_mask = yu == 1
        if np.any(pos_mask):
            psc_p_list.append(pu[pos_mask])
            psc_e_list.append(eu[pos_mask])
            psc_studies.add(sid)

    psc_p = np.concatenate(psc_p_list)
    psc_e = np.concatenate(psc_e_list)

    lineage_order = [
        "ectoderm",
        "ectoderm_clean",
        "mesoderm",
        "mesoderm_clean",
        "endoderm",
        "other_somatic",
        "all_non_psc_somatic",
    ]

    per_lineage_out: Dict[str, Any] = {}
    for lin in lineage_order:
        if lin not in neg_pools or not neg_pools[lin]["p"]:
            continue
        npool = np.concatenate(neg_pools[lin]["p"])
        epool = np.concatenate(neg_pools[lin]["e"])
        n_unique_neg = int(len(npool))
        n_fp_cell_65 = int((npool >= evt_cutoff).sum())
        n_fp_cell_50 = int((npool >= 0.50).sum())
        fpr65_ci = wilson_ci(n_fp_cell_65, n_unique_neg)
        fpr50_ci = wilson_ci(n_fp_cell_50, n_unique_neg)

        q_res = resolve_background_quantification(qcal, background_lineage=lin)
        sens_use = float(q_res["sens"])
        fpr_lin = float(n_fp_cell_65 / max(1, n_unique_neg))

        level_results: Dict[str, Any] = {}
        for pct in levels_pct:
            n_sp = 0 if pct == 0.0 else max(1, int(round((pct / 100.0) * n_sample)))
            n_bg = n_sample - n_sp
            n_flagged_samples = 0
            n_non_release_samples = 0
            n_quarantine_samples = 0
            n_binom_sig_samples = 0
            n_below_loq_samples = 0
            rep_recalls: List[float] = []
            rep_precs: List[float] = []
            rep_fps: List[int] = []
            rep_tps: List[int] = []
            rep_rg_pct: List[float] = []
            rep_loq_pct: List[float] = []
            rep_ucl95_pct: List[float] = []
            rep_binom_p: List[float] = []
            last_display = "<LOQ"

            for _ in range(n_replicates):
                bg_idx = rng.integers(0, n_unique_neg, size=n_bg)
                bp = npool[bg_idx]
                be = epool[bg_idx]
                fp_evt = int((bp >= evt_cutoff).sum())
                rep_fps.append(fp_evt)

                if n_sp > 0:
                    sp_idx = rng.integers(0, len(psc_p), size=n_sp)
                    pp = psc_p[sp_idx]
                    pe = psc_e[sp_idx]
                    mix_e = np.concatenate([be, pe])
                    tp_evt = int((pp >= evt_cutoff).sum())
                    rep_tps.append(tp_evt)
                    rep_recalls.append(float(tp_evt / n_sp))
                else:
                    mix_e = be
                    tp_evt = 0

                n_det = tp_evt + fp_evt
                if n_sp > 0:
                    rep_precs.append(float(tp_evt / n_det) if n_det > 0 else 0.0)
                if n_det > 0:
                    n_flagged_samples += 1

                qb = quantify_psc_burden(
                    n_cells=n_sample,
                    n_flagged=n_det,
                    sens=sens_use,
                    fpr_bg=fpr_lin,
                    n_neg_ref=n_unique_neg,
                    fp_ref=n_fp_cell_65,
                    background_label=lin,
                )
                rep_rg_pct.append(float(qb["rogan_gladen_pct"]))
                rep_loq_pct.append(float(qb["loq_pct"]))
                rep_ucl95_pct.append(float(qb["psc_pct_ucl95"]))
                rep_binom_p.append(float(qb["binomial_p_value"]))
                last_display = str(qb["estimated_psc_fraction_display"])
                if qb["below_loq"]:
                    n_below_loq_samples += 1
                if qb["binomial_significant_alpha_0_05"]:
                    n_binom_sig_samples += 1

                dec = adc.classify(
                    n_cells=n_sample,
                    n_detected=n_det,
                    estimated_fraction=float(qb["rogan_gladen_fraction"]),
                    mean_epistemic=float(np.mean(mix_e)),
                    uncertain_pct=float(100.0 * np.mean(mix_e > 0.45)),
                    kl_divergence=0.0,
                    calibration_status="STABLE",
                )["decision"]
                if dec != "RELEASE":
                    n_non_release_samples += 1
                if dec == "QUARANTINE":
                    n_quarantine_samples += 1

            det_rate = n_non_release_samples / float(n_replicates)
            det_ci = wilson_ci(n_non_release_samples, n_replicates)
            binom_rate = n_binom_sig_samples / float(n_replicates)
            binom_ci = wilson_ci(n_binom_sig_samples, n_replicates)
            flagged_rate = n_flagged_samples / float(n_replicates)
            flagged_ci = wilson_ci(n_flagged_samples, n_replicates)
            quar_rate = n_quarantine_samples / float(n_replicates)
            below_loq_rate = n_below_loq_samples / float(n_replicates)
            mean_est_v = float(np.mean(rep_rg_pct))
            mean_loq_v = float(np.mean(rep_loq_pct))
            med_display = f"<LOQ ({mean_loq_v:.4f}%)" if (below_loq_rate >= 0.5 or mean_est_v < mean_loq_v) else f"{mean_est_v:.4f}%"

            rec_entry: Dict[str, Any] = {
                "target_pct": float(pct),
                "true_pct": round(100.0 * n_sp / float(n_sample), 4),
                "n_sample_cells": int(n_sample),
                "n_psc_spiked": int(n_sp),
                "n_replicates": int(n_replicates),
                "background_fpr_used": round(fpr_lin, 6),
                "estimated_psc_pct_mean": round(mean_est_v, 5),
                "estimated_psc_display": med_display,
                "below_loq_rate": round(below_loq_rate, 4),
                "loq_pct": round(mean_loq_v, 5),
                "psc_pct_ucl95_mean": round(float(np.mean(rep_ucl95_pct)), 5),
                "binom_sig_rate_vs_fpr": round(binom_rate, 4),
                "binom_sig_ci95": [round(binom_ci[0], 4), round(binom_ci[1], 4)],
                "median_binom_p_value": round(float(np.median(rep_binom_p)), 6),
                "sample_non_release_rate": round(det_rate, 4),
                "sample_non_release_ci95": [round(det_ci[0], 4), round(det_ci[1], 4)],
                "sample_any_flagged_rate": round(flagged_rate, 4),
                "sample_any_flagged_ci95": [round(flagged_ci[0], 4), round(flagged_ci[1], 4)],
                "sample_quarantine_rate": round(quar_rate, 4),
                "mean_fp_per_sample": round(float(np.mean(rep_fps)), 2),
                "mean_tp_per_sample": round(float(np.mean(rep_tps)), 2) if rep_tps else 0.0,
            }
            if pct == 0.0:
                rec_entry["false_alarm_rate"] = round(det_rate, 4)
                rec_entry["false_alarm_ci95"] = [round(det_ci[0], 4), round(det_ci[1], 4)]
                rec_entry["binomial_false_alarm_rate"] = round(binom_rate, 4)
                rec_entry["binomial_false_alarm_ci95"] = [round(binom_ci[0], 4), round(binom_ci[1], 4)]
                rec_entry["cell_fpr_in_batches"] = round(float(np.sum(rep_fps) / (n_replicates * n_sample)), 6)
            else:
                rec_entry["detection_rate"] = round(det_rate, 4)
                rec_entry["detection_rate_ci95"] = [round(det_ci[0], 4), round(det_ci[1], 4)]
                rec_entry["binomial_detection_rate"] = round(binom_rate, 4)
                rec_entry["binomial_detection_ci95"] = [round(binom_ci[0], 4), round(binom_ci[1], 4)]
                rec_entry["mean_psc_cell_recall"] = round(float(np.mean(rep_recalls)), 4)
                rec_entry["mean_precision"] = round(float(np.mean(rep_precs)), 4)
            level_results[f"pct_{pct}"] = rec_entry

        per_lineage_out[lin] = {
            "n_held_out_negatives": n_unique_neg,
            "n_studies": len(neg_pools[lin]["studies"]),
            "rule_of_three_fpr_bound": rule_of_three_fpr(n_unique_neg),
            "background_fpr_used": round(fpr_lin, 6),
            "sensitivity_used": round(sens_use, 4),
            f"cell_fpr_at_{evt_cutoff}": round(fpr_lin, 6),
            f"cell_fpr_at_{evt_cutoff}_ci95": [round(fpr65_ci[0], 6), round(fpr65_ci[1], 6)],
            "cell_fpr_at_0.50": round(n_fp_cell_50 / max(1, n_unique_neg), 6),
            "cell_fpr_at_0.50_ci95": [round(fpr50_ci[0], 6), round(fpr50_ci[1], 6)],
            "levels": level_results,
        }

    return {
        "scheme": "Held-out OOF sample-level spike-in & unspiked false-alarm benchmark (>=50 replicates per level & lineage)",
        "provenance": "Out-of-fold predictions from 4-fold Leave-Study-Out CV; per-background Rogan-Gladen + LOQ + Binomial(N, FPR_bg).",
        "evt_cutoff": float(evt_cutoff),
        "quantification_sensitivity": round(float(qcal.get("sens", 0.6152)), 4),
        "n_sample_cells_per_replicate": int(n_sample),
        "n_replicates": int(n_replicates),
        "n_held_out_psc_pool": int(len(psc_p)),
        "n_held_out_psc_studies": len(psc_studies),
        "per_lineage": per_lineage_out,
    }
