"""Prevalence quantification, background-specific FPR, LOQ, and Binomial testing (BUG-01).

Fixes zero-clipping blindness in Rogan-Gladen quantification by:
  1. Estimating FPR per background lineage instead of using a single global constant (0.0199)
  2. Preserving the Rogan-Gladen clip while outputting ``<LOQ (<value>%)`` whenever the
     estimated fraction is 0.0 or below the assay's Limit of Quantification (LOQ)
  3. Testing flagged cell count k against Binomial(N, FPR_bg) (one-sided exact test)
  4. Reporting a conservative 95% upper confidence bound (Clopper-Pearson + Rogan-Gladen)
     on the true residual PSC fraction
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
from scipy import stats as sps

from resipsc.validation.adaptive_threshold import clopper_pearson_upper

# Empirically derived per-background FPR priors from Step-2 4-fold study-disjoint OOF @0.65.
# Clean mature somatic panels have near-zero FPR (0/1831 endoderm, 0/3670 mature ectoderm,
# 0/3108 mature mesoderm, 1/3930 other_somatic); early differentiating or partial-diff cultures
# (d11/d24 limbal in ectoderm; Day2/Day5 mesendoderm in mesoderm) carry nonzero background rates.
DEFAULT_PER_LINEAGE_FPR: Dict[str, Dict[str, Any]] = {
    "endoderm": {"fpr": 0.0, "fp": 0, "n_neg": 1831, "notes": "Clean adult/definitive endoderm"},
    "ectoderm_clean": {"fpr": 0.0, "fp": 0, "n_neg": 3670, "notes": "Mature ectoderm excluding GSE248497 d11/d24"},
    "ectoderm": {"fpr": 0.021663, "fp": 112, "n_neg": 5170, "notes": "All ectoderm incl. incomplete-diff d11/d24"},
    "mesoderm_clean": {"fpr": 0.0, "fp": 0, "n_neg": 3108, "notes": "Mature mesoderm excluding E-MTAB-6268 Day2/5"},
    "mesoderm": {"fpr": 0.042099, "fp": 146, "n_neg": 3468, "notes": "All mesoderm incl. Day2/Day5 progenitors"},
    "other_somatic": {"fpr": 0.000254, "fp": 1, "n_neg": 3930, "notes": "Mixed mature non-PSC somatic organs"},
    "mature_somatic_all": {"fpr": 0.000080, "fp": 1, "n_neg": 12539, "notes": "All mature non-PSC somatic units"},
    "all_non_psc_somatic": {"fpr": 0.017987, "fp": 259, "n_neg": 14399, "notes": "Pooled non-PSC somatic negatives"},
}


def compute_per_lineage_quantification(
    units: List[Dict[str, Any]],
    p_oof: np.ndarray,
    y_all: np.ndarray,
    evt_cutoff: float = 0.65,
    germ_layer_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """Derive empirical per-lineage and overall sensitivity/FPR table from OOF predictions."""
    if germ_layer_fn is None:
        from scripts.eval_utils import germ_layer_of
        germ_layer_fn = germ_layer_of

    pos_mask_all = y_all == 1
    n_pos_all = int(pos_mask_all.sum())
    sens_global = float((p_oof[pos_mask_all] >= evt_cutoff).mean()) if n_pos_all > 0 else 0.7

    buckets: Dict[str, List[int]] = {}  # key -> [fp_count, n_neg_count]
    off = 0
    for u in units:
        nu = int(u["X"].shape[0])
        pu = np.asarray(p_oof[off : off + nu], dtype=np.float32)
        yu = np.asarray(y_all[off : off + nu], dtype=int)
        off += nu

        neg_m = yu == 0
        if not np.any(neg_m):
            continue
        uid = str(u["unit_id"])
        gl = str(germ_layer_fn(u))
        is_day25 = ("Day2" in uid) or ("Day5" in uid)
        is_d1124 = ("d11" in uid) or ("d24" in uid)

        keys: List[str] = []
        if gl in ("ectoderm", "mesoderm", "endoderm", "other_somatic"):
            keys.extend([gl, "all_non_psc_somatic"])
        if gl == "ectoderm" and not is_d1124:
            keys.append("ectoderm_clean")
        if gl == "mesoderm" and not is_day25:
            keys.append("mesoderm_clean")
        if gl != "pluripotent" and not is_day25 and not is_d1124:
            keys.append("mature_somatic_all")

        fp_u = int((pu[neg_m] >= evt_cutoff).sum())
        n_neg_u = int(neg_m.sum())
        for k in keys:
            st = buckets.setdefault(k, [0, 0])
            st[0] += fp_u
            st[1] += n_neg_u

    per_lineage_fpr: Dict[str, Dict[str, Any]] = {}
    for k, (fp, n_neg) in sorted(buckets.items()):
        fpr = float(fp / max(1, n_neg))
        per_lineage_fpr[k] = {
            "fpr": round(fpr, 6),
            "fp": int(fp),
            "n_neg": int(n_neg),
            "rule_of_three_bound": round(min(1.0, 3.0 / max(1, n_neg)), 6),
        }

    overall_neg = buckets.get("all_non_psc_somatic", [0, 1])
    fpr_global = float(overall_neg[0] / max(1, overall_neg[1]))
    return {
        "sens": round(sens_global, 4),
        "fpr": round(fpr_global, 6),
        "n_pos_oof": n_pos_all,
        "n_neg_oof": int(overall_neg[1]),
        "evt_cutoff": float(evt_cutoff),
        "per_lineage_fpr": per_lineage_fpr,
    }


def resolve_background_quantification(
    qcal: Optional[Dict[str, Any]],
    background_lineage: str = "other_somatic",
) -> Dict[str, Any]:
    """Look up sensitivity + per-lineage FPR entry with safe fallbacks."""
    qcal = dict(qcal or {})
    sens = float(qcal.get("sens", 0.695))
    per_lin = qcal.get("per_lineage_fpr") or DEFAULT_PER_LINEAGE_FPR
    entry = per_lin.get(background_lineage)
    if entry is None:
        # Fallback chain: specific clean variant -> generic lineage -> DEFAULT table -> global fpr
        for cand in (background_lineage, f"{background_lineage}_clean", "mature_somatic_all", "all_non_psc_somatic"):
            if cand in per_lin:
                entry = per_lin[cand]
                break
            if cand in DEFAULT_PER_LINEAGE_FPR:
                entry = DEFAULT_PER_LINEAGE_FPR[cand]
                break
    if isinstance(entry, dict):
        fpr_bg = float(entry.get("fpr", qcal.get("fpr", 0.0)))
        n_neg_ref = int(entry.get("n_neg", 1500))
        fp_ref = entry.get("fp")
    else:
        fpr_bg = float(qcal.get("fpr", 0.0))
        n_neg_ref = int(qcal.get("n_neg_oof", 1500))
        fp_ref = None
    return {
        "background_key": background_lineage,
        "sens": sens,
        "fpr_bg": fpr_bg,
        "n_neg_ref": n_neg_ref,
        "fp_ref": int(fp_ref) if fp_ref is not None else int(round(fpr_bg * n_neg_ref)),
    }


def quantify_psc_burden(
    n_cells: int,
    n_flagged: int,
    sens: float = 0.6152,
    fpr_bg: float = 0.0,
    n_neg_ref: int = 1500,
    fp_ref: Optional[int] = None,
    alpha: float = 0.05,
    background_label: str = "background",
) -> Dict[str, Any]:
    """Compute Rogan-Gladen estimate, LOQ (<LOQ display), Binomial(N, FPR) p-value, and UCL95.

    Keeps the Rogan-Gladen clip [0, 1] on the point estimate while preventing silent 0.0%
    misreporting below the Limit of Quantification or on zero-count batches.
    """
    n = max(1, int(n_cells))
    k = max(0, min(int(n_flagged), n))
    sens_c = float(np.clip(sens, 0.05, 1.0))
    fpr_c = float(np.clip(fpr_bg, 0.0, max(0.0, sens_c - 0.05)))
    denom = max(0.05, sens_c - fpr_c)

    raw_frac = float(k / n)
    est_frac = float(np.clip((raw_frac - fpr_c) / denom, 0.0, 1.0))
    est_pct = 100.0 * est_frac

    # Jeffreys / half-count continuity rate when empirical background FP count == 0
    n_ref = max(1, int(n_neg_ref))
    fpr_null = fpr_c if fpr_c > 0.0 else float(0.5 / (n_ref + 1.0))
    binom_p = float(sps.binom.sf(k - 1, n, fpr_null)) if k > 0 else 1.0
    expected_fp = float(n * fpr_c)
    binom_sig = bool(binom_p < alpha)

    # Limit of Quantification (LOQ): max of 3*sigma_RG background noise bound and 3/(sens*N)
    sigma_rg = float(np.sqrt(max(0.0, fpr_null * (1.0 - fpr_null)) / n) / denom)
    min_finite_loq = float(3.0 / (sens_c * n))
    loq_frac = float(min(1.0, max(min_finite_loq, 3.0 * sigma_rg)))
    loq_pct = 100.0 * loq_frac

    below_loq = bool((k == 0) or (est_frac <= 0.0) or (est_frac < loq_frac))
    display = f"<LOQ ({loq_pct:.4f}%)" if below_loq else f"{est_pct:.4f}%"

    # Upper 95% confidence bound on true PSC fraction:
    # Combines exact Clopper-Pearson upper bound on observed rate with lower 95% bound on FPR_ref,
    # floored by sensitivity-adjusted finite-N Clopper-Pearson ceiling at k=0 so UCL95 > 0 always.
    raw_ucl95 = clopper_pearson_upper(k, n, alpha=alpha)
    fp_r = int(fp_ref) if fp_ref is not None else int(round(fpr_c * n_ref))
    if fp_r > 0 and fp_r <= n_ref:
        fpr_lo95 = float(sps.beta.ppf(alpha, fp_r, max(1, n_ref - fp_r + 1)))
    else:
        fpr_lo95 = 0.0
    rg_ucl95 = float(np.clip((raw_ucl95 - fpr_lo95) / max(0.05, sens_c - fpr_lo95), 0.0, 1.0))
    zero_detect_ceiling = float(min(1.0, clopper_pearson_upper(0, n, alpha=alpha) / sens_c))
    ucl95_frac = float(max(rg_ucl95, zero_detect_ceiling))

    return {
        "background_label": background_label,
        "n_cells": n,
        "n_flagged": k,
        "raw_flagged_fraction": round(raw_frac, 6),
        "raw_flagged_pct": round(100.0 * raw_frac, 5),
        "rogan_gladen_fraction": round(est_frac, 6),
        "rogan_gladen_pct": round(est_pct, 5),
        "estimated_psc_fraction_display": display,
        "below_loq": below_loq,
        "loq_fraction": round(loq_frac, 6),
        "loq_pct": round(loq_pct, 5),
        "psc_fraction_ucl95": round(ucl95_frac, 6),
        "psc_pct_ucl95": round(100.0 * ucl95_frac, 5),
        "raw_clopper_pearson_ucl95_pct": round(100.0 * raw_ucl95, 5),
        "sensitivity_used": round(sens_c, 4),
        "background_fpr_used": round(fpr_c, 6),
        "binomial_null_fpr_used": round(fpr_null, 6),
        "binomial_expected_fp": round(expected_fp, 2),
        "binomial_p_value": float(f"{binom_p:.4e}") if binom_p < 1e-4 else round(binom_p, 6),
        "binomial_significant_alpha_0_05": binom_sig,
    }
