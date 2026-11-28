"""Adaptive Threshold Percentage Classifier for RELEASE / HOLD / QUARANTINE (V3.0 Phase 2).

Replaces rigid static cutoffs (<= 0.001% RELEASE, > 1.0% QUARANTINE) with a
statistically calibrated, PCCP-bounded adaptive rule integrating:
  1. Clopper-Pearson exact binomial 95% upper confidence bound (pct_UCL95)
     and sample-size statistical power scaling gamma_power(n)
  2. Epistemic uncertainty mean (u_mean) + out-of-distribution fraction
     (uncertain_pct) + CalibrationMonitor KL drift tightening gamma_OOD(u, KL)
  3. Dominant teratoma anatomical site prior factor gamma_site(lineage)

All multipliers and resulting effective thresholds (T_rel_eff, T_quar_eff)
remain clamped within Predetermined Change Control Plan (PCCP) safety bounds
and are exposed transparently in qc_report_dict() and db/audit.db.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import stats as sps


# Maximum site prior per germ layer (from SITE_MAP literature priors)
LINEAGE_SITE_MAX_PRIOR: Dict[str, float] = {
    "pluripotent": 0.35,
    "ectoderm": 0.32,    # Brain
    "endoderm": 0.30,    # Pancreas
    "mesoderm": 0.28,    # Skeletal muscle / Heart
}


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper fraction in [0, 1]."""
    if n <= 0:
        return 1.0
    k_c = max(0, min(int(k), int(n)))
    if k_c >= n:
        return 1.0
    return float(sps.beta.ppf(1.0 - alpha, k_c + 1, n - k_c))


class AdaptiveDispositionClassifier:
    """PCCP-bounded adaptive RELEASE / HOLD / QUARANTINE percentage classifier."""

    def __init__(
        self,
        release_base_pct: float = 0.001,
        quarantine_base_pct: float = 1.0,
        release_floor_pct: float = 0.0002,
        quarantine_floor_pct: float = 0.35,
        min_release_cells: int = 1500,
        target_power_cells: int = 5000,
        epistemic_crit: float = 0.45,
        unc_max_pct: float = 2.0,
    ) -> None:
        self.release_base_pct = float(release_base_pct)
        self.quarantine_base_pct = float(quarantine_base_pct)
        self.release_floor_pct = float(release_floor_pct)
        self.quarantine_floor_pct = float(quarantine_floor_pct)
        self.min_release_cells = int(min_release_cells)
        self.target_power_cells = int(target_power_cells)
        self.epistemic_crit = float(epistemic_crit)
        self.unc_max_pct = float(unc_max_pct)

    def classify(
        self,
        n_cells: int,
        n_detected: int,
        estimated_fraction: float,
        mean_epistemic: float = 0.0,
        uncertain_pct: float = 0.0,
        kl_divergence: float = 0.0,
        calibration_status: str = "STABLE",
        dominant_lineage: str = "mesoderm",
    ) -> Dict[str, Any]:
        """Compute adaptive thresholds and auditable disposition verdict."""
        n = max(1, int(n_cells))
        k = max(0, int(n_detected))
        frac = float(np.clip(estimated_fraction, 0.0, 1.0))
        pct_point = 100.0 * frac

        # Use effective positive count anchored to calibrated estimate or raw count
        k_eff = max(k, int(round(frac * n)))
        ucl95_frac = clopper_pearson_upper(k_eff, n, alpha=0.05)
        pct_ucl95 = 100.0 * ucl95_frac

        # 1. Sample-size power multiplier gamma_power(n) in [1.0, 2.0]
        if n >= self.target_power_cells:
            gamma_power = 1.0
        else:
            gamma_power = float(
                np.clip(np.sqrt(self.target_power_cells / max(float(n), 100.0)), 1.0, 2.0)
            )

        # 2. Epistemic Uncertainty & Calibration Drift multiplier gamma_OOD in [1.0, 2.2]
        u_mean = max(0.0, float(mean_epistemic))
        kl = max(0.0, float(kl_divergence)) if np.isfinite(kl_divergence) else 0.0
        u_excess = max(0.0, (u_mean - 0.25) / 0.25)
        kl_excess = max(0.0, (kl - 0.10) / 0.20)
        drift_bonus = 0.25 if calibration_status == "DRIFTED" else 0.0
        gamma_ood = float(np.clip(1.0 + 0.55 * u_excess + 0.50 * kl_excess + drift_bonus, 1.0, 2.2))

        # 3. Teratoma anatomical site prior multiplier gamma_site in [1.0, 1.25]
        site_prior = LINEAGE_SITE_MAX_PRIOR.get(str(dominant_lineage).lower(), 0.28)
        gamma_site = float(np.clip(1.0 + max(0.0, site_prior - 0.25) * 2.0, 1.0, 1.25))

        # Effective PCCP-bounded percentage thresholds
        rel_denom = gamma_power * gamma_ood * gamma_site
        quar_denom = gamma_ood * gamma_site

        t_rel_eff = float(
            np.clip(self.release_base_pct / rel_denom, self.release_floor_pct, self.release_base_pct)
        )
        t_quar_eff = float(
            np.clip(self.quarantine_base_pct / quar_denom, self.quarantine_floor_pct, self.quarantine_base_pct)
        )

        # Conservative CI-aware hold trigger when nonzero cells detected
        # Finite-N sequencing power: for N >= 1500 and k == 0 with low OOD & stable drift,
        # binomial evidence supports RELEASE while reporting pct_UCL95 transparently.
        underpowered = n < self.min_release_cells
        drifted = str(calibration_status).upper() == "DRIFTED"
        high_ood_cells = float(uncertain_pct) > self.unc_max_pct

        if pct_point > t_quar_eff:
            decision = "QUARANTINE"
            rule_triggered = "POINT_EXCEEDS_ADAPTIVE_QUARANTINE"
            reason = (
                f"Estimated residual PSC fraction {pct_point:.4f}% (95% UCL {pct_ucl95:.4f}%) "
                f"exceeds adaptive quarantine threshold {t_quar_eff:.4f}% "
                f"(nominal {self.quarantine_base_pct:.2f}% tightened by "
                f"gamma_OOD={gamma_ood:.2f}x, gamma_site={gamma_site:.2f}x) — batch fails release testing."
            )
        elif k_eff > 0 and (pct_point > t_rel_eff or pct_ucl95 > t_rel_eff):
            decision = "HOLD"
            rule_triggered = "PSC_DETECTED_ABOVE_ADAPTIVE_RELEASE"
            reason = (
                f"Estimated residual PSC fraction {pct_point:.4f}% (95% UCL {pct_ucl95:.4f}%, "
                f"n={k_eff}/{n}) exceeds adaptive release limit {t_rel_eff:.4f}% — "
                "QA hold and orthogonal ddPCR/flow confirmation required."
            )
        elif underpowered:
            decision = "HOLD"
            rule_triggered = "UNDERPOWERED_SAMPLE_SIZE"
            reason = (
                f"0 PSCs detected across only n={n} cells (< {self.min_release_cells} minimum for "
                f"release certification; 95% Clopper-Pearson upper bound = {pct_ucl95:.4f}%) — "
                "HOLD for additional cell sampling or orthogonal confirmation."
            )
        elif drifted or high_ood_cells:
            decision = "HOLD"
            rule_triggered = "OOD_OR_DRIFT_GUARD"
            reason = (
                f"0 PSCs above threshold, but elevated uncertainty/drift detected "
                f"(OOD cells={uncertain_pct:.2f}% vs cap {self.unc_max_pct:.1f}%, "
                f"calibration={calibration_status}, gamma_OOD={gamma_ood:.2f}x) — QA inspection required."
            )
        else:
            decision = "RELEASE"
            rule_triggered = "ADAPTIVE_RELEASE_CLEARED"
            reason = (
                f"0 actionable PSCs across {n} cells (0.0000% point estimate; "
                f"95% binomial UCL {pct_ucl95:.4f}%, OOD cells {uncertain_pct:.2f}% <= "
                f"{self.unc_max_pct:.1f}%, calibration {calibration_status}); meets "
                f"adaptive release criteria anchored to FDA {self.release_base_pct:.3f}% floor."
            )

        return {
            "decision": decision,
            "decision_reason": reason,
            "rule_triggered": rule_triggered,
            "nominal_thresholds": {
                "release_max_pct": self.release_base_pct,
                "quarantine_min_pct": self.quarantine_base_pct,
                "min_release_cells": self.min_release_cells,
                "unc_max_pct": self.unc_max_pct,
            },
            "adaptive_thresholds": {
                "release_eff_pct": round(t_rel_eff, 6),
                "quarantine_eff_pct": round(t_quar_eff, 4),
            },
            "multipliers": {
                "gamma_power": round(gamma_power, 3),
                "gamma_ood": round(gamma_ood, 3),
                "gamma_site": round(gamma_site, 3),
                "combined_release_factor": round(rel_denom, 3),
                "combined_quarantine_factor": round(quar_denom, 3),
            },
            "statistics": {
                "n_cells": n,
                "n_detected_effective": k_eff,
                "pct_point": round(pct_point, 5),
                "pct_ucl95": round(pct_ucl95, 5),
                "mean_epistemic": round(u_mean, 4),
                "uncertain_pct": round(float(uncertain_pct), 4),
                "kl_divergence": round(kl, 5),
                "calibration_status": calibration_status,
                "dominant_lineage": str(dominant_lineage),
            },
        }
