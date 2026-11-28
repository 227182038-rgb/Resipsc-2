"""Extreme Value Theory (EVT) Generalized Pareto tail calibration (V3.0 Phase 2).

Fits a Generalized Pareto Distribution (GPD) to the upper tail of out-of-fold
real negative-control cell scores (Peak-Over-Threshold), providing principled
tail exceedance p-values and FDR-controlled extreme quantile cutoffs.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import stats as sps

from resipsc.utils.logging import get_logger

LOGGER = get_logger("validation.evt")


class EVTTailCalibrator:
    """Peak-Over-Threshold GPD calibrator over real somatic negative scores."""

    def __init__(
        self,
        tail_quantile: float = 0.95,
        target_fpr: float = 0.008,
        min_threshold: float = 0.35,
        max_threshold: float = 0.65,
    ) -> None:
        self.tail_quantile = float(tail_quantile)
        self.target_fpr = float(target_fpr)
        self.min_threshold = float(min_threshold)
        self.max_threshold = float(max_threshold)

        self.u_anchor: float = 0.15
        self.shape: float = 0.05
        self.scale: float = 0.05
        self.exceed_prob: float = 0.05
        self.n_neg_fit: int = 0
        self.cutoff_prob: float = 0.5
        self._sorted_neg: np.ndarray | None = None
        self._fitted: bool = False

    def fit(self, neg_scores: np.ndarray) -> "EVTTailCalibrator":
        """Fit GPD Peak-Over-Threshold on negative-control probabilities."""
        s = np.asarray(neg_scores, dtype=np.float64).ravel()
        s = s[np.isfinite(s)]
        s = np.clip(s, 0.0, 1.0)
        self.n_neg_fit = int(len(s))
        if len(s) < 50:
            LOGGER.warning("Insufficient negative samples (%d) for EVT fit; keeping 0.5", len(s))
            self.cutoff_prob = 0.5
            self._fitted = True
            return self

        self._sorted_neg = np.sort(s)
        u = float(np.quantile(s, self.tail_quantile))
        exceedances = s[s > u] - u
        if len(exceedances) < 15:
            u = float(np.quantile(s, 0.90))
            exceedances = s[s > u] - u

        self.u_anchor = u
        self.exceed_prob = float(len(exceedances)) / float(len(s))

        if len(exceedances) >= 10 and float(exceedances.std()) > 1e-6:
            try:
                c, loc, scale = sps.genpareto.fit(exceedances, floc=0.0)
                # Clamp shape to avoid extreme heavy/bounded degeneracy
                self.shape = float(np.clip(c, -0.35, 0.45))
                self.scale = float(np.clip(scale, 1e-4, 0.5))
            except Exception:  # noqa: BLE001 - method-of-moments fallback
                m = float(exceedances.mean())
                v = float(max(1e-8, exceedances.var()))
                c_mom = 0.5 * (1.0 - (m * m / v))
                sc_mom = 0.5 * m * (1.0 + (m * m / v))
                self.shape = float(np.clip(c_mom, -0.35, 0.45))
                self.scale = float(np.clip(sc_mom, 1e-4, 0.5))
        else:
            self.shape = 0.0
            self.scale = max(1e-3, float(exceedances.mean()) if len(exceedances) else 0.05)

        self.cutoff_prob = self.threshold_for_fpr(self.target_fpr)
        self._fitted = True
        LOGGER.info(
            "EVT GPD fit on %d negatives: u=%.4f, xi=%.4f, beta=%.4f, exceed_rate=%.4f -> cutoff=%.4f (target FPR=%.4f)",
            self.n_neg_fit,
            self.u_anchor,
            self.shape,
            self.scale,
            self.exceed_prob,
            self.cutoff_prob,
            self.target_fpr,
        )
        return self

    def threshold_for_fpr(self, target_fpr: float | None = None) -> float:
        """Compute PCCP-clamped score cutoff achieving target false positive rate."""
        alpha = float(self.target_fpr if target_fpr is None else target_fpr)
        if self.n_neg_fit < 50:
            return 0.5
        p_tail = min(0.999, max(1e-6, alpha / max(self.exceed_prob, 1e-6)))
        if alpha >= self.exceed_prob:
            # Target FPR is looser than the POT anchor; use empirical quantile directly
            q = float(np.quantile(self._sorted_neg, 1.0 - alpha)) if self._sorted_neg is not None else self.u_anchor
        else:
            # GPD inverse survival function: u + (beta/xi) * (p_tail^(-xi) - 1)
            if abs(self.shape) < 1e-4:
                q = self.u_anchor - self.scale * np.log(p_tail)
            else:
                q = self.u_anchor + (self.scale / self.shape) * (p_tail ** (-self.shape) - 1.0)
        return float(np.clip(q, self.min_threshold, self.max_threshold))

    def tail_pvalues(self, scores: np.ndarray) -> np.ndarray:
        """Right-tail GPD-calibrated p-value per cell (smaller => more PSC-like)."""
        s = np.asarray(scores, dtype=np.float64).ravel()
        pvals = np.ones_like(s)
        if not self._fitted or self._sorted_neg is None or len(self._sorted_neg) == 0:
            return 1.0 - np.clip(s, 0.0, 1.0)

        above = s > self.u_anchor
        if np.any(above):
            ex = np.maximum(0.0, s[above] - self.u_anchor)
            sf = sps.genpareto.sf(ex, c=self.shape, loc=0.0, scale=self.scale)
            pvals[above] = np.clip(self.exceed_prob * sf, 1e-9, 1.0)

        below = ~above
        if np.any(below):
            idx = np.searchsorted(self._sorted_neg, s[below], side="left")
            emp_sf = 1.0 - (idx / float(len(self._sorted_neg)))
            pvals[below] = np.clip(emp_sf, 1e-6, 1.0)
        return pvals.astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fitted": self._fitted,
            "n_neg_fit": self.n_neg_fit,
            "tail_quantile": self.tail_quantile,
            "target_fpr": self.target_fpr,
            "u_anchor": round(self.u_anchor, 5),
            "gpd_shape_xi": round(self.shape, 5),
            "gpd_scale_beta": round(self.scale, 5),
            "exceed_prob": round(self.exceed_prob, 5),
            "evt_cutoff_prob": round(self.cutoff_prob, 4),
        }
