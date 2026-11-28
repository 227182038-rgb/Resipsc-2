"""Bi-Directional Biological Prior Gate & 60-Gene Master Panel (V3.0 Phase 1).

Empirically calibrated against real human PSC and somatic single-cell atlases
to avoid suppressing genuine PSCs while strongly damping false positives caused
by ambient pluripotency transcripts in terminally differentiated cells.

Design:
  - Sparse-safe extraction of only the 60 master panel columns (never calling
    .todense() across 20k-60k genes).
  - Bi-directional comparison: mature terminal-lineage signal vs active
    pluripotency regulon support (POU5F1, NANOG, SOX2, LIN28A, DPPA4, TDGF1,
    DNMT3B, ZFP42, SALL4, PODXL).
  - Separates strict terminal blockers (0.0-0.1% PSC baseline: TNNT2, MYH6,
    MYBPC3, ACTN2, ALB, CYP3A4, PAX6, GFAP, PTPRC, CD3D, DCN, etc.) from broad
    stromal/progenitor markers so markers like THY1/NES/COL1A1 never erase
    real PSCs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from resipsc.utils.logging import get_logger

LOGGER = get_logger("models.bio_gate")

# ---------------------------------------------------------------------------
# 60-Gene Curated Master Panel: Pluripotency (20) + Mature Blockers (40)
# ---------------------------------------------------------------------------

# Core & naive/primed pluripotency (10 genes)
PLURIPOTENCY_CORE: List[str] = [
    "POU5F1", "NANOG", "SOX2", "LIN28A", "DPPA4",
    "TDGF1", "DNMT3B", "ZFP42", "SALL4", "PODXL",
]

# Extended pluripotency & reprogramming regulators (10 genes)
PLURIPOTENCY_EXTENDED: List[str] = [
    "ESRG", "DPPA2", "DPPA3", "GDF3", "LEFTY2",
    "UTF1", "TERT", "FGF4", "EPCAM", "KLF4",
]

# Mature ectoderm / neural / RPE blockers (10 genes)
ECTODERM_BLOCKERS: List[str] = [
    "PAX6", "SOX1", "GFAP", "MAP2", "SYN1",
    "MBP", "DCX", "TUBB3", "RBFOX3", "RPE65",
]

# Mature mesoderm / cardiac / endothelial blockers (11 genes)
MESODERM_BLOCKERS: List[str] = [
    "TNNT2", "MYH6", "MYH7", "MYBPC3", "ACTN2",
    "NKX2-5", "ACTA2", "DES", "CDH5", "PECAM1", "TBXT",
]

# Mature endoderm / hepatic / pancreatic blockers (10 genes)
ENDODERM_BLOCKERS: List[str] = [
    "ALB", "AFP", "HNF4A", "CYP3A4", "APOB",
    "PDX1", "SOX17", "FOXA2", "GATA4", "GATA6",
]

# Mature immune / hematopoietic blockers (5 genes)
BLOOD_BLOCKERS: List[str] = [
    "PTPRC", "CD3D", "CD14", "CD19", "FCGR3A",
]

# Mature stromal / fibroblast blockers (4 genes — THY1 removed: enriched in real PSCs)
STROMAL_BLOCKERS: List[str] = [
    "DCN", "COL3A1", "COL1A1", "FAP",
]

# Complete 60-gene unique master panel
MASTER_GENE_PANEL: List[str] = (
    PLURIPOTENCY_CORE
    + PLURIPOTENCY_EXTENDED
    + ECTODERM_BLOCKERS
    + MESODERM_BLOCKERS
    + ENDODERM_BLOCKERS
    + BLOOD_BLOCKERS
    + STROMAL_BLOCKERS
)

# Strict terminal blockers (near-zero expression in real undifferentiated PSCs)
STRICT_BLOCKER_GENES: List[str] = [
    "PAX6", "SOX1", "GFAP", "MAP2", "SYN1", "MBP", "RPE65",
    "TNNT2", "MYH6", "MYH7", "MYBPC3", "ACTN2", "NKX2-5", "ACTA2", "DES", "CDH5", "PECAM1",
    "ALB", "HNF4A", "CYP3A4", "APOB", "PDX1", "SOX17", "FOXA2", "GATA4",
    "PTPRC", "CD3D", "CD14", "FCGR3A",
    "DCN", "COL3A1", "FAP",
]

# Broad blocker list retained for interpretability summaries
ALL_BLOCKER_GENES: List[str] = (
    ECTODERM_BLOCKERS
    + MESODERM_BLOCKERS
    + ENDODERM_BLOCKERS
    + BLOOD_BLOCKERS
    + STROMAL_BLOCKERS
)

PLURIPOTENCY_SUPPORT_GENES: List[str] = PLURIPOTENCY_CORE


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _slice_sparse_or_dense(X, col_indices: List[int]) -> np.ndarray:
    """Extract only requested columns as dense float32 (memory-safe)."""
    if not col_indices:
        return np.zeros((X.shape[0], 0), dtype=np.float32)
    try:
        import scipy.sparse as sp

        if sp.issparse(X):
            sub = X[:, col_indices]
            return np.asarray(sub.toarray(), dtype=np.float32)
    except Exception:  # noqa: BLE001
        pass
    arr = np.asarray(X)
    return np.asarray(arr[:, col_indices], dtype=np.float32)


class BiologicalPriorGate:
    """Bi-directional inhibitory gate suppressing mature-lineage false positives.

    Parameters
    ----------
    blocker_threshold : float
        Minimum mature terminal blocker expression required before inhibition
        can engage (log1p CP10k scale, default 1.5).
    pluri_margin : float
        Mature signal must exceed the active pluripotency regulon score by at
        least ``pluri_margin`` before inhibition applies (default 0.35).
    psc_prob_floor : float
        Only damp cells with raw PSC probability >= ``psc_prob_floor`` (default 0.25).
    slope : float
        Steepness of the multiplicative sigmoid gate (default 3.0).
    max_suppression : float
        Maximum fractional damping applied by the gate (default 0.92).
    """

    def __init__(
        self,
        blocker_threshold: float = 1.5,
        pluri_margin: float = 0.35,
        psc_prob_floor: float = 0.25,
        slope: float = 3.0,
        max_suppression: float = 0.92,
    ) -> None:
        self.blocker_threshold = blocker_threshold
        self.pluri_margin = pluri_margin
        self.psc_prob_floor = psc_prob_floor
        self.slope = slope
        self.max_suppression = max_suppression

    def evaluate_matrix(
        self,
        X_log1p: Any,
        var_names: Sequence[str],
        psc_probs: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute gated probabilities and detailed per-cell diagnostic trace."""
        probs = np.asarray(psc_probs, dtype=np.float64).ravel()
        n_cells = len(probs)
        if n_cells == 0:
            return {
                "gated_probs": probs,
                "inhib_scores": np.zeros(0, dtype=np.float32),
                "suppressed_mask": np.zeros(0, dtype=bool),
                "gate_reasons": [],
                "n_suppressed": 0,
                "blocker_counts": {},
            }

        var_idx = {str(g): i for i, g in enumerate(var_names)}

        strict_names = [g for g in STRICT_BLOCKER_GENES if g in var_idx]
        strict_cols = [var_idx[g] for g in strict_names]
        pluri_names = [g for g in PLURIPOTENCY_SUPPORT_GENES if g in var_idx]
        pluri_cols = [var_idx[g] for g in pluri_names]

        B = _slice_sparse_or_dense(X_log1p, strict_cols)
        P = _slice_sparse_or_dense(X_log1p, pluri_cols)

        if B.shape[1] == 0:
            return {
                "gated_probs": probs.copy(),
                "inhib_scores": np.zeros(n_cells, dtype=np.float32),
                "suppressed_mask": np.zeros(n_cells, dtype=bool),
                "gate_reasons": [""] * n_cells,
                "n_suppressed": 0,
                "blocker_counts": {},
            }

        # Mature signal: combine strongest terminal blocker & top-2 average
        max_b = B.max(axis=1)
        if B.shape[1] >= 2:
            top2_vals = np.partition(B, -2, axis=1)[:, -2:]
            top2_mean = top2_vals.mean(axis=1)
        else:
            top2_mean = max_b
        mature_signal = np.maximum(max_b, 1.15 * top2_mean)

        # Pluripotency regulon support: top-3 mean of active core markers
        if P.shape[1] >= 3:
            pluri_support = np.partition(P, -3, axis=1)[:, -3:].mean(axis=1)
        elif P.shape[1] > 0:
            pluri_support = P.mean(axis=1)
        else:
            pluri_support = np.zeros(n_cells, dtype=np.float32)

        effective_floor = np.maximum(
            self.blocker_threshold, pluri_support + self.pluri_margin
        )
        margin = mature_signal - effective_floor

        # Bi-directional sigmoid gate only engages when margin > 0 AND raw prob >= floor
        engage = (margin > 0.0) & (probs >= self.psc_prob_floor)
        raw_inhib = _sigmoid(self.slope * margin) * self.max_suppression
        inhib_scores = np.where(engage, raw_inhib, 0.0).astype(np.float32)
        gated_probs = np.clip(probs * (1.0 - inhib_scores), 0.0, 1.0)

        # Suppressed = crossed below 0.5 OR heavily damped (>0.35 inhibition)
        suppressed_mask = (
            ((probs >= 0.5) & (gated_probs < 0.5)) | (inhib_scores >= 0.35)
        )

        gate_reasons: List[str] = [""] * n_cells
        blocker_counts: Dict[str, int] = {}
        if np.any(suppressed_mask):
            sup_indices = np.where(suppressed_mask)[0]
            for i in sup_indices:
                row_b = B[i]
                top_cols = np.argsort(-row_b)[:3]
                triggered = [
                    strict_names[c]
                    for c in top_cols
                    if row_b[c] > max(1.0, self.blocker_threshold * 0.7)
                ]
                if not triggered and len(top_cols) > 0:
                    triggered = [strict_names[top_cols[0]]]
                for g in triggered:
                    blocker_counts[g] = blocker_counts.get(g, 0) + 1
                gate_reasons[i] = (
                    f"Mature-lineage inhibition ({', '.join(triggered)}; "
                    f"mature={mature_signal[i]:.2f}, pluri={pluri_support[i]:.2f})"
                )

        n_sup = int(suppressed_mask.sum())
        if n_sup > 0:
            LOGGER.info(
                "BiologicalPriorGate inhibited %d/%d cells (%.1f%%): %s",
                n_sup,
                n_cells,
                100.0 * n_sup / max(1, n_cells),
                blocker_counts,
            )

        return {
            "gated_probs": gated_probs,
            "inhib_scores": inhib_scores,
            "suppressed_mask": suppressed_mask,
            "gate_reasons": gate_reasons,
            "n_suppressed": n_sup,
            "blocker_counts": blocker_counts,
            "mean_inhib_score": float(np.mean(inhib_scores)),
        }

    def apply(
        self,
        a_norm,
        psc_probs: np.ndarray,
    ) -> Tuple[np.ndarray, List[str]]:
        """Backward-compatible wrapper returning (gated_probs, gate_reasons)."""
        res = self.evaluate_matrix(a_norm.X, a_norm.var_names, psc_probs)
        return res["gated_probs"], res["gate_reasons"]

    def summary(self, gate_reasons: List[str]) -> Dict[str, int]:
        """Count how many cells were gated by each blocker gene."""
        counts: Dict[str, int] = {}
        for reason in gate_reasons:
            if reason:
                for gene in ALL_BLOCKER_GENES:
                    if gene in reason:
                        counts[gene] = counts.get(gene, 0) + 1
        return counts
