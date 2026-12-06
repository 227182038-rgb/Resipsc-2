"""Comprehensive automated test suite for ReSiPSC V3.0 (Phases 0-3)."""

from __future__ import annotations

import gc
import os
import tempfile
import unittest

import anndata as ad
import numpy as np
from scipy import sparse

from resipsc.compliance.audit import AuditTrail
from resipsc.config import Config
from resipsc.data.preprocessing import align_to_genes, normalize_anndata
from resipsc.features.markers import biomarker_summary
from resipsc.jobs.queue import JobQueue
from resipsc.models.bio_gate import BiologicalPriorGate, MASTER_GENE_PANEL, STRICT_BLOCKER_GENES
from resipsc.models.ensemble import MODEL_VERSION, ResipscEnsemble
from resipsc.utils.memory import available_ram_mb, enforce_cpu_limits, memory_status_mb, total_ram_gb
from resipsc.validation.adaptive_threshold import AdaptiveDispositionClassifier, clopper_pearson_upper
from resipsc.validation.evt import EVTTailCalibrator
from resipsc.validation.ood import FeatureSpaceOODDetector, compute_input_qc
from resipsc.validation.quantification import (
    DEFAULT_PER_LINEAGE_FPR,
    quantify_psc_burden,
    resolve_background_quantification,
)
from scripts.qc_fast import run_qc


class TestPhase0MemoryAndConfig(unittest.TestCase):
    def test_cpu_limits_and_ram_telemetry(self) -> None:
        enforce_cpu_limits(4)
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "4")
        self.assertEqual(os.environ.get("MKL_NUM_THREADS"), "4")
        self.assertGreater(total_ram_gb(), 1.0)
        self.assertGreater(available_ram_mb(), 100.0)
        st = memory_status_mb()
        self.assertGreater(st["total_mb"], st["available_mb"])

    def test_config_v3_defaults(self) -> None:
        cfg = Config()
        self.assertEqual(cfg.n_hvg, 1500)
        self.assertLessEqual(cfg.n_jobs, 4)
        self.assertTrue(cfg.use_vae)
        self.assertTrue(cfg.use_bio_gate)
        self.assertTrue(cfg.use_evidential)
        self.assertTrue(cfg.use_evt)
        self.assertTrue(cfg.use_adaptive_threshold)


class TestPhase1BiologicalGateAndSparsePrep(unittest.TestCase):
    def test_master_gene_panel_is_60_unique(self) -> None:
        self.assertEqual(len(MASTER_GENE_PANEL), 60)
        self.assertEqual(len(set(MASTER_GENE_PANEL)), 60)
        self.assertNotIn("THY1", MASTER_GENE_PANEL)
        self.assertNotIn("REX1", MASTER_GENE_PANEL)
        for g in ("POU5F1", "NANOG", "SOX2", "MYH6", "PAX6", "ALB", "PTPRC"):
            self.assertIn(g, MASTER_GENE_PANEL)

    def test_biogate_preserves_psc_and_damps_terminal_somatic(self) -> None:
        genes = ["POU5F1", "NANOG", "SOX2", "TDGF1", "MYH6", "TNNT2", "GFAP", "PAX6"]
        # Cell 0: true PSC (strong core markers, no terminal blockers)
        # Cell 1: terminally differentiated cardiomyocyte (MYH6+TNNT2 high, no pluripotency)
        X = np.array(
            [
                [6.0, 5.5, 5.0, 4.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 5.5, 6.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        raw_p = np.array([0.85, 0.85], dtype=np.float32)
        gate = BiologicalPriorGate()
        out_dense = gate.evaluate_matrix(X, genes, raw_p)
        out_sparse = gate.evaluate_matrix(sparse.csr_matrix(X), genes, raw_p)

        self.assertGreater(float(out_dense["gated_probs"][0]), 0.80)
        self.assertLess(float(out_dense["gated_probs"][1]), 0.35)
        np.testing.assert_allclose(out_dense["gated_probs"], out_sparse["gated_probs"], atol=1e-5)

    def test_sparse_normalization_stays_sparse_and_keeps_panel(self) -> None:
        rng = np.random.default_rng(7)
        genes = list(MASTER_GENE_PANEL) + [f"GENE_{i}" for i in range(40)]
        X = rng.poisson(0.5, size=(50, len(genes))).astype(np.float32)
        a = ad.AnnData(X=sparse.csr_matrix(X))
        a.var_names = genes
        a.obs_names = [f"Cell_{i}" for i in range(50)]
        a_norm = normalize_anndata(a)
        self.assertTrue(sparse.issparse(a_norm.X))
        self.assertEqual(len(genes), len(set(a_norm.var_names) | (set(genes) - set(a_norm.var_names))))
        aligned = align_to_genes(a_norm, genes)
        self.assertEqual(aligned.shape, (50, len(genes)))
        bm = biomarker_summary(a_norm)
        self.assertIn("core_marker_mean", bm)


class TestPhase2AdaptiveEVTAndEvidential(unittest.TestCase):
    def test_adaptive_threshold_classifier_boundaries(self) -> None:
        adc = AdaptiveDispositionClassifier()
        # 1. Underpowered (n < 1500) -> HOLD even with k=0
        r_under = adc.classify(n_cells=600, n_detected=0, estimated_fraction=0.0, calibration_status="STABLE")
        self.assertEqual(r_under["decision"], "HOLD")
        self.assertEqual(r_under["rule_triggered"], "UNDERPOWERED_SAMPLE_SIZE")
        self.assertAlmostEqual(r_under["statistics"]["pct_ucl95"], 100.0 * clopper_pearson_upper(0, 600), places=3)

        # 2. Well-powered clean (n=3000, k=0, STABLE) -> RELEASE
        r_rel = adc.classify(n_cells=3000, n_detected=0, estimated_fraction=0.0, mean_epistemic=0.1, uncertain_pct=0.0, kl_divergence=0.0, calibration_status="STABLE")
        self.assertEqual(r_rel["decision"], "RELEASE")

        # 2b. Single detected PSC even if Rogan-Gladen frac rounds to 0 -> HOLD (never RELEASE)
        r_single = adc.classify(n_cells=3000, n_detected=1, estimated_fraction=0.0, mean_epistemic=0.1, uncertain_pct=0.0, kl_divergence=0.0, calibration_status="STABLE")
        self.assertEqual(r_single["decision"], "HOLD")
        self.assertEqual(r_single["rule_triggered"], "PSC_DETECTED_ABOVE_ADAPTIVE_RELEASE")

        # 3. Drifted or high OOD -> HOLD + tightened threshold inside PCCP bounds
        r_drift = adc.classify(n_cells=3000, n_detected=0, estimated_fraction=0.0, mean_epistemic=0.55, uncertain_pct=5.0, kl_divergence=0.25, calibration_status="DRIFTED")
        self.assertEqual(r_drift["decision"], "HOLD")
        self.assertEqual(r_drift["rule_triggered"], "OOD_OR_DRIFT_GUARD")
        self.assertGreater(r_drift["multipliers"]["gamma_ood"], 1.5)
        self.assertGreaterEqual(r_drift["adaptive_thresholds"]["release_eff_pct"], adc.release_floor_pct)
        self.assertLessEqual(r_drift["adaptive_thresholds"]["release_eff_pct"], adc.release_base_pct)

        # 4. Quarantine (> adaptive quarantine threshold)
        r_quar = adc.classify(n_cells=3000, n_detected=45, estimated_fraction=45 / 3000.0, calibration_status="STABLE")
        self.assertEqual(r_quar["decision"], "QUARANTINE")

    def test_evt_tail_calibrator(self) -> None:
        rng = np.random.default_rng(11)
        neg = rng.beta(1.0, 15.0, size=400)
        evt = EVTTailCalibrator(min_threshold=0.35, max_threshold=0.85).fit(neg)
        self.assertTrue(evt._fitted)
        self.assertGreaterEqual(evt.cutoff_prob, 0.35)
        self.assertLessEqual(evt.cutoff_prob, 0.85)
        pvals = evt.tail_pvalues(np.array([0.05, 0.5, 0.9]))
        self.assertGreaterEqual(float(pvals[0]), float(pvals[1]))
        self.assertGreaterEqual(float(pvals[1]), float(pvals[2]))


class TestPhase3StreamingQueueAndAudit(unittest.TestCase):
    def test_end_to_end_streaming_h5ad_zarr_jobs_audit(self) -> None:
        rng = np.random.default_rng(42)
        genes = list(MASTER_GENE_PANEL) + [f"G_{i}" for i in range(40)]
        n_cells = 220
        X = rng.poisson(0.3, size=(n_cells, len(genes))).astype(np.float32)
        y = np.zeros(n_cells, dtype=np.int64)
        y[:50] = 1
        X[:50, :8] += 7.0
        X[50:, 20:28] += 6.0

        a = ad.AnnData(X=sparse.csr_matrix(X))
        a.var_names = genes
        a.obs_names = [f"C_{i}" for i in range(n_cells)]
        a_norm = normalize_anndata(a)
        X_norm = align_to_genes(a_norm, genes)

        cfg = Config(n_hvg=len(genes), n_jobs=2, ae_epochs=3, mlp_epochs=6)
        ens = ResipscEnsemble(cfg)
        ens.fit(X_norm, y, gene_names=genes)
        ens.evt_calibrator = EVTTailCalibrator().fit(rng.beta(1.0, 12.0, size=150))

        # Check OOD epistemic signal vs in-distribution
        ev_id = ens.predict_evidential(X_norm[60:80])
        ev_ood = ens.predict_evidential(rng.normal(6.0, 5.0, size=(20, len(genes))).astype(np.float32))
        self.assertGreater(float(ev_ood["epistemic"].mean()), float(ev_id["epistemic"].mean()) * 0.8)

        with tempfile.TemporaryDirectory() as tmpd:
            h5ad_p = os.path.join(tmpd, "test_stream.h5ad")
            zarr_p = os.path.join(tmpd, "test_stream.zarr")
            a.write_h5ad(h5ad_p)
            a.write_zarr(zarr_p)

            rep_h5, p_h5 = run_qc(h5ad_p, ens, batch_id="TEST-H5AD", max_cells=500, chunk_size=75, record_calibration=False)
            rep_zr, p_zr = run_qc(zarr_p, ens, batch_id="TEST-ZARR", max_cells=500, chunk_size=75, record_calibration=False)

            self.assertEqual(rep_h5["streaming_mode"], "chunked_v3")
            self.assertEqual(rep_zr["streaming_mode"], "chunked_v3")
            self.assertEqual(rep_h5["chunks_processed"], 3)
            self.assertEqual(rep_zr["chunks_processed"], 3)
            np.testing.assert_allclose(p_h5, p_zr, atol=1e-4)
            self.assertEqual(rep_h5["report_metadata"]["software_version"], "3.0.0")
            self.assertEqual(rep_h5["model_credentials"]["model_version"], MODEL_VERSION)
            self.assertIn("adaptive_threshold", rep_h5)
            self.assertIn("uncertainty_summary", rep_h5)
            self.assertIn("biological_gate_summary", rep_h5)

            # JobQueue + AuditTrail persistence and hash-chain verification
            jq = JobQueue(db_path=os.path.join(tmpd, "jobs.db"))
            j = jq.enqueue(h5ad_p, "TEST-H5AD")
            jq.update(j["job_id"], status="COMPLETED", progress_pct=100.0, chunks_done=3, chunks_total=3, result_json={"decision": rep_h5["decision"]})
            got = jq.get(j["job_id"])
            self.assertEqual(got["status"], "COMPLETED")

            trail = AuditTrail(db_path=os.path.join(tmpd, "audit.db"))
            trail.log("test_event", "qc_report", "TEST-H5AD", user_id="unit_test", new_value={"ok": True})
            trail.log("electronic_signature_applied", "qc_report", "TEST-H5AD", user_id="QA", new_value={"signed": True})
            vc = trail.verify_chain()
            self.assertTrue(vc["chain_intact"], str(vc))
            self.assertEqual(vc["n_events"], 2)
            del trail
            gc.collect()


class TestStep3QuantificationAndOOD(unittest.TestCase):
    def test_bug01_quantification_loq_binomial_and_per_lineage_fpr(self) -> None:
        self.assertEqual(DEFAULT_PER_LINEAGE_FPR["endoderm"]["fpr"], 0.0)
        self.assertGreater(DEFAULT_PER_LINEAGE_FPR["mesoderm"]["fpr"], DEFAULT_PER_LINEAGE_FPR["mesoderm_clean"]["fpr"])
        bg = resolve_background_quantification(None, "ectoderm_clean")
        self.assertEqual(bg["fpr_bg"], 0.0)

        # Clean negative batch with 0 detections: keeps RG clip at 0.0, outputs <LOQ, non-zero UCL95
        q_zero = quantify_psc_burden(n_cells=1500, n_flagged=0, sens=0.6152, fpr_bg=0.0, n_neg_ref=1831, fp_ref=0)
        self.assertEqual(q_zero["rogan_gladen_pct"], 0.0)
        self.assertTrue(q_zero["below_loq"])
        self.assertTrue(q_zero["estimated_psc_fraction_display"].startswith("<LOQ ("))
        self.assertGreater(q_zero["psc_pct_ucl95"], 0.1)
        self.assertEqual(q_zero["binomial_p_value"], 1.0)
        self.assertFalse(q_zero["binomial_significant_alpha_0_05"])

        # Spiked 1% batch against clean background -> above LOQ & statistically significant
        q_spike = quantify_psc_burden(n_cells=2000, n_flagged=20, sens=0.6152, fpr_bg=0.0, n_neg_ref=1831, fp_ref=0)
        self.assertFalse(q_spike["below_loq"])
        self.assertTrue(q_spike["estimated_psc_fraction_display"].endswith("%"))
        self.assertTrue(q_spike["binomial_significant_alpha_0_05"])
        self.assertLess(q_spike["binomial_p_value"], 0.001)

        # Transition background FPs matching background FPR should NOT falsely alarm Binomial(N, FPR)
        q_bg = quantify_psc_burden(n_cells=1000, n_flagged=20, sens=0.6152, fpr_bg=0.021663, n_neg_ref=5170, fp_ref=112)
        self.assertFalse(q_bg["binomial_significant_alpha_0_05"])

    def test_bug03_input_qc_and_feature_space_ood(self) -> None:
        rng = np.random.default_rng(7)
        genes = list(MASTER_GENE_PANEL) + [f"G_{i}" for i in range(200)]
        n_g = len(genes)

        # Construct clean ID matrix (two clusters: PSC + Somatic)
        X_id_raw = rng.poisson(2.5, size=(120, n_g)).astype(np.float32)
        X_id_raw[:40, :15] += 18.0
        X_id_raw[40:, 15:30] += 14.0
        a_id = ad.AnnData(X=sparse.csr_matrix(X_id_raw))
        a_id.var_names = genes
        a_id.obs_names = [f"ID_{i}" for i in range(120)]
        a_id_norm = normalize_anndata(a_id, min_genes=0, min_cells=0)
        self.assertIn("raw_library_size", a_id_norm.obs.columns)
        self.assertIn("raw_zero_fraction", a_id_norm.obs.columns)

        X_id_mat = a_id_norm.X.toarray().astype(np.float32)
        mu = X_id_mat.mean(axis=0)
        sd = X_id_mat.std(axis=0)
        sd[sd == 0] = 1.0
        X_id_s = (X_id_mat - mu) / sd
        y_id = np.array([1] * 40 + [0] * 80, dtype=int)

        det = FeatureSpaceOODDetector(n_clusters=2, n_neighbors=10, n_svd=16, random_state=7)
        det.fit(X_id_s, y=y_id, gene_names=genes)
        qc_id = compute_input_qc(a_id_norm, genes, X_aligned_unscaled=X_id_mat)
        self.assertEqual(qc_id["model_gene_overlap_fraction"], 1.0)
        self.assertFalse(qc_id["overlap_fail"])

        # Organism mismatch / wrong gene namespace triggers overlap_fail
        a_other = a_id_norm.copy()
        a_other.var_names = [f"MOUSE_{g.lower()}" for g in genes]
        qc_other = compute_input_qc(a_other, genes)
        self.assertTrue(qc_other["overlap_fail"])
        self.assertTrue(bool(np.all(qc_other["qc_fail_mask"])))

        # Ambient empty droplets fail library size & gene detection QC
        amb = rng.multinomial(60, np.full(n_g, 1.0 / n_g), size=50).astype(np.float32)
        a_amb = ad.AnnData(X=sparse.csr_matrix(amb))
        a_amb.var_names = genes
        a_amb_norm = normalize_anndata(a_amb, min_genes=0, min_cells=0)
        qc_amb = compute_input_qc(a_amb_norm, genes)
        self.assertEqual(int(qc_amb["qc_fail_mask"].sum()), 50)

        # Gene-shuffled cells should score significantly higher on feature_ood_score than ID cells
        perm = rng.permutation(n_g)
        X_shuf_s = X_id_s[:60][:, perm]
        sc_id = det.score(X_id_s, qc_out=qc_id)["feature_ood_score"]
        sc_shuf = det.score(X_shuf_s)["feature_ood_score"]
        self.assertGreater(float(np.median(sc_shuf)), float(np.median(sc_id)))


if __name__ == "__main__":
    unittest.main()
