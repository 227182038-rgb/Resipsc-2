"""TDD suite for the real-only dataset discovery, cloud training bundle, and gated promotion workflow."""

from __future__ import annotations

import csv
import gc
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import anndata as ad
import numpy as np
from scipy import sparse


class TestCoreFixesSerializationAndImport(unittest.TestCase):
    def test_ood_import_before_ensemble_has_no_circular_error(self) -> None:
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-c", "from resipsc.validation.ood import FeatureSpaceOODDetector; print('OK')"],
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_save_load_full_ensemble_with_ood_detector(self) -> None:
        from resipsc.config import Config
        from resipsc.models.bio_gate import MASTER_GENE_PANEL
        from resipsc.models.ensemble import ResipscEnsemble
        from resipsc.utils.io import load_joblib, load_pickle, save_joblib, save_pickle
        from resipsc.validation.evt import EVTTailCalibrator

        rng = np.random.default_rng(17)
        genes = list(MASTER_GENE_PANEL) + [f"G_{i}" for i in range(40)]
        X = rng.normal(0.0, 1.0, size=(90, len(genes))).astype(np.float32)
        y = np.array([1] * 25 + [0] * 65, dtype=int)
        X[:25, :10] += 3.0
        X[25:, 20:30] += 2.5

        cfg = Config(n_hvg=len(genes), n_jobs=1, ae_epochs=2, mlp_epochs=4)
        model = ResipscEnsemble(cfg).fit(X, y, gene_names=genes)
        model.evt_calibrator = EVTTailCalibrator().fit(rng.beta(1.0, 12.0, size=120))
        self.assertIsNotNone(model.ood_detector)
        self.assertTrue(model.ood_detector._fitted)

        with tempfile.TemporaryDirectory() as td:
            p_pkl = os.path.join(td, "model.pkl")
            p_jl = os.path.join(td, "model.joblib")
            save_pickle(model, p_pkl)
            save_joblib(model, p_jl)

            loaded_pkl = load_pickle(p_pkl)
            loaded_jl = load_joblib(p_jl)
            self.assertTrue(loaded_pkl.ood_detector._fitted)
            self.assertTrue(loaded_jl.ood_detector._fitted)
            p1 = loaded_pkl.predict_proba(X[:5])[:, 1]
            p2 = loaded_jl.predict_proba(X[:5])[:, 1]
            np.testing.assert_allclose(p1, p2, atol=1e-5)


class TestDriveCorpusCloudSafeAndRealCuration(unittest.TestCase):
    def test_build_all_tasks_does_not_crash_without_drive(self) -> None:
        from scripts import drive_corpus

        with mock.patch.object(drive_corpus, "PN_POS_ROOT", r"Z:\NonExistent\Positive"), \
             mock.patch.object(drive_corpus, "PN_NEG_ROOT", r"Z:\NonExistent\Negative"), \
             mock.patch.object(drive_corpus, "RESIPSC_ROOT", r"Z:\NonExistent\Resipsc"):
            tasks, manifest = drive_corpus.build_all_tasks()
        self.assertEqual(tasks, [])
        self.assertEqual(manifest, [])

    def test_obs_cell_type_curation_and_real_only_rejection(self) -> None:
        from scripts.drive_corpus import DatasetTask, discover_datasets_from_catalog, run_task

        rng = np.random.default_rng(9)
        genes = ["POU5F1", "NANOG", "SOX2", "TNNT2", "MYH6", "ALB"] + [f"BG_{i}" for i in range(40)]
        X = rng.poisson(1.0, size=(30, len(genes))).astype(np.float32)
        X[:10, :3] += 15.0
        X[10:25, 3:5] += 12.0
        cell_types = (
            ["pluripotent stem cell"] * 10
            + ["cardiomyocyte"] * 15
            + ["primordial germ cell"] * 5
        )
        a = ad.AnnData(X=sparse.csr_matrix(X))
        a.var_names = genes
        a.obs_names = [f"C_{i}" for i in range(30)]
        a.obs["cell_type"] = cell_types

        with tempfile.TemporaryDirectory() as td:
            h5_path = os.path.join(td, "atlas.h5ad")
            cat_path = os.path.join(td, "cat.csv")
            syn_cat = os.path.join(td, "syn_cat.csv")
            cache_dir = os.path.join(td, "cache")
            a.write_h5ad(h5_path)

            with open(cat_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["dataset_id", "source_path", "study_id", "folder_group", "lineage", "protocol", "psc_mode", "max_cells"])
                w.writerow(["REAL_ATLAS_01", h5_path, "CXG_Study_1", "CELLxGENE", "mesoderm", "10x 3' v3", "obs_cell_type", 50])

            tasks = discover_datasets_from_catalog(cat_path, real_only=True)
            self.assertEqual(len(tasks), 1)
            res = run_task(tasks[0], cache_dir=cache_dir, seed=42)
            self.assertEqual(res["status"], "EXTRACTED")
            self.assertEqual(res["n_cells"], 25)  # 5 germ cells excluded
            self.assertEqual(res["n_psc"], 10)

            with open(syn_cat, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["dataset_id", "source_path", "study_id", "folder_group", "lineage", "protocol", "psc_mode", "max_cells"])
                w.writerow(["SYN_00001", h5_path, "Study_SYN_00001", "Virtual_Synthetic", "mesoderm", "10x", "neg", 50])
            with self.assertRaises(ValueError):
                discover_datasets_from_catalog(syn_cat, real_only=True)


class TestDiscoveryCloudBundleAndPromotion(unittest.TestCase):
    def test_discover_real_datasets_filters_duplicates_and_flags_review(self) -> None:
        from scripts.discover_real_datasets import curate_cellxgene_collections

        mock_collections = [
            {
                "collection_id": "col-dup",
                "name": "Existing Study",
                "doi": "10.1016/j.cell.2017.09.004",  # already in registry
                "datasets": [
                    {
                        "dataset_id": "ds-dup",
                        "title": "Adult pancreas",
                        "organism": [{"label": "Homo sapiens"}],
                        "tissue": [{"label": "pancreas"}],
                        "assay": [{"label": "Smart-seq2"}],
                        "cell_type": [{"label": "pancreatic A cell"}],
                        "cell_count": 500,
                        "assets": [{"filetype": "H5AD", "url": "https://example.org/dup.h5ad"}],
                    }
                ],
            },
            {
                "collection_id": "col-new",
                "name": "Human iPSC and Cardiomyocyte Differentiation Atlas",
                "doi": "10.1038/s41586-026-00001-x",
                "datasets": [
                    {
                        "dataset_id": "ds-mouse",
                        "title": "Mouse control",
                        "organism": [{"label": "Mus musculus"}],
                        "tissue": [{"label": "heart"}],
                        "assay": [{"label": "10x 3' v3"}],
                        "cell_type": [{"label": "cardiomyocyte"}],
                        "cell_count": 1000,
                        "assets": [{"filetype": "H5AD", "url": "https://example.org/mouse.h5ad"}],
                    },
                    {
                        "dataset_id": "ds-eb",
                        "title": "Day 4 embryoid body timecourse",
                        "organism": [{"label": "Homo sapiens"}],
                        "tissue": [{"label": "embryo"}],
                        "assay": [{"label": "10x 3' v3"}],
                        "cell_type": [{"label": "pluripotent stem cell"}, {"label": "mesodermal cell"}],
                        "cell_count": 3000,
                        "assets": [{"filetype": "H5AD", "url": "https://example.org/eb.h5ad"}],
                    },
                    {
                        "dataset_id": "ds-heart",
                        "title": "Healthy adult human myocardium",
                        "organism": [{"label": "Homo sapiens"}],
                        "tissue": [{"label": "heart"}],
                        "assay": [{"label": "10x 3' v3"}],
                        "cell_type": [{"label": "cardiac muscle cell"}],
                        "cell_count": 4000,
                        "assets": [{"filetype": "H5AD", "url": "https://example.org/heart.h5ad"}],
                    },
                ],
            },
        ]

        rows = curate_cellxgene_collections(
            mock_collections,
            existing_study_ids={"Resipsc_doi:10.1016/j.cell.2017.09.004"},
            existing_dataset_ids=set(),
            auto_approve_clean=True,
        )
        by_id = {r["dataset_id"]: r for r in rows}
        self.assertNotIn("ds-dup", by_id)     # deduplicated
        self.assertNotIn("ds-mouse", by_id)   # non-human filtered
        self.assertEqual(by_id["ds-eb"]["curation_status"], "NEEDS_REVIEW")
        self.assertEqual(by_id["ds-heart"]["curation_status"], "APPROVED")
        self.assertEqual(by_id["ds-heart"]["psc_mode"], "obs_cell_type")

    def test_cloud_bundle_and_gated_promotion_end_to_end(self) -> None:
        from resipsc.compliance.audit import AuditTrail
        from resipsc.config import Config
        from resipsc.models.bio_gate import MASTER_GENE_PANEL
        from resipsc.models.ensemble import ResipscEnsemble
        from resipsc.utils.io import load_pickle, save_pickle
        from resipsc.validation.calibration import CalibrationMonitor
        from resipsc.validation.evt import EVTTailCalibrator
        from scripts.cloud_train_pipeline import package_cloud_bundle, train_real_corpus_for_cloud
        from scripts.drive_corpus import _save_unit_npz
        from scripts.promote_cloud_bundle import promote_bundle

        rng = np.random.default_rng(123)
        genes = list(MASTER_GENE_PANEL) + [f"BG_{i:03d}" for i in range(60)]
        n_g = len(genes)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            bundle_dir = root / "bundle"
            prod_results = root / "prod_results"
            prod_db = root / "prod_db"
            cache_dir.mkdir()
            prod_results.mkdir()
            prod_db.mkdir()

            # Build 4 real-style multi-study units (1 PSC + 3 lineages)
            specs = [
                ("UNIT_PSC_S1", "STUDY_1", "pluripotent", 40, 40),
                ("UNIT_ECTO_S2", "STUDY_2", "ectoderm", 45, 0),
                ("UNIT_MESO_S3", "STUDY_3", "mesoderm", 45, 0),
                ("UNIT_ENDO_S4", "STUDY_4", "endoderm", 45, 0),
                ("UNIT_PSC_S5", "STUDY_5", "pluripotent", 40, 40),
                ("UNIT_MESO_S6", "STUDY_6", "mesoderm", 45, 0),
            ]
            for uid, sid, lin, nc, np_cnt in specs:
                X = rng.uniform(0.0, 0.5, size=(nc, n_g)).astype(np.float32)
                if np_cnt > 0:
                    X[:np_cnt, :12] += 4.0
                    y = np.ones(nc, dtype=np.int8)
                else:
                    X[:, 22:32] += 3.5
                    y = np.zeros(nc, dtype=np.int8)
                _save_unit_npz(
                    str(cache_dir / f"{uid}.npz"),
                    sparse.csr_matrix(X),
                    genes,
                    y,
                    np.full(nc, sid, dtype=object),
                    uid,
                    lin,
                    "10x 3' v3",
                    [f"/cloud/{uid}.h5ad"],
                )

            # Train baseline "old" production model & seed existing audit chain
            X_old = rng.uniform(0.0, 0.5, size=(80, n_g)).astype(np.float32)
            X_old[:20, :12] += 4.0
            X_old[20:, 22:32] += 3.5
            y_old = np.array([1] * 20 + [0] * 60, dtype=int)
            cfg = Config(n_hvg=n_g, n_jobs=1, ae_epochs=2, mlp_epochs=4)
            old_model = ResipscEnsemble(cfg).fit(X_old, y_old, gene_names=genes)
            old_model.evt_calibrator = EVTTailCalibrator().fit(rng.beta(1.0, 12.0, size=100))
            save_pickle(old_model, str(prod_results / "final_model.pkl"))
            (prod_results / "model_card.json").write_text('{"model_version": "old"}', encoding="utf-8")

            audit_db = str(prod_db / "audit.db")
            cal_db = str(prod_db / "calibration.db")
            trail = AuditTrail(db_path=audit_db)
            trail.log("initial_baseline", "model", "old", user_id="setup")
            CalibrationMonitor(db_path=cal_db).initialize_baseline(np.array([0.01, 0.02, 0.03]), batch_id="OLD")

            # Run cloud real-only training & packaging
            out = train_real_corpus_for_cloud(
                cache_dir=str(cache_dir),
                output_dir=str(bundle_dir / "work"),
                n_hvg=n_g,
                real_only=True,
                run_benchmarks=False,
            )
            self.assertIn("per_lineage_fpr", out["model"].quantification)
            self.assertTrue(out["model"].ood_detector._fitted)

            manifest = package_cloud_bundle(
                work_dir=str(bundle_dir / "work"),
                bundle_dir=str(bundle_dir / "release"),
            )
            self.assertTrue((bundle_dir / "release" / "bundle_manifest.json").exists())
            self.assertIn("final_model.pkl", manifest["files"])

            # Verify tamper rejection
            tampered_target = bundle_dir / "release" / "model_card.json"
            orig_bytes = tampered_target.read_bytes()
            tampered_target.write_text('{"tampered": true}', encoding="utf-8")
            with self.assertRaises(ValueError):
                promote_bundle(
                    bundle_dir=str(bundle_dir / "release"),
                    results_dir=str(prod_results),
                    audit_db_path=audit_db,
                    calibration_db_path=cal_db,
                    eval_cache_dir=str(cache_dir),
                    allow_pccp_shift=True,
                    reason="tamper test",
                )
            tampered_target.write_bytes(orig_bytes)

            # Promote cleanly and verify everything updated + audit chain intact
            prom = promote_bundle(
                bundle_dir=str(bundle_dir / "release"),
                results_dir=str(prod_results),
                audit_db_path=audit_db,
                calibration_db_path=cal_db,
                eval_cache_dir=str(cache_dir),
                min_auc=0.70,
                allow_pccp_shift=True,
                reason="cloud real corpus update",
                user_id="qa_lead",
            )
            self.assertEqual(prom["status"], "ok")
            promoted_m = load_pickle(str(prod_results / "final_model.pkl"))
            self.assertIn("per_lineage_fpr", promoted_m.quantification)
            self.assertTrue((prod_results / "comparability_report.json").exists())
            self.assertTrue((prod_results / "final_model.sha256.json").exists())
            self.assertEqual(len(list((prod_results / "backups").iterdir())), 1)

            vc = AuditTrail(db_path=audit_db).verify_chain()
            self.assertTrue(vc["chain_intact"], str(vc))
            self.assertEqual(vc["n_events"], 4)  # initial + training + comparability + promotion
            del trail
            gc.collect()


if __name__ == "__main__":
    unittest.main()
