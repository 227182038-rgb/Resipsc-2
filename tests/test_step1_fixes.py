"""Regression tests for Step 1 fixes:
1. Automatic sidecar SHA-256 verification in resipsc.utils.joblib_utils.load_joblib / io.load_pickle.
2. Harmonized average_precision_score (AP) PR-AUC in scripts.run_master_benchmark.compute_metrics.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, precision_recall_curve


class TestSidecarSHA256ModelLoader(unittest.TestCase):
    def _make_dummy_model(self) -> LogisticRegression:
        X = np.array([[0.0, 1.0], [1.0, 0.0], [0.1, 0.9], [0.9, 0.1]])
        y = np.array([0, 1, 0, 1])
        return LogisticRegression().fit(X, y)

    def test_valid_sidecar_verifies_automatically(self) -> None:
        from resipsc.utils.io import load_pickle
        from resipsc.utils.joblib_utils import compute_model_hash, save_joblib

        model = self._make_dummy_model()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "final_model.pkl")
            save_joblib(model, p)
            digest = compute_model_hash(p)
            with open(os.path.join(td, "final_model.sha256.json"), "w", encoding="utf-8") as fh:
                json.dump({"sha256": digest}, fh)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = load_pickle(p, require_hash=True)
            self.assertIsInstance(loaded, LogisticRegression)
            self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])

    def test_tampered_file_rejected_before_unpickling(self) -> None:
        from resipsc.utils.io import load_pickle
        from resipsc.utils.joblib_utils import compute_model_hash, save_joblib

        model = self._make_dummy_model()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "final_model.pkl")
            save_joblib(model, p)
            orig_digest = compute_model_hash(p)
            with open(os.path.join(td, "final_model.sha256.json"), "w", encoding="utf-8") as fh:
                json.dump({"sha256": orig_digest}, fh)
            # Tamper with file bytes
            with open(p, "ab") as fh:
                fh.write(b"TAMPER")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_pickle(p)

    def test_malformed_sidecar_fails_closed(self) -> None:
        from resipsc.utils.io import load_joblib
        from resipsc.utils.joblib_utils import save_joblib

        model = self._make_dummy_model()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "final_model.pkl")
            save_joblib(model, p)
            with open(os.path.join(td, "final_model.sha256.json"), "w", encoding="utf-8") as fh:
                fh.write("{not-valid-json")
            with self.assertRaisesRegex(ValueError, "Malformed SHA-256 sidecar"):
                load_joblib(p)

    def test_missing_sidecar_respects_require_hash_and_warns_otherwise(self) -> None:
        from resipsc.utils.io import load_joblib
        from resipsc.utils.joblib_utils import save_joblib

        model = self._make_dummy_model()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "model.pkl")
            save_joblib(model, p)
            with self.assertRaisesRegex(ValueError, "no SHA-256 sidecar"):
                load_joblib(p, require_hash=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = load_joblib(p, require_hash=False)
            self.assertIsInstance(loaded, LogisticRegression)
            self.assertTrue(any("without SHA-256 verification" in str(w.message) for w in caught))


class TestBenchmarkPRAUCHarmonization(unittest.TestCase):
    def test_compute_metrics_matches_average_precision_on_tied_scores(self) -> None:
        from scripts.run_master_benchmark import ResipscBenchmark

        # Heavy ties trigger the old trapezoidal auc(rec, prec) vs AP inflation bug
        y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        y_prob = np.array([0.8, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.1])
        y_pred = (y_prob >= 0.5).astype(int)

        m = ResipscBenchmark.compute_metrics(y_true, y_pred, y_prob)
        expected_ap = round(float(average_precision_score(y_true, y_prob)), 4)
        prec_c, rec_c, _ = precision_recall_curve(y_true, y_prob)
        old_trap = round(float(auc(rec_c, prec_c)), 4)

        self.assertNotAlmostEqual(expected_ap, old_trap, places=3)
        self.assertEqual(m["pr_auc"], expected_ap)


if __name__ == "__main__":
    unittest.main()
