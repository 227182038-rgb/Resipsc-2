#!/usr/bin/env python3
"""Security tests for FastAPI V3 inference service, path validation, and Celery tasks."""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from fastapi.testclient import TestClient
    from src.api.inference_service import app as inference_app
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

try:
    from src.api.tasks import run_inference_job
    HAS_CELERY = True
except ImportError:
    HAS_CELERY = False


@unittest.skipIf(not HAS_FASTAPI, "fastapi / testclient not installed")
class TestFastAPISecurity(unittest.TestCase):
    def setUp(self):
        self._orig_key = os.environ.get("RESIPSC_V3_API_KEY")
        self._orig_secret = os.environ.get("AUTH_SECRET")
        os.environ["RESIPSC_V3_API_KEY"] = "test-v3-api-key-12345"
        os.environ.pop("AUTH_SECRET", None)
        self.client = TestClient(inference_app)

    def tearDown(self):
        if self._orig_key is None:
            os.environ.pop("RESIPSC_V3_API_KEY", None)
        else:
            os.environ["RESIPSC_V3_API_KEY"] = self._orig_key
        if self._orig_secret is not None:
            os.environ["AUTH_SECRET"] = self._orig_secret

    def test_predict_requires_auth(self):
        res = self.client.post("/predict", json={"batch_id": "B1", "file_path": "data/pbmc3k_raw.h5ad"})
        self.assertEqual(res.status_code, 401)

    def test_results_requires_auth_and_valid_job_id(self):
        res = self.client.get("/results/job_1234")
        self.assertEqual(res.status_code, 401)

        bad = self.client.get("/results/..%2Fetc", headers={"X-API-Key": "test-v3-api-key-12345"})
        self.assertIn(bad.status_code, (400, 404, 422))

    def test_predict_blocks_sensitive_files_and_traversal(self):
        headers = {"X-API-Key": "test-v3-api-key-12345"}
        for bad_path in [".", ".env", "db/audit.db", "../etc/passwd", "results/final_model.pkl"]:
            res = self.client.post("/predict", json={"batch_id": "B1", "file_path": bad_path}, headers=headers)
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad_path}, got {res.status_code}")


@unittest.skipIf(not HAS_CELERY, "celery / numpy not installed")
class TestCeleryTaskSecurity(unittest.TestCase):
    def test_celery_task_rejects_traversal(self):
        with self.assertRaises(ValueError):
            run_inference_job({"job_id": "../evil", "batch_id": "B1", "file_path": "data/pbmc3k_raw.h5ad"})
        with self.assertRaises(ValueError):
            run_inference_job({"job_id": "job_1234", "batch_id": "../evil", "file_path": "data/pbmc3k_raw.h5ad"})
        with self.assertRaises(ValueError):
            run_inference_job({"job_id": "job_1234", "batch_id": "B1", "file_path": ".env"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
