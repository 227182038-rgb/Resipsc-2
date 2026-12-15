#!/usr/bin/env python3
"""cloud_train_pipeline.py — High-RAM cloud training & verifiable release bundler.

Stages:
  1. Ingest APPROVED real datasets from curated catalog CSVs (optional if cache_dir
     already holds extracted float32 .npz units), strictly enforcing real_only=True.
  2. Train ResipscEnsemble V3.0 end-to-end via leak-free LSO CV, EVT calibration,
     and per-lineage Rogan-Gladen quantification (using all available cloud RAM).
  3. Optionally execute full benchmark & Phase-4 validation suites so all dashboard
     metrics (multisite, spike-in, LOLO lineage, gap_fix_summary) update in sync.
  4. Package a SHA-256-verified release bundle (bundle_manifest.json + optional .tar.gz)
     ready for local ICH Q5E comparability gating & promotion via promote_cloud_bundle.py.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import pandas as pd

from resipsc.config import default_config
from resipsc.models.ensemble import MODEL_VERSION
from resipsc.utils.io import load_json, save_json
from resipsc.utils.joblib_utils import compute_model_hash
from resipsc.utils.logging import get_logger
from resipsc.utils.memory import memory_status_mb, total_ram_gb
from resipsc.utils.seed import seed_everything
from scripts.drive_corpus import CACHE_DIR, discover_datasets_from_catalog, run_task
from scripts.train_drive_all import run_training_pipeline

LOGGER = get_logger("cloud_train_pipeline")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_BUNDLE_FILES = (
    "final_model.pkl",
    "final_model.sha256.json",
    "model_card.json",
    "dataset_registry.csv",
    "drive_ingestion_manifest.csv",
    "drive_cv_results.json",
    "oof_predictions.npz",
    "calibration_baseline_probs.npy",
)

OPTIONAL_BUNDLE_FILES = (
    "multisite_results.json",
    "spikein_results.json",
    "lineage_results.json",
    "gap_fix_summary.json",
    "benchmark_v3/benchmark_results_v3.json",
    "benchmark_v3/BENCHMARK_REPORT_V3.md",
    "phase4_benchmark/phase4_results.json",
)


def _ingest_catalogs(
    catalog_files: List[str],
    cache_dir: str,
    download_dir: str,
    max_cells_per_dataset: int,
    real_only: bool,
) -> tuple[List[Any], List[Dict[str, Any]]]:
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)
    tasks: List[Any] = []
    manifest: List[Dict[str, Any]] = []

    for cat in catalog_files:
        if not os.path.exists(cat):
            raise FileNotFoundError(f"Catalog CSV not found: {cat}")
        cat_tasks = discover_datasets_from_catalog(
            cat,
            config_max_cells=max_cells_per_dataset,
            real_only=real_only,
            approved_only=True,
            download_dir=download_dir,
        )
        total_cat = len(cat_tasks)
        for idx, t in enumerate(cat_tasks, start=1):
            res = run_task(t, cache_dir=cache_dir, seed=42)
            print(
                f"  [Catalog {idx}/{total_cat}] {t.unit_id} -> {res.get('status')} "
                f"(cells={res.get('n_cells', 0)}, psc={res.get('n_psc', 0)}, {res.get('seconds', 0)}s)",
                flush=True,
            )
            tasks.append(t)
            manifest.append({
                "file": t.source_paths[0] if t.source_paths else "unknown",
                "folder": t.folder_group,
                "unit_id": t.unit_id,
                "disposition": "ACTIVE_CATALOG",
                "reason": f"Curated catalog: {cat}",
                "extraction_status": res.get("status", "UNKNOWN"),
                "cells_extracted": res.get("n_cells", 0),
                "psc_cells": res.get("n_psc", 0),
                "genes": res.get("n_genes", 0),
            })
    return tasks, manifest


def _run_cloud_benchmarks(cache_dir: str, output_dir: str) -> None:
    """Run master benchmark + Phase 4 validation against output_dir cleanly."""
    with tempfile.TemporaryDirectory() as stage_dir:
        stage_path = Path(stage_dir)
        stage_results = stage_path / "results"
        stage_cache = stage_path / "data" / "drive_extracted"
        stage_paper = stage_path / "paper" / "figures"
        stage_paper.mkdir(parents=True, exist_ok=True)
        shutil.copytree(output_dir, stage_results, dirs_exist_ok=True)
        shutil.copytree(cache_dir, stage_cache, dirs_exist_ok=True)

        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{prev_pp}" if prev_pp else REPO_ROOT

        for script_rel, extra_args in (
            ("scripts/run_master_benchmark.py", []),
            ("scripts/run_phase4_validation.py", ["--step1-eval"]),
        ):
            print(f"=== RUNNING CLOUD BENCHMARK: {script_rel} {' '.join(extra_args)} ===", flush=True)
            cmd = [sys.executable, "-u", os.path.join(REPO_ROOT, script_rel), *extra_args]
            proc = subprocess.Popen(
                cmd,
                cwd=stage_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            tail_lines: List[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                tail_lines.append(line)
                if len(tail_lines) > 40:
                    tail_lines.pop(0)
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(
                    f"{script_rel} failed (exit={rc}): {''.join(tail_lines[-20:])}"
                )

        shutil.copytree(stage_results, output_dir, dirs_exist_ok=True)


def train_real_corpus_for_cloud(
    cache_dir: str,
    output_dir: str,
    catalog_files: Optional[List[str]] = None,
    n_hvg: int = 1500,
    real_only: bool = True,
    run_benchmarks: bool = True,
    max_cells_per_dataset: int = 400,
    download_dir: str = "data/cellxgene_downloads",
) -> Dict[str, Any]:
    """Train full ResipscEnsemble V3.0 on real scRNA-seq units in output_dir."""
    seed_everything(42)
    os.makedirs(output_dir, exist_ok=True)

    tasks: Optional[List[Any]] = None
    manifest: Optional[List[Dict[str, Any]]] = None
    if catalog_files:
        tasks, manifest = _ingest_catalogs(
            catalog_files=catalog_files,
            cache_dir=cache_dir,
            download_dir=download_dir,
            max_cells_per_dataset=max_cells_per_dataset,
            real_only=real_only,
        )

    cfg = default_config()
    cfg.n_hvg = int(n_hvg)
    cfg.max_cells_per_dataset = int(max_cells_per_dataset)
    print(
        f"=== CLOUD TRAINING ENV: RAM={total_ram_gb():.1f} GB ({memory_status_mb()['total_mb']:.0f} MB) | "
        f"n_hvg={cfg.n_hvg} | real_only={real_only} ===",
        flush=True,
    )

    train_res = run_training_pipeline(
        cache_dir=cache_dir,
        output_dir=output_dir,
        cfg=cfg,
        manifest=manifest,
        tasks=tasks,
        real_only=real_only,
        update_local_dbs=False,
        source_label="real (cloud scRNA-seq corpus)",
        run_label="Real Cloud scRNA-seq corpus",
    )

    manifest_path = os.path.join(output_dir, "drive_ingestion_manifest.csv")
    if manifest is not None:
        pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    else:
        reg_df = pd.read_csv(os.path.join(output_dir, "dataset_registry.csv"))
        rows = [
            {
                "file": f"{r['dataset_id']}.npz",
                "folder": r.get("publication", "CloudCache"),
                "unit_id": r["dataset_id"],
                "disposition": "ACTIVE_CLOUD_CACHE",
                "reason": "Extracted real .npz corpus unit",
                "extraction_status": "CACHED",
                "cells_extracted": int(r["n_cells"]),
                "psc_cells": int(r["n_psc"]),
                "genes": int(train_res["cv_summary"]["n_features"]),
            }
            for _, r in reg_df.iterrows()
        ]
        pd.DataFrame(rows).to_csv(manifest_path, index=False)

    if run_benchmarks:
        _run_cloud_benchmarks(cache_dir=cache_dir, output_dir=output_dir)

    return train_res


def package_cloud_bundle(
    work_dir: str,
    bundle_dir: str,
    create_archive: bool = False,
) -> Dict[str, Any]:
    """Copy trained model + synchronized reports into bundle_dir with SHA-256 manifest."""
    work_path = Path(work_dir)
    bundle_path = Path(bundle_dir)
    bundle_path.mkdir(parents=True, exist_ok=True)

    for req in REQUIRED_BUNDLE_FILES:
        src = work_path / req
        if not src.is_file():
            raise FileNotFoundError(f"Required training artifact missing from {work_dir}: {req}")

    manifest_files: Dict[str, Dict[str, Any]] = {}
    for rel in (*REQUIRED_BUNDLE_FILES, *OPTIONAL_BUNDLE_FILES):
        src = work_path / rel
        if not src.is_file():
            continue
        dst = bundle_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest_files[rel] = {
            "sha256": compute_model_hash(str(dst)),
            "size_bytes": dst.stat().st_size,
        }

    cv_path = bundle_path / "drive_cv_results.json"
    cv_summary = load_json(str(cv_path)) if cv_path.is_file() else {}
    bundle_manifest: Dict[str, Any] = {
        "bundle_version": "resipsc-cloud-bundle-v1",
        "model_version": cv_summary.get("model_version", MODEL_VERSION),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "real_only": bool(cv_summary.get("real_only", True)),
        "n_units": int(cv_summary.get("n_active_units", 0)),
        "n_studies": int(cv_summary.get("n_unique_studies", 0)),
        "n_cells": int(cv_summary.get("total_cells", 0)),
        "n_psc": int(cv_summary.get("total_psc_cells", 0)),
        "model_sha256": manifest_files["final_model.pkl"]["sha256"],
        "files": manifest_files,
    }
    save_json(bundle_manifest, str(bundle_path / "bundle_manifest.json"))

    if create_archive:
        archive_path = f"{str(bundle_path)}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(bundle_path, arcname=bundle_path.name)
        bundle_manifest["archive_path"] = archive_path

    return bundle_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Cloud Real-Corpus Training & Release Packager")
    ap.add_argument("--catalog-files", nargs="*", default=[], help="Curated CSV catalogs to ingest before training")
    ap.add_argument("--cache-dir", default=CACHE_DIR, help="Directory holding extracted float32 .npz files")
    ap.add_argument("--output-dir", default="work/cloud_train", help="Intermediate training outputs directory")
    ap.add_argument("--bundle-dir", default="bundles/latest", help="Output release bundle directory")
    ap.add_argument("--download-dir", default="data/cellxgene_downloads", help="Staging dir for H5AD downloads")
    ap.add_argument("--n-hvg", type=int, default=1500, help="Number of HVG features for ResipscEnsemble")
    ap.add_argument("--max-cells-per-dataset", type=int, default=400, help="Cap sampled cells per dataset")
    ap.add_argument("--skip-benchmarks", action="store_true", help="Skip master benchmark & Phase-4 evaluation")
    ap.add_argument("--archive", action="store_true", help="Also emit <bundle-dir>.tar.gz archive")
    ap.add_argument("--allow-synthetic", dest="real_only", action="store_false", default=True)
    args = ap.parse_args()

    train_res = train_real_corpus_for_cloud(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        catalog_files=args.catalog_files or None,
        n_hvg=args.n_hvg,
        real_only=args.real_only,
        run_benchmarks=False,
        max_cells_per_dataset=args.max_cells_per_dataset,
        download_dir=args.download_dir,
    )
    manifest = package_cloud_bundle(
        work_dir=args.output_dir,
        bundle_dir=args.bundle_dir,
        create_archive=args.archive,
    )
    print(
        f"CHECKPOINT bundle={args.bundle_dir} files={len(manifest['files'])} "
        f"sha256={manifest['model_sha256'][:16]}...",
        flush=True,
    )
    if not args.skip_benchmarks:
        _run_cloud_benchmarks(cache_dir=args.cache_dir, output_dir=args.output_dir)
        manifest = package_cloud_bundle(
            work_dir=args.output_dir,
            bundle_dir=args.bundle_dir,
            create_archive=args.archive,
        )
    print(
        f"OK bundle={args.bundle_dir} files={len(manifest['files'])} "
        f"sha256={manifest['model_sha256'][:16]}...",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
