#!/usr/bin/env python3
"""promote_cloud_bundle.py — Gated promotion of a cloud-trained ResiPSC bundle.

Verifies every SHA-256 digest in bundle_manifest.json, safely loads the candidate
model via RestrictedNumpyUnpickler, runs ICH Q5E comparability against the current
production model, snapshots a rollback backup, atomically updates all model/report
files in results/, re-seeds db/calibration.db, and appends tamper-evident events
to db/audit.db.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from resipsc.compliance.audit import AuditTrail
from resipsc.models.ensemble import MODEL_VERSION
from resipsc.utils.io import load_json, save_json
from resipsc.utils.joblib_utils import compute_model_hash, load_joblib
from resipsc.utils.logging import get_logger
from resipsc.validation.calibration import CalibrationMonitor
from scripts.comparability_api import run_comparability

LOGGER = get_logger("promote_cloud_bundle")

BACKUP_CANDIDATES = (
    "final_model.pkl",
    "final_model.sha256.json",
    "model_card.json",
    "dataset_registry.csv",
    "drive_ingestion_manifest.csv",
    "drive_cv_results.json",
    "comparability_report.json",
    "multisite_results.json",
    "spikein_results.json",
    "lineage_results.json",
    "gap_fix_summary.json",
)


def _safe_bundle_child(bundle_root: Path, rel_path: str) -> Path:
    if not rel_path or "\x00" in rel_path or ".." in Path(rel_path).parts:
        raise ValueError(f"Unsafe relative path in bundle_manifest.json: {rel_path!r}")
    candidate = (bundle_root / rel_path).resolve()
    root_resolved = bundle_root.resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes bundle root: {rel_path!r}")
    return candidate


def _verify_bundle_manifest(bundle_root: Path) -> Dict[str, Any]:
    manifest_path = bundle_root / "bundle_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle_manifest.json in {bundle_root}")

    manifest = load_json(str(manifest_path))
    if not manifest.get("real_only", False):
        raise ValueError("Refusing promotion: bundle_manifest.json does not certify real_only=True")

    files = manifest.get("files") or {}
    for req in ("final_model.pkl", "model_card.json", "dataset_registry.csv", "drive_cv_results.json"):
        if req not in files:
            raise ValueError(f"Missing required bundle entry in manifest: {req}")

    for rel, meta in files.items():
        fp = _safe_bundle_child(bundle_root, rel)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing bundle artifact listed in manifest: {rel}")
        expected_sha = str(meta.get("sha256", "")).strip()
        actual_sha = compute_model_hash(str(fp))
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 verification failed for '{rel}': expected {expected_sha[:16]}..., got {actual_sha[:16]}..."
            )
    return manifest


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dst.parent), suffix=".tmp")
    os.close(fd)
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _backup_production_state(results_path: Path, calibration_db_path: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    backup_root = results_path / "backups" / stamp
    suffix_i = 0
    while backup_root.exists():
        suffix_i += 1
        backup_root = results_path / "backups" / f"{stamp}_{suffix_i}"
    backup_root.mkdir(parents=True, exist_ok=True)

    for rel in BACKUP_CANDIDATES:
        src = results_path / rel
        if src.is_file():
            shutil.copy2(src, backup_root / src.name)

    if calibration_db_path and os.path.isfile(calibration_db_path):
        shutil.copy2(calibration_db_path, backup_root / os.path.basename(calibration_db_path))

    return str(backup_root)


def _safe_extract_tar_gz(archive_path: Path, dest_dir: str) -> None:
    dest_resolved = Path(dest_dir).resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (dest_resolved / member.name).resolve()
            if not member_path.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
        if sys.version_info >= (3, 12):
            tf.extractall(dest_dir, filter="data")
        else:
            tf.extractall(dest_dir)


def promote_bundle(
    bundle_dir: str,
    results_dir: str = "results",
    audit_db_path: str = "db/audit.db",
    calibration_db_path: str = "db/calibration.db",
    eval_cache_dir: Optional[str] = None,
    min_auc: float = 0.85,
    allow_pccp_shift: bool = False,
    reason: str = "cloud real-corpus promotion",
    user_id: str = "qa_officer",
) -> Dict[str, Any]:
    """Verify, gate, backup, and atomically promote a cloud-trained release bundle."""
    raw_bundle = Path(bundle_dir)
    if raw_bundle.is_file() and str(raw_bundle).endswith(".tar.gz"):
        with tempfile.TemporaryDirectory() as extract_tmp:
            _safe_extract_tar_gz(raw_bundle, extract_tmp)
            subdirs = [p for p in Path(extract_tmp).iterdir() if p.is_dir()]
            resolved_bundle = subdirs[0] if len(subdirs) == 1 and (subdirs[0] / "bundle_manifest.json").is_file() else Path(extract_tmp)
            return promote_bundle(
                bundle_dir=str(resolved_bundle),
                results_dir=results_dir,
                audit_db_path=audit_db_path,
                calibration_db_path=calibration_db_path,
                eval_cache_dir=eval_cache_dir,
                min_auc=min_auc,
                allow_pccp_shift=allow_pccp_shift,
                reason=reason,
                user_id=user_id,
            )

    bundle_root = raw_bundle.resolve()
    manifest = _verify_bundle_manifest(bundle_root)

    model_sha = manifest["files"]["final_model.pkl"]["sha256"]
    candidate_model_path = bundle_root / "final_model.pkl"
    new_model = load_joblib(str(candidate_model_path), expected_hash=model_sha)

    cv_summary = load_json(str(bundle_root / "drive_cv_results.json"))
    oof_metrics = cv_summary.get("oof_metrics") or {}
    oof_auc = oof_metrics.get("roc_auc")
    if oof_auc is not None and float(oof_auc) < float(min_auc):
        raise ValueError(
            f"Candidate OOF ROC-AUC {oof_auc:.4f} is below promotion threshold min_auc={min_auc:.4f}"
        )

    results_path = Path(results_dir).resolve()
    results_path.mkdir(parents=True, exist_ok=True)
    existing_model_path = results_path / "final_model.pkl"

    with tempfile.TemporaryDirectory() as comp_stage:
        if existing_model_path.is_file():
            old_model = load_joblib(str(existing_model_path))
            comparison, _ = run_comparability(
                old_model=old_model,
                new_model=new_model,
                old_path=str(existing_model_path),
                new_path=str(candidate_model_path),
                eval_cache_dir=eval_cache_dir,
                out_dir=comp_stage,
                audit_db_path=audit_db_path,
                log_audit=False,
            )
            verdict = str(comparison.get("verdict", ""))
            if verdict != "COMPARABLE" and not allow_pccp_shift:
                raise ValueError(
                    f"ICH Q5E comparability gate failed ({verdict}; kappa={comparison.get('cohens_kappa')}, "
                    f"sens_delta={comparison.get('sensitivity_delta')}, spec_delta={comparison.get('specificity_delta')}). "
                    "Pass --allow-pccp-shift if authorized by PCCP review."
                )
            comp_report_src = Path(comp_stage) / "comparability_report.json"
        else:
            comparison = {
                "standard": "ICH Q5E Comparability of Biotechnological/Biological Products",
                "verdict": "INITIAL_PROMOTION",
                "cohens_kappa": 1.0,
                "sensitivity_delta": 0.0,
                "specificity_delta": 0.0,
                "eval_source": f"real_npz:{eval_cache_dir}" if eval_cache_dir else "initial_baseline",
            }
            comp_report_src = Path(comp_stage) / "comparability_report.json"
            save_json({"comparison": comparison, "note": "Initial production baseline promotion"}, str(comp_report_src))

        backup_dir = _backup_production_state(results_path, calibration_db_path)

        promoted_files: List[str] = []
        for rel in manifest["files"]:
            src = _safe_bundle_child(bundle_root, rel)
            dst = results_path / rel
            _atomic_copy_file(src, dst)
            promoted_files.append(rel)

        _atomic_copy_file(comp_report_src, results_path / "comparability_report.json")
        promoted_files.append("comparability_report.json")

        _atomic_copy_file(bundle_root / "bundle_manifest.json", results_path / "bundle_manifest.json")
        if "final_model.sha256.json" not in manifest["files"]:
            save_json(
                {
                    "file": "final_model.pkl",
                    "model_version": manifest.get("model_version", MODEL_VERSION),
                    "sha256": model_sha,
                    "size_bytes": candidate_model_path.stat().st_size,
                },
                str(results_path / "final_model.sha256.json"),
            )

    cal_probs_path = results_path / "calibration_baseline_probs.npy"
    if cal_probs_path.is_file():
        cal_probs = np.load(str(cal_probs_path))
        if len(cal_probs) > 0:
            CalibrationMonitor(db_path=calibration_db_path).initialize_baseline(
                cal_probs,
                batch_id=f"CLOUD-{manifest.get('model_version', MODEL_VERSION)}-{model_sha[:8]}",
            )

    trail = AuditTrail(db_path=audit_db_path)
    model_ver = str(manifest.get("model_version", MODEL_VERSION))
    trail.log(
        "model_training",
        "model",
        model_ver,
        new_value={
            "model_sha256": model_sha,
            "real_only": True,
            "n_units": manifest.get("n_units"),
            "n_studies": manifest.get("n_studies"),
            "n_cells": manifest.get("n_cells"),
            "n_psc": manifest.get("n_psc"),
            "oof_roc_auc": oof_auc,
        },
        reason=f"cloud real-corpus training registered: {reason}",
        user_id="cloud_trainer",
    )
    trail.log(
        "comparability_study",
        "model",
        model_ver,
        new_value={
            "verdict": comparison.get("verdict"),
            "kappa": comparison.get("cohens_kappa"),
            "sens_delta": comparison.get("sensitivity_delta"),
            "spec_delta": comparison.get("specificity_delta"),
            "allow_pccp_shift": bool(allow_pccp_shift),
            "eval_source": comparison.get("eval_source"),
        },
        reason=f"ICH Q5E comparability gate: {reason}",
        user_id=user_id,
    )
    trail.log(
        "model_promotion",
        "model",
        model_ver,
        new_value={
            "model_sha256": model_sha,
            "backup_dir": backup_dir,
            "promoted_files": sorted(promoted_files),
            "min_auc": float(min_auc),
        },
        reason=reason,
        user_id=user_id,
    )

    chain_status = trail.verify_chain()
    if not chain_status.get("chain_intact", False):
        raise RuntimeError(f"Audit chain verification failed after promotion: {chain_status}")

    return {
        "status": "ok",
        "model_version": model_ver,
        "model_sha256": model_sha,
        "backup_dir": backup_dir,
        "promoted_files": sorted(promoted_files),
        "comparability": comparison,
        "audit_chain": chain_status,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify & promote cloud-trained ResiPSC bundle to local repo")
    ap.add_argument("--bundle", required=True, help="Path to cloud release bundle folder or .tar.gz")
    ap.add_argument("--results-dir", default="results", help="Local production results/ directory")
    ap.add_argument("--audit-db", default="db/audit.db", help="Local audit trail SQLite path")
    ap.add_argument("--calibration-db", default="db/calibration.db", help="Local calibration monitor SQLite path")
    ap.add_argument("--eval-npz-dir", default=None, help="Real extracted .npz corpus for ICH Q5E comparability")
    ap.add_argument("--min-auc", type=float, default=0.85, help="Minimum OOF ROC-AUC required to promote")
    ap.add_argument("--allow-pccp-shift", action="store_true", help="Allow promotion when calibrated EVT cutoff or corpus expansion shifts comparability metrics")
    ap.add_argument("--reason", default="cloud real-corpus update", help="Audit log promotion reason")
    ap.add_argument("--user-id", default="qa_officer", help="QA approver user ID recorded in audit.db")
    args = ap.parse_args()

    out = promote_bundle(
        bundle_dir=args.bundle,
        results_dir=args.results_dir,
        audit_db_path=args.audit_db,
        calibration_db_path=args.calibration_db,
        eval_cache_dir=args.eval_npz_dir,
        min_auc=args.min_auc,
        allow_pccp_shift=args.allow_pccp_shift,
        reason=args.reason,
        user_id=args.user_id,
    )
    print(
        f"OK promoted={out['model_version']} sha256={out['model_sha256'][:16]}... "
        f"verdict={out['comparability']['verdict']} audit_events={out['audit_chain']['n_events']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
