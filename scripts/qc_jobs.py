#!/usr/bin/env python3
"""qc_jobs.py — SQLite WAL-backed async job queue CLI for ReSiPSC V3.0 Phase 3.

Supports:
  --enqueue --input <path> [--batch-id ...]
  --run-job <job_id> [--model results/final_model.pkl] [--save 1]
  --status <job_id>
  --list [--limit 25]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resipsc.jobs.queue import JobQueue  # noqa: E402
from resipsc.utils.memory import enforce_cpu_limits  # noqa: E402

enforce_cpu_limits(4)

DEFAULT_MAX_CELLS = int(os.environ.get("RESIPSC_MAX_CELLS", "100000"))
DEFAULT_CHUNK_SIZE = int(os.environ.get("RESIPSC_CHUNK_SIZE", "2000"))


def _execute_job(
    jq: JobQueue,
    job_id: str,
    model_path: str = "results/final_model.pkl",
    save_report: bool = True,
    max_cells: int = DEFAULT_MAX_CELLS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict:
    from resipsc.compliance.audit import AuditTrail
    from resipsc.utils.io import load_pickle, save_json
    from scripts.qc_fast import run_qc

    job = jq.get(job_id)
    if not job:
        return {"status": "error", "message": f"job not found: {job_id}"}

    input_path = job["input_path"]
    batch_id = job["batch_id"]
    jq.update(job_id, status="RUNNING", progress_pct=5.0, stage="loading_model")

    trail = AuditTrail()
    try:
        model = load_pickle(model_path)
    except Exception as exc:  # noqa: BLE001
        err = f"cannot load model ({model_path}): {exc}"
        jq.update(job_id, status="FAILED", stage="error", error_message=err)
        return {"status": "error", "job_id": job_id, "message": err}

    trail.log(
        "qc_job_started",
        "qc_report",
        batch_id,
        new_value={"job_id": job_id, "input": input_path},
        user_id="job_worker",
    )

    def _on_progress(done: int, total: int, stage: str) -> None:
        pct = 10.0 + (85.0 * done / max(1, total))
        jq.update(
            job_id,
            status="RUNNING",
            progress_pct=round(pct, 1),
            stage=stage,
            chunks_done=done,
            chunks_total=total,
        )

    t0 = time.time()
    try:
        report, _ = run_qc(
            input_path,
            model,
            batch_id=batch_id,
            max_cells=max_cells,
            chunk_size=chunk_size,
            record_calibration=True,
            progress_cb=_on_progress,
        )
    except BaseException as exc:  # noqa: BLE001
        err = str(exc) or exc.__class__.__name__
        jq.update(job_id, status="FAILED", stage="error", error_message=err)
        trail.log(
            "qc_job_failed",
            "qc_report",
            batch_id,
            new_value={"job_id": job_id, "error": err[:400]},
            user_id="job_worker",
        )
        return {"status": "error", "job_id": job_id, "message": err}

    report["runtime_seconds"] = round(time.time() - t0, 2)
    report["status"] = "ok"
    report["job_id"] = job_id

    out_path = ""
    if save_report:
        os.makedirs("results/qc_reports", exist_ok=True)
        safe_batch = "".join(c if (c.isalnum() or c in "-_") else "_" for c in batch_id)
        out_path = os.path.join(
            "results", "qc_reports", f"{safe_batch}_{report['report_metadata']['report_id'][:12]}.json"
        )
        save_json(report, out_path)
        report["saved_report_path"] = out_path

    jq.update(
        job_id,
        status="COMPLETED",
        progress_pct=100.0,
        stage="completed",
        chunks_done=report.get("chunks_processed", 1),
        chunks_total=report.get("chunks_processed", 1),
        report_path=out_path or None,
        result_json=report,
    )
    trail.log(
        "qc_job_completed",
        "qc_report",
        batch_id,
        new_value={
            "job_id": job_id,
            "decision": report.get("decision"),
            "n_cells": report.get("n_cells"),
            "report_id": report["report_metadata"]["report_id"],
        },
        user_id="job_worker",
    )
    return {"status": "ok", "job": jq.get(job_id)}


def main() -> int:
    ap = argparse.ArgumentParser(description="ReSiPSC SQLite async job runner")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--run-job", default="")
    ap.add_argument("--status", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--input", default="")
    ap.add_argument("--batch-id", default="")
    ap.add_argument("--model", default="results/final_model.pkl")
    ap.add_argument("--save", default="1")
    ap.add_argument("--max-cells", type=int, default=DEFAULT_MAX_CELLS)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--db-path", default="db/jobs.db")
    args = ap.parse_args()

    jq = JobQueue(db_path=args.db_path)

    if args.enqueue:
        if not args.input:
            print(json.dumps({"status": "error", "message": "--input required with --enqueue"}))
            return 1
        clean_name = os.path.splitext(os.path.basename(args.input.rstrip("/\\")))[0]
        batch_id = args.batch_id or clean_name[:24].upper()
        job = jq.enqueue(args.input, batch_id)
        print(json.dumps({"status": "ok", "job": job}, default=str))
        return 0

    if args.run_job:
        out = _execute_job(
            jq,
            args.run_job,
            model_path=args.model,
            save_report=args.save == "1",
            max_cells=args.max_cells,
            chunk_size=args.chunk_size,
        )
        print(json.dumps(out, default=str))
        return 0 if out.get("status") == "ok" else 1

    if args.status:
        job = jq.get(args.status)
        if not job:
            print(json.dumps({"status": "error", "message": f"job not found: {args.status}"}))
            return 1
        print(json.dumps({"status": "ok", "job": job}, default=str))
        return 0

    if args.list:
        print(json.dumps({"status": "ok", "jobs": jq.list_recent(limit=args.limit)}, default=str))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
