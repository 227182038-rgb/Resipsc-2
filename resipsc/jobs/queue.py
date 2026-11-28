"""SQLite-backed async job queue (db/jobs.db) — Phase 3 of V3.0.

Replaces fragile synchronous child_process spawns and avoids heavy Redis/Celery
daemons by persisting job state cleanly in WAL-mode SQLite.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

DB_PATH = "db/jobs.db"


class JobQueue:
    """Bounded local SQLite queue for streaming single-cell QC runs."""

    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS qc_jobs (
                    job_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    stage TEXT NOT NULL DEFAULT 'queued',
                    chunks_done INTEGER NOT NULL DEFAULT 0,
                    chunks_total INTEGER NOT NULL DEFAULT 0,
                    report_path TEXT,
                    error_message TEXT,
                    result_json TEXT
                )
                """
            )

    @staticmethod
    def _now_utc() -> str:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC"

    def enqueue(self, input_path: str, batch_id: str) -> Dict[str, Any]:
        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        now = self._now_utc()
        with self._conn() as c:
            c.execute(
                """INSERT INTO qc_jobs
                   (job_id, created_at_utc, updated_at_utc, batch_id, input_path, status, progress_pct, stage)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (job_id, now, now, batch_id, input_path, "QUEUED", 0.0, "queued"),
            )
        return self.get(job_id) or {"job_id": job_id, "status": "QUEUED"}

    def update(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress_pct: Optional[float] = None,
        stage: Optional[str] = None,
        chunks_done: Optional[int] = None,
        chunks_total: Optional[int] = None,
        report_path: Optional[str] = None,
        error_message: Optional[str] = None,
        result_json: Optional[Dict[str, Any]] = None,
    ) -> None:
        fields = ["updated_at_utc = ?"]
        vals: List[Any] = [self._now_utc()]
        if status is not None:
            fields.append("status = ?")
            vals.append(status)
        if progress_pct is not None:
            fields.append("progress_pct = ?")
            vals.append(float(progress_pct))
        if stage is not None:
            fields.append("stage = ?")
            vals.append(stage)
        if chunks_done is not None:
            fields.append("chunks_done = ?")
            vals.append(int(chunks_done))
        if chunks_total is not None:
            fields.append("chunks_total = ?")
            vals.append(int(chunks_total))
        if report_path is not None:
            fields.append("report_path = ?")
            vals.append(report_path)
        if error_message is not None:
            fields.append("error_message = ?")
            vals.append(str(error_message)[:1500])
        if result_json is not None:
            fields.append("result_json = ?")
            vals.append(json.dumps(result_json, default=str))
        vals.append(job_id)
        with self._conn() as c:
            c.execute(f"UPDATE qc_jobs SET {', '.join(fields)} WHERE job_id = ?", vals)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            row = c.execute(
                """SELECT job_id, created_at_utc, updated_at_utc, batch_id, input_path,
                          status, progress_pct, stage, chunks_done, chunks_total,
                          report_path, error_message, result_json
                   FROM qc_jobs WHERE job_id = ?""",
                (job_id,),
            ).fetchone()
        if not row:
            return None
        keys = [
            "job_id", "created_at_utc", "updated_at_utc", "batch_id", "input_path",
            "status", "progress_pct", "stage", "chunks_done", "chunks_total",
            "report_path", "error_message", "result_json",
        ]
        d = dict(zip(keys, row))
        if d.get("result_json"):
            try:
                d["result"] = json.loads(d["result_json"])
            except Exception:  # noqa: BLE001
                d["result"] = None
        else:
            d["result"] = None
        d.pop("result_json", None)
        return d

    def list_recent(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                """SELECT job_id, created_at_utc, updated_at_utc, batch_id, input_path,
                          status, progress_pct, stage, chunks_done, chunks_total,
                          report_path, error_message
                   FROM qc_jobs ORDER BY created_at_utc DESC LIMIT ?""",
                (int(limit),),
            ).fetchall()
        keys = [
            "job_id", "created_at_utc", "updated_at_utc", "batch_id", "input_path",
            "status", "progress_pct", "stage", "chunks_done", "chunks_total",
            "report_path", "error_message",
        ]
        return [dict(zip(keys, r)) for r in rows]
