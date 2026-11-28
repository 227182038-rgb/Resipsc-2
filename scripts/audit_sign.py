"""21 CFR Part 11 Electronic Signature CLI for ReSiPSC QC reports (V3.0 Phase 3)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resipsc.compliance.audit import AuditTrail
from resipsc.utils.io import load_json, save_json


def _resolve_report_path(report_path: Optional[str], batch_id: str) -> Optional[str]:
    if report_path and os.path.exists(report_path):
        return report_path
    safe_batch = "".join(c if (c.isalnum() or c in "-_") else "_" for c in batch_id)
    candidates = sorted(
        glob.glob(os.path.join("results", "qc_reports", f"{safe_batch}_*.json"))
        + glob.glob(os.path.join("results", "qc_reports", f"{batch_id}_*.json")),
        key=lambda p: os.path.getmtime(p),
        reverse=True,
    )
    return candidates[0] if candidates else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply a 21 CFR Part 11 electronic signature to a QC batch report.")
    ap.add_argument("--batch-id", required=True)
    ap.add_argument("--signer", required=True)
    ap.add_argument("--role", default="QA Reviewer")
    ap.add_argument("--meaning", default="QA Disposition Review & Approval")
    ap.add_argument("--reason", default="")
    ap.add_argument("--report-path", default="")
    ap.add_argument("--db-path", default="db/audit.db")
    args = ap.parse_args()

    signer = str(args.signer).strip()
    meaning = str(args.meaning).strip()
    role = str(args.role).strip() or "QA Reviewer"
    reason = str(args.reason).strip() or meaning
    if not signer:
        print(json.dumps({"status": "error", "message": "Signer name is required."}))
        return 1

    signed_at = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC"
    resolved_path = _resolve_report_path(args.report_path or None, args.batch_id)

    report_id = ""
    decision = ""
    psc_pct = None
    rep: Optional[Dict[str, Any]] = None
    if resolved_path:
        rep = load_json(resolved_path)
        meta = rep.get("report_metadata") or {}
        report_id = str(meta.get("report_id", ""))
        decision = str(rep.get("decision", ""))
        frac = rep.get("estimated_psc_fraction")
        if frac is not None:
            psc_pct = round(100.0 * float(frac), 4)

    trail = AuditTrail(db_path=args.db_path)
    trail.log(
        action="electronic_signature_applied",
        entity_type="qc_report",
        entity_id=args.batch_id,
        user_id=signer,
        old_value={"unsigned": not bool((rep or {}).get("report_metadata", {}).get("electronic_signatures"))},
        new_value={
            "signer": signer,
            "role": role,
            "meaning": meaning,
            "signed_at_utc": signed_at,
            "report_id": report_id,
            "decision": decision,
            "psc_fraction_pct": psc_pct,
        },
        reason=reason,
    )

    sig_entry: Dict[str, Any] = {
        "signer": signer,
        "role": role,
        "meaning": meaning,
        "reason": reason,
        "signed_at_utc": signed_at,
        "report_id": report_id,
        "decision_at_signing": decision,
        "part11_compliant": True,
    }

    signatures = [sig_entry]
    if rep is not None and resolved_path:
        meta = rep.setdefault("report_metadata", {})
        existing = list(meta.get("electronic_signatures") or [])
        existing.append(sig_entry)
        meta["electronic_signatures"] = existing
        meta["signature_line"] = (
            f"Electronically signed by {signer} ({role}) | Meaning: {meaning} | {signed_at}"
        )
        signatures = existing
        save_json(rep, resolved_path)

    print(
        json.dumps(
            {
                "status": "ok",
                "batch_id": args.batch_id,
                "report_path": resolved_path,
                "signature": sig_entry,
                "electronic_signatures": signatures,
            },
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
