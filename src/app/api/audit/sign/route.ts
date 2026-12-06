import { NextRequest, NextResponse } from "next/server";
import { existsSync } from "fs";
import path from "path";

import { PROJECT_ROOT, parseLastJsonLine, pj, runPython, safeStr } from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";

function sanitizeReportPath(rawPath: string): string | null {
  if (!rawPath) return "";
  if (rawPath.includes("..") || rawPath.includes("\0")) return null;
  const abs = path.isAbsolute(rawPath) ? rawPath : pj(PROJECT_ROOT, rawPath);
  const rootNorm = path.normalize(PROJECT_ROOT);
  const absNorm = path.normalize(abs);
  if (!absNorm.startsWith(rootNorm + path.sep) && absNorm !== rootNorm) return null;
  return existsSync(absNorm) ? absNorm : null;
}

export async function POST(req: NextRequest) {
  // Authentication required - requires ADMIN for electronic signatures
  const authResult = await requireRole(req, [ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const body = (await req.json()) as Record<string, unknown>;
    const batchId = safeStr(body?.batch_id, 64).trim();
    const signer = safeStr(body?.signer, 120).trim();
    const role = safeStr(body?.role, 80).trim() || "QA Reviewer";
    const meaning = safeStr(body?.meaning, 120).trim() || "QA Disposition Review & Approval";
    const reason = safeStr(body?.reason, 300).trim() || meaning;
    const rawReportPath = safeStr(body?.report_path, 400).trim();

    if (!batchId || !signer) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "batch_id and signer are required" } },
        { status: 400 },
      );
    }

    const args = [
      pj(PROJECT_ROOT, "scripts", "audit_sign.py"),
      "--batch-id",
      batchId,
      "--signer",
      signer,
      "--role",
      role,
      "--meaning",
      meaning,
      "--reason",
      reason,
    ];
    if (rawReportPath) {
      const safeReport = sanitizeReportPath(rawReportPath);
      if (safeReport === null) {
        return NextResponse.json(
          { error: { code: "VALIDATION_ERROR", message: "Invalid report_path" } },
          { status: 400 },
        );
      }
      if (safeReport) {
        args.push("--report-path", safeReport);
      }
    }

    const res = await runPython(args, 30_000);
    const parsed = parseLastJsonLine<Record<string, unknown>>(res.stdout);
    if (res.ok && parsed?.status === "ok") {
      return NextResponse.json(parsed, { status: 200 });
    }
    return NextResponse.json(
      {
        error: { code: "INTERNAL_ERROR", message: String(parsed?.message || "Electronic signature failed"), id: "SIGN_POST_001" },
        detail: res.stderr.slice(-500),
      },
      { status: 500 },
    );
  } catch (err) {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: err instanceof Error ? err.message : String(err), id: "SIGN_POST_002" } },
      { status: 500 },
    );
  }
}
