import { NextRequest, NextResponse } from "next/server";
import { existsSync } from "fs";

import {
  PROJECT_ROOT,
  parseLastJsonLine,
  pj,
  runPython,
  safeStr,
  sanitizeBatchId,
  sanitizePathUnderRoot,
} from "@/lib/resipsc-server";
import { requireRole, ROLES, verifySigningCredential } from "@/lib/auth";
import { checkRateLimit } from "@/lib/rate-limit";

function safeCliText(raw: unknown, fallback: string, maxLen: number): string {
  const val = safeStr(raw, maxLen).trim().replace(/^-+/, "");
  return val || fallback;
}

export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "audit_sign", 20, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;

    // 21 CFR Part 11 (§11.200): require password/credential re-verification at signing time
    const credential = typeof body?.credential === "string" ? body.credential : undefined;
    const reauth = verifySigningCredential(authResult.userId, credential);
    if (!reauth.ok) {
      return NextResponse.json(
        { error: { code: reauth.code, message: `Signature re-authentication failed: ${reauth.message}` } },
        { status: reauth.status },
      );
    }

    const batchId = sanitizeBatchId(body?.batch_id, "");
    const signer = safeCliText(body?.signer, authResult.userId, 120);
    const role = safeCliText(body?.role, "QA Reviewer", 80);
    const meaning = safeCliText(body?.meaning, "QA Disposition Review & Approval", 120);
    const reason = safeCliText(body?.reason, meaning, 300);
    const rawReportPath = safeStr(body?.report_path, 400).trim();

    if (!batchId || !signer) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Valid batch_id and signer are required" } },
        { status: 400 },
      );
    }

    const args = [
      pj(PROJECT_ROOT, "scripts", "audit_sign.py"),
      "--batch-id",
      batchId,
      "--signer",
      `${signer} [session:${authResult.userId}]`,
      "--role",
      role,
      "--meaning",
      meaning,
      "--reason",
      reason,
    ];
    if (rawReportPath) {
      const safeReport = sanitizePathUnderRoot(rawReportPath, {
        subdirs: ["results"],
        extensions: [".json"],
      });
      if (!safeReport || !existsSync(/*turbopackIgnore: true*/ safeReport)) {
        return NextResponse.json(
          { error: { code: "VALIDATION_ERROR", message: "Invalid report_path" } },
          { status: 400 },
        );
      }
      args.push("--report-path", safeReport);
    }

    const res = await runPython(args, 30_000);
    const parsed = parseLastJsonLine<Record<string, unknown>>(res.stdout);
    if (res.ok && parsed?.status === "ok") {
      return NextResponse.json(parsed, { status: 200 });
    }
    return NextResponse.json(
      {
        error: { code: "INTERNAL_ERROR", message: String(parsed?.message || "Electronic signature failed"), id: "SIGN_POST_001" },
      },
      { status: 500 },
    );
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "SIGN_POST_002" } },
      { status: 500 },
    );
  }
}
