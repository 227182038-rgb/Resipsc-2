import { NextRequest, NextResponse } from "next/server";
import path from "path";

import { PROJECT_ROOT, runPython, sanitizePathUnderRoot } from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { checkRateLimit } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

function safeFilterParam(raw: string | null, isDate = false): string | null {
  if (!raw) return null;
  const trimmed = raw.trim().slice(0, 200);
  if (!trimmed || trimmed.startsWith("-")) return null;
  if (isDate && !/^\d{4}-\d{2}-\d{2}$/.test(trimmed)) return null;
  return trimmed;
}

/**
 * GET /api/audit — 21 CFR Part 11 read-only audit trail query.
 */
export async function GET(req: NextRequest) {
  const authResult = await requireRole(req, [ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const url = new URL(req.url);
    if (url.searchParams.has("export_csv")) {
      return NextResponse.json(
        { error: { code: "METHOD_NOT_ALLOWED", message: "Use POST /api/audit to export CSV to disk" } },
        { status: 405 },
      );
    }

    const rawLimit = Number(url.searchParams.get("limit") ?? "200");
    const limit = Number.isFinite(rawLimit) ? Math.min(10_000, Math.max(1, Math.trunc(rawLimit))) : 200;

    const args = [
      path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "audit_api.py"),
      "--limit",
      String(limit),
    ];
    const passthrough: Array<[string, string, boolean]> = [
      ["entity_type", "--entity-type", false],
      ["entity_id", "--entity-id", false],
      ["action", "--action", false],
      ["from", "--from", true],
      ["to", "--to", true],
    ];
    for (const [param, flag, isDate] of passthrough) {
      const raw = url.searchParams.get(param);
      if (raw !== null && raw.trim() !== "") {
        const safeVal = safeFilterParam(raw, isDate);
        if (!safeVal) {
          return NextResponse.json(
            { error: { code: "VALIDATION_ERROR", message: `Invalid ${param} filter parameter` } },
            { status: 400 },
          );
        }
        args.push(flag, safeVal);
      }
    }

    const { ok, code, stdout } = await runPython(args, 120_000);
    const lines = stdout.trim().split("\n");
    const last = lines[lines.length - 1] || "{}";
    let parsed: Record<string, unknown> = {};
    try {
      parsed = JSON.parse(last) as Record<string, unknown>;
    } catch {
      parsed = {};
    }
    if (!ok && parsed.status !== "ok") {
      return NextResponse.json(
        {
          error: { code: "INTERNAL_ERROR", message: `audit query failed (exit ${code})`, id: "AUDIT_GET_001" },
        },
        { status: 500 },
      );
    }
    return NextResponse.json(parsed);
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "AUDIT_GET_002" } },
      { status: 500 },
    );
  }
}

/**
 * POST /api/audit — state-changing CSV export under results/ or data/ (CSRF-safe).
 */
export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "audit_export", 10, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const body = (await req.json().catch(() => ({}))) as { export_csv?: string };
    const exportCsv = typeof body.export_csv === "string" ? body.export_csv.trim() : "";
    if (!exportCsv) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "export_csv is required" } },
        { status: 400 },
      );
    }
    const safeExportPath = sanitizePathUnderRoot(exportCsv, {
      subdirs: ["results", "data"],
      extensions: [".csv"],
    });
    if (!safeExportPath) {
      return NextResponse.json(
        { error: { code: "INVALID_PATH", message: "Invalid export_csv path: must be a .csv file under results/ or data/" } },
        { status: 400 },
      );
    }

    const args = [
      path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "audit_api.py"),
      "--export-csv",
      safeExportPath,
    ];
    const { ok, code, stdout } = await runPython(args, 120_000);
    const lines = stdout.trim().split("\n");
    const last = lines[lines.length - 1] || "{}";
    let parsed: Record<string, unknown> = {};
    try {
      parsed = JSON.parse(last) as Record<string, unknown>;
    } catch {
      parsed = {};
    }
    if (!ok && parsed.status !== "ok") {
      return NextResponse.json(
        {
          error: { code: "INTERNAL_ERROR", message: `audit export failed (exit ${code})`, id: "AUDIT_POST_001" },
        },
        { status: 500 },
      );
    }
    return NextResponse.json(parsed);
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "AUDIT_POST_002" } },
      { status: 500 },
    );
  }
}
