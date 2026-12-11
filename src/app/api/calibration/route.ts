import { NextRequest, NextResponse } from "next/server";
import { existsSync } from "fs";
import path from "path";

import {
  ALLOWED_DATA_EXTENSIONS,
  PROJECT_ROOT,
  runPython,
  sanitizeBatchId,
  sanitizePathUnderRoot,
} from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { acquireConcurrencySlot, checkRateLimit } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * GET /api/calibration — drift monitoring status (KL/JS/Wasserstein/KS).
 * POST /api/calibration { filePath, batchId } — run a drift check on a file.
 */
export async function GET(req: NextRequest) {
  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  const { ok, code, stdout } = await runPython(
    [path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "calibration_api.py"), "--status"],
    120_000,
  );
  if (!ok) {
    return NextResponse.json(
      {
        error: { code: "INTERNAL_ERROR", message: `calibration status failed (exit ${code})`, id: "CALIB_GET_001" },
      },
      { status: 500 },
    );
  }
  const lines = stdout.trim().split("\n");
  const last = lines[lines.length - 1] || "{}";
  try {
    const parsed = JSON.parse(last) as unknown;
    return NextResponse.json(parsed);
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "bad calibration payload", id: "CALIB_GET_002" } },
      { status: 500 },
    );
  }
}

export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "calibration", 10, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  const releaseSlot = acquireConcurrencySlot("calibration", 2);
  if (!releaseSlot) {
    return NextResponse.json(
      { error: { code: "BUSY", message: "Calibration worker busy. Try again shortly." } },
      { status: 429 },
    );
  }

  try {
    const body = (await req.json().catch(() => ({}))) as {
      filePath?: string;
      batchId?: string;
    };
    const filePath = (body.filePath ?? "").trim();
    const batchId = sanitizeBatchId(body.batchId, "CALIB-CHECK");
    if (!filePath || !batchId) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Valid filePath and batchId are required" } },
        { status: 400 },
      );
    }

    const abs = sanitizePathUnderRoot(filePath, {
      subdirs: ["data", "results"],
      extensions: [...ALLOWED_DATA_EXTENSIONS],
    });
    if (!abs) {
      return NextResponse.json(
        { error: { code: "INVALID_PATH", message: "Invalid file path: must be a supported data file under data/ or results/" } },
        { status: 400 },
      );
    }
    if (!existsSync(/*turbopackIgnore: true*/ abs)) {
      return NextResponse.json(
        { error: { code: "FILE_NOT_FOUND", message: "Target file not found" } },
        { status: 404 },
      );
    }

    const { ok, stdout } = await runPython(
      [
        path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "calibration_api.py"),
        "--check",
        abs,
        "--batch-id",
        batchId,
      ],
      240_000,
    );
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
          error: { code: "INTERNAL_ERROR", message: (parsed.message as string) ?? "calibration check failed", id: "CALIB_POST_001" },
        },
        { status: 500 },
      );
    }
    return NextResponse.json(parsed);
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "CALIB_POST_002" } },
      { status: 500 },
    );
  } finally {
    releaseSlot();
  }
}
