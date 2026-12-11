import { NextRequest, NextResponse } from "next/server";
import { spawn } from "child_process";
import { existsSync } from "fs";
import path from "path";

import {
  ALLOWED_DATA_EXTENSIONS,
  LowMemoryError,
  PROJECT_ROOT,
  assertMemory,
  buildSubprocessEnv,
  parseLastJsonLine,
  pj,
  pythonBin,
  runPython,
  safeStr,
  sanitizeBatchId,
  sanitizePathUnderRoot,
} from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { checkRateLimit } from "@/lib/rate-limit";

function clampFiniteInt(raw: unknown, fallback: number, min: number, max: number): number {
  const num = Number(raw);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(num)));
}

export async function GET(req: NextRequest) {
  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const limit = clampFiniteInt(req.nextUrl.searchParams.get("limit") ?? 25, 25, 1, 100);
    const res = await runPython(
      [pj(PROJECT_ROOT, "scripts", "qc_jobs.py"), "--list", "--limit", String(limit)],
      30_000,
    );
    const parsed = parseLastJsonLine<Record<string, unknown>>(res.stdout);
    if (res.ok && parsed) {
      return NextResponse.json(parsed, { status: 200 });
    }
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Failed to list QC jobs", id: "JOBS_GET_001" } },
      { status: 500 },
    );
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "JOBS_GET_002" } },
      { status: 500 },
    );
  }
}

export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "resipsc_jobs", 15, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    assertMemory();
    const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
    const rawFilePath = safeStr(body?.file_path, 400).trim();
    if (!rawFilePath) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "file_path is required" } },
        { status: 400 },
      );
    }
    const absPath = sanitizePathUnderRoot(rawFilePath, {
      subdirs: ["data", "results"],
      extensions: [...ALLOWED_DATA_EXTENSIONS],
    });
    if (!absPath || !existsSync(/*turbopackIgnore: true*/ absPath)) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Invalid or missing supported file_path under data/ or results/" } },
        { status: 400 },
      );
    }

    const cleanBase = path.basename(absPath, path.extname(absPath)).replace(/[^a-zA-Z0-9_-]/g, "");
    const batchId = sanitizeBatchId(
      body?.batch_id,
      cleanBase.slice(0, 18).toUpperCase() || "BATCH",
    );
    if (!batchId) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Invalid batch_id format" } },
        { status: 400 },
      );
    }
    const maxCells = clampFiniteInt(body?.max_cells ?? 100_000, 100_000, 100, 200_000);
    const chunkSize = clampFiniteInt(body?.chunk_size ?? 2_000, 2_000, 200, 5_000);

    const enq = await runPython(
      [
        pj(PROJECT_ROOT, "scripts", "qc_jobs.py"),
        "--enqueue",
        "--input",
        absPath,
        "--batch-id",
        batchId,
      ],
      30_000,
    );
    const parsed = parseLastJsonLine<{ status: string; job?: { job_id: string } }>(enq.stdout);
    if (!enq.ok || !parsed?.job?.job_id) {
      return NextResponse.json(
        { error: { code: "INTERNAL_ERROR", message: "Failed to enqueue QC job", id: "JOBS_POST_001" } },
        { status: 500 },
      );
    }

    const jobId = parsed.job.job_id;
    const bin = pythonBin();
    const worker = spawn(
      /*turbopackIgnore: true*/ bin,
      [
        pj(PROJECT_ROOT, "scripts", "qc_jobs.py"),
        "--run-job",
        jobId,
        "--model",
        pj(PROJECT_ROOT, "results", "final_model.pkl"),
        "--max-cells",
        String(maxCells),
        "--chunk-size",
        String(chunkSize),
      ],
      {
        cwd: PROJECT_ROOT,
        detached: true,
        stdio: "ignore",
        windowsHide: true,
        env: buildSubprocessEnv(),
      },
    );
    worker.unref();

    return NextResponse.json({ status: "ok", job: parsed.job }, { status: 202 });
  } catch (err) {
    if (err instanceof LowMemoryError) {
      return NextResponse.json(
        { error: { code: "INSUFFICIENT_MEMORY", message: err.message } },
        { status: 507 },
      );
    }
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "JOBS_POST_002" } },
      { status: 500 },
    );
  }
}
