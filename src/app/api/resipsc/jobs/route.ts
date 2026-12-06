import { NextRequest, NextResponse } from "next/server";
import { spawn } from "child_process";
import { existsSync } from "fs";
import path from "path";

import {
  LowMemoryError,
  PROJECT_ROOT,
  assertMemory,
  parseLastJsonLine,
  pj,
  pythonBin,
  runPython,
  safeStr,
} from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";

function sanitizePathUnderRoot(rawPath: string): string | null {
  if (!rawPath || rawPath.includes("..") || rawPath.includes("\0")) return null;
  const abs = path.isAbsolute(rawPath) ? rawPath : pj(PROJECT_ROOT, rawPath);
  const rootNorm = path.normalize(PROJECT_ROOT);
  const absNorm = path.normalize(abs);
  if (!absNorm.startsWith(rootNorm + path.sep) && absNorm !== rootNorm) return null;
  return absNorm;
}

export async function GET(req: NextRequest) {
  // Authentication required
  const authResult = await requireRole(req, [ROLES.OPERATOR]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const limit = Math.min(100, Math.max(1, Number(req.nextUrl.searchParams.get("limit") || 25)));
    const res = await runPython(
      [pj(PROJECT_ROOT, "scripts", "qc_jobs.py"), "--list", "--limit", String(limit)],
      30_000,
    );
    const parsed = parseLastJsonLine<Record<string, unknown>>(res.stdout);
    if (res.ok && parsed) {
      return NextResponse.json(parsed, { status: 200 });
    }
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Failed to list QC jobs", id: "JOBS_GET_001" }, detail: res.stderr.slice(-500) },
      { status: 500 },
    );
  } catch (err) {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "JOBS_GET_002" }, message: err instanceof Error ? err.message : String(err) },
      { status: 500 },
    );
  }
}

export async function POST(req: NextRequest) {
  // Authentication required
  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    assertMemory();
    const body = (await req.json()) as Record<string, unknown>;
    const rawFilePath = safeStr(body?.file_path, 400).trim();
    if (!rawFilePath) {
      return NextResponse.json({ error: { code: "VALIDATION_ERROR", message: "file_path is required" } }, { status: 400 });
    }
    const absPath = sanitizePathUnderRoot(rawFilePath);
    if (!absPath || !existsSync(absPath)) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: `Invalid or missing file_path under project root: ${rawFilePath}` } },
        { status: 400 },
      );
    }

    const cleanBase = path.basename(absPath, path.extname(absPath)).replace(/[^a-zA-Z0-9_-]/g, "");
    const batchId = safeStr(body?.batch_id, 48).trim() || `${cleanBase.slice(0, 18).toUpperCase() || "BATCH"}`;
    const maxCells = Math.min(200_000, Math.max(100, Number(body?.max_cells || 100_000)));
    const chunkSize = Math.min(5_000, Math.max(200, Number(body?.chunk_size || 2_000)));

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
        { error: { code: "INTERNAL_ERROR", message: "Failed to enqueue QC job", id: "JOBS_POST_001" }, detail: enq.stderr.slice(-500) },
        { status: 500 },
      );
    }

    const jobId = parsed.job.job_id;
    const workerEnv: Record<string, string> = {
      PYTHONWARNINGS: "ignore",
      PYTHONUNBUFFERED: "1",
      OMP_NUM_THREADS: "4",
      MKL_NUM_THREADS: "4",
      OPENBLAS_NUM_THREADS: "4",
      HDF5_USE_FILE_LOCKING: "FALSE",
    };
    for (const [k, v] of Object.entries(process.env)) {
      if (k === "DATABASE_URL" || k === "DATABASE_URL_FILE") continue;
      if (typeof v === "string" && !(k in workerEnv)) workerEnv[k] = v;
    }

    const worker = spawn(
      pythonBin(),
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
        env: workerEnv as unknown as NodeJS.ProcessEnv,
      },
    );
    worker.unref();

    return NextResponse.json({ status: "ok", job: parsed.job }, { status: 202 });
  } catch (err) {
    if (err instanceof LowMemoryError) {
      return NextResponse.json({ error: { code: "INSUFFICIENT_MEMORY", message: err.message } }, { status: 507 });
    }
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "JOBS_POST_002" }, message: err instanceof Error ? err.message : String(err) },
      { status: 500 },
    );
  }
}
