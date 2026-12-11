import { NextRequest, NextResponse } from "next/server";
import { spawn } from "child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync, statSync } from "fs";
import path from "path";
import { freemem } from "os";

import {
  ALLOWED_DATA_EXTENSIONS,
  PROJECT_ROOT,
  buildSubprocessEnv,
  parseLastJsonLine,
  pythonBin,
  sanitizeBatchId,
  sanitizePathUnderRoot,
  sanitizeUploadedDataFilename,
} from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { acquireConcurrencySlot, checkRateLimit } from "@/lib/rate-limit";

function readJsonSafe(filePath: string): unknown {
  try {
    if (!existsSync(/*turbopackIgnore: true*/ filePath)) return null;
    return JSON.parse(readFileSync(/*turbopackIgnore: true*/ filePath, "utf-8"));
  } catch {
    return null;
  }
}

function modelStatus(): { ready: boolean; path: string; size_mb: number } {
  const rel = path.join("results", "final_model.pkl");
  const abs = path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, rel);
  if (!existsSync(/*turbopackIgnore: true*/ abs)) {
    return { ready: false, path: rel, size_mb: 0 };
  }
  try {
    const sizeMb = Math.round((statSync(/*turbopackIgnore: true*/ abs).size / (1024 * 1024)) * 100) / 100;
    return { ready: sizeMb > 0, path: rel, size_mb: sizeMb };
  } catch {
    return { ready: false, path: rel, size_mb: 0 };
  }
}

/** Spawn the QC python and parse its report. */
async function runQc(
  inputPath: string,
  batchId: string,
): Promise<{ status: number; body: unknown }> {
  const args = [
    path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "qc_fast.py"),
    "--input",
    inputPath,
    "--batch-id",
    batchId,
    "--model",
    path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "results", "final_model.pkl"),
  ];
  return await new Promise((resolve) => {
    const bin = pythonBin();
    const proc = spawn(/*turbopackIgnore: true*/ bin, args, {
      cwd: PROJECT_ROOT,
      env: buildSubprocessEnv(),
    });
    let out = "";
    let errOut = "";
    proc.stdout.on("data", (d: Buffer) => {
      out += d.toString();
    });
    proc.stderr.on("data", (d: Buffer) => {
      errOut += d.toString();
    });
    const timer = setTimeout(() => proc.kill("SIGKILL"), 300_000);
    proc.on("error", () => {
      clearTimeout(timer);
      resolve({ status: 500, body: { status: "error", message: "QC worker failed to start" } });
    });
    proc.on("close", (code) => {
      clearTimeout(timer);
      const parsed = parseLastJsonLine<Record<string, unknown>>(out);
      if (parsed && (parsed.status === "ok" || parsed.status === "error")) {
        if (parsed.status === "error") {
          resolve({ status: (parsed.exit_code as number) === 2 ? 507 : 400, body: parsed });
        } else {
          resolve({ status: 200, body: parsed });
        }
      } else {
        resolve({
          status: 500,
          body: {
            status: "error",
            message: `QC pipeline failed (exit ${code})`,
            ...(process.env.NODE_ENV !== "production"
              ? { detail: errOut.split("\n").slice(-8).join("\n").slice(0, 1000) }
              : {}),
          },
        });
      }
    });
  });
}

/** GET: benchmark results + model status for the dashboard. */
export async function GET(req: NextRequest) {
  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const R = (f: string) =>
      readJsonSafe(path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "results", f));

    const multisite = R("multisite_results.json");
    const spikein = R("spikein_results.json");
    const lineage = R("lineage_results.json");
    const gaps = R("gap_fix_summary.json");
    const card = R("model_card.json");

    let registry: Array<Record<string, unknown>> = [];
    try {
      const csv = readFileSync(
        /*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "results", "dataset_registry.csv"),
        "utf-8",
      );
      const lines = csv.trim().split("\n");
      const header = lines[0].split(",");
      registry = lines.slice(1).map((line) => {
        const cells = line.split(",");
        const row: Record<string, unknown> = {};
        header.forEach((h, i) => (row[h] = cells[i] ?? ""));
        return row;
      });
    } catch {
      registry = [];
    }

    const trainingCorpus = (card as Record<string, Record<string, unknown>> | null)
      ?.training_data_summary;

    return NextResponse.json({
      status: "ok",
      software: "resipsc v2.0.0",
      model: modelStatus(),
      benchmarks: { multisite, spikein, lineage, gap_summary: gaps },
      model_card: card,
      dataset_registry: registry,
      training: trainingCorpus ?? null,
    });
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "GET_001" } },
      { status: 500 },
    );
  }
}

/** POST: file-path QC (JSON) or direct upload QC (multipart, < 5 MB). */
export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "resipsc_qc", 20, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  const releaseSlot = acquireConcurrencySlot("qc", 2);
  if (!releaseSlot) {
    return NextResponse.json(
      { error: { code: "BUSY", message: "QC worker pool is busy. Try again shortly." } },
      { status: 429 },
    );
  }

  try {
    const freeMb = freemem() / 1e6;
    if (freeMb < 400) {
      return NextResponse.json(
        { error: { code: "INSUFFICIENT_MEMORY", message: `Insufficient RAM: ${Math.round(freeMb)} MB free (< 400 MB)` } },
        { status: 507 },
      );
    }

    const contentType = req.headers.get("content-type") ?? "";

    // ---- Method 1: JSON body with a server-side file path ---------------
    if (contentType.includes("application/json")) {
      const body = (await req.json().catch(() => ({}))) as {
        filePath?: string;
        batchId?: string;
      };
      const filePath = (body.filePath ?? "").trim();
      const batchId = sanitizeBatchId(body.batchId, "BATCH-000");

      if (!filePath || !batchId) {
        return NextResponse.json(
          { error: { code: "VALIDATION_ERROR", message: "Valid filePath and batchId are required" } },
          { status: 400 },
        );
      }

      const safePath = sanitizePathUnderRoot(filePath, {
        subdirs: ["data", "results"],
        extensions: [...ALLOWED_DATA_EXTENSIONS],
      });
      if (!safePath) {
        return NextResponse.json(
          { error: { code: "INVALID_PATH", message: "Invalid file path: must be a supported data file under data/ or results/" } },
          { status: 400 },
        );
      }

      if (!existsSync(/*turbopackIgnore: true*/ safePath)) {
        return NextResponse.json(
          { error: { code: "FILE_NOT_FOUND", message: "Input file not found" } },
          { status: 404 },
        );
      }
      const { status, body: out } = await runQc(safePath, batchId);
      return NextResponse.json(out, { status });
    }

    // ---- Method 2: direct multipart upload (< 5 MB) ----------------------
    if (contentType.includes("multipart/form-data")) {
      const form = await req.formData();
      const file = form.get("file");
      const batchId = sanitizeBatchId(form.get("batchId"), "BATCH-UPLOAD");
      if (!(file instanceof File) || !batchId) {
        return NextResponse.json(
          { error: { code: "VALIDATION_ERROR", message: "Valid file field and batchId are required" } },
          { status: 400 },
        );
      }
      const safeName = sanitizeUploadedDataFilename(file.name);
      if (!safeName) {
        return NextResponse.json(
          {
            error: {
              code: "VALIDATION_ERROR",
              message: `Unsupported file extension. Allowed: ${ALLOWED_DATA_EXTENSIONS.join(", ")}`,
            },
          },
          { status: 400 },
        );
      }
      if (file.size > 5 * 1024 * 1024) {
        return NextResponse.json(
          {
            error: {
              code: "PAYLOAD_TOO_LARGE",
              message: `File too large for direct upload (${(file.size / 1e6).toFixed(1)} MB > 5 MB). Use chunked upload.`,
            },
          },
          { status: 413 },
        );
      }
      const uploadDir = path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "data", "uploads");
      mkdirSync(/*turbopackIgnore: true*/ uploadDir, { recursive: true });
      const dest = path.join(/*turbopackIgnore: true*/ uploadDir, `direct_${Date.now()}_${safeName}`);
      const buf = Buffer.from(await file.arrayBuffer());
      writeFileSync(/*turbopackIgnore: true*/ dest, buf);
      const { status, body: out } = await runQc(dest, batchId);
      if (status !== 200) {
        try {
          rmSync(/*turbopackIgnore: true*/ dest, { force: true });
        } catch {
          /* ignore */
        }
      }
      return NextResponse.json(out, { status });
    }

    return NextResponse.json(
      { error: { code: "UNSUPPORTED_MEDIA_TYPE", message: "unsupported content type (use JSON or multipart)" } },
      { status: 400 },
    );
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "POST_001" } },
      { status: 500 },
    );
  } finally {
    releaseSlot();
  }
}
