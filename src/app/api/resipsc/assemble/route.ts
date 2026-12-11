import { NextRequest, NextResponse } from "next/server";
import { spawn } from "child_process";
import { existsSync, mkdirSync, readdirSync, rmSync, statSync } from "fs";
import path from "path";
import { freemem } from "os";

import {
  ALLOWED_DATA_EXTENSIONS,
  PROJECT_ROOT,
  buildSubprocessEnv,
  parseLastJsonLine,
  pythonBin,
  sanitizeBatchId,
  sanitizeUploadedDataFilename,
} from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { acquireConcurrencySlot, checkRateLimit } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_ASSEMBLE_BYTES = 1024 * 1024 * 1024; // 1 GB
const MAX_CHUNKS = 512;
const RESERVED_UPLOAD_IDS = new Set(["assembled", "chunks"]);

/**
 * POST /api/resipsc/assemble — stitch sequential chunks + run QC.
 */
export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "resipsc_assemble", 10, 60_000);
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

    const body = (await req.json().catch(() => ({}))) as {
      uploadId?: string;
      fileName?: string;
      totalChunks?: number;
      batchId?: string;
    };
    const rawUploadId = (body.uploadId ?? "").trim();
    const uploadId = rawUploadId.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 64);
    if (!uploadId || uploadId.length < 4 || uploadId !== rawUploadId || RESERVED_UPLOAD_IDS.has(uploadId.toLowerCase())) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Valid uploadId is required" } },
        { status: 400 },
      );
    }

    const batchId = sanitizeBatchId(
      body.batchId,
      `ASSEMBLED-${uploadId.slice(0, 10).toUpperCase()}`,
    );
    if (!batchId) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Invalid batchId format" } },
        { status: 400 },
      );
    }

    const safeName = sanitizeUploadedDataFilename(body.fileName ?? "upload.h5ad");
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

    const sessionDir = path.join(
      /*turbopackIgnore: true*/ PROJECT_ROOT,
      "data",
      "uploads",
      uploadId,
    );
    if (!existsSync(/*turbopackIgnore: true*/ sessionDir)) {
      return NextResponse.json(
        { error: { code: "FILE_NOT_FOUND", message: "Upload session not found" } },
        { status: 404 },
      );
    }

    const parts = readdirSync(/*turbopackIgnore: true*/ sessionDir)
      .filter((f) => /^part_\d{6}\.bin$/.test(f))
      .sort();
    if (parts.length === 0 || parts.length > MAX_CHUNKS) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Invalid chunk count for this uploadId" } },
        { status: 400 },
      );
    }
    if (body.totalChunks && parts.length < body.totalChunks) {
      return NextResponse.json(
        {
          error: { code: "VALIDATION_ERROR", message: `incomplete upload: ${parts.length}/${body.totalChunks} chunks` },
        },
        { status: 400 },
      );
    }

    const totalBytes = parts.reduce(
      (s, f) => s + statSync(/*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ sessionDir, f)).size,
      0,
    );
    if (totalBytes === 0 || totalBytes > MAX_ASSEMBLE_BYTES) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Assembled file size is invalid or exceeds 1 GB limit" } },
        { status: 400 },
      );
    }

    const freeMbForQc = freemem() / 1e6;
    const neededMb = Math.max(400, (totalBytes / 1e6) * 0.8);
    if (freeMbForQc < neededMb) {
      return NextResponse.json(
        {
          error: {
            code: "INSUFFICIENT_MEMORY",
            message: `Insufficient RAM for QC of a ${(totalBytes / 1e6).toFixed(0)} MB file: ${Math.round(freeMbForQc)} MB free (need ${Math.round(neededMb)})`,
          },
        },
        { status: 507 },
      );
    }

    const outDir = path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "data", "uploads", "assembled");
    mkdirSync(/*turbopackIgnore: true*/ outDir, { recursive: true });
    const finalPath = path.join(/*turbopackIgnore: true*/ outDir, `${uploadId}_${safeName}`);

    if (existsSync(/*turbopackIgnore: true*/ finalPath)) {
      rmSync(/*turbopackIgnore: true*/ finalPath, { force: true });
    }

    const fsp = await import("fs/promises");
    let written = 0;
    try {
      for (const part of parts) {
        const buf = await fsp.readFile(path.join(/*turbopackIgnore: true*/ sessionDir, part));
        await fsp.appendFile(finalPath, buf);
        written += buf.length;
      }
    } catch {
      return NextResponse.json(
        { error: { code: "INTERNAL_ERROR", message: "Failed to assemble uploaded chunks", id: "ASSEMBLE_POST_001" } },
        { status: 500 },
      );
    }
    if (written !== totalBytes) {
      return NextResponse.json(
        { error: { code: "INTERNAL_ERROR", message: `size validation failed during stitch (${written} vs ${totalBytes} bytes)`, id: "ASSEMBLE_POST_002" } },
        { status: 500 },
      );
    }

    const args = [
      path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "qc_fast.py"),
      "--input",
      finalPath,
      "--batch-id",
      batchId,
      "--model",
      path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "results", "final_model.pkl"),
    ];

    const result = await new Promise<{ status: number; body: unknown }>((resolve) => {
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
      const timer = setTimeout(() => proc.kill("SIGKILL"), 420_000);
      proc.on("error", () => {
        clearTimeout(timer);
        resolve({ status: 500, body: { status: "error", message: "QC worker failed to start" } });
      });
      proc.on("close", (code) => {
        clearTimeout(timer);
        const parsed = parseLastJsonLine<Record<string, unknown>>(out);
        if (parsed && (parsed.status === "ok" || parsed.status === "error")) {
          resolve({
            status: parsed.status === "ok" ? 200 : 400,
            body: parsed,
          });
        } else {
          resolve({
            status: 500,
            body: {
              status: "error",
              message: `QC on assembled file failed (exit ${code})`,
              ...(process.env.NODE_ENV !== "production"
                ? { detail: errOut.split("\n").slice(-8).join("\n").slice(0, 1000) }
                : {}),
            },
          });
        }
      });
    });

    try {
      rmSync(/*turbopackIgnore: true*/ sessionDir, { recursive: true, force: true });
      if (result.status !== 200) {
        rmSync(/*turbopackIgnore: true*/ finalPath, { force: true });
      }
    } catch {
      /* best-effort */
    }

    return NextResponse.json(
      {
        ...(result.body as Record<string, unknown>),
        assembled_file: `data/uploads/assembled/${uploadId}_${safeName}`,
        assembled_bytes: totalBytes,
        chunks_stitched: parts.length,
      },
      { status: result.status },
    );
  } catch {
    return NextResponse.json(
      {
        error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "ASSEMBLE_POST_003" },
        hint: "If the upload contained a partial JSON body, the file may be corrupt — re-upload.",
      },
      { status: 500 },
    );
  } finally {
    releaseSlot();
  }
}
