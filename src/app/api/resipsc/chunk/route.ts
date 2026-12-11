import { NextRequest, NextResponse } from "next/server";
import { mkdirSync, readdirSync, rmSync, statSync, writeFileSync, existsSync } from "fs";
import path from "path";

import { PROJECT_ROOT, sanitizeUploadedDataFilename } from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { checkRateLimit } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_CHUNKS = 512;
const MAX_CHUNK_BYTES = 16 * 1024 * 1024;
const MAX_SESSION_BYTES = 1024 * 1024 * 1024; // 1 GB
const MAX_ACTIVE_SESSIONS = 25;
const RESERVED_UPLOAD_IDS = new Set(["assembled", "chunks"]);

const UPLOAD_ROOT = () =>
  path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "data", "uploads");

/**
 * POST /api/resipsc/chunk — receive ONE chunk of a file with bounds and extension checks.
 */
export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "resipsc_chunk", 240, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const url = new URL(req.url);
    const rawUploadId = (url.searchParams.get("uploadId") ?? "").trim();
    const uploadId = rawUploadId.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 64);
    const index = Number(url.searchParams.get("index") ?? "-1");
    const totalChunks = Number(url.searchParams.get("totalChunks") ?? "0");
    const rawFileName = url.searchParams.get("fileName");

    if (
      !uploadId ||
      uploadId.length < 4 ||
      uploadId !== rawUploadId ||
      RESERVED_UPLOAD_IDS.has(uploadId.toLowerCase()) ||
      !Number.isInteger(index) ||
      index < 0 ||
      !Number.isInteger(totalChunks) ||
      totalChunks < 1 ||
      totalChunks > MAX_CHUNKS ||
      index >= totalChunks
    ) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Invalid uploadId, index, or totalChunks query parameter" } },
        { status: 400 },
      );
    }

    if (rawFileName && !sanitizeUploadedDataFilename(rawFileName)) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "Unsupported file extension" } },
        { status: 400 },
      );
    }

    const uploadRoot = UPLOAD_ROOT();
    mkdirSync(/*turbopackIgnore: true*/ uploadRoot, { recursive: true });

    // Stale session cleanup: remove upload session dirs untouched for 2 hours
    try {
      const now = Date.now();
      for (const entry of readdirSync(/*turbopackIgnore: true*/ uploadRoot)) {
        const d = path.join(/*turbopackIgnore: true*/ uploadRoot, entry);
        try {
          const st = statSync(/*turbopackIgnore: true*/ d);
          if (st.isDirectory() && now - st.mtimeMs > 2 * 3600 * 1000) {
            rmSync(/*turbopackIgnore: true*/ d, { recursive: true, force: true });
          }
        } catch {
          /* ignore */
        }
      }
    } catch {
      /* ignore */
    }

    const sessionDir = path.join(/*turbopackIgnore: true*/ uploadRoot, uploadId);
    if (!existsSync(/*turbopackIgnore: true*/ sessionDir)) {
      const activeCount = readdirSync(/*turbopackIgnore: true*/ uploadRoot).filter((entry) => {
        if (RESERVED_UPLOAD_IDS.has(entry.toLowerCase())) return false;
        try {
          return statSync(/*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ uploadRoot, entry)).isDirectory();
        } catch {
          return false;
        }
      }).length;
      if (activeCount >= MAX_ACTIVE_SESSIONS) {
        return NextResponse.json(
          { error: { code: "TOO_MANY_SESSIONS", message: "Too many concurrent upload sessions active" } },
          { status: 429 },
        );
      }
    }

    const buf = Buffer.from(await req.arrayBuffer());
    if (buf.length === 0) {
      return NextResponse.json({ error: { code: "VALIDATION_ERROR", message: "empty chunk" } }, { status: 400 });
    }
    if (buf.length > MAX_CHUNK_BYTES) {
      return NextResponse.json(
        { error: { code: "PAYLOAD_TOO_LARGE", message: `chunk too large (${buf.length} bytes > 16 MB)` } },
        { status: 413 },
      );
    }

    mkdirSync(/*turbopackIgnore: true*/ sessionDir, { recursive: true });

    const currentBytes = readdirSync(/*turbopackIgnore: true*/ sessionDir)
      .filter((f) => /^part_\d{6}\.bin$/.test(f))
      .reduce((s, f) => s + statSync(/*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ sessionDir, f)).size, 0);
    if (currentBytes + buf.length > MAX_SESSION_BYTES) {
      return NextResponse.json(
        { error: { code: "PAYLOAD_TOO_LARGE", message: "Upload session exceeds 1 GB quota" } },
        { status: 413 },
      );
    }

    const partPath = path.join(/*turbopackIgnore: true*/ sessionDir, `part_${String(index).padStart(6, "0")}.bin`);
    writeFileSync(/*turbopackIgnore: true*/ partPath, buf);

    let received = 0;
    try {
      received = readdirSync(/*turbopackIgnore: true*/ sessionDir).filter((f) => f.endsWith(".bin")).length;
    } catch {
      received = 1;
    }

    return NextResponse.json({
      status: "ok",
      uploadId,
      index,
      bytes: buf.length,
      received_chunks: received,
      total_chunks: totalChunks,
      part_path: `data/uploads/${uploadId}/part_${String(index).padStart(6, "0")}.bin`,
    });
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "CHUNK_POST_001" } },
      { status: 500 },
    );
  }
}

/** GET: list incomplete upload sessions (admin monitoring). */
export async function GET(req: NextRequest) {
  const authResult = await requireRole(req, [ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const root = UPLOAD_ROOT();
    if (!existsSync(/*turbopackIgnore: true*/ root)) {
      return NextResponse.json({ status: "ok", sessions: [] });
    }
    const sessions = readdirSync(/*turbopackIgnore: true*/ root)
      .filter((d) => !RESERVED_UPLOAD_IDS.has(d.toLowerCase()) && statSync(/*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ root, d)).isDirectory())
      .map((d) => {
        const dir = path.join(/*turbopackIgnore: true*/ root, d);
        const parts = readdirSync(/*turbopackIgnore: true*/ dir).filter((f) => f.endsWith(".bin"));
        const bytes = parts.reduce(
          (s, f) => s + statSync(/*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ dir, f)).size,
          0,
        );
        return { uploadId: d, parts: parts.length, bytes, modified: statSync(/*turbopackIgnore: true*/ dir).mtime.toISOString() };
      });
    return NextResponse.json({ status: "ok", sessions });
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "CHUNK_GET_001" } },
      { status: 500 },
    );
  }
}
