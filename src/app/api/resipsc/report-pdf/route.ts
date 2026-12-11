import { NextRequest, NextResponse } from "next/server";
import { spawn } from "child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "fs";
import path from "path";
import { tmpdir } from "os";

import {
  PROJECT_ROOT,
  buildSubprocessEnv,
  pythonBin,
  sanitizePathUnderRoot,
} from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { acquireConcurrencySlot, checkRateLimit } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * GET /api/resipsc/report-pdf?path=<json-or-plain>
 */
export async function GET(req: NextRequest) {
  const limited = checkRateLimit(req, "resipsc_pdf", 20, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  const releaseSlot = acquireConcurrencySlot("pdf", 2);
  if (!releaseSlot) {
    return NextResponse.json(
      { error: { code: "BUSY", message: "PDF renderer busy. Try again shortly." } },
      { status: 429 },
    );
  }

  const tmpDir = mkdtempSync(path.join(tmpdir(), "resipsc-pdf-"));
  try {
    const url = new URL(req.url);
    const raw = url.searchParams.get("path") ?? "";

    let reportPath = raw;
    if (raw.startsWith("%22") || raw.startsWith('"') || raw.startsWith("%7B")) {
      try {
        const dec = decodeURIComponent(raw);
        const parsed = JSON.parse(dec) as unknown;
        if (typeof parsed === "string") reportPath = parsed;
      } catch {
        /* fall through with the raw value */
      }
    }
    if (!reportPath) {
      return NextResponse.json(
        { error: { code: "VALIDATION_ERROR", message: "path query parameter is required" } },
        { status: 400 },
      );
    }

    const abs = sanitizePathUnderRoot(reportPath, {
      subdirs: ["results"],
      extensions: [".json"],
    });
    if (!abs) {
      return NextResponse.json(
        { error: { code: "INVALID_PATH", message: "Invalid report path: must be a .json file under results/" } },
        { status: 400 },
      );
    }
    if (!existsSync(/*turbopackIgnore: true*/ abs)) {
      return NextResponse.json(
        { error: { code: "FILE_NOT_FOUND", message: "Report file not found" } },
        { status: 404 },
      );
    }

    const outPdf = path.join(/*turbopackIgnore: true*/ tmpDir, "report.pdf");
    const proc = await new Promise<{ code: number; stdout: string; stderr: string }>((resolve) => {
      const bin = pythonBin();
      const p = spawn(
        /*turbopackIgnore: true*/ bin,
        [
          path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "render_qc_pdf.py"),
          "--report",
          abs,
          "--out",
          outPdf,
        ],
        { cwd: PROJECT_ROOT, env: buildSubprocessEnv() },
      );
      let stdout = "";
      let stderr = "";
      p.stdout.on("data", (d: Buffer) => {
        stdout += d.toString();
      });
      p.stderr.on("data", (d: Buffer) => {
        stderr += d.toString();
      });
      const timer = setTimeout(() => p.kill("SIGKILL"), 120_000);
      p.on("error", (e) => {
        clearTimeout(timer);
        resolve({ code: -1, stdout, stderr: `${stderr}\n${e}` });
      });
      p.on("close", (code) => {
        clearTimeout(timer);
        resolve({ code: code ?? -1, stdout, stderr });
      });
    });

    if (proc.code !== 0 || !existsSync(/*turbopackIgnore: true*/ outPdf)) {
      return NextResponse.json(
        {
          error: { code: "INTERNAL_ERROR", message: "PDF rendering failed", id: "REPORT_PDF_GET_001" },
          ...(process.env.NODE_ENV !== "production"
            ? { detail: proc.stderr.split("\n").slice(-8).join("\n").slice(0, 1000) }
            : {}),
        },
        { status: 500 },
      );
    }

    const bytes = readFileSync(/*turbopackIgnore: true*/ outPdf);
    const batchHint = path.basename(abs).split("_")[0].replace(/[^a-zA-Z0-9_-]/g, "_") || "batch";
    return new NextResponse(new Uint8Array(bytes), {
      status: 200,
      headers: {
        "Content-Type": "application/pdf",
        "Content-Length": String(bytes.length),
        "Content-Disposition": `attachment; filename="resipsc_qc_report_${batchHint}.pdf"`,
        "Cache-Control": "no-store",
      },
    });
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "REPORT_PDF_GET_002" } },
      { status: 500 },
    );
  } finally {
    releaseSlot();
    try {
      rmSync(/*turbopackIgnore: true*/ tmpDir, { recursive: true, force: true });
    } catch {
      /* best effort */
    }
  }
}
