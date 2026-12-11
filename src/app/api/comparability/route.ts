import { NextRequest, NextResponse } from "next/server";
import { existsSync } from "fs";
import path from "path";

import { PROJECT_ROOT, runPython, sanitizePathUnderRoot } from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";
import { acquireConcurrencySlot, checkRateLimit } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/**
 * POST /api/comparability — ICH Q5E comparability between two model versions.
 */
export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "comparability", 5, 60_000);
  if (limited) return limited;

  const authResult = await requireRole(req, [ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  const releaseSlot = acquireConcurrencySlot("comparability", 1);
  if (!releaseSlot) {
    return NextResponse.json(
      { error: { code: "BUSY", message: "A comparability study is already running. Try again shortly." } },
      { status: 429 },
    );
  }

  try {
    const body = (await req.json().catch(() => ({}))) as {
      old?: string;
      new?: string;
      trainCandidate?: boolean;
    };
    const args = [
      path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "scripts", "comparability_api.py"),
    ];
    if (body.old) {
      const abs = sanitizePathUnderRoot(body.old, {
        subdirs: ["results", "models"],
        extensions: [".pkl", ".joblib"],
      });
      if (!abs || !existsSync(/*turbopackIgnore: true*/ abs)) {
        return NextResponse.json(
          { error: { code: "VALIDATION_ERROR", message: "Invalid or missing old model path under results/ or models/" } },
          { status: 400 },
        );
      }
      args.push("--old", abs);
    }
    if (body.new) {
      const abs = sanitizePathUnderRoot(body.new, {
        subdirs: ["results", "models"],
        extensions: [".pkl", ".joblib"],
      });
      if (!abs || !existsSync(/*turbopackIgnore: true*/ abs)) {
        return NextResponse.json(
          { error: { code: "VALIDATION_ERROR", message: "Invalid or missing new model path under results/ or models/" } },
          { status: 400 },
        );
      }
      args.push("--new", abs);
    }
    if (body.trainCandidate !== false) {
      args.push("--train-candidate");
    }

    const { ok, code, stdout } = await runPython(args, 420_000);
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
          error: { code: "INTERNAL_ERROR", message: (parsed.message as string) ?? `comparability failed (exit ${code})`, id: "COMPARABILITY_POST_001" },
        },
        { status: 500 },
      );
    }
    return NextResponse.json(parsed);
  } catch {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: "Internal server error", id: "COMPARABILITY_POST_002" } },
      { status: 500 },
    );
  } finally {
    releaseSlot();
  }
}
