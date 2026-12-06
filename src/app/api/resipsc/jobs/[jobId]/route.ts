import { NextRequest, NextResponse } from "next/server";

import { PROJECT_ROOT, parseLastJsonLine, pj, runPython } from "@/lib/resipsc-server";
import { requireRole, ROLES } from "@/lib/auth";

export async function GET(
  req: NextRequest,
  context: { params: Promise<{ jobId: string }> },
) {
  // Authentication required
  const authResult = await requireRole(req, [ROLES.OPERATOR, ROLES.REVIEWER, ROLES.ADMIN]);
  if (authResult instanceof NextResponse) return authResult;

  try {
    const { jobId } = await context.params;
    if (!/^job_[a-zA-Z0-9_-]{4,64}$/.test(jobId || "")) {
      return NextResponse.json({ error: { code: "VALIDATION_ERROR", message: "Invalid jobId" } }, { status: 400 });
    }
    const res = await runPython(
      [pj(PROJECT_ROOT, "scripts", "qc_jobs.py"), "--status", jobId],
      30_000,
    );
    const parsed = parseLastJsonLine<Record<string, unknown>>(res.stdout);
    if (res.ok && parsed?.status === "ok") {
      return NextResponse.json(parsed, { status: 200 });
    }
    return NextResponse.json(
      { error: { code: "NOT_FOUND", message: String(parsed?.message || "Job not found"), id: "JOBS_STATUS_001" } },
      { status: 404 },
    );
  } catch (err) {
    return NextResponse.json(
      { error: { code: "INTERNAL_ERROR", message: err instanceof Error ? err.message : String(err), id: "JOBS_STATUS_002" } },
      { status: 500 },
    );
  }
}
