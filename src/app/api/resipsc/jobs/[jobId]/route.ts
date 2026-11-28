import { NextRequest, NextResponse } from "next/server";

import { PROJECT_ROOT, parseLastJsonLine, pj, runPython } from "@/lib/resipsc-server";

export async function GET(
  _req: NextRequest,
  context: { params: Promise<{ jobId: string }> },
) {
  try {
    const { jobId } = await context.params;
    if (!/^job_[a-zA-Z0-9_-]{4,64}$/.test(jobId || "")) {
      return NextResponse.json({ status: "error", message: "Invalid jobId" }, { status: 400 });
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
      { status: "error", message: String(parsed?.message || "Job not found") },
      { status: 404 },
    );
  } catch (err) {
    return NextResponse.json(
      { status: "error", message: err instanceof Error ? err.message : String(err) },
      { status: 500 },
    );
  }
}
