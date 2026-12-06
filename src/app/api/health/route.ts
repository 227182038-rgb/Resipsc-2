import { NextRequest, NextResponse } from "next/server";

/**
 * Health check endpoint for container orchestration
 * Returns 200 OK if the service is running
 */
export async function GET(req: NextRequest) {
  return NextResponse.json({
    status: "ok",
    timestamp: new Date().toISOString(),
    service: "resipsc-v2.0.0",
  });
}

export async function HEAD(req: NextRequest) {
  return new NextResponse(null, { status: 200 });
}