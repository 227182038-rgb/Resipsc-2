import { NextRequest, NextResponse } from "next/server";

import {
  SESSION_COOKIE_NAME,
  authenticateCredentials,
  createSessionToken,
  extractTokenFromRequest,
  getAuthenticatedUser,
  isAuthConfigured,
  revokeSessionToken,
} from "@/lib/auth";
import { checkRateLimit } from "@/lib/rate-limit";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

function isHttpsRequest(req: NextRequest): boolean {
  return (
    req.nextUrl.protocol === "https:" ||
    req.headers.get("x-forwarded-proto") === "https"
  );
}

export async function GET(req: NextRequest) {
  const user = await getAuthenticatedUser(req);
  return NextResponse.json({
    status: "ok",
    authenticated: Boolean(user?.authenticated),
    user: user ? { userId: user.userId, role: user.role } : null,
    accessCodeRequired: true,
    authConfigured: isAuthConfigured(),
  });
}

export async function POST(req: NextRequest) {
  const limited = checkRateLimit(req, "auth_session", 15, 60_000);
  if (limited) return limited;

  const body = (await req.json().catch(() => ({}))) as {
    userId?: string;
    role?: string;
    accessCode?: string;
  };

  const authCheck = authenticateCredentials(
    typeof body.userId === "string" ? body.userId : "",
    typeof body.role === "string" ? body.role : undefined,
    typeof body.accessCode === "string" ? body.accessCode : undefined,
  );

  if (!authCheck.ok) {
    return NextResponse.json(
      { error: { code: authCheck.code, message: authCheck.message } },
      { status: authCheck.status },
    );
  }

  let token: string;
  try {
    token = createSessionToken(authCheck.userId, authCheck.role);
  } catch {
    return NextResponse.json(
      { error: { code: "AUTH_NOT_CONFIGURED", message: "Authentication signing secret is not configured." } },
      { status: 503 },
    );
  }

  const res = NextResponse.json({
    status: "ok",
    authenticated: true,
    user: { userId: authCheck.userId, role: authCheck.role },
  });

  res.cookies.set(SESSION_COOKIE_NAME, token, {
    httpOnly: true,
    sameSite: "lax",
    path: "/",
    maxAge: 12 * 60 * 60,
    secure: process.env.NODE_ENV === "production" && isHttpsRequest(req),
  });

  return res;
}

export async function DELETE(req: NextRequest) {
  const token = extractTokenFromRequest(req);
  if (token) {
    revokeSessionToken(token);
  }

  const res = NextResponse.json({
    status: "ok",
    authenticated: false,
    user: null,
  });
  res.cookies.set(SESSION_COOKIE_NAME, "", {
    httpOnly: true,
    sameSite: "lax",
    path: "/",
    maxAge: 0,
    secure: process.env.NODE_ENV === "production" && isHttpsRequest(req),
  });
  return res;
}
