/** Authentication and Authorization helpers for RESiPSC API routes.
 *
 * Implements role-based access control for 21 CFR Part 11 compliance.
 * Roles: operator, reviewer, admin
 */

import { NextRequest, NextResponse } from "next/server";

// Role constants
export const ROLES = {
  OPERATOR: "operator",
  REVIEWER: "reviewer",
  ADMIN: "admin",
} as const;

export type Role = (typeof ROLES)[keyof typeof ROLES];

// Default role for unauthenticated access
const DEFAULT_ROLE = ROLES.OPERATOR;

/** Middleware that enforces role-based access.
 * Returns 401 if not authenticated, 403 if role insufficient.
 *
 * @param req - The Next.js request
 * @param requiredRoles - Array of roles allowed to access
 * @returns User info if authorized, or NextResponse with error if not
 */
export async function requireRole(
  req: NextRequest,
  requiredRoles: Role[]
): Promise<{ userId: string; role: Role } | NextResponse> {
  const user = await getAuthenticatedUser(req);

  if (!user || !user.authenticated) {
    return NextResponse.json(
      { error: { code: "UNAUTHENTICATED", message: "Authentication required" } },
      { status: 401 }
    );
  }

  if (!requiredRoles.includes(user.role)) {
    return NextResponse.json(
      { error: { code: "FORBIDDEN", message: "Insufficient permissions" } },
      { status: 403 }
    );
  }

  return user;
}

/** Extract authenticated user from request headers.
 *
 * For initial rollout: reads from X-User-Id and X-User-Role headers.
 * In production, this will validate JWT/session tokens via NextAuth.js.
 *
 * @param req - The Next.js request
 * @returns User info or null if not authenticated
 */
export async function getAuthenticatedUser(
  req: NextRequest
): Promise<{ userId: string; role: Role; authenticated: boolean } | null> {
  const authHeader = req.headers.get("Authorization");
  const userId = req.headers.get("X-User-Id") || "anonymous";
  const roleHeader = req.headers.get("X-User-Role") || DEFAULT_ROLE;

  // Validate role is legitimate
  const validRoles = Object.values(ROLES);
  const role = validRoles.includes(roleHeader as Role) ? (roleHeader as Role) : DEFAULT_ROLE;

  // If no auth header, reject (default deny - authentication required)
  if (!authHeader || authHeader === "Bearer none") {
    return null;
  }

  return {
    userId,
    role,
    authenticated: true,
  };
}

/** Extract user ID from authenticated request, returning error response if not authenticated.
 * This is a convenience wrapper that combines requireRole extraction.
 */
export function requireAuth(req: NextRequest): Promise<string | NextResponse> {
  return requireRole(req, Object.values(ROLES)).then(result => {
    if (result instanceof NextResponse) {
      return result;
    }
    return result.userId;
  });
}

/** Generate a secure error response with consistent format */
export function authErrorResponse(error: string, status: number): NextResponse {
  return NextResponse.json(
    { error: { code: "AUTH_ERROR", message: error } },
    { status }
  );
}