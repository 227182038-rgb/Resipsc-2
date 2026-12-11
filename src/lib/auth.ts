/**
 * Authentication and Authorization helpers for RESiPSC API routes.
 *
 * Implements HMAC-SHA256 signed session tokens (via HttpOnly cookie or Bearer header)
 * with server-verified role-bound credentials, token revocation (jti), and RBAC
 * enforcement for 21 CFR Part 11 compliance.
 */

import {
  createHash,
  createHmac,
  randomBytes,
  scryptSync,
  timingSafeEqual,
} from "crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "fs";
import path from "path";
import { NextRequest, NextResponse } from "next/server";

import { PROJECT_ROOT } from "@/lib/resipsc-server";

export const ROLES = {
  OPERATOR: "operator",
  REVIEWER: "reviewer",
  ADMIN: "admin",
} as const;

export type Role = (typeof ROLES)[keyof typeof ROLES];

const ROLE_RANK: Record<Role, number> = {
  operator: 1,
  reviewer: 2,
  admin: 3,
};

export const SESSION_COOKIE_NAME = "resipsc_session";
const SESSION_TTL_SECONDS = 12 * 60 * 60; // 12 hours

interface SessionPayload {
  sub: string;
  role: Role;
  jti: string;
  iat: number;
  exp: number;
}

interface UserRecord {
  userId: string;
  passwordHash: string;
  role: Role;
}

export class AuthConfigurationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AuthConfigurationError";
  }
}

const g = globalThis as unknown as {
  __resipscRuntimeAuthSecret?: string;
  __resipscCompareKey?: Buffer;
  __resipscRevokedTokens?: Map<string, number>;
  __resipscRevokedLoaded?: boolean;
};

function getCompareKey(): Buffer {
  if (!g.__resipscCompareKey) {
    g.__resipscCompareKey = randomBytes(32);
  }
  return g.__resipscCompareKey;
}

function safeTimingEqual(a: string, b: string): boolean {
  const key = getCompareKey();
  const ha = createHmac("sha256", key).update(a, "utf-8").digest();
  const hb = createHmac("sha256", key).update(b, "utf-8").digest();
  return timingSafeEqual(ha, hb);
}

function getConfiguredAuthSecret(): string | null {
  const configured =
    process.env.AUTH_SECRET?.trim() ||
    process.env.JWT_SECRET?.trim() ||
    process.env.NEXTAUTH_SECRET?.trim();
  return configured && configured.length > 0 ? configured : null;
}

function getAuthSecret(): string {
  const configured = getConfiguredAuthSecret();
  if (configured) return configured;

  if (process.env.NODE_ENV === "production") {
    throw new AuthConfigurationError(
      "AUTH_SECRET (or JWT_SECRET / NEXTAUTH_SECRET) must be configured in production.",
    );
  }

  // Dev-only ephemeral secret kept in process memory (never stored on process.env).
  if (!g.__resipscRuntimeAuthSecret) {
    g.__resipscRuntimeAuthSecret = randomBytes(32).toString("hex");
  }
  return g.__resipscRuntimeAuthSecret;
}

function revocationFilePath(): string {
  const override = process.env.RESIPSC_REVOCATION_FILE?.trim();
  if (override) return override;
  return path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "db", "revoked_sessions.json");
}

function getRevokedMap(): Map<string, number> {
  const map = (g.__resipscRevokedTokens ??= new Map<string, number>());
  if (!g.__resipscRevokedLoaded) {
    g.__resipscRevokedLoaded = true;
    const file = revocationFilePath();
    try {
      if (existsSync(/*turbopackIgnore: true*/ file)) {
        const parsed = JSON.parse(readFileSync(/*turbopackIgnore: true*/ file, "utf-8")) as Record<
          string,
          unknown
        >;
        const now = Math.floor(Date.now() / 1000);
        for (const [jti, exp] of Object.entries(parsed)) {
          if (typeof exp === "number" && exp > now) {
            map.set(jti, exp);
          }
        }
      }
    } catch {
      /* start clean if file unreadable */
    }
  }
  return map;
}

function persistRevokedMap(map: Map<string, number>): void {
  const now = Math.floor(Date.now() / 1000);
  const pruned: Record<string, number> = {};
  for (const [jti, exp] of map.entries()) {
    if (exp > now) {
      pruned[jti] = exp;
    } else {
      map.delete(jti);
    }
  }
  const file = revocationFilePath();
  try {
    mkdirSync(/*turbopackIgnore: true*/ path.dirname(file), { recursive: true });
    const tmp = `${file}.tmp.${process.pid}`;
    writeFileSync(/*turbopackIgnore: true*/ tmp, JSON.stringify(pruned), "utf-8");
    renameSync(/*turbopackIgnore: true*/ tmp, /*turbopackIgnore: true*/ file);
  } catch {
    /* in-memory revocation still active for this server process */
  }
}

function isTokenRevoked(jti: string): boolean {
  const map = getRevokedMap();
  const exp = map.get(jti);
  if (exp === undefined) return false;
  const now = Math.floor(Date.now() / 1000);
  if (exp <= now) {
    map.delete(jti);
    return false;
  }
  return true;
}

function signPayload(payloadB64: string, secret: string): string {
  return createHmac("sha256", secret).update(payloadB64).digest("base64url");
}

export function isValidRole(role: string): role is Role {
  return (Object.values(ROLES) as string[]).includes(role);
}

export function sanitizeUserId(raw: string): string {
  return raw.trim().replace(/[^a-zA-Z0-9._@ -]/g, "").slice(0, 64);
}

function verifyPasswordHash(candidate: string, encoded: string): boolean {
  const parts = encoded.split("$");
  if (parts.length !== 3) return false;
  const [alg, salt, expectedHex] = parts;
  if (!salt || !expectedHex || !/^[0-9a-f]+$/i.test(expectedHex)) return false;

  if (alg === "scrypt") {
    try {
      const expected = Buffer.from(expectedHex, "hex");
      const derived = scryptSync(candidate, salt, expected.length);
      return timingSafeEqual(derived, expected);
    } catch {
      return false;
    }
  }

  if (alg === "sha256") {
    const actualHex = createHash("sha256").update(`${salt}${candidate}`, "utf-8").digest("hex");
    return safeTimingEqual(actualHex, expectedHex.toLowerCase());
  }

  return false;
}

function loadConfiguredUsers(): UserRecord[] {
  const raw = process.env.RESIPSC_USERS_JSON?.trim();
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw) as unknown;
    const records: UserRecord[] = [];
    if (Array.isArray(parsed)) {
      for (const item of parsed) {
        if (
          item &&
          typeof item === "object" &&
          typeof (item as Record<string, unknown>).userId === "string" &&
          typeof (item as Record<string, unknown>).passwordHash === "string" &&
          typeof (item as Record<string, unknown>).role === "string"
        ) {
          const r = String((item as Record<string, unknown>).role).trim().toLowerCase();
          if (isValidRole(r)) {
            records.push({
              userId: sanitizeUserId(String((item as Record<string, unknown>).userId)),
              passwordHash: String((item as Record<string, unknown>).passwordHash),
              role: r,
            });
          }
        }
      }
    } else if (parsed && typeof parsed === "object") {
      for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
        if (v && typeof v === "object") {
          const obj = v as Record<string, unknown>;
          const r = typeof obj.role === "string" ? obj.role.trim().toLowerCase() : "";
          if (typeof obj.passwordHash === "string" && isValidRole(r)) {
            records.push({
              userId: sanitizeUserId(k),
              passwordHash: obj.passwordHash,
              role: r,
            });
          }
        }
      }
    }
    return records.filter((u) => Boolean(u.userId));
  } catch {
    return [];
  }
}

function getConfiguredRoleCodes(): Array<{ role: Role; code: string }> {
  const entries: Array<{ role: Role; code: string }> = [];
  const adminCode = process.env.RESIPSC_ADMIN_CODE?.trim();
  const reviewerCode = process.env.RESIPSC_REVIEWER_CODE?.trim();
  const operatorCode = process.env.RESIPSC_OPERATOR_CODE?.trim();
  const legacyAccessCode = process.env.RESIPSC_ACCESS_CODE?.trim();

  if (adminCode) entries.push({ role: ROLES.ADMIN, code: adminCode });
  if (reviewerCode) entries.push({ role: ROLES.REVIEWER, code: reviewerCode });
  if (operatorCode) entries.push({ role: ROLES.OPERATOR, code: operatorCode });
  // Legacy RESIPSC_ACCESS_CODE grants operator privileges only (never reviewer/admin).
  if (legacyAccessCode) entries.push({ role: ROLES.OPERATOR, code: legacyAccessCode });

  return entries;
}

export function isAuthConfigured(): boolean {
  const hasSecret =
    process.env.NODE_ENV !== "production" || getConfiguredAuthSecret() !== null;
  const hasCredentials =
    loadConfiguredUsers().length > 0 || getConfiguredRoleCodes().length > 0;
  return hasSecret && hasCredentials;
}

export type AuthCheckResult =
  | { ok: true; userId: string; role: Role }
  | { ok: false; status: 400 | 401 | 403 | 503; code: string; message: string };

/**
 * Verify credentials fail-closed and bind role strictly to server-side secrets.
 */
export function authenticateCredentials(
  rawUserId: string,
  rawRequestedRole: string | undefined,
  rawCredential: string | undefined,
): AuthCheckResult {
  if (process.env.NODE_ENV === "production" && !getConfiguredAuthSecret()) {
    return {
      ok: false,
      status: 503,
      code: "AUTH_NOT_CONFIGURED",
      message: "Server authentication secret is not configured.",
    };
  }

  const users = loadConfiguredUsers();
  const roleCodes = getConfiguredRoleCodes();
  if (users.length === 0 && roleCodes.length === 0) {
    return {
      ok: false,
      status: 503,
      code: "AUTH_NOT_CONFIGURED",
      message: "Server authentication credentials are not configured.",
    };
  }

  const userId = sanitizeUserId(rawUserId);
  if (!userId) {
    return {
      ok: false,
      status: 400,
      code: "VALIDATION_ERROR",
      message: "Valid userId is required",
    };
  }

  let requestedRole: Role | undefined;
  if (rawRequestedRole !== undefined && rawRequestedRole !== "") {
    const normalized = rawRequestedRole.trim().toLowerCase();
    if (!isValidRole(normalized)) {
      return {
        ok: false,
        status: 400,
        code: "VALIDATION_ERROR",
        message: "Invalid role specified",
      };
    }
    requestedRole = normalized;
  }

  const credential = typeof rawCredential === "string" ? rawCredential : "";
  if (!credential) {
    return {
      ok: false,
      status: 401,
      code: "INVALID_CREDENTIALS",
      message: "Access credential is required",
    };
  }

  // 1. Check per-user configured directory if present
  if (users.length > 0) {
    const matchedUser = users.find((u) => safeTimingEqual(u.userId, userId));
    if (matchedUser && verifyPasswordHash(credential, matchedUser.passwordHash)) {
      if (requestedRole && ROLE_RANK[requestedRole] > ROLE_RANK[matchedUser.role]) {
        return {
          ok: false,
          status: 403,
          code: "FORBIDDEN",
          message: "Credential does not authorize the requested role",
        };
      }
      return {
        ok: true,
        userId: matchedUser.userId,
        role: requestedRole ?? matchedUser.role,
      };
    }
    if (roleCodes.length === 0) {
      return {
        ok: false,
        status: 401,
        code: "INVALID_CREDENTIALS",
        message: "Invalid userId or credential",
      };
    }
  }

  // 2. Check role-bound access codes (highest matching authorized role wins)
  let authorizedMaxRole: Role | null = null;
  for (const entry of roleCodes) {
    if (safeTimingEqual(credential, entry.code)) {
      if (!authorizedMaxRole || ROLE_RANK[entry.role] > ROLE_RANK[authorizedMaxRole]) {
        authorizedMaxRole = entry.role;
      }
    }
  }

  if (!authorizedMaxRole) {
    return {
      ok: false,
      status: 401,
      code: "INVALID_CREDENTIALS",
      message: "Invalid access credential",
    };
  }

  if (requestedRole && ROLE_RANK[requestedRole] > ROLE_RANK[authorizedMaxRole]) {
    return {
      ok: false,
      status: 403,
      code: "FORBIDDEN",
      message: "Credential does not authorize the requested role",
    };
  }

  return {
    ok: true,
    userId,
    role: requestedRole ?? authorizedMaxRole,
  };
}

/** Verify admin re-authentication credential for 21 CFR Part 11 electronic signatures. */
export function verifySigningCredential(userId: string, credential: string | undefined): AuthCheckResult {
  return authenticateCredentials(userId, ROLES.ADMIN, credential);
}

export function createSessionToken(userId: string, role: Role): string {
  const now = Math.floor(Date.now() / 1000);
  const payload: SessionPayload = {
    sub: sanitizeUserId(userId) || "operator",
    role,
    jti: randomBytes(16).toString("hex"),
    iat: now,
    exp: now + SESSION_TTL_SECONDS,
  };
  const payloadB64 = Buffer.from(JSON.stringify(payload), "utf-8").toString("base64url");
  const sig = signPayload(payloadB64, getAuthSecret());
  return `${payloadB64}.${sig}`;
}

export function verifySessionToken(
  token: string,
): { userId: string; role: Role; authenticated: boolean; jti: string; exp: number } | null {
  if (!token || typeof token !== "string") return null;
  const dotIdx = token.indexOf(".");
  if (dotIdx <= 0 || dotIdx === token.length - 1) return null;

  const payloadB64 = token.slice(0, dotIdx);
  const sig = token.slice(dotIdx + 1);
  if (!payloadB64 || !sig) return null;

  let secret: string;
  try {
    secret = getAuthSecret();
  } catch {
    return null;
  }

  const expectedSig = signPayload(payloadB64, secret);
  const sigBuf = Buffer.from(sig, "utf-8");
  const expBuf = Buffer.from(expectedSig, "utf-8");
  if (sigBuf.length !== expBuf.length || !timingSafeEqual(sigBuf, expBuf)) {
    return null;
  }

  try {
    const raw = Buffer.from(payloadB64, "base64url").toString("utf-8");
    const parsed = JSON.parse(raw) as Partial<SessionPayload>;
    if (
      !parsed ||
      typeof parsed.sub !== "string" ||
      typeof parsed.role !== "string" ||
      typeof parsed.jti !== "string" ||
      parsed.jti.length < 16
    ) {
      return null;
    }
    if (!isValidRole(parsed.role)) return null;
    const now = Math.floor(Date.now() / 1000);
    if (typeof parsed.exp !== "number" || parsed.exp <= now) return null;
    if (isTokenRevoked(parsed.jti)) return null;
    const userId = sanitizeUserId(parsed.sub);
    if (!userId) return null;
    return {
      userId,
      role: parsed.role,
      authenticated: true,
      jti: parsed.jti,
      exp: parsed.exp,
    };
  } catch {
    return null;
  }
}

export function revokeSessionToken(token: string): boolean {
  const verified = verifySessionToken(token);
  if (!verified) return false;
  const map = getRevokedMap();
  map.set(verified.jti, verified.exp);
  persistRevokedMap(map);
  return true;
}

export function extractTokenFromRequest(req: NextRequest): string | null {
  const authHeader = req.headers.get("Authorization")?.trim();
  if (authHeader && authHeader.toLowerCase().startsWith("bearer ")) {
    const bearerToken = authHeader.slice(7).trim();
    return bearerToken || null;
  }
  const cookieToken = req.cookies.get(SESSION_COOKIE_NAME)?.value;
  return cookieToken || null;
}

/**
 * Extract authenticated user from a signed Bearer token or signed HttpOnly session cookie.
 */
export async function getAuthenticatedUser(
  req: NextRequest,
): Promise<{ userId: string; role: Role; authenticated: boolean } | null> {
  const authHeader = req.headers.get("Authorization")?.trim();
  if (authHeader && authHeader.toLowerCase().startsWith("bearer ")) {
    const bearerToken = authHeader.slice(7).trim();
    const verified = verifySessionToken(bearerToken);
    return verified
      ? { userId: verified.userId, role: verified.role, authenticated: true }
      : null;
  }

  const cookieToken = req.cookies.get(SESSION_COOKIE_NAME)?.value;
  if (cookieToken) {
    const verified = verifySessionToken(cookieToken);
    return verified
      ? { userId: verified.userId, role: verified.role, authenticated: true }
      : null;
  }

  return null;
}

/**
 * Middleware that enforces role-based access.
 * Returns 401 if not authenticated, 403 if role insufficient.
 */
export async function requireRole(
  req: NextRequest,
  requiredRoles: Role[],
): Promise<{ userId: string; role: Role } | NextResponse> {
  const user = await getAuthenticatedUser(req);

  if (!user || !user.authenticated) {
    return NextResponse.json(
      { error: { code: "UNAUTHENTICATED", message: "Authentication required" } },
      { status: 401 },
    );
  }

  if (!requiredRoles.includes(user.role)) {
    return NextResponse.json(
      { error: { code: "FORBIDDEN", message: "Insufficient permissions for role: " + user.role } },
      { status: 403 },
    );
  }

  return user;
}

/** Extract user ID from authenticated request, returning error response if not authenticated. */
export async function requireAuth(req: NextRequest): Promise<string | NextResponse> {
  const result = await requireRole(req, Object.values(ROLES));
  if (result instanceof NextResponse) return result;
  return result.userId;
}

/** Generate a consistent auth error response. */
export function authErrorResponse(error: string, status: number): NextResponse {
  return NextResponse.json(
    { error: { code: "AUTH_ERROR", message: error } },
    { status },
  );
}
