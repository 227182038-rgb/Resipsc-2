import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import { createHash, scryptSync } from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { pathToFileURL } from "node:url";
import { createJiti } from "jiti";
import { NextRequest } from "next/server.js";

const jiti = createJiti(pathToFileURL(path.join(process.cwd(), "tests/security/auth_and_routes.test.ts")).href, {
  alias: {
    "@": path.join(process.cwd(), "src"),
  },
});

const authMod = (await jiti.import("../../src/lib/auth.ts")) as typeof import("../../src/lib/auth");
const serverMod = (await jiti.import("../../src/lib/resipsc-server.ts")) as typeof import("../../src/lib/resipsc-server");
const sessionRoute = (await jiti.import("../../src/app/api/auth/session/route.ts")) as typeof import("../../src/app/api/auth/session/route");
const auditRoute = (await jiti.import("../../src/app/api/audit/route.ts")) as typeof import("../../src/app/api/audit/route");
const compRoute = (await jiti.import("../../src/app/api/comparability/route.ts")) as typeof import("../../src/app/api/comparability/route");

const TEST_FIXTURE_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "resipsc-auth-test-"));
const TEST_REVOCATION_FILE = path.join(TEST_FIXTURE_DIR, "revoked_sessions_test.json");
const ENV_KEYS = [
  "AUTH_SECRET",
  "JWT_SECRET",
  "NEXTAUTH_SECRET",
  "RESIPSC_ACCESS_CODE",
  "RESIPSC_OPERATOR_CODE",
  "RESIPSC_REVIEWER_CODE",
  "RESIPSC_ADMIN_CODE",
  "RESIPSC_USERS_JSON",
  "RESIPSC_REVOCATION_FILE",
  "DATABASE_URL",
] as const;

describe("Security Controls: Auth, RBAC, Path & Subprocess Hygiene", () => {
  const savedEnv: Record<string, string | undefined> = {};

  before(() => {
    for (const k of ENV_KEYS) savedEnv[k] = process.env[k];
    fs.mkdirSync(path.dirname(TEST_REVOCATION_FILE), { recursive: true });
    process.env.RESIPSC_REVOCATION_FILE = TEST_REVOCATION_FILE;
  });

  after(() => {
    for (const k of ENV_KEYS) {
      if (savedEnv[k] === undefined) delete process.env[k];
      else process.env[k] = savedEnv[k];
    }
    fs.rmSync(TEST_FIXTURE_DIR, { recursive: true, force: true });
  });

  it("fails closed when no server credentials are configured", async () => {
    delete process.env.RESIPSC_ACCESS_CODE;
    delete process.env.RESIPSC_OPERATOR_CODE;
    delete process.env.RESIPSC_REVIEWER_CODE;
    delete process.env.RESIPSC_ADMIN_CODE;
    delete process.env.RESIPSC_USERS_JSON;
    process.env.AUTH_SECRET = "test-signing-secret-32-chars-minimum-ok";

    const req = new NextRequest("http://localhost:3000/api/auth/session", {
      method: "POST",
      headers: { "content-type": "application/json", "x-forwarded-for": "10.0.0.1" },
      body: JSON.stringify({ userId: "attacker", role: "admin" }),
    });
    const res = await sessionRoute.POST(req);
    assert.equal(res.status, 503);
  });

  it("prevents privilege escalation when using operator/legacy RESIPSC_ACCESS_CODE", () => {
    process.env.RESIPSC_ACCESS_CODE = "op-only-secret";
    process.env.RESIPSC_ADMIN_CODE = "admin-only-secret";

    const escalated = authMod.authenticateCredentials("alice", "admin", "op-only-secret");
    assert.equal(escalated.ok, false);
    if (!escalated.ok) assert.equal(escalated.status, 403);

    const allowed = authMod.authenticateCredentials("alice", "operator", "op-only-secret");
    assert.equal(allowed.ok, true);
    if (allowed.ok) assert.equal(allowed.role, authMod.ROLES.OPERATOR);

    const adminOk = authMod.authenticateCredentials("bob", "admin", "admin-only-secret");
    assert.equal(adminOk.ok, true);
    if (adminOk.ok) assert.equal(adminOk.role, authMod.ROLES.ADMIN);
  });

  it("verifies per-user scrypt hashes and enforces user role ceiling", () => {
    const salt = "somesalt123";
    const derived = scryptSync("strong-pass-1", salt, 32).toString("hex");
    process.env.RESIPSC_USERS_JSON = JSON.stringify([
      { userId: "reviewer1", passwordHash: `scrypt$${salt}$${derived}`, role: "reviewer" },
    ]);
    delete process.env.RESIPSC_ACCESS_CODE;
    delete process.env.RESIPSC_ADMIN_CODE;

    const badEsc = authMod.authenticateCredentials("reviewer1", "admin", "strong-pass-1");
    assert.equal(badEsc.ok, false);
    if (!badEsc.ok) assert.equal(badEsc.status, 403);

    const ok = authMod.authenticateCredentials("reviewer1", undefined, "strong-pass-1");
    assert.equal(ok.ok, true);
    if (ok.ok) assert.equal(ok.role, authMod.ROLES.REVIEWER);

    const signCheck = authMod.verifySigningCredential("reviewer1", "strong-pass-1");
    assert.equal(signCheck.ok, false);
    delete process.env.RESIPSC_USERS_JSON;
  });

  it("revokes session tokens immediately on logout (DELETE /api/auth/session)", async () => {
    process.env.AUTH_SECRET = "test-signing-secret-32-chars-minimum-ok";
    const token = authMod.createSessionToken("qa-admin", authMod.ROLES.ADMIN);
    assert.ok(authMod.verifySessionToken(token));

    const delReq = new NextRequest("http://localhost:3000/api/auth/session", {
      method: "DELETE",
      headers: { Authorization: `Bearer ${token}` },
    });
    const delRes = await sessionRoute.DELETE(delReq);
    assert.equal(delRes.status, 200);
    assert.equal(authMod.verifySessionToken(token), null);

    const token2 = authMod.createSessionToken("qa-op", authMod.ROLES.OPERATOR);
    assert.equal(authMod.revokeSessionToken(token2), true);
    assert.equal(authMod.verifySessionToken(token2), null);
  });

  it("blocks state-changing export_csv on GET /api/audit and blocks uploads in POST /api/comparability", async () => {
    process.env.AUTH_SECRET = "test-signing-secret-32-chars-minimum-ok";
    const revToken = authMod.createSessionToken("qa-rev", authMod.ROLES.REVIEWER);

    const auditReq = new NextRequest("http://localhost:3000/api/audit?export_csv=results/evil.csv", {
      method: "GET",
      headers: { Authorization: `Bearer ${revToken}` },
    });
    const auditRes = await auditRoute.GET(auditReq);
    assert.equal(auditRes.status, 405);

    const compReq = new NextRequest("http://localhost:3000/api/comparability", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${revToken}`,
        "content-type": "application/json",
        "x-forwarded-for": "10.0.0.2",
      },
      body: JSON.stringify({ old: "data/uploads/evil.pkl" }),
    });
    const compRes = await compRoute.POST(compReq);
    assert.equal(compRes.status, 400);
  });

  it("sanitizes paths, upload filenames, batchIds, and subprocess env", () => {
    assert.equal(serverMod.sanitizePathUnderRoot("."), null);
    assert.equal(serverMod.sanitizePathUnderRoot("../etc/passwd"), null);
    assert.equal(serverMod.sanitizePathUnderRoot(".env", { subdirs: ["data", "results"] }), null);
    assert.equal(
      serverMod.sanitizePathUnderRoot("data/uploads/evil.pkl", { subdirs: ["results", "models"], extensions: [".pkl"] }),
      null,
    );

    assert.equal(serverMod.sanitizeUploadedDataFilename("evil.pkl"), null);
    assert.equal(serverMod.sanitizeUploadedDataFilename("shell.py"), null);
    assert.equal(serverMod.sanitizeUploadedDataFilename("../../sample.h5ad"), "sample.h5ad");

    assert.equal(serverMod.sanitizeBatchId("--no-cal"), null);
    assert.equal(serverMod.sanitizeBatchId("BATCH-001"), "BATCH-001");

    process.env.AUTH_SECRET = "super-secret-value";
    process.env.RESIPSC_ADMIN_CODE = "super-admin-code";
    process.env.DATABASE_URL = "file:./dev.db";
    const childEnv = serverMod.buildSubprocessEnv();
    assert.equal(childEnv.AUTH_SECRET, undefined);
    assert.equal(childEnv.RESIPSC_ADMIN_CODE, undefined);
    assert.equal(childEnv.DATABASE_URL, undefined);
    assert.equal(childEnv.HDF5_USE_FILE_LOCKING, "FALSE");

    assert.equal(createHash("sha256").update("a").digest("hex").length, 64);
  });
});
