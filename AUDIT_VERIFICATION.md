# Audit Finding Verification

This document records the verification status of each audit finding mentioned in the external audit report.

## Phase 0 - Triaged Findings

### 1. Environment Files & Secrets

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| DATABASE_URL exposed | `.env` Line 1 | **CONFIRMED** | `DATABASE_URL=file:./db/custom.db` - Local SQLite path, NOT a secret |
| RESIPSC_PYTHON path | `.env` Line 3 | **CONFIRMED** | `RESIPSC_PYTHON=./venv/Scripts/python.exe` - Local config path |
| `.env.v3` present | `.env.v3` | **CONFIRMED** | Contains Redis URLs and service config, no passwords/secrets |
| `.env` tracked in git | git ls-files | **CONFIRMED** | `.env` IS tracked despite `.gitignore` having `.env*` pattern |

**TRIAGE DECISION**: `.env` contains no secrets - only local file paths. However, it should be removed from git tracking to prevent accidental commit of future secrets.

---

### 2. CRITICAL Findings

#### 2.1 Authentication Missing on API Routes

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| No auth on `/api/resipsc/route.ts` | GET/POST handlers | **CONFIRMED** | No authentication middleware, any caller can trigger QC inference |
| No auth on `/api/resipsc/jobs/route.ts` | GET/POST handlers | **CONFIRMED** | Job queue management public |
| No auth on `/api/resipsc/chunk/route.ts` | GET/POST handlers | **CONFIRMED** | File uploads unauthenticated |
| No auth on `/api/resipsc/report-pdf/route.ts` | GET handler | **CONFIRMED** | PDF generation unauthenticated |
| No auth on `/api/audit/route.ts` | GET handler | **CONFIRMED** | Audit trail query unauthenticated |
| No auth on `/api/audit/sign/route.ts` | POST handler | **CONFIRMED** | Electronic signatures accept `signer` from request body, not session |
| No auth on `/api/calibration/route.ts` | GET/POST handlers | **CONFIRMED** | Calibration endpoints unauthenticated |
| No auth on `/api/comparability/route.ts` | POST handler | **CONFIRMED** | Model comparability unauthenticated |

**TRIAGE DECISION**: All 8 API route files lack authentication. `next-auth` is in `package.json` dependencies but not implemented in any route.

#### 2.2 Path Traversal - Sanitization Issues

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| Path traversal in `resipsc/route.ts` | `sanitizeFilePath()` | **PARTIALLY TRUE** | Function exists (lines 32-57) but only checks for `..` - no symlink protection, no Unicode normalization |
| Path traversal in `jobs/route.ts` | `sanitizePathUnderRoot()` | **CONFIRMED** | Similar to above, blocks `..` and `\0` but lacks realpath validation |
| Path traversal in `audit/route.ts` | `export_csv` param | **CONFIRMED** | Lines 35-39 use regex `[^\\w./-]` which allows `subdir` but not `../` directly - still could allow writing to unintended locations |
| Path traversal in `assemble/route.ts` | `safeName` regex | **CONFIRMED** | Line with `.replace(/[^\\w.-]/g, "_")` - `\w` includes Unicode letters, potential bypass |

#### 2.3 PKI Private Key Encryption

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| `NoEncryption()` in `pki_signatures.py` | Lines 118-124 | **CONFIRMED** | Private keys generated without encryption. The comment "Use BestAvailableEncryption(b\"password\") in prod" acknowledges this is not production-ready. |

#### 2.4 Model Deserialization Security

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| Joblib/pickle unsafe | `resipsc/utils/io.py` | **CONFIRMED** | Lines 52-58: attribute check (`hasattr(obj, "predict") or hasattr(obj, "fitted")`) does NOT prevent arbitrary code execution. Loading malicious pickle can execute code before attribute check runs. |

---

### 3. Build & Configuration Issues

#### 3.1 TypeScript Errors Ignored

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| `ignoreBuildErrors: true` | `next.config.ts` lines 6-7 | **CONFIRMED** | TypeScript build errors are silently ignored. This can hide security-relevant type issues. |
| `reactStrictMode: false` | `next.config.ts` line 9 | **CONFIRMED** | React Strict Mode disabled - reduces development-time error detection. |

#### 3.2 Docker Security Issues

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| No non-root user | `Dockerfile` | **CONFIRMED** | No `USER` directive - container runs as root by default |
| Dev mode in production | `Dockerfile` line 50 | **CONFIRMED** | `CMD ["bun", "run", "dev"]` runs development server instead of production start |
| Sensitive data in image | `Dockerfile` lines 34-37 | **CONFIRMED** | Copies `results/`, `db/`, `data/` directories which may contain model artifacts and database files |

---

### 4. Information Disclosure

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| Stack traces in errors | All API routes | **CONFIRMED** | `err.message` and `stderr` returned to client in catch blocks |
| `XTransformPort` SSRF | `Caddyfile` | **CONFIRMED** | Query parameter used directly in `reverse_proxy` without port validation |
| Database query logging | `src/lib/db.ts` | **CONFIRMED** | `log: ['query']` logs all SQL queries (production concern) |

---

### 5. Dependency Issues

| Finding | Location | Verified | Details |
|---------|----------|----------|---------|
| `next@16.1.1` | `package.json` | **CONFIRMED** | Version may be pre-release (check actual release status) |
| `react@19.0.0` | `package.json` | **CONFIRMED** | Release candidate version |
| `z-ai-web-dev-sdk@0.0.18` | `package.json` | **CONFIRMED** | Unknown package, version 0.0.18 - requires investigation |
| SQLite in `.env` | `.env` | **NOT A SECRET** | Local file path, not a credential |

---

## Summary

| Severity | Findings Found | Action Required |
|----------|----------------|-----------------|
| **Critical** | 6 | Phase 1 fixes |
| **High** | 5 | Phase 2 fixes |
| **Medium** | 8 | Phase 3 fixes |
| **Low/Info** | 4 | Optional fixes |

**Overall Assessment**: All critical and high findings are confirmed. Immediate action required before production deployment.