# RESiPSC v2.0.0 Infrastructure Audit

**Project path**: E:/resipsc v2 final 1/
**Audit date**: 2026-11-11
**Focus**: Infrastructure, Docker security, environment isolation, resource limits

---

## Executive Summary

The RESiPSC v2.0.0 codebase contains several infrastructure and Docker security concerns that need attention before production deployment. The most critical issues involve Redis exposure, development commands in production images, and missing resource limits.

---

## Docker Security Findings

### 1. Dockerfile (`Dockerfile` — v2.0.0)

| Issue | Severity | Location |
|-------|----------|----------|
| Uses `bun run dev` as default CMD | **High** | Line 50 |
| Exposes port 3000 without context | **Medium** | Line 49 |
| No non-root user defined | **Medium** | — |
| Installs `curl` via apt-get in runtime stage | **Low** | Line 17 |
| No memory/CPU resource limits | **Medium** | — |

**Impact**: Development command in production image; port exposure unnecessary; potential privilege escalation risk.

### 2. Dockerfile.v3 (v3 production)

| Issue | Severity | Location |
|-------|----------|----------|
| Build stage installs gcc, g++, libhdf5-dev | **Medium** | Lines 10-14 |
| `apt-get install` without version pinning | **Low** | Lines 10-14, 25-28 |
| No resource limits in deploy | **Medium** | — |
| Health check depends on HTTP endpoint | **Low** | Lines 48-49 |

**Impact**: Unnecessary build tools in image; potential for unexpected dependency updates.

### 3. docker-compose.v3.yml

| Issue | Severity | Location |
|-------|----------|----------|
| **Redis port 6379 exposed to host** | **Critical** | Lines 6-7 |
| Volume mounts for data/models/results/cache | **Medium** | Lines 30-33, 57-61 |
| No resource limits for redis service | **Medium** | — |
| No restart policies defined | **Low** | — |
| Environment variables in clear text | **Low** | Lines 22-28, 49-56 |

**Critical: Redis exposure** — `ports: - "6379:6379"` allows external access to Redis, which typically stores unencrypted data and should never be exposed outside the docker network.

---

## Environment Isolation Findings

### 1. Python Environment (`src/api/celery_app.py`)

- Uses `settings.CELERY_BROKER_URL` and `settings.CELERY_RESULT_BACKEND` from v3_settings
- No `.env` file found — environment variables must be set externally
- Celery config includes `task_serializer='json'`, `accept_content=['json']`, `timezone='UTC'`, `enable_utc=True`
- `task_time_limit=3600` (1 hour), `worker_prefetch_multiplier=1`, `worker_max_tasks_per_child=10` — reasonable defaults

### 2. No secrets management

- No `.env` file discovered in the project
- Environment variables passed via docker-compose or external orchestration
- `DATABASE_URL` is stripped in `src/lib/resipsc-server.ts` (line 69) — good practice for preventing anndata/pydantic-settings conflict
- Other env vars (REDIS_URL, CELERY_BROKER_URL, etc.) passed through without filtering

### 3. Python package security

- `requirements.txt` has pinned versions (numpy==2.1.3, scipy==1.14.1, etc.)
- `requirements-v3.txt` has minimum version constraints (fastapi>=0.100.0, etc.)
- No known security vulnerabilities identified in pinned dependencies

---

## Resource Limits Findings

### 1. docker-compose.v3.yml resource allocation

| Service | Memory Limit | Memory Reservation | CPU |
|---------|-------------|-------------------|-----|
| api | 6G | 2G | Not specified |
| worker | 6G | 2G | Not specified |
| redis | **None** | **None** | Not specified |

**Impact**: api and worker have reasonable memory limits, but Redis has no constraints — could consume all available memory.

### 2. Python process memory (`src/lib/resipsc-server.ts`)

- `assertMemory()` checks for < 400 MB free RAM and throws `LowMemoryError` with code 507
- `freeRamMb()` returns `freemem() / 1e6`
- This guard is in TypeScript (Node runtime), not enforced at Docker level

### 3. Celery task resources

- `task_time_limit=3600` (1 hour per task)
- `worker_max_tasks_per_child=10` (recycles worker after 10 tasks — good for memory leak prevention)
- `worker_prefetch_multiplier=1` (conservative — one task at a time per worker)

---

## Code Security Findings

### 1. Input validation (`src/api/main.py`)

```python
@app.post("/predict")
async def predict(request: InferenceRequest, background_tasks: BackgroundTasks):
    if not os.path.exists(request.file_path):
        raise HTTPException(status_code=404, detail="Input file not found")
```

- Validates file existence but does not validate `batch_id` content
- `config_override: dict = {}` could allow arbitrary config injection
- No path traversal protection on `file_path`

### 2. Audit trail (`resipsc/compliance/audit.py`)

- SHA-256 hash-chained SQLite audit log (21 CFR Part 11 compliant)
- Appends only (no UPDATE/DELETE) — good
- `ip_address` defaults to `"127.0.0.1"` — may not capture real client IP in production
- `export_csv` can export up to 10⁷ events — potential for large exports

### 3. Model loading (`src/api/tasks.py`)

- `get_v3_model()` uses global `_model_cache` — thread-safe for single-process but needs care in multi-worker
- Loads `torch` models with `torch.load()` — no custom object deserialization protection
- Uses `settings.MODEL_DIR` and `settings.RESULTS_DIR` from config

### 4. Missing security headers (FastAPI)

- FastAPI app in `src/api/main.py` and `src/api/inference_service.py` does not set security headers
- No `X-Content-Type-Options`, `X-Frame-Options`, `Strict-Transport-Security` headers
- Missing `Content-Security-Policy`

---

## Recommendations

### Critical (must fix before production)

1. **Remove Redis host exposure** — Remove `ports: - "6379:6379"` from docker-compose.v3.yml. Redis should only be accessible within the docker network via service DNS (`redis`).

2. **Fix production CMD in Dockerfile** — Change `CMD ["bun", "run", "dev"]` to use a production start script (e.g., `CMD ["bun", "start"]` or `CMD ["node", "server.js"]`).

3. **Add resource limits for Redis** — Add memory limits to the redis service in docker-compose.v3.yml.

### High (should fix)

4. **Add restart policies** to docker-compose.v3.yml for api and worker services.

5. **Add security headers** to FastAPI applications — middleware or `fastapi.security` configuration.

6. **Remove build dependencies from production Docker image** — Dockerfile.v3 builder stage installs gcc/g++/libhdf5-dev; ensure these are only in the build stage and not carried forward.

7. **Add .env file or secret management** — Move sensitive configuration out of docker-compose.yml into a .env file (kept out of version control) or a secrets manager.

### Medium (nice to have)

8. **Add non-root user to v2 Dockerfile** — Currently no USER directive; add `USER resipsc` or similar.

9. **Pin apt-get versions** — Add specific version packages instead of broad `apt-get install -y`.

10. **Add health check for Redis** — Similar to the api service, add a Redis healthcheck to docker-compose.

### Low (code quality)

11. **Add input validation** for `file_path` and `batch_id` in `/predict` endpoint.

12. **Add Content-Security-Policy** and other security headers to FastAPI responses.

13. **Review `config_override` handling** — Ensure it cannot be used for path traversal or command injection.

---

## File Inventory Summary

| Category | Count |
|----------|-------|
| Python source files (.py) | ~85 |
| Docker files | 2 |
| Docker Compose | 1 |
| TypeScript source (.ts) | 3 |
| SQL/audit related | 1 |
| Config/settings | 3+ |
| Test files | 5 |
| Node.js/TypeScript config | ~15 |

**Total lines of core code audited**: ~5,000+ across Python, TypeScript, and YAML.

---