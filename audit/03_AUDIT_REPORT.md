# RESiPSC (`resipsc`) — Full Security, Quality & Scientific Audit Report

- **Repository**: `e:\resipsc v2 final 1` (`main` @ `7aec5bfd`, `2026-11-28`)
- **Audit Mode**: Strict read-only inspection + isolated temp/in-memory execution & reproduction.
- **Rules**: Facts (`IS`), Findings (`WRONG`), and Fixes (`DO`) are separated. Every claim cites verified `path:lines` or directly observed command output. Speculation/deduction is marked `[INFERRED]`; unexecuted paths are marked `[UNVERIFIED]`.

---

## PART I — Phase 3 Execution Results & Onboarding Friction

### Executed Checks (Observed Output Summary)

1. **Python Unit/Integration Suite (`.\venv\Scripts\python.exe -B -m unittest tests/test_v3_suite.py -v`)**: **PASS (`8/8 OK`, `14.900s`)**
   ```text
   test_config_v3_defaults ... ok
   test_cpu_limits_and_ram_telemetry ... ok
   test_biogate_preserves_psc_and_damps_terminal_somatic ... ok
   test_master_gene_panel_is_60_unique ... ok
   test_sparse_normalization_stays_sparse_and_keeps_panel ... ok
   test_adaptive_threshold_classifier_boundaries ... ok
   test_evt_tail_calibrator ... ok
   test_end_to_end_streaming_h5ad_zarr_jobs_audit ... ok
   Ran 8 tests in 14.900s — OK
   ```
   *(Note: `test_end_to_end_streaming_h5ad_zarr_jobs_audit` writes only inside `tempfile.TemporaryDirectory()` and passes `record_calibration=False`.)*

2. **Python AST Compilation (`ast.parse` across 95 non-excluded `.py` files)**: **FAIL (3 syntax-broken files)**
   - `./src/migration.py:16`: `unexpected character after line continuation character` (`spec = importlib.util.spec_from_file_location(\"config\", v2_config_path)`)
   - `./src/api/inference_service.py:12`: `unexpected character after line continuation character` (`title=\"Resipsc V3 Inference Service\",`)
   - `./src/api/tasks.py:30`: `unexpected character after line continuation character` (`device\]}')`)

3. **Python Dependencies (`.\venv\Scripts\pip.exe check`)**: **PASS (`rc=0`, `No broken requirements found.` across 68 `venv` packages)**

4. **Python Linter (`ruff check --no-cache --statistics resipsc scripts tests src`)**: **FAIL (`832` issues)**
   - `304 UP006` (non-PEP585 annotations), `132 invalid-syntax` (from literal escaped quotes in broken v3 files), `79 UP035` (`typing` deprecations), `50 F401` (unused imports), `46 UP045`, `41 RUF100`, `39 I001`, `35 RUF046`, `20 RUF059`, `12 S110` (`try-except-pass`), `12 F841` (unused vars), `7 SIM115`, `5 B023`, `4 BLE001`, `1 E722` (bare except).

5. **Python Typechecker (`mypy --no-incremental --explicit-package-bases --follow-imports=silent --ignore-missing-imports resipsc`)**:
   - Default `mypy` without `--explicit-package-bases` exited immediately (`scripts\qc_fast.py: error: Source file found twice under different module names: "qc_fast" and "scripts.qc_fast"`).
   - With `--explicit-package-bases`, partial observed output (86+ diagnostic lines) flagged **real bugs** including `resipsc\cli.py:42: error: "tuple[dict[Any, Any], ndarray[...]]" has no attribute "get" [attr-defined]`, `resipsc\models\transformer.py:99,106`, `classical.py:94-202`, `gating_layer.py:78,150`, `vae_encoder.py:126-197`, `embedding.py:56,62`, `synthetic.py`, `preprocessing.py` (total final mypy summary count `[UNVERIFIED]` due to run cut-off; errors reported verbatim).

6. **TypeScript Compiler (`npx tsc --noEmit --incremental false`)**: **FAIL (`rc=1`, 2 errors)**
   - Zero errors inside `src/` (helped by `noImplicitAny: false` in `tsconfig.json:13`).
   - Fails on template directory not excluded in `tsconfig.json:40`:
     `examples/websocket/frontend.tsx(4,20): error TS2307: Cannot find module 'socket.io-client'`
     `examples/websocket/server.ts(2,24): error TS2307: Cannot find module 'socket.io'`

7. **ESLint (`npm run lint` -> `eslint .`)**: **FAIL (`rc=1`, 75 problems: 23 errors, 52 warnings)**
   - Even with 29 TypeScript/React/JS rules disabled in `eslint.config.mjs:10-45`, `eslint .` fails on:
     - `src/app/elevated-qc-report.tsx:185,189,283` (`react-hooks/preserve-manual-memoization`)
     - `src/app/page.tsx:132,1217` (`react-hooks/set-state-in-effect`) and `:220` (`react-hooks/immutability`: `chunkedUpload` accessed before declaration)
     - `src/components/ui/carousel.tsx:98` & `src/hooks/use-mobile.ts:14` (`react-hooks/set-state-in-effect`)
     - `.agents/skills/*` (`@typescript-eslint/no-require-imports`) and `venv/Lib/site-packages/{matplotlib,torch}/*` (neither `.agents/` nor `venv/` is in `eslint.config.mjs:47` ignores).

8. **Node Security Audit (`npm audit`)**: **FAIL (`rc=1`, 19 vulnerabilities: 11 moderate, 7 high, 1 critical)**
   - **Critical**: `next` (`16.4.0` installed; 10 advisories covering `16.0.0 - 16.4.4`, including RCE in Image Optimization SVG `GHSA-2464-fhr4-w9xw`, `use cache` RCE `GHSA-673q-mjm6-r5xr`, Server Actions DoS, cache poisoning).
   - **High**: `sharp` (CVE-2026-33327/33328/35590/35591/96889), `zod` (`<4.6.6` memory exhaustion), `js-yaml` (via `@mdxeditor/editor`), `deepmerge-ts` & `effect` (via `@prisma/config`/`prisma`).
   - **Moderate**: `prismjs` (via `react-syntax-highlighter`), `minimatch` (via `typescript-eslint`).

9. **Production Next.js Build & Secret/Notebook Scans**:
   - Temp `npx next build` failed on Turbopack (`Error [TurbopackInternalError]: Symlink node_modules could not be resolved: the symlink target leaves the filesystem root`); `npx next build --webpack` did not finish within observation timeout (`[UNVERIFIED]`; `next.config.ts:5` sets `typescript: { ignoreBuildErrors: true }`).
   - `git grep` secret scan: `0` API key / private key token hits; `.env` (`DATABASE_URL`, `RESIPSC_PYTHON`) is tracked in git (`986e33db`).
   - `pip-audit`, `gitleaks`, `trufflehog`, `bun` CLI: **NOT INSTALLED** on Windows host (`[UNVERIFIED]` via dedicated scanners).
   - Notebooks (`*.ipynb`): `resipsc_v3_train_robust.ipynb` fails JSON parsing at line 285 (`JSONDecodeError`); `resipsc_colab_pipeline.ipynb` & `resipsc_v3_train.ipynb` have 0 cell outputs.

### Onboarding Friction Score
- **Using Pre-Populated Repo Snapshot (`.env`, `venv/`, `node_modules/`, `results/final_model.pkl`, `db/` present on Windows)**: **Low-Medium (~15 min, 3 manual workarounds)** — must ignore `package.json` `bun`/`tee` scripts and run `npx next dev` directly, plus use `-B` / `--no-cal` to avoid dirtying git-tracked SQLite DBs.
- **From a Truly Clean Git Checkout / Linux Container / Re-Training Setup**: **HIGH (6+ blockers, 60–120+ min)** — `LICENSE` missing, `requirements.txt` pins conflicting V2 versions (`scikit-learn==1.5.2`), `pyproject.toml` lists uninstalled `harmonypy>=0.0.24` while omitting `torch`/`zarr`/`reportlab`, `Dockerfile.v3` has syntax errors and wipes `$PATH`, `Dockerfile` runs `bun run dev` with `NODE_ENV=production`, and `scripts/drive_corpus.py` hardcodes developer path `G:\My Drive\...`.

---

## PART II — Phase 4 Dimension Scorecard (0–5)

| Dimension | Score | Justification |
|---|---:|---|
| 1. Correctness & Bugs | **2.0 / 5** | Core V3 streaming (`test_v3_suite.py`) functions on clean `.h5ad`/`.zarr` inputs, but severe logic defects distort production decisions: Rogan-Gladen clipping zeros `<1.99%` PSC contamination and prevents `QUARANTINE` between `1.0%–1.98%`, CSV/Parquet uploads with `n_cells < n_genes` silently transpose, `cli.py qc` crashes on tuple unpacking, `calibration_api.py` overwrites drift status with `"ok"`, and `chunk/route.ts` deletes `assembled/`. |
| 2. Security | **1.0 / 5** | All 12 Next.js API endpoints lack authentication/authorization/RBAC despite regulatory Part 11 claims, allowing anyone to forge QA signatures or run jobs. `/api/resipsc/report-pdf`, `/api/comparability`, `/api/calibration`, and `/api/audit?export_csv=` allow arbitrary path traversal leading to local file disclosure, arbitrary CSV writes, and Python pickle RCE via `load_joblib`; `AuditTrail` hash chain is unkeyed and races under concurrency; Next.js `16.4.0` carries a critical advisory. |
| 3. Architecture & Design | **2.0 / 5** | While V3 pragmatic Next.js -> SQLite WAL -> Python worker separation cleanly avoids RAM blowups on CPU hosts, the repo is split between two conflicting architectures: working `scripts/qc_fast.py` vs broken FastAPI/Celery/scVI microservice stubs (`src/api/*`, `src/streaming/*`, 0-byte `v3_settings.py`) that fail AST/import checks. `ensemble.py` (1,295 lines) and `page.tsx` (1,405 lines) act as tightly coupled god files. |
| 4. Code Quality & Maintainability | **2.0 / 5** | `resipsc/` modules generally have clear docstrings and sparse-aware helpers, yet maintainability suffers heavily from 832 `ruff` diagnostics (3 `SyntaxError` files, 50 unused imports, 12 `try-except-pass`), 23 ESLint errors with 29 ESLint rules switched `"off"`, `typescript: { ignoreBuildErrors: true }`, broken `examples/`, and 12 leftover root `fix_*.py` patch scripts. |
| 5. Testing | **1.5 / 5** | Only one automated Python test file (`tests/test_v3_suite.py`, 8 tests) exists, relying heavily on small synthetic mocks and containing a relaxed OOD assertion (`> 0.8 * ID_mean`, passing even when OOD uncertainty is lower than ID). There are zero automated unit/integration/E2E tests for Next.js API routes, React UI flows, CSV/MTX/Parquet streaming branches, concurrency, or PDF rendering. |
| 6. Performance & Scalability | **3.0 / 5** | Genuine engineering effort shows in `qc_fast.py` HDF5/Zarr CSR row-slicing, sparse CSR CP10k normalization, column-sliced `BiologicalPriorGate`, RAM guards (`freemem` / `GlobalMemoryStatusEx`), and thread pinning (`OMP_NUM_THREADS=4`). Scalability bottlenecks remain: CSV/TSV/Parquet/MTX still load fully into memory, `api/resipsc/route.ts` JSON streaming buffers full stdout, and `test`/`UI` polling times out at 180s. |
| 7. Reliability & Operations | **2.0 / 5** | SQLite WAL + atomic temp-file writes prevent partial JSON corruption, and `instrumentation.ts` traps uncaught Node exceptions. However, `db/calibration.db` shows 75 of 78 checks in `DRIFTED` status, `db/audit.db` logs 37 failed runs out of 108 started, detached worker processes lack heartbeats/reapers, and the audit hash chain breaks under concurrent threads (`VERIFY 4`). |
| 8. Dependencies & Supply Chain | **1.5 / 5** | Local `venv` passes `pip check`, but manifests are fractured across conflicting `requirements.txt` (v2), `requirements-v3*.txt` (unpinned `>=`), `pyproject.toml`, `package-lock.json`, and `bun.lock`. `npm audit` flags 19 vulnerabilities (1 critical on `next`, 7 high on `sharp`/`zod`/`prisma`), unused packages (`next-auth`, `z-ai-web-dev-sdk`) remain installed, and `load_joblib` permits arbitrary pickle code execution. |
| 9. DevOps & Delivery | **1.0 / 5** | Zero CI/CD workflows (no GitHub Actions or automated test/build gates). `Dockerfile` sets `NODE_ENV=production` then launches `bun run dev` as root with `.db` and `data/` baked in; `Dockerfile.v3` fails due to escaped quotes and overwrites `$PATH` (`ENV PATH=/root/.local/bin:`); `docker-compose.v3.yml` exposes unauthenticated Redis `6379`. |
| 10. Documentation & Onboarding | **2.0 / 5** | `worklog.md`, `infrastructure_audit.md`, and `paper/manuscript_draft.md` provide informative context, yet top-level `README.md`, `sbom.json`, `layout.tsx`, and `GET /api/resipsc` still claim V2 `300 HVGs` / `0.883 AUC` / `0.01% LOD` / RBAC / 15-min auth timeouts that contradict V3 code and reality. One training notebook (`resipsc_v3_train_robust.ipynb`) is invalid JSON. |
| 11. Repository & Open-Source Hygiene | **1.0 / 5** | No `LICENSE` file exists at repo root despite MIT claims in `pyproject.toml` and `README.md`. Committed `.env`, live SQLite `.db` files (2 already dirty at checkout), `.pkl` checkpoints, 34 MB `.h5ad` blobs in git history, an 86 MB `resipsc_code.zip`, personal email addresses, and prompt logs bloat the repository. |
| 12. UX / Accessibility / i18n | **2.5 / 5** | Dashboard clearly highlights RUO status banners, disposition badges, confidence intervals, and interactive SVG/Recharts plots. UX is weakened by no Audit Trail viewer tab in the UI, a broken blue-to-white discontinuity at the heatmap midpoint (`elevated-qc-report.tsx:1223`), ESLint hook memoization warnings, an external CDN favicon (`z-cdn.chatglm.cn`), and English-only hardcoded UI/PDF strings. |
| **Domain: Scientific / ML / Bio** | **2.0 / 5** | Strong domain motivation (strict 4-fold Leave-Study-Out & Leave-One-Lineage-Out splits, removing `THY1`/`REX1` based on 53.8% PSC baseline, EVT GPD tail modeling, Clopper-Pearson bounds). Compromised in practice by severe data leakage in the 100k-cell `0.001%` LOD titration and Fold-1 gene list, Rogan-Gladen zeroing `<1.99%` positives, `LayerNorm` blinding OOD vacuity (`0%` flagged on noise), `ESC-77h` mislabeling, and `G:\My Drive` non-reproducibility. |

---

## PART III — Findings (Ordered by Severity, Grouped by Category)

### CRITICAL Findings

#### `SEC-01` | Zero Authentication, Authorization, or RBAC Across All Endpoints & Part 11 Signing
- **Category**: Security (OWASP A01:2021 Broken Access Control / A07:2021 Identification & Auth Failures)
- **Severity**: **CRITICAL**
- **Confidence**: **HIGH** (Verified across all 12 Next.js route handlers)
- **Location**: `src/app/api/**` (e.g., `src/app/api/audit/sign/route.ts:17-60`, `src/app/api/resipsc/jobs/route.ts:49-115`), `package.json:45`, `sbom.json:46`
- **Evidence**:
  ```ts
  // src/app/api/audit/sign/route.ts:17-22
  export async function POST(req: NextRequest) {
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const batchId = safeStr(body?.batch_id, 64).trim();
      const signer = safeStr(body?.signer, 120).trim();
  ```
  `next-auth` (`package.json:45`) is never imported anywhere in `src/`, contradicting `sbom.json:46` (`"RBAC-ready API surface; session timeout 15 min"`).
- **Impact**: Any anonymous network caller able to reach port `3000`/`81` can forge arbitrary 21 CFR Part 11 electronic signatures under any QA identity (`signer`), enqueue unbounded compute jobs, read audit logs, or overwrite saved QC reports.
- **Fix**: Implement real session authentication (`next-auth` or reverse-proxy JWT/mTLS) with server-derived signer identity (`session.user`), role checks (`QA_REVIEWER` required for `/api/audit/sign` & `/api/comparability`), CSRF tokens, and re-authentication prompt on Part 11 signatures.
- **Effort**: **L** (>3 days)

---

#### `SEC-02` | Arbitrary Path Traversal & Pickle Deserialization RCE via `/api/comparability` and `/api/calibration`
- **Category**: Security (OWASP A01:2021 Path Traversal / A08:2021 Software & Data Integrity Failures)
- **Severity**: **CRITICAL**
- **Confidence**: **HIGH** (Reproduced `load_joblib` arbitrary execution before validation in Verify 6 + code path read)
- **Location**: `src/app/api/comparability/route.ts:26-37`, `src/app/api/calibration/route.ts:50-58`, `resipsc/utils/io.py:47-58`
- **Evidence**:
  ```ts
  // src/app/api/comparability/route.ts:26-31
  if (body.old) {
    const abs = path.isAbsolute(body.old)
      ? body.old
      : path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, body.old);
    args.push("--old", abs);
  }
  ```
  ```python
  # resipsc/utils/io.py:52-57
  obj = joblib.load(path)
  if not hasattr(obj, "predict") and not hasattr(obj, "fitted"):
      raise ValueError(...)
  ```
  Verify 6 output: `Caught ValueError ... executed BEFORE ValueError: ['REDUCE_EXECUTED']`.
- **Impact**: An attacker can upload a crafted `.pkl` (even disguised via `POST /api/resipsc` multipart upload which writes `data/uploads/direct_*_<name>` without extension filtering) or reference a UNC/local path via `/api/comparability` (`old`/`new`), achieving immediate **Remote Code Execution** inside Python before `hasattr` runs. `/api/calibration` similarly resolves arbitrary paths outside `PROJECT_ROOT`.
- **Fix**: Enforce `realpath()` jail checks to `results/` or `data/` allowlists (matching/fixing `sanitizeFilePath` with `fs.realpathSync`), disallow absolute paths from HTTP callers, and replace `pickle`/`joblib` model serialization with `safetensors`/ONNX/`json` weights+metadata for inference (or sign `.pkl` files with HMAC-SHA256 verified before calling `joblib.load()`).
- **Effort**: **M** (1–3 days)

---

#### `SEC-03` | Arbitrary Local File Read / Path Traversal via `GET /api/resipsc/report-pdf`
- **Category**: Security (OWASP A01:2021 Broken Access Control / Path Traversal)
- **Severity**: **CRITICAL**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `src/app/api/resipsc/report-pdf/route.ts:43-51,66-75`
- **Evidence**:
  ```ts
  // src/app/api/resipsc/report-pdf/route.ts:43-51
  const abs = path.isAbsolute(reportPath)
    ? reportPath
    : path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, reportPath);
  if (!existsSync(abs)) {
    return NextResponse.json({ status: "error", message: `report not found: ${reportPath}` }, { status: 404 });
  }
  ```
- **Impact**: Unauthenticated callers can probe existence of arbitrary files across the entire host filesystem via `404` vs `500` responses or feed arbitrary JSON files (such as `package.json`, `.env`, or external host JSONs) into `render_qc_pdf.py` to leak key values into returned PDF error/content payloads.
- **Fix**: Reuse strict canonicalized containment checking (`realpathSync(abs)` must start with `realpathSync(path.join(PROJECT_ROOT, "results", "qc_reports")) + path.sep`) and accept only a safe filename/report ID rather than raw paths.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-01` | Rogan-Gladen Zero-Clipping Masks `<1.99%` PSC Contamination as `0.0%` & Prevents `QUARANTINE` (`1.0%–1.98%`)
- **Category**: Correctness & Bugs / Scientific Validity
- **Severity**: **CRITICAL**
- **Confidence**: **HIGH** (Verified in production `results/final_model.pkl`, live report `vishk_0e6e20ac949d.json`, `phase4_results.json`, and Verify 1 reproduction)
- **Location**: `resipsc/models/ensemble.py:449-456,629-645`, `resipsc/validation/adaptive_threshold.py:126-142`
- **Evidence**:
  ```python
  # resipsc/models/ensemble.py:450-456
  q = self.quantification or {"sens": 1.0, "fpr": 0.0}
  denom = q.get("sens", 1.0) - q.get("fpr", 0.0)
  if denom > 0.05:
      frac = float(np.clip((raw_frac - q.get("fpr", 0.0)) / denom, 0.0, 1.0))
  ```
  In `results/final_model.pkl`, `quantification = {'sens': 0.695, 'fpr': 0.0199}`.
  Verify 1 live output (`n=5000`): `raw=1.98% (k=99/5000) -> rg_frac=0.0000% (est_k=0) -> decision=HOLD, pct_point=0.0, pct_ucl95=2.33572`.
  Live report `results/qc_reports/vishk_0e6e20ac949d.json:3-9`: `n_cells=600, n_cells_above_threshold=6 (1.0%), estimated_psc_fraction=0.0, estimated_psc_count=0`, `risk_tier="T1"` (`<= 0.001%`).
  `phase4_results.json:302-318`: `target 1.0%` titration reports `estimated_pct_mean=0.0`, `typical_decision="HOLD"` instead of `QUARANTINE`.
- **Impact**: Every contaminated batch between `0.001%` and `1.989%` detected PSCs reports **`0.0%` estimated PSC fraction**, **`0` estimated PSC cells**, and **`Risk Tier T1 (Negligible burden <= 0.001%)`**, AND fails to trigger **`QUARANTINE`** at the nominal `1.0%` safety limit because `adaptive_threshold.py:126` tests `if pct_point > t_quar_eff` on the zero-clipped `pct_point = 0.0`! (Only `HOLD` via `k_eff > 0` saves batches < 1,990 ppm from `RELEASE`.)
- **Fix**: Never feed pooled `oof_fpr = 0.0199` (inflated by ambiguous Day 11/24 differentiating controls!) as the somatic clean-batch FPR in Rogan-Gladen subtraction; compute `fpr` strictly on terminally differentiated somatic controls (`0 / 100,000` in Phase 4!), report Bayesian/Wilson credible intervals alongside `raw_measured_fraction`, and trigger `QUARANTINE` on `max(pct_point, raw_pct) > t_quar_eff` (or `raw_pct > t_quar_eff` when `k_eff` exceeds count thresholds).
- **Effort**: **M** (1–3 days)

---

#### `SCI-01` | 100k-Cell `0.001%` LOD Titration Evaluates `final_model.pkl` In-Sample on Its Own Training Cells
- **Category**: Domain Module — Scientific / ML Validity (Train/Test Leakage)
- **Severity**: **CRITICAL**
- **Confidence**: **HIGH** (Verified directly across `train_drive_all.py:443-465` and `run_phase4_validation.py:296-378,667-673`)
- **Location**: `scripts/run_phase4_validation.py:296-346,667-673`, `scripts/train_drive_all.py:443-465`
- **Evidence**:
  ```python
  # scripts/run_phase4_validation.py:667-673 (calls full-corpus final_model.pkl!)
  model = load_pickle("results/final_model.pkl")
  units = [load_unit_npz(...)]
  ...
  lod_dict, spikein_dash = run_100k_spikein_titration(model, units)
  # Inside run_100k_spikein_titration (:314-315, 339):
  scale_j = rng.uniform(0.90, 1.10, size=(k_c, 1)).astype(np.float32)
  a_ch = ad.AnnData(X=sparse.csr_matrix(X_neg_base[idx] * scale_j)) # CP10k invariant!
  ```
- **Impact**: `final_model.pkl` was trained on **100% of `units`** (`train_drive_all.py:443-452`). `run_100k_spikein_titration` draws both somatic background cells (multiplied by scalar row factor `scale_j`, which **`normalize_anndata` CP10k division cancels out back to exact training vectors** `[INFERRED/mathematical identity]`) and spiked PSCs directly from `units`. Therefore the headline **`0 / 100,000` false alarms and `1.000` recall at `0.001%` LOD** in `manuscript_draft.md:10,44` and `phase4_results.json` measures **training-set memorization**, NOT unseen-cell generalization!
- **Fix**: Perform the 100k-cell spike-in LOD benchmark strictly out-of-fold using held-out study/donor models (e.g., Fold-1..Fold-4 models scoring only their held-out test studies), or against genuinely held-out external negative/PSC cohorts excluded from `train_drive_all.py`.
- **Effort**: **M** (1–3 days)

---

### HIGH Findings

#### `SEC-04` | Path Traversal (`..`) Allowed in `GET /api/audit?export_csv=`
- **Category**: Security (OWASP A01:2021 Path Traversal)
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `src/app/api/audit/route.ts:35-39`, `scripts/audit_api.py:34-37`
- **Evidence**:
  ```ts
  // src/app/api/audit/route.ts:35-39
  const exportCsv = url.searchParams.get("export_csv");
  if (exportCsv) {
    const safe = exportCsv.replace(/[^\w./-]/g, "_").slice(0, 200);
    args.push("--export-csv", path.join(PROJECT_ROOT, safe));
  }
  ```
- **Impact**: Forward slashes `/`, dots `.`, and `..` pass `/[^\w./-]/g` untouched. Passing `?export_csv=../../arbitrary.csv` causes `audit_api.py` -> `AuditTrail.export_csv()` to write outside `PROJECT_ROOT`.
- **Fix**: Ignore client-supplied directory components; allow only a basename under `results/audit_exports/` or stream CSV directly in the HTTP response without writing server files.
- **Effort**: **S** (<0.5 day)

---

#### `SEC-05` | Audit Trail Chain Race Condition (TOCTOU), Unkeyed Hashing, & Post-Sign Report Tampering Gap
- **Category**: Security & Compliance (21 CFR Part 11 Integrity / CWE-362)
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Reproduced hash-chain break in Verify 4 + Verify 9 1-MiB hash check)
- **Location**: `resipsc/compliance/audit.py:80-121`, `scripts/audit_sign.py:68-108`, `resipsc/models/ensemble.py:777-778`
- **Evidence**:
  ```python
  # resipsc/compliance/audit.py:97-111
  prev = self._head()
  ...
  with self._conn() as c:
      c.execute("""INSERT INTO audit_events ...""", (..., prev, h))
  ```
  Verify 4 (8 concurrent threads x 24 `log()` calls): `{'chain_intact': False, 'n_events': 24, 'broken_at_event': 2}`.
  Verify 9 (`pbmc3k_raw.h5ad` 7.42 MB): `fh_in.read(1 << 20)` hash equals first-1 MiB only (`equal=False` vs full SHA-256).
  Additionally, `audit_sign.py:108` mutates saved `results/qc_reports/*.json` *without* storing a report file SHA-256 digest in `db/audit.db`, and hashes in `audit.py` use unkeyed SHA-256 (an attacker with DB access can recompute hashes).
- **Impact**: Parallel async QC jobs (`qc_jobs.py`) or concurrent `/api/audit/sign` requests can race `_head()` -> `INSERT`, **permanently breaking 21 CFR Part 11 chain verification** (`verify_chain() -> False`). Partial 1-MiB hashing misses tampering beyond byte `1,048,576`, and `results/qc_reports/*.json` can be silently altered on disk undetected.
- **Fix**: Wrap `_head()` read + `INSERT` inside a `BEGIN IMMEDIATE` transaction in a single SQLite connection; hash full files streaming in 1-MiB chunks; record `report_sha256` in `audit_events` upon completion/signing; sign chain checkpoints with an HMAC key or append-only external WORM log.
- **Effort**: **M** (1–3 days)

---

#### `SEC-06` | Critical Next.js `16.4.0` Vulnerability + 19 Dependency Advisories (`npm audit`)
- **Category**: Security / Dependencies & Supply Chain (OWASP A06:2021)
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (`npm audit` observed output)
- **Location**: `package.json`, `package-lock.json`
- **Evidence**:
  `npm audit` reported `19 vulnerabilities (11 moderate, 7 high, 1 critical)`, including `next 16.0.0 - 16.4.4` (10 advisories, 1 critical `GHSA-2464-fhr4-w9xw`), `sharp <=0.35.5-rc.1` (high), `zod <4.6.6` (high), `js-yaml 4.0.0-4.3.1` (high), `deepmerge-ts`/`effect` (high), `prismjs`/`minimatch` (moderate).
- **Impact**: Known remote code execution, DoS, cache poisoning, and ReDoS vectors exist in the installed frontend/BFF dependency tree.
- **Fix**: Upgrade `next`, `zod`, `prisma`, `sharp`, `@mdxeditor/editor`, and `react-syntax-highlighter` to patched versions and verify lockfiles (`package-lock.json` and `bun.lock` synced, removing unused packages like `next-auth` / `z-ai-web-dev-sdk` if unneeded).
- **Effort**: **M** (1–3 days)

---

#### `SEC-07` | Tracked `.env`, SQLite DBs, Pre-Trained Pickles, & Large Blobs in Git History
- **Category**: Repository Hygiene & Security
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (`git log --all --stat`, `git status --short` observed)
- **Location**: `.env` (committed `986e33db`, updated `43a2ee20`), `db/{audit,calibration,custom}.db`, `results/final_model.pkl`, `.git` (65.55 MB), `resipsc_code.zip` (86.28 MB untracked)
- **Evidence**:
  `git log --all --stat -- .env db/ results/final_model.pkl` confirms `.env`, SQLite DBs, and `.pkl` artifacts are committed across 12 commits despite `.gitignore` entries; `results/qc_reports` has 2 untracked reports and `db/audit.db` / `db/calibration.db` were dirty on clean repo checkout. Personal author email (`bv2005phy@gmail.com`) and local Windows username/drive (`G:\My Drive`) appear in commits/scripts.
- **Impact**: Every local test run mutates tracked `db/` files; large `.h5ad` blobs (up to 34.56 MB) make clones slow; `.env` presence sets dangerous precedent for secret leaks even though currently only `DATABASE_URL` and `RESIPSC_PYTHON` keys are present.
- **Fix**: Untrack `.env`, `db/*.db*`, `results/final_model.pkl`, `results/qc_reports/*`, and large `.h5ad` files (`git rm --cached`), scrub blobs from history (`git filter-repo`) if publishing publicly, keep only `.env.example`, and store model weights in Git LFS or release artifacts.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-02` | CSV/TSV/Parquet Auto-Transpose Bug Corrupts Valid Matrices Having `n_cells < n_genes`
- **Category**: Correctness & Bugs / Data Handling
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Reproduced live in Verify 3)
- **Location**: `scripts/qc_fast.py:108-109,159-160`, `scripts/calibration_api.py:63-64`
- **Evidence**:
  ```python
  # scripts/qc_fast.py:108-109
  if df.shape[0] < df.shape[1]:
      df = df.T
  ```
  Verify 3: Input valid CSV `(10 cells x 60 genes)` -> `qc_fast total_cells=60, chunk.shape=(50, 10), var_names[:3]=['Cell_0', 'Cell_1', 'Cell_2']`.
- **Impact**: Standard scRNA-seq matrices are frequently oriented cells-by-genes with 2,000–20,000 gene columns. Any CSV/TSV/Parquet submission with fewer cells than gene columns (e.g., 500 cells x 15,000 genes) gets silently transposed, turning cell barcodes into gene names (0/1500 gene match) and genes into fake "cells", producing nonsensical probabilities (`p ~ baseline`).
- **Fix**: Detect orientation using known HGNC marker symbols (`POU5F1`, `ACTB`, `GAPDH`, `Ensemble ENSG*`) across `df.index` vs `df.columns` instead of `shape[0] < shape[1]`, and fail loudly or offer an explicit `--orientation` flag if ambiguous.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-03` | Evidential Epistemic OOD Gate (`0.45`) Is Effectively Dead in Production (`0%` Flagged on Noise)
- **Category**: Correctness & Bugs / ML Calibration
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Reproduced live on `results/final_model.pkl` in Verify 8)
- **Location**: `resipsc/models/deep.py:44-59`, `resipsc/features/vae_encoder.py:38-46`, `resipsc/models/ensemble.py:469-472`, `resipsc/config.py:60`
- **Evidence**:
  ```python
  # resipsc/models/deep.py:44-59
  self.net = nn.Sequential(nn.Linear(in_dim, h1), nn.LayerNorm(h1), nn.SiLU(), ..., nn.Linear(h1, h2), nn.LayerNorm(h2), ...)
  ```
  Verify 8 on `results/final_model.pkl` with 100 extreme OOD random vectors `N(0, 3.5)`:
  `OOD Normal(0, 3.5) mean_epistemic=0.1254, max_epistemic=0.2534, pct_above_0.45=0.0%`.
  Meanwhile `phase4_results.json` itself measured `OOD ROC-AUC = 0.5966`.
- **Impact**: `nn.LayerNorm` inside both `VAEEncoder` and `_EvidentialMLPNet` projects arbitrary large OOD inputs onto a bounded sphere, keeping `S = alpha0 + alpha1` near `~16` (`u = 2/S ~ 0.125`). As a result, `unc_mask = epistemic > 0.45` (`ensemble.py:470`) NEVER triggers on OOD batches, completely bypassing `OOD_OR_DRIFT_GUARD` epistemic safety protection.
- **Fix**: Remove `LayerNorm` on the final hidden layer feeding the Dirichlet evidence head (or replace vacuity-only OOD detection with distance/Mahalanobis/reconstruction error/ensemble variance in `VAE` z-space and calibrate `adaptive_epistemic_crit` empirically via 99th-percentile ID somatic quantiles).
- **Effort**: **M** (1–3 days)

---

#### `BUG-04` | Chunk Cleanup Sweep Deletes `data/uploads/assembled/` & Stitch Appends Duplicate Bytes on Retry
- **Category**: Correctness & Bugs / Reliability
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `src/app/api/resipsc/chunk/route.ts:44-50`, `src/app/api/resipsc/assemble/route.ts:107-121`
- **Evidence**:
  ```ts
  // src/app/api/resipsc/chunk/route.ts:44-50
  for (const entry of readdirSync(UPLOAD_ROOT())) {
    const d = path.join(UPLOAD_ROOT(), entry);
    if (st.isDirectory() && now - st.mtimeMs > 2 * 3600 * 1000) {
      rmSync(d, { recursive: true, force: true });
    }
  }
  ```
  ```ts
  // src/app/api/resipsc/assemble/route.ts:117-121
  for (const part of parts) {
    const buf = await fsp.readFile(path.join(sessionDir, part));
    await fsp.appendFile(finalPath, buf);
  ```
- **Impact**: (1) Every chunk upload sweeps ALL subdirectories under `data/uploads/` older than 2 hours — which includes `data/uploads/assembled/`, destroying previously uploaded/assembled `.h5ad` inputs referenced by historical jobs! (2) If `assemble` fails or retries after partial writes, `appendFile` appends onto an existing `finalPath`, doubling the `.h5ad` file and failing HDF5 parsing (`written == totalBytes` passes per-attempt while disk file is `2x`).
- **Fix**: Exclude `entry !== "assembled"` (better: isolate temp chunks under `data/uploads/chunks/`) and write assembled files atomically via `open(finalPath + ".tmp", "w")` + `rename` (or truncate before loop).
- **Effort**: **S** (<0.5 day)

---

#### `BUG-05` | `calibration_api.py` Overwrites Drift Verdict With `"ok"` & `CalibrationMonitor` Suppresses Zero/Downward Shift
- **Category**: Correctness & Bugs / Reliability
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct code reading + reproduced live in Verify 2)
- **Location**: `scripts/calibration_api.py:43-45`, `resipsc/validation/calibration.py:195-199`
- **Evidence**:
  ```python
  # scripts/calibration_api.py:43-45
  res = cm.check(p, batch_id=args.batch_id)
  res["status"] = "ok"
  ```
  ```python
  # resipsc/validation/calibration.py:195-199
  upward_or_material = (p95_val >= 0.15) or (mean_val >= 0.08) or (wass >= WASS_THRESH)
  drifted = bool(upward_or_material and ((kl > KL_THRESH) or ...))
  ```
  Verify 2 (`p = np.zeros(1000)` vs reference with `mean ~ 0.088`): `kl_divergence: 13.8152`, `js_divergence: 0.6931`, `ks_statistic: 1.0`, `ks_pvalue: 0.0`, **`status: 'STABLE'`**.
- **Impact**: (1) `POST /api/calibration` ALWAYS returns `"status": "ok"`, clobbering `"STABLE"`/`"DRIFTED"` so the UI cannot display the drift verdict of a manually checked batch! (2) If model inference breaks or receives zero/corrupted counts producing all-zero probabilities, `CalibrationMonitor` masks `KL=13.8` and `KS=1.0` as `"STABLE"`!
- **Fix**: Keep HTTP status in `api_status="ok"` and return `drift_status: res["status"]`; distinguish `"CLEAN_LOW"` from `"DRIFTED"` rather than reporting extreme divergence (`KS=1.0`) as `"STABLE"`.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-06` | `python -m resipsc.cli qc` Crashes Immediately With `AttributeError`
- **Category**: Correctness & Bugs
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Confirmed both statically and by `mypy resipsc\cli.py:42`)
- **Location**: `resipsc/cli.py:37-42`, `scripts/qc_fast.py:459`
- **Evidence**:
  ```python
  # resipsc/cli.py:37,42
  report = run_qc(args.input, model, batch_id=args.batch_id)
  ...
  print(json.dumps({"status": "ok", "decision": report.get("decision")}))
  ```
  `scripts/qc_fast.py:459` returns `Tuple[dict, np.ndarray]`; `mypy` output: `resipsc\cli.py:42: error: "tuple[...]" has no attribute "get"`.
- **Impact**: The documented CLI entry point `python -m resipsc.cli qc` fails cleanly 100% of the time after completing scoring (and writing to `db/calibration.db` before crashing).
- **Fix**: Unpack `report, _ = run_qc(...)` and expose `--no-cal`/`--chunk-size` CLI options consistently.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-07` | `resipsc/pipeline.py:run_pipeline()` Double-Preprocesses Held-Out Data & Mismatches `var_names`
- **Category**: Correctness & Bugs
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `resipsc/pipeline.py:101-126`
- **Evidence**:
  ```python
  # resipsc/pipeline.py:101-126
  held_normed = normalize_anndata(held_out)
  Xh = align_to_genes(held_normed, gene_list)
  Xh_scaled = scale_with(Xh, mu, sd)
  held_adata = _HeldAnnData(Xh_scaled, gene_list, mu, sd, held_out.n_obs, list(held_out.var_names))
  report = model.qc_report_dict(held_adata, ...)
  ```
- **Impact**: `Xh_scaled` has shape `(n_obs, 1500)` while `held_out.var_names` contains all original ~20k genes (or non-matching order/count), and `qc_report_dict()` runs `featurize()` again — normalizing and scaling z-scored negative/positive values a second time (after clipping `<0` values in `normalize_anndata`!).
- **Fix**: Pass `held_out` (raw held-out AnnData) directly into `model.qc_report_dict(held_out, ...)`, removing the broken `_HeldAnnData` wrapper.
- **Effort**: **S** (<0.5 day)

---

#### `ARCH-01` | Fractured Dual Codebase: Broken V3 Microservice Skeleton Checked Into `src/` & `resipsc/`
- **Category**: Architecture & Design
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Verified by AST `SyntaxError` check + Verify 5 `ModuleNotFoundError` trace)
- **Location**: `src/api/{main,inference_service,celery_app,tasks}.py`, `src/streaming/{loader,streaming_engine,worker_interface}.py`, `src/migration.py`, `src/config/v3_settings.py` (0 bytes), `resipsc/{data/real_acquisition.py,models/gating_layer.py,models/scvi_trainer.py,training/v3_pipeline.py}`, `run_v3_pipeline.py`, `resipsc_v3_train.ipynb`, `resipsc_v3_train_robust.ipynb`, `.env.v3`, `Dockerfile.v3`, `docker-compose.v3.yml`
- **Evidence**:
  AST check failed with 3 `SyntaxError`s (`src/migration.py:16`, `src/api/inference_service.py:12`, `src/api/tasks.py:30` from literal `\"`).
  Verify 5 failed on `src.streaming.streaming_engine`: `ModuleNotFoundError: No module named 'resipsc.config.v3_settings'; 'resipsc.config' is not a package`, and `scvi`/`fastapi` are absent from `venv`.
- **Impact**: A substantial (~1,600+ lines) second "V3" subsystem is non-functional, unreferenced by the running Next.js app, fails Python syntax/linter checks (`132 invalid-syntax` ruff errors), and actively misleads new contributors trying to launch `uvicorn src.api.inference_service:app` or run V3 Kaggle notebooks.
- **Fix**: Either delete/archive the broken microservice prototype to an `archive/` branch/tag before any release, or finish implementing `v3_settings`, fix syntax/loss bugs, and isolate it as a clean installable extra.
- **Effort**: **M** (1–3 days)

---

#### `SCI-02` | Feature-Selection Leakage in Fold-1 Head-to-Head Benchmark
- **Category**: Domain Module — Scientific / ML Validity
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct inspection of `run_master_benchmark.py:459` vs `drive_cv_results.json`)
- **Location**: `scripts/run_master_benchmark.py:459`, `results/benchmark_v3/benchmark_results_v3.json`
- **Evidence**:
  ```python
  # scripts/run_master_benchmark.py:457-461
  tr_units = [u for u, f in zip(units, fold_ids) if f != 0]
  te_units = [u for u, f in zip(units, fold_ids) if f == 0]
  genes_f = list(model.gene_names) if getattr(model, "gene_names", None) else _select_corpus_genes(tr_units, n_hvg=default_config().n_hvg)
  ```
- **Impact**: Supervised Fisher-score genes (`model.gene_names` from full-corpus `final_model.pkl`) computed using Fold-1 test studies (`GSE248497`) were reused to train and compare `resipsc_v3` vs `kuroda_3gene` / `celltypist_l2` / `singler_spearman`. Comparing `benchmark_results_v3.json` (`0.8663`) against leak-free Fold-1 in `drive_cv_results.json` (`0.8454`) shows an optimistic `+0.0209` AUC inflation `[INFERRED from both observed files]`.
- **Fix**: Remove `model.gene_names` shortcut in `run_master_benchmark.py:459` so `genes_f = _select_corpus_genes(tr_units, ...)` selects features strictly from `tr_units`.
- **Effort**: **S** (<0.5 day)

---

#### `SCI-03` | Asymmetric Evaluation & Data Leakage in ICH Q5E Comparability Promotion Gate
- **Category**: Domain Module — Scientific / ML Validity / Regulatory
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct reading of `scripts/comparability_api.py:72-92`)
- **Location**: `scripts/comparability_api.py:72-92`, `resipsc/validation/comparability.py:33`
- **Evidence**:
  ```python
  # scripts/comparability_api.py:72-92
  X, y, genes, mu, sd, sites = build_training_matrix(ads, n_hvg=cfg.n_hvg)
  ...
  new_model.fit(X, y, gene_names=genes, mu=mu, sd=sd)
  ...
  p_old = old_model.predict_proba(X_old)[:, 1] # NO BioPriorGate!
  if hasattr(new_model, "score_chunk"):
      p_new = np.concatenate([np.asarray(new_model.score_chunk(a)["p"], ...) for a in ads]) # WITH BioPriorGate!
  ```
- **Impact**: When evaluating ICH Q5E comparability: (1) the default candidate model trains and evaluates on the **exact same golden dataset `ads`**; (2) `old_model` (`final_model.pkl`, which has `score_chunk`!) is scored via `predict_proba` (**bypassing `BiologicalPriorGate`**), while `new_model` is scored via `score_chunk` (**including `BiologicalPriorGate`**), making the paired comparison asymmetric; and (3) `ComparabilityEngine` judges concordance at cutoff `0.5` rather than production's EVT cutoff (`0.65`).
- **Fix**: Train candidate models only on a non-overlapping training split, evaluate BOTH `old_model` and `new_model` identically through `score_chunk()` on held-out real golden batches, and compare at each model's effective EVT threshold.
- **Effort**: **M** (1–3 days)

---

#### `SCI-04` | Corpus Ingestion Labels `ESC-77h` Unconditionally Positive & Truncates Labels on Sparse Filter
- **Category**: Domain Module — Data & Label Quality / Reproducibility
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `scripts/drive_corpus.py:446-455,501-508,40-42`
- **Evidence**:
  ```python
  # scripts/drive_corpus.py:446-455
  elif task.psc_mode == "mixed_hesc":
      pos_i = [i for i, c in enumerate(cell_cols) if c.startswith("ESC-0h_")]
      late_i = [i for i, c in enumerate(cell_cols) if c.startswith("ESC-77h_")]
      ...
      sel_y = [1] * len(sel_idx)
  # Line 508:
  return X_norm, genes_out, y_arr[: X_norm.shape[0]]
  ```
- **Impact**: (1) All `GSE226228` `ESC-77h` cells (after 77 hours of differentiation) are labeled `1` (`is_psc=1`); (2) `_normalize_csr_rows()` can drop zero-sum cells *after* `y_arr` filtering at line 506, causing `y_arr[:X_norm.shape[0]]` to misalign labels with surviving cell rows if any cell normalizes to zero; (3) `G:\My Drive\...` hardcoded paths make corpus curation unreproducible outside the author's machine.
- **Fix**: Propagate cell indices alongside CSR normalization so row drops filter `y_arr` by exact mask rather than slice `[:shape[0]]`, verify `ESC-77h` pluripotency markers/subpopulation labels, and document public accession download manifests instead of `G:\My Drive`.
- **Effort**: **M** (1–3 days)

---

#### `SCI-05` | Teratoma Anatomical Risk `abs_risk` Ignores Lineage Cell Fraction
- **Category**: Domain Module — Biological Risk Modeling
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Verified in `ensemble.py:1184-1205` & live `vishk_0e6e20ac949d.json`)
- **Location**: `resipsc/models/ensemble.py:1184-1205`
- **Evidence**:
  ```python
  # resipsc/models/ensemble.py:1190-1193
  lineage_probability = float(n_lin) / max(1, n)
  for s in sites:
      site_p = s["prior"]
      abs_risk = float(np.mean(lin_probs) * site_p) if n_lin else 0.0
  ```
  In `results/qc_reports/vishk_0e6e20ac949d.json:18-19`: with only `6/600` (`1.0%`) cells assigned `pluripotent`, `max_teratoma_risk_score` equals `0.2596` (`"HIGH"`, `>= 0.15`), identical regardless of whether `1` cell or `600` cells are pluripotent!
- **Impact**: `lineage_probability` is computed on line 1190 and **unused** in `abs_risk`, overstating anatomical site risk by orders of magnitude for trace contamination vs bulk pluripotency.
- **Fix**: Weight `abs_risk` explicitly by `lineage_probability` (or `estimated_psc_fraction`) and clearly distinguish per-PSC conditional anatomical distribution (`site_prior`) from batch-level absolute teratoma hazard.
- **Effort**: **S** (<0.5 day)

---

#### `OPS-01` | Zero CI/CD Pipelines, Suppressed Next Build Gates, & Broken Dockerfiles
- **Category**: DevOps & Delivery / Infrastructure
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct file inspection; no `.github/workflows/` exists)
- **Location**: `next.config.ts:5`, `eslint.config.mjs:12-44`, `Dockerfile:41,50`, `Dockerfile.v3:10-13,40,53`, `package.json`
- **Evidence**:
  ```dockerfile
  # Dockerfile:41,50
  ENV NODE_ENV=production ...
  CMD ["bun", "run", "dev"]
  # Dockerfile.v3:40
  ENV PATH=/root/.local/bin:
  ```
  `next.config.ts:5` disables build type errors (`ignoreBuildErrors: true`), and `package.json` build/start scripts depend on `bun`/`bash` (`cp -r`, `tee`), failing natively on Windows.
- **Impact**: Broken code (`SyntaxError`s, React Compiler hook errors, missing packages) can be pushed without CI blocking; `Dockerfile` runs a dev server (`bun run dev`) in production as root with embedded DB/data; `Dockerfile.v3` fails `docker build` cleanly on literal `\\`/`\"` and strips `/usr/local/bin:/usr/bin:/bin` from `$PATH`.
- **Fix**: Add GitHub Actions CI running `unittest`, `ruff`, `tsc --noEmit`, `eslint src`, and `next build`; fix `Dockerfile` to run `next start` as non-root without baking `db/`/`data/`; repair or remove `Dockerfile.v3` and `docker-compose.v3.yml`; remove `ignoreBuildErrors: true`.
- **Effort**: **M** (1–3 days)

---

#### `REPO-01` | Missing `LICENSE` File, Conflicting Dependency Manifests, & Stale V2 Documentation
- **Category**: Repository & Open-Source Readiness / Documentation
- **Severity**: **HIGH**
- **Confidence**: **HIGH** (Direct check of root directory, `pyproject.toml`, `requirements*.txt`, `README.md`, `sbom.json`)
- **Location**: Root (absent `LICENSE`), `pyproject.toml:9-20`, `requirements.txt`, `requirements-v3.txt`, `README.md`, `sbom.json`, `resipsc/__init__.py:17`, `src/app/api/resipsc/route.ts:94`
- **Evidence**:
  `README.md:6` links to `[License: MIT](LICENSE)` which **does not exist** at repo root.
  `requirements.txt` pins `scikit-learn==1.5.2`, `matplotlib==3.9.2` (vs `venv` `1.9.1`, `3.11.2`, plus omits `torch`, `zarr`, `scanpy`, `xgboost`, `umap-learn`, `reportlab`!). `pyproject.toml` lists `harmonypy>=0.0.24` (absent from `venv`). `README.md`, `resipsc/__init__.py:17`, `pyproject.toml:3`, and `GET /api/resipsc` all report `v2.0.0` while `ensemble.py:88` and `page.tsx:398` report `v3.0`.
- **Impact**: Clean installs via `pip install -r requirements.txt` or `pip install .` fail to produce the working V3 runtime; downstream users lack legally binding MIT license text; stale V2 metrics (`300 HVGs`, `0.883 AUC`, `0.01% LOD`) confuse operators and reviewers.
- **Fix**: Commit an actual root `LICENSE` file, export an accurate V3 `requirements.txt` / `pyproject.toml` lock (`pip freeze` / `uv.lock`), unify package version strings to `3.0.0`, and rewrite `README.md` and `sbom.json` to match V3 reality.
- **Effort**: **S** (<0.5 day)

---

### MEDIUM Findings

#### `BUG-08` | `resipsc/training/spikein.py` Raises `NameError` & `benchmark.py` Stacks Mismatched HVGs
- **Category**: Correctness & Bugs
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `resipsc/training/spikein.py:39-40`, `resipsc/training/benchmark.py:50-65`
- **Evidence**:
  `spikein.py:39`: `Xn, _, _ = matrix_from_anldata_safe(neg_p)` (undefined typo name).
  `benchmark.py:51,63`: calls `preprocess_anndata(a, n_hvg=Config().n_hvg)` independently per AnnData then `np.vstack(Xs)` across unaligned column spaces.
- **Impact**: Calling `resipsc.training.spikein.spikein_sweep()` immediately crashes with `NameError`; calling legacy `run_multisite_cv()` aligns columns by index rather than gene symbol!
- **Fix**: Fix typo (`matrix_from_anndata`) and align all datasets to a single training-split `gene_list` via `align_to_genes()`.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-09` | Shape Broadcast Bug in `MiniSCTransformer.fit()` & Loss Math Bugs in `v3_pipeline.py`
- **Category**: Correctness & Bugs
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `resipsc/models/transformer.py:90-96`, `resipsc/training/v3_pipeline.py:111-123`
- **Evidence**:
  `transformer.py:96`: `p` has shape `(m, 1)`, `y01` has shape `(m,)` -> `p - y01` broadcasts to `(m, m)` (`skip_transformer=True` currently masks this).
  `v3_pipeline.py:113`: computes `labels * (torch.digamma(S) - torch.digamma(alphas))` where `labels` is `(B, 1)` scalar `{0,1}` rather than 2-class one-hot, weighting both `alpha_0` and `alpha_1` identically when `label=1` and zeroing gradient when `label=0`!
- **Impact**: Enabling `skip_transformer=False` breaks training gradients; running `train_v3_complete()` learns an inverted/collapsed Dirichlet head.
- **Fix**: Reshape `y01.reshape(-1, 1)` in `transformer.py`; reuse `_evidential_loss()` from `resipsc/models/deep.py` if `v3_pipeline.py` is retained.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-10` | `ClassicalEnsemble` Platt Fallback Applies Double-Sigmoid Log Formula
- **Category**: Correctness & Bugs
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct inspection)
- **Location**: `resipsc/models/classical.py:143-150,163-168`
- **Evidence**:
  `classical.py:167`: `p = 1.0 / (1.0 + np.exp(-(a * np.log(np.clip(p, 1e-9, None)) + mu)))` after computing `p = sigmoid(d)`, rather than logistic regression on `d`.
- **Impact**: On tiny/imbalanced folds where `CalibratedClassifierCV` falls back to `_svm_platt`, SVM probability calibration is severely distorted (`a=1.0`, log-odds offset bias).
- **Fix**: Fit `LogisticRegression` on `d.reshape(-1, 1)` during fallback instead of hand-rolled `log(sigmoid(d))`.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-11` | `BioPriorGate.summary()` Substring Bug & `assign_lineage()` Zero-Cell Ectoderm Bias
- **Category**: Correctness & Bugs / Scientific Logic
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct code inspection + Verify 7 check)
- **Location**: `resipsc/models/bio_gate.py:281-289`, `resipsc/features/markers.py:95-107`
- **Evidence**:
  `bio_gate.py:286-288`: checks `if gene in reason:` over `ALL_BLOCKER_GENES` (could match substring `"ALB"` in another symbol or miss strict-vs-all separation).
  `markers.py:102-105`: picks `max(lineage_scores, key=lambda k: scores[k][i])`, so cells with `[0, 0, 0]` across ectoderm/mesoderm/endoderm always default to `"ectoderm"` (or tie-break arbitrarily).
- **Impact**: Uninformative/zero-expression cells inflate `"ectoderm"` counts and bias `dominant_lineage` (`gamma_site=1.08x` vs mesoderm `1.03x`).
- **Fix**: Parse structured blocker lists directly instead of string search in `summary()`; emit `"undetermined"` / `"unassigned"` when max germ-layer marker score `== 0.0`.
- **Effort**: **S** (<0.5 day)

---

#### `BUG-12` | `POST /api/resipsc` Reads `parsed.exit_code` Instead of `parsed.code` on OOM
- **Category**: Correctness & Bugs
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct comparison of `route.ts:157` vs `qc_fast.py:55-58`)
- **Location**: `src/app/api/resipsc/route.ts:157`
- **Evidence**:
  `route.ts:157` checks `(parsed.exit_code as number) === 2 ? 507 : 400`, whereas `qc_fast.py` emits `"code": code` (`Verify 3` & `qc_fast.py _fail`).
- **Impact**: Sync Python memory-guard failures (`code: 2`) return HTTP `400 Bad Request` instead of intended `507 Insufficient Storage`.
- **Fix**: Read `parsed.code` (falling back to child process close `code === 2`).
- **Effort**: **S** (<0.5 day)

---

#### `BUG-13` | `AdaptiveDispositionClassifier` Effective Release Limit `t_rel_eff` Is Mathematically Inert Below 474,400 Cells
- **Category**: Correctness & Bugs / Statistical Design
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Verified algebraically & against `adaptive_threshold.py:112-160`)
- **Location**: `resipsc/validation/adaptive_threshold.py:112-160`
- **Evidence**:
  For `k_eff >= 1` and any `n <= 100,000` (streaming cap), the one-sided 95% Clopper-Pearson upper bound is at least `1 - 0.05^(1/100000) ~ 0.00474%` (`pct_ucl95 >= 0.00474% > release_base_pct = 0.001% >= t_rel_eff`). Conversely, when `k_eff == 0`, line 135 (`elif k_eff > 0 and ...`) skips `t_rel_eff` completely, and line 143 only checks `n < 1500`!
- **Impact**: Scaling `t_rel_eff` between `0.0002%` and `0.001%` via `gamma_power`, `gamma_OOD`, and `gamma_site` (`adaptive_threshold.py:112-114`) has **zero effect on any decision** across the entire `[1, 100,000]` operating range! Every `k_eff >= 1` triggers `HOLD`, and every `k_eff == 0` with `n >= 1500` and stable OOD/drift triggers `RELEASE` regardless of `t_rel_eff`.
- **Fix**: Apply `pct_ucl95 <= t_rel_eff` (or minimum required `n >= ceil(ln(0.05) / ln(1 - t_rel_eff/100))`, ~300k–1.5M cells) honestly if tightening `t_rel_eff` is meant to gate release statistical power, OR clarify in documentation/code that `t_rel_eff` modulates `HOLD`-to-`RELEASE` reporting bounds only when `n` scales higher.
- **Effort**: **S** (<0.5 day)

---

#### `SEC-08` | Unfiltered Server-Side Multipart Extensions & Exposed Unauthenticated Redis Port in Docker Compose
- **Category**: Security
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct code inspection)
- **Location**: `src/app/api/resipsc/route.ts:244-250`, `docker-compose.v3.yml:6-7`
- **Evidence**:
  `route.ts:246` persists uploaded files to `data/uploads/` without checking extension allowlist (`.h5ad`, `.h5`, `.zarr`, `.csv`, `.tsv`, `.mtx`, `.parquet`) before writing to disk; `docker-compose.v3.yml:6-7` binds Redis `"6379:6379"` with no `requirepass` or `maxmemory`.
- **Impact**: Any caller can deposit `.pkl` or arbitrary payloads inside `data/uploads/` (combining fatally with `SEC-02`), and Docker Redis is exposed unauthenticated on the host interface.
- **Fix**: Reject non-allowlisted extensions and verify magic bytes before disk write; bind Redis internally only (remove `ports:`) and configure password/memory limits if Compose v3 is retained.
- **Effort**: **S** (<0.5 day)

---

#### `OPS-02` | High Observed Drift/Failure Rates (`75/78` DRIFTED, `37/108` Failed Audits) & Lack of Worker Reaping
- **Category**: Reliability & Operations
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Observed live SQLite queries in `task-262` & `page.tsx:152`)
- **Location**: `db/calibration.db`, `db/audit.db`, `src/app/page.tsx:152`, `src/app/api/resipsc/jobs/route.ts:102-112`
- **Evidence**:
  `db/calibration.db`: `75 DRIFTED` vs `3 STABLE` (`reference` updated `2026-11-28 11:07:57 UTC`).
  `db/audit.db`: `qc_run_started: 110`, `qc_run_completed: 71`, `qc_run_failed: 37` (~34% historical failure rate).
  `src/app/page.tsx:152`: polls `/api/resipsc/jobs/[jobId]` for `180 * 1s` (3 minutes) then raises client timeout even though detached worker (`max_cells=100,000`) continues running with no timeout, PID tracking, or stale-`RUNNING` cleanup if killed/OOM'd.
- **Impact**: Operational monitoring is drowned in `DRIFTED` alerts (`CalibrationMonitor`), failed jobs leave `RUNNING` zombies in `db/jobs.db`, and legitimate 100k-cell batches taking >3 min appear failed in the browser UI.
- **Fix**: Separate healthy control drift vs expected test-batch variance (`CalibrationMonitor` baseline per product line), record worker PID + heartbeat timestamp in `qc_jobs` with startup stale-job recovery, and increase or uncap client poll duration while `status === "RUNNING"`.
- **Effort**: **M** (1–3 days)

---

#### `TEST-01` | Minimal Test Suite With Relaxed Assertion & Zero API/Frontend/E2E Tests
- **Category**: Testing
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct inspection of `tests/test_v3_suite.py` and repo tree)
- **Location**: `tests/test_v3_suite.py:160`, repo test coverage
- **Evidence**:
  Only 1 Python test file (8 tests) exists. Line 160 asserts `self.assertGreater(float(ev_ood["epistemic"].mean()), float(ev_id["epistemic"].mean()) * 0.8)` — passing even when OOD epistemic uncertainty is 20% *below* ID! Zero tests exist for `.h5`/`.csv`/`.tsv`/`.mtx`/`.parquet` streaming, `qc_fast.py` main CLI, Next.js API routes (security/path checks), or React UI.
- **Impact**: Critical security regressions, CSV transpose corruption, and OOD collapse slipped through tests undetected.
- **Fix**: Add strict OOD separation tests (no `* 0.8` relaxation), format matrix tests (including `n_cells < n_genes` CSVs), concurrent `AuditTrail` stress tests, and Vitest/Playwright route & security regression tests.
- **Effort**: **M** (1–3 days)

---

#### `UX-01` | UI Missing Audit Trail Viewer, Discontinuous Heatmap Midpoint, & ESLint React Hook Errors
- **Category**: UX / Accessibility / i18n
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Direct reading of `elevated-qc-report.tsx:1216-1231`, `page.tsx:450-464`, `layout.tsx:31`, `npm run lint` output)
- **Location**: `src/app/elevated-qc-report.tsx:185,283,1216-1231`, `src/app/page.tsx:132,220,450-464,1217`, `src/app/layout.tsx:31`
- **Evidence**:
  `heatStyle()` (`elevated-qc-report.tsx:1223`) computes `rgb(r - 160*u, g - 100*u, b - 40*u)` so at `t=0.5` (`u=1`) the color hits dark steel-blue `rgb(95, 155, 215)` before snapping abruptly to white `rgb(255, 255, 255)` at `t=0.5001`! `page.tsx` has 5 tabs (`Benchmark`, `Sensitivity`, `QC Report`, `Datasets`, `Calibration`) — no tab exposes `GET /api/audit` to QA users despite the header claiming `21 CFR Part 11 audit trail`. `layout.tsx:31` fetches favicon from `https://z-cdn.chatglm.cn/z-ai/static/logo.svg` (breaks offline hospital intranets). Zero i18n support.
- **Impact**: Gene-expression heatmaps misrepresent mid-expression values visually; QA officers cannot browse or export the Part 11 audit log in the dashboard; React Compiler skips memoization optimizations on hook lint errors.
- **Fix**: Fix `heatStyle()` interpolation to smoothly pass through `rgb(255,255,255)` at `t=0.5`; add an Audit Trail tab wired to `/api/audit`; fix ESLint hook dependency/declaration order (`chunkedUpload` defined before `runQcOnFile`); host static favicon locally under `public/`.
- **Effort**: **M** (1–3 days)

---

#### `DOC-01` | Invalid JSON in `resipsc_v3_train_robust.ipynb` & Non-Reproducible Clean Training Without Drive Data
- **Category**: Domain Module — Notebooks & Reproducibility
- **Severity**: **MEDIUM**
- **Confidence**: **HIGH** (Observed `json.load` `JSONDecodeError` in `task-213` / `task-236`)
- **Location**: `resipsc_v3_train_robust.ipynb:285`, `resipsc_colab_pipeline.ipynb`, `resipsc_v3_train.ipynb`, `scripts/drive_corpus.py:40-42`
- **Evidence**:
  `resipsc_v3_train_robust.ipynb` fails `json.load` (`Expecting value: line 285 column 9`) due to an unquoted commented line (`# print(...)`) inside the `"source"` JSON array; neither remaining `.ipynb` contains execution outputs; `resipsc_colab_pipeline.ipynb` executes `scripts/train_hybrid.py` (which uses V2 synthetic/local splits) while cloning `resipsc-v2`.
- **Impact**: Jupyter/nbformat refuses to open `resipsc_v3_train_robust.ipynb`; training notebooks reference stale repo/APIs and cannot reproduce the 90-study real corpus offline.
- **Fix**: Repair or remove broken `.ipynb` files, verify notebooks via `nbformat.validate`, and add a reproducible script/config downloading public GEO/CELLxGENE datasets without `G:\My Drive`.
- **Effort**: **S** (<0.5 day)

---

### LOW / INFO Findings

#### `QUAL-01` | ESLint Misconfiguration Lint-Bombs `venv/` & `.agents/`, `tsc` Fails on `examples/`, `ruff` Reports 832 Findings
- **Category**: Code Quality & Maintainability
- **Severity**: **LOW**
- **Confidence**: **HIGH** (Observed `npm run lint`, `tsc --noEmit`, `ruff check`)
- **Location**: `eslint.config.mjs:47`, `tsconfig.json:39`
- **Evidence**: `npm run lint` scans `venv/Lib/site-packages/...` and `.agents/`; `tsc` checks `examples/websocket/*.ts(x)`.
- **Fix**: Add `venv/**`, `.agents/**`, and `scripts/**` exclusions to `eslint.config.mjs`, exclude `examples` (or delete unused template) from `tsconfig.json`, and run `ruff check --fix` incrementally on active Python packages.
- **Effort**: **S** (<0.5 day)

---

#### `QUAL-02` | Oversized God Files, 12 Root `fix_*.py` Scripts, & Unused Template Scaffolding
- **Category**: Code Quality & Maintainability
- **Severity**: **LOW**
- **Confidence**: **HIGH** (Line counts & AST inspection)
- **Location**: `resipsc/models/ensemble.py` (1,295 lines), `src/app/page.tsx` (1,405 lines), `src/app/elevated-qc-report.tsx` (1,231 lines), root `fix_*.py` (12 files), `prisma/schema.prisma`, `examples/websocket/`
- **Evidence**: 12 one-off patch scripts (`fix_all_bom.py`, `fix_bench2.py`, etc.), 86.28 MB `resipsc_code.zip`, `upload/` & `tool-results/` prompt logs remain in workspace root alongside unused `User`/`Post` Prisma tables (`db/custom.db` 0 rows).
- **Fix**: Split `ensemble.py` (reporting vs scoring) and React page tabs into cohesive modules; remove scratch `fix_*.py`, `resipsc_code.zip`, `upload/`, `tool-results/`, and unused template code.
- **Effort**: **M** (1–3 days)

---

#### `INFO-01` | EVT GPD Parameters Hit Hard Clamps (`xi=-0.35`, `beta=0.5`) on Production Model
- **Category**: Domain Module — Statistical Calibration
- **Severity**: **INFO**
- **Confidence**: **HIGH** (Inspected live `results/final_model.pkl` `evt_calibrator.__dict__`)
- **Location**: `resipsc/validation/evt.py:68-71`, `results/final_model.pkl`
- **Evidence**: `evt_calibrator` stores `shape=-0.35`, `scale=0.5`, `u_anchor=0.1454223`, `cutoff_prob=0.65` (exact hard bounds of `np.clip(c, -0.35, 0.45)`, `np.clip(scale, 1e-4, 0.5)`, `max_threshold=0.65`). Note also that `_sorted_neg` embeds 14,799 raw float scores directly inside `final_model.pkl`.
- **Fix**: Validate whether GPD empirical exceedances on bounded `[0, 1]` logit-transformed scores (rather than probability space) fit more naturally without hitting parameter clamps.
- **Effort**: **S** (<0.5 day)

---

#### `INFO-02` | `expm1` Auto-Inversion Heuristic Mis-Scales Log2/CPM-Normalized Inputs Without Warning
- **Category**: Domain Module — Data Handling
- **Severity**: **INFO**
- **Confidence**: **MEDIUM** (Static inspection of `preprocessing.py:69-73` & `drive_corpus.py:9`)
- **Location**: `resipsc/data/preprocessing.py:69-73`
- **Evidence**: Assumes any sparse matrix with non-integer probe max in `(0, 16.0]` is natural-log `log1p(x)` and applies `np.expm1` before `CP10k + log1p`.
- **Fix**: Check `adata.uns.get("log1p", {}).get("base")` metadata when present, and emit a `qc_flags` info/warning notice whenever automatic `expm1` inversion triggers.
- **Effort**: **S** (<0.5 day)

---

## PART IV — Phase 5 Verification Summary

| Finding IDs Verified | Verification Method | Result |
|---|---|---|
| `BUG-01`, `BUG-13` | Python simulation with `final_model.pkl` (`sens=0.695, fpr=0.0199`) + live `phase4_results.json` & `vishk_0e6e20ac949d.json` | Confirmed: `raw=1.98%` -> `rg_frac=0.0%`, `decision=HOLD`, `Risk Tier=T1`; `t_rel_eff` redundant for `n < 474k`. |
| `BUG-03` | Live `load_pickle("results/final_model.pkl").predict_evidential()` on 100 `N(0, 3.5)` vectors | Confirmed: `mean_epistemic=0.1254`, `max=0.2534`, `0.0% > 0.45`. |
| `BUG-02` | `scripts.qc_fast.open_chunk_stream()` on temporary `10 cells x 60 genes` CSV | Confirmed: transposed to `60 cells x 10 genes` with `Cell_0..Cell_2` as `var_names`. |
| `BUG-05` | `CalibrationMonitor.check(np.zeros(1000))` in temp SQLite DB + code check `calibration_api.py:44` | Confirmed: `KL=13.8152`, `KS=1.0`, yet returns `'status': 'STABLE'`. |
| `SEC-05` | 8-thread concurrent `AuditTrail.log()` stress test + full-vs-1MB hash check on `pbmc3k_raw.h5ad` | Confirmed: `chain_intact=False, broken_at_event=2`; `1<<20` hash differs from full SHA-256 (`equal=False`). |
| `SEC-02` | `resipsc.utils.io.load_joblib()` on crafted `__reduce__` payload | Confirmed: `eval` probe executed **before** `ValueError` raised. |
| `ARCH-01`, `BUG-06` | `ast.parse`, module `importlib` probes, `mypy` diagnostic on `cli.py:42` | Confirmed: 3 `SyntaxError`s, `ModuleNotFoundError`s, `tuple.get` `attr-defined`. |
| `SEC-01`, `SEC-03`, `SEC-04`, `BUG-04`, `SCI-01..05` | Exact code-path + artifact tracing (`results/*.json`, DB queries) | High-confidence verified statically and against runtime artifacts. |
