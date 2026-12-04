# Executive Summary — RESiPSC (`resipsc`) Audit

**Verdict: PROTOTYPE / ALPHA — NOT PRODUCTION- OR REGULATED-USE READY.**
RESiPSC (`v3.0.0`, Research Use Only) delivers a working single-host scRNA-seq QC workstation (`Next.js 16` + Python `ResipscEnsemble`: XGBoost/RF/LinearSVC + VAE + Evidential Dirichlet MLP + Biological Prior Gate + EVT tail cutoff `0.65` + SQLite WAL queue/audit logs) that passes its 8-test Python suite (`8/8 OK`). However, critical unauthenticated security holes (arbitrary file read, pickle RCE, forgeable Part 11 e-signatures), a prevalence zero-clipping defect masking `<1.99%` PSCs as `0.0%` (`T1` / no `QUARANTINE`), severe train/test leakage in the 100k-cell `0.001%` LOD claim, and an abandoned syntax-broken microservice skeleton (`src/api/*`) block clinical, SaaS, or public release.

## Scorecard (0–5)

| Dimension | Score | Dimension | Score |
|---|---:|---|---:|
| 1. Correctness & Bugs | 2.0 | 8. Dependencies & Supply Chain | 1.5 |
| 2. Security | 1.0 | 9. DevOps & Delivery | 1.0 |
| 3. Architecture & Design | 2.0 | 10. Documentation & Onboarding | 2.0 |
| 4. Code Quality & Maintainability | 2.0 | 11. Repository & Open-Source Hygiene | 1.0 |
| 5. Testing | 1.5 | 12. UX / Accessibility / i18n | 2.5 |
| 6. Performance & Scalability | 3.0 | **Domain: Scientific / ML / Bio** | **2.0** |
| 7. Reliability & Operations | 2.0 | **Composite Mean** | **1.8 / 5.0** |

## Top 10 Risks
1. **`SEC-01` (CRIT)** — Zero auth/RBAC across all 12 Next.js routes; anyone can forge 21 CFR Part 11 signatures.
2. **`SEC-02` (CRIT)** — Unsanitized model paths in `/api/comparability` & `/api/calibration` enable Pickle RCE (`load_joblib`).
3. **`SEC-03` (CRIT)** — `GET /api/resipsc/report-pdf?path=...` allows arbitrary local file access/traversal.
4. **`BUG-01` (CRIT)** — Rogan-Gladen subtraction (`fpr=0.0199`) zeros `<1.99%` PSCs to `0.0%` (`T1`) and blocks `QUARANTINE` at `1.0%–1.98%`.
5. **`SCI-01` (CRIT)** — `100,000`-cell `0.001%` LOD sweep scores `final_model.pkl` on exact/CP10k-invariant copies of its training cells.
6. **`BUG-02` (HIGH)** — CSV/TSV/Parquet with `n_cells < n_genes` silently transpose (`Cell_0` treated as genes).
7. **`SEC-05` (HIGH)** — `AuditTrail.log()` TOCTOU race breaks the SHA-256 chain under concurrent threads; `1 MiB` partial input hashing.
8. **`BUG-03` (HIGH)** — `LayerNorm` collapses Evidential OOD epistemic uncertainty (`0%` flagged at `0.45` on `N(0, 3.5)` noise).
9. **`BUG-04` (HIGH)** — `/api/resipsc/chunk` deletes `data/uploads/assembled/` after 2h; `assemble` appends bytes on retry.
10. **`OPS-01` / `REPO-01` (HIGH)** — Zero CI/CD, broken `Dockerfile.v3` (`$PATH` wipe), `next@16.4.0` critical CVE, missing `LICENSE`.

## Top 10 Quick Wins (< 0.5 Day Each)
1. Jail `/api/resipsc/report-pdf`, `/api/calibration`, `/api/comparability`, `/api/audit?export_csv=` via `realpath` containment (`SEC-02/03/04`).
2. Exclude `"assembled"` from chunk cleanup sweep and write stitched files atomically (`BUG-04`).
3. Stop overwriting `"STABLE"`/`"DRIFTED"` with `"ok"` in `scripts/calibration_api.py:44` (`BUG-05`).
4. Fix `report, _ = run_qc(...)` unpacking crash in `resipsc/cli.py:37` (`BUG-06`).
5. Detect CSV/Parquet orientation via marker gene lookup instead of `shape[0] < shape[1]` (`BUG-02`).
6. Fix `parsed.code` check in `src/app/api/resipsc/route.ts:157` (`BUG-12`).
7. Wrap `AuditTrail._head()` + `INSERT` inside SQLite `BEGIN IMMEDIATE` transaction (`SEC-05`).
8. Include `lineage_probability` in teratoma `abs_risk` (`ensemble.py:1193`, `SCI-05`) and fix `BioPriorGate.summary()` (`BUG-11`).
9. Fix `run_master_benchmark.py:459` leak-free gene selection (`SCI-02`), `spikein.py:39` typo (`BUG-08`), `transformer.py:96` shape (`BUG-09`).
10. Add `LICENSE` (MIT), exclude `venv/`/`.agents/` in `eslint.config.mjs` & `examples/` in `tsconfig.json`, and fix `heatStyle()` midpoint (`UX-01`).

## Biggest Unknowns
- **True Out-of-Sample `0.001%` LOD**: Real-world generalization at 1:100,000 dilution without training-cell reuse is **unmeasured**.
- **Production Next.js Bundle**: Full `next build` could not complete cleanly inside a symlinked temp copy (Turbopack symlink panic; webpack build timed out) with `ignoreBuildErrors: true`.
- **Architecture Direction**: Unclear whether the team intends to revive `src/api/*` (FastAPI/Celery/scVI) or retire it in favor of the SQLite WAL pipeline (`audit/05_OPEN_QUESTIONS.md`).
- **Training Data Access**: Raw 229 biological datasets live on developer-local `G:\My Drive\...`; provenance/redistribution rights are unverified.
