# Remediation Roadmap

Prioritized sequence of fixes referencing Finding IDs in [`audit/03_AUDIT_REPORT.md`](file:///e:/resipsc%20v2%20final%201/audit/03_AUDIT_REPORT.md).

---

## NOW — This Week (Security Blockers, Data Corruption, & Silent Disposition Bugs)

| Order | Step | Finding IDs | Effort | Dependencies | Acceptance Check |
|---:|---|---|---|---|---|
| 1 | **Lock Down Path Traversal & Upload Surface**: Add canonical `realpathSync` root jails to `/api/resipsc/report-pdf` (`results/qc_reports` only), `/api/comparability` (`results/` `.pkl` allowlist or HMAC check), `/api/calibration`, `/api/audit?export_csv=` (basename or inline CSV download), and validate allowed file extensions + magic bytes on multipart upload. | `SEC-02`, `SEC-03`, `SEC-04`, `SEC-08` | **S–M** | None | Automated negative route tests verify `400`/`403` for `..`, absolute external paths, and `.pkl` uploads. |
| 2 | **Fix Rogan-Gladen Zero-Clipping & Quarantine Thresholding**: Compute clean-somatic FPR strictly from terminal controls (`~0.0`), trigger `QUARANTINE` cleanly above `1.0%` using calibrated + raw conservative bounds, and expose both raw and Bayesian/Wilson intervals in reports. | `BUG-01`, `BUG-13` | **M** | Agree clinical cutoff rule (`05_OPEN_QUESTIONS`) | Re-running `1.0%–1.98%` contaminated spike-in batches yields `QUARANTINE` / non-zero `estimated_psc_fraction`, never `T1 0.0%`. |
| 3 | **Fix File Stitching, CLI, & Drift Reporting Bugs**: Exclude `assembled/` in `chunk/route.ts`, truncate/temp-rename in `assemble/route.ts`, return `drift_status` cleanly in `calibration_api.py`, fix `cli.py:37` unpacking, fix `parsed.code` in `resipsc/route.ts:157`, and inspect marker symbols before CSV/Parquet transposing. | `BUG-02`, `BUG-04`, `BUG-05`, `BUG-06`, `BUG-12` | **S** | None | `python -m resipsc.cli qc` succeeds; `10x60` CSV keeps `obs=10, vars=60`; retry upload keeps exact byte size. |
| 4 | **Harden Audit Chain Integrity**: Wrap `AuditTrail._head()` + `INSERT` in SQLite `BEGIN IMMEDIATE` transactions, hash full input files (not first 1 MiB), and record report SHA-256 before/after signing. | `SEC-05` | **M** | None | 8-thread concurrent `AuditTrail.log()` stress test returns `chain_intact: True`. |
| 5 | **Quick Repo & Hygiene Wins**: Commit `LICENSE` (MIT), untrack `.env` & SQLite DBs (keep `.env.example`), update `npm audit` critical/high packages (`next`, `zod`, `sharp`), exclude `venv/` & `.agents/` from ESLint, fix `heatStyle()` midpoint (`elevated-qc-report.tsx:1223`). | `SEC-06`, `SEC-07`, `REPO-01`, `QUAL-01`, `UX-01` | **M** | Verify UI & API compatibility after Next upgrade | `npm audit` shows 0 critical; `npm run lint` and `tsc --noEmit` exit `0`. |

---

## NEXT — This Month (Authentication, Scientific Validity, Testing, & CI)

| Order | Step | Finding IDs | Effort | Dependencies | Acceptance Check |
|---:|---|---|---|---|---|
| 6 | **Add Authentication, RBAC & Real Part 11 Re-Auth**: Wire `next-auth` (or enterprise SSO/OIDC) across all `/api/*` routes; derive Part 11 `signer` server-side from verified user sessions; restrict `/api/audit/sign` & `/api/comparability` to QA roles. | `SEC-01` | **L** | Step 1 | Unauthenticated API requests return `401`; non-QA `POST /api/audit/sign` returns `403`. |
| 7 | **Eliminate Benchmark Leakage & Mislabeling**: Rerun 100k-cell spike-in titration strictly out-of-fold (or on truly unseen cohorts); fix Fold-1 supervised gene leakage (`run_master_benchmark.py:459`); evaluate ICH Q5E comparability symmetrically via `score_chunk` on unseen data; verify/fix `ESC-77h` labels & `y_arr` masking in `drive_corpus.py`. | `SCI-01`, `SCI-02`, `SCI-03`, `SCI-04` | **M** | Access to cached/source datasets | Recomputed out-of-fold LOD, DeLong tests, and `manuscript_draft.md` figures match leak-free code. |
| 8 | **Calibrate OOD Detection & Biological Risk Scoring**: Remove final-layer `LayerNorm` bottleneck in `_EvidentialMLPNet` or combine latent distance/reconstruction error for OOD gating; weight teratoma `abs_risk` by `lineage_probability`; fix `BioPriorGate.summary()`, `assign_lineage()`, `pipeline.py`, `classical.py`, `spikein.py`, `benchmark.py`, `transformer.py`. | `BUG-03`, `BUG-07`, `BUG-08`, `BUG-09`, `BUG-10`, `BUG-11`, `SCI-05` | **M** | Step 7 benchmark harness | Noise OOD `N(0, 3.5)` & unknown cell types trigger >95% OOD alarm cleanly (`OOD AUC >= 0.85`). |
| 9 | **Retire or Repair Broken V3 Microservice Skeleton & Unify Manifests**: Archive or fix `src/api/*`, `src/streaming/*`, `src/migration.py`, `v3_settings.py`, `Dockerfile.v3`, `resipsc_v3_train*.ipynb`, `requirements*.txt`, and `pyproject.toml`. | `ARCH-01`, `OPS-01`, `DOC-01` | **M** | Owner decision (`05_OPEN_QUESTIONS`) | Clean Docker build + `pip install .` + zero `SyntaxError`s across entire repo. |
| 10 | **Stand Up CI/CD & Test Suite Expansion**: Add GitHub Actions running `unittest`/`pytest`, `ruff`, `mypy`, `tsc`, `eslint`, `next build` (remove `ignoreBuildErrors`), and Playwright/API route security + UI tests; fix `test_v3_suite.py:160` (`0.8x` hack) and add Audit Trail UI tab + worker heartbeats. | `TEST-01`, `OPS-01`, `OPS-02`, `UX-01` | **M–L** | Steps 3, 5, 6, 9 | Green CI workflow on clean runner; >80% Python + API route test coverage. |

---

## LATER — Quarter / Pre-Submission Hardening

| Order | Step | Finding IDs | Effort | Dependencies | Acceptance Check |
|---:|---|---|---|---|---|
| 11 | **Replace Pickle Serialization With Safe Format**: Migrate `ResipscEnsemble` inference artifacts from `.pkl` to ONNX/safetensors + JSON parameter manifests to eliminate pickle attack surface completely. | `SEC-02`, `INFO-01` | **L** | Steps 2, 8 | Inference runtime never calls `pickle.load` or `joblib.load`. |
| 12 | **Orthogonal Wet-Lab Validation & Multi-Language/A11y Polish**: Generate physical ddPCR / flow-cytometry / clonogenicity paired validation benchmarks; split god files (`ensemble.py`, `page.tsx`, `elevated-qc-report.tsx`); scrub git history before open-source publishing. | `QUAL-02`, `SEC-07`, `UX-01`, `INFO-02` | **L** | Wet-lab study | Clinical parity report published; clean git clone `<10 MB`. |
