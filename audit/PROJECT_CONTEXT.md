# RESiPSC Project Context (AI Agent Brief)

- **Purpose**: Single-cell RNA-seq QC platform detecting residual pluripotent stem cells (PSCs) in stem-cell therapies (`RELEASE` / `HOLD` / `QUARANTINE`), with 22-site teratoma priors, 14-page PDFs, and SHA-256 audit logs. **Research Use Only — NOT FDA-cleared.**
- **Tech Stack**:
  - **UI/API**: Next.js `16.4.0` (React 19, Tailwind, Recharts, shadcn/ui) spawning Python workers via Node `child_process.spawn`.
  - **ML Runtime**: Python `3.13.14` (`./venv/Scripts/python.exe`), PyTorch `2.14.1` (CPU VAE + Evidential Dirichlet MLP), XGBoost `2.1.3`, scikit-learn `1.9.1`, `anndata` `0.13.4`, `zarr` `3.4.1`, `reportlab` `4.2.5`.
  - **Storage**: SQLite WAL DBs `db/audit.db`, `db/calibration.db`, `db/jobs.db`; `results/final_model.pkl` (3.90 MB, 1,500 genes); `results/qc_reports/*.json`. (`db/custom.db` + `prisma/schema.prisma` are unused template tables.)

## Directory Map (Active vs Broken/Excluded)
- `resipsc/`: Active ML package (`models/ensemble.py`, `models/bio_gate.py`, `models/classical.py`, `models/deep.py`, `features/vae_encoder.py`, `validation/{adaptive_threshold,evt,calibration,comparability}.py`, `compliance/audit.py`, `jobs/queue.py`). *Ignore/broken*: `scvi_trainer.py`, `gating_layer.py`, `training/v3_pipeline.py`, `data/real_acquisition.py`.
- `scripts/`: Active CLI workers (`qc_fast.py`, `qc_jobs.py`, `audit_api.py`, `audit_sign.py`, `calibration_api.py`, `comparability_api.py`, `render_qc_pdf.py`) + training/benchmarks (`drive_corpus.py`, `train_drive_all.py`, `run_phase4_validation.py`, `run_master_benchmark.py`).
- `src/app/` & `src/app/api/`: Active SPA (`page.tsx`, `elevated-qc-report.tsx`) + 10 RESiPSC Route Handlers + `src/lib/resipsc-server.ts`.
- `src/api/*`, `src/streaming/*`, `src/migration.py`, `src/config/v3_settings.py`, `Dockerfile.v3`, `docker-compose.v3.yml`, `run_v3_pipeline.py`: **BROKEN / UNWIRED** microservice skeleton (`SyntaxError`s, 0-byte settings, missing `fastapi`/`scvi`).
- `tests/`: `test_v3_suite.py` (8 Python tests) + Linux shell tests.
- `nextflow/`: `main.nf` & `nextflow.config` (DSL2 pipeline).
- `examples/`, `upload/`, `tool-results/`, root `fix_*.py`, `.agents/`: Template/logs/ECC scaffolding — do not treat as app logic.

## Exact Working Commands (Windows PowerShell)
- **Start Web UI/API**: `npx next dev -p 3000` *(do NOT run `npm run dev` or `bun` — scripts require Linux `tee`/`bun`)*.
- **Run All Tests (clean, no DB mutations)**: `.\venv\Scripts\python.exe -B -m unittest tests/test_v3_suite.py -v`
- **Run Single Test**: `.\venv\Scripts\python.exe -B -m unittest tests.test_v3_suite.TestPhase1BiologicalGateAndSparsePrep.test_biogate_preserves_psc_and_damps_terminal_somatic -v`
- **Run Streaming QC Safely (read-only on `calibration.db`)**: `.\venv\Scripts\python.exe scripts/qc_fast.py --input data/pbmc3k_raw.h5ad --batch-id TEST --no-cal --save 0`
- **Verify Audit Chain**: `.\venv\Scripts\python.exe -m resipsc.cli audit verify`
- **Typecheck**: `npx tsc --noEmit --incremental false` *(expect 2 missing-pkg errors only in `examples/websocket/`)*.

## Critical Conventions & Gotchas
- **`DATABASE_URL` Must Be Stripped**: Child Python processes crash on `anndata` import if `DATABASE_URL` is set (`pydantic-settings` conflict). Handled in `src/lib/resipsc-server.ts`, `scripts/sitecustomize.py`, and `resipsc/__init__.py`.
- **Last-Line JSON IPC**: Worker scripts log text then emit 1 JSON object on the final stdout line (`parseLastJsonLine()` in Node).
- **Rogan-Gladen + `final_model.pkl` Gotcha**: With `fpr=0.0199` in `results/final_model.pkl`, raw PSC fractions `< 1.99%` clip to `estimated_psc_fraction = 0.0` (`T1`) and prevent `QUARANTINE` (`1.0%–1.98%`).
- **CSV Transpose Bug**: `qc_fast.py` & `calibration_api.py` transpose CSV/TSV/Parquet whenever `n_rows < n_cols` — breaks valid cells-by-genes tables when `n_cells < n_genes`.
- **`python -m resipsc.cli qc` Broken**: Line 37 fails `AttributeError` unpacking `(report, probs)`. Use `scripts/qc_fast.py`.
- **Dead OOD Epistemic Gate**: `LayerNorm` keeps `epistemic < 0.26` even on random noise, below `adaptive_epistemic_crit = 0.45`.
- **Tracked Dirty/Runtime Files**: `.env`, `db/{audit,calibration,custom}.db`, and `results/final_model.pkl` are git-tracked.
- **No Auth / Security Boundary**: ALL HTTP routes lack auth/RBAC; `/api/resipsc/report-pdf`, `/api/comparability`, `/api/calibration`, and `/api/audit?export_csv=` lack path containment + pickle safety.

## Fragile Areas & "NEVER DO" Rules
- **NEVER** deploy directly to untrusted networks without adding auth + fixing `report-pdf`/`comparability`/`calibration`/`audit` path traversal & pickle RCE (`load_joblib`).
- **NEVER** call `AuditTrail.log()` from concurrent processes/threads (`audit.py:98` races `_head()` and corrupts `db/audit.db`).
- **NEVER** trigger `POST /api/resipsc/chunk` if files in `data/uploads/assembled/` are >2h old (sweeps and deletes `assembled/`).
- **NEVER** trust `next.config.ts` build safety (`ignoreBuildErrors: true`) or `eslint .` (29 rules `"off"`, scans `venv/`).
- **NEVER** rely on `requirements.txt` (`scikit-learn==1.5.2`), `Dockerfile.v3` (broken `$PATH`), or `resipsc_v3_train_robust.ipynb` (invalid JSON).
- **NEVER** modify `AGENTS.md` Next.js rules block or mutate tracked `db/*.db` without backups (`audit.db` is hash-chained).
