# RESiPSC (`resipsc`) — Complete Project Knowledge Base

> **Audience**: A new engineer or AI agent onboarding onto `e:\resipsc v2 final 1` cold.
> **Scope & Truthfulness**: Every path, symbol, config default, endpoint, and behavior below is derived from direct inspection of the repository source and runtime artifacts. Anything inferred is labeled **`[INFERRED]`**; anything not executed end-to-end is labeled **`[UNVERIFIED]`**.

---

## PART I — 5-Minute Overview

### What Problem This Project Solves
**RESiPSC** (*Residual Pluripotent Stem Cell Detection*) detects residual undifferentiated pluripotent stem cells (PSCs — hESCs / hiPSCs) inside stem-cell-derived regenerative therapy products using single-cell RNA-seq (scRNA-seq). Residual PSCs carry tumorigenic (teratoma) risk under FDA 21 CFR 1271 and EMA EMEA/CHMP/410869/2006 guidelines. The system:
1. Scores individual cells (`p ∈ [0, 1]`) from raw or log-normalized scRNA-seq matrices (`.h5ad`, 10x `.h5`, `.zarr`, `.csv`, `.tsv`, `.mtx`, `.parquet`) up to 100,000 cells via 2,000-cell chunk streaming.
2. Applies a **Bi-Directional Biological Prior Gate** (`BiologicalPriorGate`) to suppress ambient pluripotency noise in mature somatic lineages without attenuating true PSCs.
3. Quantifies per-cell **Dirichlet uncertainty** (`aleatoric` ambiguity + `epistemic` vacuity via VAE + Evidential MLP), fits an **Extreme Value Theory (EVT)** Generalized Pareto upper-tail cutoff (`0.65`), adjusts fraction estimates via Rogan-Gladen affine correction, and classifies batch disposition (`RELEASE`, `HOLD`, or `QUARANTINE`) via **`AdaptiveDispositionClassifier`**.
4. Provides a Next.js 16 operational QC dashboard, orthogonal pluripotency cross-checks, germ-layer & 22-site teratoma risk projections, 14-page ReportLab PDF export, ICH Q5E comparability checks, SQLite calibration drift monitoring, and SHA-256 hash-chained 21 CFR Part 11 audit logs + e-signatures.
5. **Intended Use**: Explicitly **Research Use Only — NOT FDA-cleared** (`paper/manuscript_draft.md:10`, `resipsc/compliance/model_card.py:43`).

### Critical Architectural Reality: Two Divergent "V3" Codepaths
A newcomer will immediately notice contradictory files claiming "V3":
1. **Production Working System (`v3.0.0`)** — Active & tested (`tests/test_v3_suite.py`, commits `99a3245`, `7aec5bf`):
   - **Frontend/BFF**: Next.js `16.4.0` App Router (`src/app/page.tsx`, `src/app/elevated-qc-report.tsx`) + 10 RESiPSC Route Handlers (`src/app/api/*`) spawning Python subprocesses via `src/lib/resipsc-server.ts`.
   - **ML Engine & CLI Workers**: `resipsc/` (`ResipscEnsemble` in `resipsc/models/ensemble.py`) + `scripts/qc_fast.py`, `scripts/qc_jobs.py`, `scripts/audit_*.py`, `scripts/calibration_api.py`, `scripts/comparability_api.py`, `scripts/render_qc_pdf.py`.
   - **Storage**: 3 operational SQLite WAL databases (`db/audit.db`, `db/calibration.db`, `db/jobs.db`), serialized model pickle `results/final_model.pkl` (3.90 MB, 1,500 genes), JSON QC reports in `results/qc_reports/`, Nextflow pipeline `nextflow/main.nf`.
2. **Abandoned/Broken V3 Microservice Skeleton** — Non-functional scaffolding (`09ebbf7`, `2da61ad`):
   - `src/api/{main,inference_service,celery_app,tasks}.py`, `src/streaming/{loader,streaming_engine,worker_interface}.py`, `src/migration.py`, `src/config/v3_settings.py` (0 bytes), `Dockerfile.v3`, `docker-compose.v3.yml`, `resipsc/models/{scvi_trainer,gating_layer}.py`, `resipsc/data/real_acquisition.py`, `resipsc/training/v3_pipeline.py`, `run_v3_pipeline.py`.
   - **Status**: Unwired from Next.js; fails import/compilation due to literal `\"` syntax errors, empty `v3_settings.py`, missing `scvi`/`fastapi`/`celery` in `venv`, and broken training tensor math. Treat as legacy/incomplete scaffolding unless intentionally reviving a microservice split.

### Quick Stack & Directory Map

| Layer | Technology | Entry / Location |
|---|---|---|
| Web UI | Next.js `16.4.0`, React `19`, Tailwind CSS, shadcn/ui, Recharts | `src/app/page.tsx`, `src/app/elevated-qc-report.tsx`, `src/components/ui/*` |
| API Bridge | Next.js Node runtime Route Handlers -> `child_process.spawn` | `src/app/api/**`, `src/lib/resipsc-server.ts` |
| ML Core | Python `3.13.14` (`venv`), PyTorch `2.14.1`, XGBoost `2.1.3`, scikit-learn `1.9.1`, `anndata` `0.13.4`, `scanpy` `1.12.4`, `zarr` `3.4.1`, `reportlab` `4.2.5` | `resipsc/`, `scripts/` |
| Databases | SQLite (WAL) for Audit/Calibration/Jobs; Prisma + `db/custom.db` unused | `db/{audit,calibration,jobs,custom}.db`, `prisma/schema.prisma` |
| Workflows / Infra | Nextflow DSL2 (`nextflow/main.nf`), Caddy (`Caddyfile`), Z.ai shell scripts (`.zscripts/`) | `nextflow/`, `.zscripts/`, `Dockerfile` |

---

## PART II — 30-Minute Architecture

### 1. System Context Diagram

```mermaid
flowchart LR
    Operator["QA / Operator / Researcher<br/>(Browser UI)"] -->|HTTP/JSON, Multipart,<br/>Chunked Binary| NextApp["Next.js 16 App & API<br/>src/app/* (No Auth)"]
    CLIUser["Bioinformatician / Nextflow"] -->|"CLI subprocess"| PyScripts["Python Workers<br/>scripts/qc_fast.py, qc_jobs.py"]
    NextApp -->|"child_process.spawn<br/>(DATABASE_URL stripped)"| PyScripts
    NextApp -->|"Reads JSON/CSV/Files"| ResultsDir[("results/<br/>final_model.pkl, qc_reports/*.json")]
    NextApp -->|"Writes uploaded binary chunks"| UploadsDir[("data/uploads/<br/>& assembled/*.h5ad")]
    PyScripts -->|"Reads/Writes"| DBs[("SQLite WAL DBs<br/>db/audit.db, calibration.db, jobs.db")]
    PyScripts -->|"Loads model & writes reports"| ResultsDir
    TrainOffline["Offline Training Scripts<br/>drive_corpus.py, train_drive_all.py"] -->|"Local G:\\My Drive<br/>(external, developer-only)"| ExtData["90 Public scRNA-seq Studies<br/>(229 raw files)"]
    TrainOffline -->|"Writes .npz cache & .pkl"| DataCache[("data/drive_extracted/*.npz<br/>& results/final_model.pkl")]
    Prisma["Prisma Client (src/lib/db.ts)"] -.->|"Unused in active routes"| CustomDB[("db/custom.db<br/>0 rows")]
```

### 2. Module & Boundary Map

```mermaid
flowchart TB
    subgraph Frontend ["src/app (Client Components)"]
        Page["page.tsx (1405 lines)<br/>Upload/Path/Demo, Job Poller,<br/>Benchmarks, Drift, Comparability"]
        ReportView["elevated-qc-report.tsx (1231 lines)<br/>Disposition, PCA/Heatmap, Teratoma Sites,<br/>Part 11 E-Sign Modal, PDF Download"]
    end

    subgraph BFF ["src/app/api/** (Node.js Route Handlers)"]
        R_Resipsc["/api/resipsc (GET benchmarks, POST sync QC)"]
        R_Jobs["/api/resipsc/jobs & [jobId] (Async SQLite Queue)"]
        R_Upload["/api/resipsc/chunk & /assemble"]
        R_Batches["/api/resipsc/batches & /report-pdf"]
        R_Gov["/api/audit, /api/audit/sign, /api/calibration, /api/comparability"]
        Helper["src/lib/resipsc-server.ts<br/>PROJECT_ROOT, pythonBin(), runPython(), assertMemory()"]
    end

    subgraph Workers ["scripts/ (CLI Subprocesses)"]
        QCFast["qc_fast.py (Chunked Streamer & Runner)"]
        QCJobs["qc_jobs.py (JobQueue Enqueue & Detached Worker)"]
        GovScripts["audit_api.py, audit_sign.py, calibration_api.py,<br/>comparability_api.py, render_qc_pdf.py"]
        TrainBench["drive_corpus.py, train_drive_all.py,<br/>run_master_benchmark.py, run_phase4_validation.py, close_all_gaps.py"]
    end

    subgraph CorePkg ["resipsc/ (Domain & ML Package)"]
        Ensemble["models/ensemble.py (ResipscEnsemble)"]
        Models["models/classical.py, deep.py, bio_gate.py, transformer.py"]
        Features["features/vae_encoder.py, embedding.py, markers.py"]
        Preproc["data/preprocessing.py, synthetic.py"]
        Val["validation/adaptive_threshold.py, evt.py, calibration.py, comparability.py"]
        Comp["compliance/audit.py, fmea.py, model_card.py, pccp.py, comparability_report.py"]
        JobsLib["jobs/queue.py (JobQueue)"]
        Utils["utils/{io,memory,logging,seed,joblib_utils}.py"]
    end

    Page --> R_Resipsc & R_Jobs & R_Upload & R_Batches & R_Gov
    ReportView --> R_Batches & R_Gov
    R_Resipsc & R_Jobs & R_Upload & R_Batches & R_Gov --> Helper
    Helper --> QCFast & QCJobs & GovScripts
    QCFast --> Ensemble & Preproc & Val & Comp & Utils
    QCJobs --> JobsLib & QCFast & Comp
    GovScripts --> Comp & Val & Utils
    Ensemble --> Models & Features & Val
    Models --> Features
```

### 3. Key Sequence Flows

#### Flow A: Asynchronous Chunked Streaming QC (`POST /api/resipsc/jobs`)
```mermaid
sequenceDiagram
    participant UI as Browser (page.tsx)
    participant API as /api/resipsc/jobs
    participant QCLI as scripts/qc_jobs.py
    participant QDB as db/jobs.db (WAL)
    participant Worker as Detached Worker (qc_jobs.py --run-job)
    participant CalDB as db/calibration.db
    participant AudDB as db/audit.db

    UI->>API: POST {file_path, batch_id, max_cells, chunk_size}
    API->>API: assertMemory() (>=400MB) + sanitizePathUnderRoot()
    API->>QCLI: runPython(--enqueue --input <absPath> --batch-id)
    QCLI->>QDB: INSERT qc_jobs (status=QUEUED)
    QCLI-->>API: {"status":"ok","job":{job_id}}
    API->>Worker: spawn(..., {detached:true, stdio:"ignore"}).unref()
    API-->>UI: 202 {status:"queued", job}
    loop Every 1s (max 180 polls = 180s)
        UI->>API: GET /api/resipsc/jobs/[jobId]
        API->>QCLI: runPython(--status jobId)
        QCLI->>QDB: SELECT * FROM qc_jobs
        QCLI-->>UI: {status:"RUNNING", chunks_done, progress_pct}
    end
    Worker->>AudDB: AuditTrail.log("qc_job_started")
    loop Per 2,000-cell chunk (<= 100k cells)
        Worker->>Worker: model.score_chunk(a_chunk)
        Worker->>QDB: UPDATE chunks_done, progress_pct
    end
    Worker->>CalDB: CalibrationMonitor.check(p_all)
    Worker->>Worker: model.aggregate_streaming_chunks() -> qc_report_dict
    Worker->>Results: save_json -> results/qc_reports/<batch>_<hash12>.json
    Worker->>QDB: UPDATE status="COMPLETED", result_json=...
    Worker->>AudDB: AuditTrail.log("qc_job_completed")
```

#### Flow B: Large-File Browser Chunked Upload (`> 5 MB`)
```mermaid
sequenceDiagram
    participant UI as Browser (page.tsx)
    participant ChunkAPI as /api/resipsc/chunk
    participant Disk as data/uploads/<uploadId>/
    participant AsmAPI as /api/resipsc/assemble
    participant QCFast as scripts/qc_fast.py

    Note over UI: File > 5 MB triggers 1 MB sequential slices (MAX_PARALLEL=1)
    loop i = 0 .. totalChunks-1
        UI->>ChunkAPI: POST binary slice + headers (x-upload-id, x-chunk-index, x-total-chunks)
        ChunkAPI->>ChunkAPI: Clean dirs in data/uploads/ with mtime > 2h [BUG: includes assembled/]
        ChunkAPI->>Disk: writeFileSync(part_XXXXXX.bin)
        ChunkAPI-->>UI: 200 {received_chunks}
    end
    UI->>AsmAPI: POST {uploadId, fileName, batchId}
    AsmAPI->>AsmAPI: freemem check (>= max(400, 0.8*MB))
    loop Sequential chunk stitch (~1 MB RAM)
        AsmAPI->>Disk: readFile(part) -> appendFile(assembled/<uploadId>_<safeName>)
    end
    AsmAPI->>Disk: rmSync(sessionDir)
    AsmAPI->>QCFast: spawn(--input finalPath --batch-id batchId)
    QCFast-->>AsmAPI: JSON report on last stdout line
    AsmAPI-->>UI: 200 QCReport
```

#### Flow C: 21 CFR Part 11 Electronic Signature (`POST /api/audit/sign`)
```mermaid
sequenceDiagram
    participant QA as Reviewer (elevated-qc-report.tsx)
    participant SignAPI as /api/audit/sign
    participant SignPy as scripts/audit_sign.py
    participant AudDB as db/audit.db
    participant Rpt as results/qc_reports/*.json

    QA->>SignAPI: POST {batch_id, signer, role, meaning, reason, report_path}
    SignAPI->>SignAPI: sanitizeReportPath() (no auth check!)
    SignAPI->>SignPy: runPython(--batch-id --signer --role --meaning ...)
    SignPy->>Rpt: load_json(report_path) -> extract report_id & decision
    SignPy->>AudDB: AuditTrail.log("electronic_signature_applied", user_id=signer)
    SignPy->>Rpt: append signature to report_metadata.electronic_signatures & save_json()
    SignPy-->>SignAPI: {"status":"ok", signature, electronic_signatures}
    SignAPI-->>QA: 200 JSON (PDF generator now embeds signature page)
```

### 4. ML Inference & Disposition Data Flow

```mermaid
flowchart LR
    Raw["Input Chunk (AnnData <=2000 cells)<br/>.h5ad/.h5/.zarr/.csv/.tsv/.mtx/.parquet"] --> Norm["normalize_anndata()<br/>Ensembl->HGNC, expm1 if prelogged,<br/>CP10k + log1p (sparse CSR)"]
    Norm --> Align["align_to_genes(1500)<br/>Exact column alignment,<br/>missing genes = 0.0"]
    Align --> Scale["scale_with(train_mu, train_sd)<br/>Standardized matrix Xs (N x 1500)"]

    Scale --> Classical["ClassicalEnsemble (weight 0.60)<br/>XGBoost(0.50) + RF(0.25) + Calibrated LinearSVC(0.25)"]
    Scale --> Deep["VAEEncoder (1500 -> 32 latent)<br/>-> StandardScaler -> _EvidentialMLPNet<br/>Dirichlet alphas = softplus(z) + 1 (weight 0.40)"]

    Classical -->|"p_cls"| Blend["Blended Raw Probability<br/>p_raw = 0.6*p_cls + 0.4*p_edl"]
    Deep -->|"p_edl = a1/S, u_epist = 2/S, u_alea"| Blend

    Blend --> BioGate["BiologicalPriorGate (on X_log1p)<br/>32 STRICT_BLOCKER_GENES vs top-3 core pluri<br/>sigmoid damping <= 92% when mature > floor & p>=0.25"]
    Norm -->|"32 blocker & 10 pluri cols"| BioGate

    BioGate -->|"p_gated"| EVT["EVTTailCalibrator<br/>GPD POT cutoff = 0.65 (u=0.1454, xi=-0.35, beta=0.5)<br/>+ tail_pvalues()"]
    EVT -->|"k = sum(p >= 0.65)"| RG["Rogan-Gladen Prevalence<br/>clip((raw_frac - 0.0199) / (0.695 - 0.0199), 0, 1)"]
    RG --> ADC["AdaptiveDispositionClassifier<br/>Clopper-Pearson 95% UCL + gamma_power, gamma_OOD, gamma_site<br/>Outputs: RELEASE / HOLD / QUARANTINE"]
```

### 5. SQLite Storage & Entity-Relationship Diagram

```mermaid
erDiagram
    AUDIT_EVENTS {
        INTEGER event_id PK
        TEXT timestamp_utc
        TEXT user_id
        TEXT action
        TEXT entity_type
        TEXT entity_id
        TEXT old_value
        TEXT new_value
        TEXT reason_for_change
        TEXT ip_address
        TEXT prev_hash
        TEXT hash
    }
    CALIBRATION_CHECKS {
        INTEGER check_id PK
        TEXT timestamp_utc
        TEXT batch_id
        INTEGER n_cells
        REAL mean_probability
        REAL p95_probability
        REAL kl_divergence
        REAL js_divergence
        REAL wasserstein
        REAL ks_statistic
        REAL ks_pvalue
        TEXT status
        INTEGER reference_n
    }
    REFERENCE {
        INTEGER id PK "CHECK (id = 1)"
        TEXT created_at
        INTEGER n_cells
        TEXT probabilities_json "Up to 4000 floats"
    }
    QC_JOBS {
        TEXT job_id PK
        TEXT created_at_utc
        TEXT updated_at_utc
        TEXT batch_id
        TEXT input_path
        TEXT status "QUEUED|RUNNING|COMPLETED|FAILED"
        REAL progress_pct
        TEXT stage
        INTEGER chunks_done
        INTEGER chunks_total
        TEXT report_path
        TEXT error_message
        TEXT result_json
    }
    USER_UNUSED {
        TEXT id PK "Prisma custom.db - 0 rows"
        TEXT email
        TEXT name
    }
    POST_UNUSED {
        TEXT id PK "Prisma custom.db - 0 rows"
        TEXT title
        TEXT authorId
    }
    AUDIT_EVENTS ||--o| AUDIT_EVENTS : "prev_hash -> prior hash"
    USER_UNUSED ||--o{ POST_UNUSED : "author"
```

---

## PART III — Deep Reference

### 1. Entry Points & Control Flow

| Entry Point | Runtime | Trigger / Purpose |
|---|---|---|
| `src/app/page.tsx` (`/` route) | Browser / Next.js | Main UI dashboard (tabs: Run QC & Report, Benchmarks, Model Card & Registry, Calibration Drift, ICH Q5E Comparability, Regulatory & PCCP) |
| `src/app/api/resipsc/route.ts` | Next.js Node API | `GET` benchmark JSONs/registry/model status; `POST` synchronous QC (file path JSON or multipart <= 5 MB) |
| `src/app/api/resipsc/jobs/route.ts` | Next.js Node API | `GET` list jobs; `POST` enqueue + spawn detached `qc_jobs.py --run-job` worker |
| `src/app/api/resipsc/jobs/[jobId]/route.ts` | Next.js Node API | `GET` poll single job status & final report |
| `src/app/api/resipsc/chunk/route.ts` | Next.js Node API | `POST` 1–16 MB binary chunk write + `readdirSync` stale sweep; `GET` list upload sessions |
| `src/app/api/resipsc/assemble/route.ts` | Next.js Node API | `POST` sequential append stitch + synchronous `qc_fast.py` execution |
| `src/app/api/resipsc/batches/route.ts` | Next.js Node API | `GET` newest 50 JSONs in `results/qc_reports/` |
| `src/app/api/resipsc/report-pdf/route.ts` | Next.js Node API | `GET` `?path=...` -> spawns `render_qc_pdf.py` -> streams PDF |
| `src/app/api/audit/route.ts` | Next.js Node API | `GET` queries `db/audit.db` + chain check (optional CSV export) |
| `src/app/api/audit/sign/route.ts` | Next.js Node API | `POST` logs Part 11 signature to `db/audit.db` & mutates saved report JSON |
| `src/app/api/calibration/route.ts` | Next.js Node API | `GET` calibration history/reference; `POST` run drift check on a file |
| `src/app/api/comparability/route.ts` | Next.js Node API | `POST` ICH Q5E comparability (`old`/`new` `.pkl` + optional candidate seed-123 training) |
| `scripts/qc_fast.py` | Python CLI | Primary universal streaming QC runner (`--input`, `--batch-id`, `--model`, `--save`, `--max-cells`, `--chunk-size`, `--no-cal`) |
| `scripts/qc_jobs.py` | Python CLI | SQLite WAL job manager (`--enqueue`, `--run-job`, `--status`, `--list`) |
| `resipsc/cli.py` | Python `python -m resipsc.cli` | Subcommands `qc` (broken: unpack bug on line 37) and `audit` (`verify`, `export-csv`) |
| `nextflow/main.nf` | Nextflow DSL2 | Processes `STREAMING_QC`, `RENDER_PDF`, `VERIFY_AUDIT_CHAIN` |
| `src/api/main.py` / `inference_service.py` / `run_v3_pipeline.py` | Python (BROKEN/DORMANT) | Unwired v3 microservice skeleton & scVI pipeline (import/syntax failures) |

#### Five Key End-to-End Flows Traced
1. **Sync File-Path or Direct Upload QC (`POST /api/resipsc`)**:
   `src/app/api/resipsc/route.ts:176` checks `freemem() >= 400 MB` -> if JSON, validates path via `sanitizeFilePath()` (`:40-57`); if multipart (`<= 5 MB` enforced in UI, unbounded up to Node limits in route except extension whitelist `.h5ad/.h5/.zarr/.csv/.tsv/.mtx/.parquet` and filename sanitization at `:226-237`), writes `data/uploads/direct_<ts>_<name>` -> spawns `scripts/qc_fast.py` with `DATABASE_URL` stripped (`:130-138`) -> `qc_fast.py:584` opens `AuditTrail`, loads `results/final_model.pkl` via `load_pickle`, logs `qc_run_started`, calls `run_qc()` (`:451-563`) which streams chunks via `open_chunk_stream()`, calls `model.score_chunk()`, calls `CalibrationMonitor.check()`, calls `model.aggregate_streaming_chunks()`, saves JSON to `results/qc_reports/`, logs `qc_run_completed`, prints 1-line JSON on stdout.
2. **Async Streaming Job Queue (`POST /api/resipsc/jobs`)**:
   `src/app/api/resipsc/jobs/route.ts:49` validates `file_path` under `PROJECT_ROOT` -> calls `qc_jobs.py --enqueue` (`db/jobs.db`) -> spawns detached `qc_jobs.py --run-job <job_id>` (`:102-112`, returns HTTP `202`) -> `qc_jobs.py:_execute_job` (`:31-145`) updates `progress_pct` per chunk via `progress_cb` -> frontend (`src/app/page.tsx:152`) polls `/api/resipsc/jobs/[jobId]` up to `180` x `1s` before timing out client-side.
3. **Demo Batch Selection & Report Inspection**:
   User clicks a sample card in `src/app/page.tsx` (e.g., `data/pbmc3k_raw.h5ad`, `results/golden_batch.h5ad`, `results/clean_batch.h5ad`) -> triggers Flow 2 (Async) with fallback to Flow 1 (Sync) -> renders `<ElevatedQcReport>` (`src/app/elevated-qc-report.tsx`), including interactive PCA scatter, 15-gene top/bottom heatmap, 22-site teratoma chart, threshold sensitivity sweep, biomarker disagreement warning, and Part 11 sign-off modal.
4. **Offline Corpus Ingestion -> Training -> Phase 4 Validation**:
   `scripts/drive_corpus.py` (reads hardcoded `G:\My Drive\...`) -> extracts 129 active `.npz` sparse normalized caches in `data/drive_extracted/` + `results/drive_ingestion_manifest.csv` -> `scripts/train_drive_all.py` fits 4-fold Leave-Study-Out CV (`oof_predictions.npz`, `drive_cv_results.json`) + full-corpus `ResipscEnsemble` + `EVTTailCalibrator` -> saves `results/final_model.pkl`, updates `db/calibration.db` baseline, generates `model_card.json`, logs `model_training` -> `scripts/run_master_benchmark.py` & `scripts/run_phase4_validation.py` compute Kuroda/CellTypist/SingleR DeLong tests, LOLO lineage CV, 100k-cell spike-in sweep, ablation/OOD benchmark, and 300-DPI figures (`paper/figures/*`).
5. **ICH Q5E Comparability (`POST /api/comparability`)**:
   `src/app/api/comparability/route.ts:16` passes `--old`/`--new` (UNSANITIZED paths!) and `--train-candidate` (default `true`) -> `scripts/comparability_api.py` optionally trains `candidate_seed123.pkl` on golden + synthetic balanced cells -> `ComparabilityEngine.compare()` computes sensitivity/specificity deltas (`<=0.02`), Cohen's `kappa` (`>=0.90`), and Bland-Altman statistics -> logs `comparability_study` to `db/audit.db`.

---

### 2. Module Catalog & Public API Surfaces

#### Package `resipsc/` (Active V3 Production Core vs Dormant/Broken Modules)

| Module (`lines`) | Responsibility | Key Classes / Functions | Dependencies & Side Effects | Gotchas |
|---|---|---|---|---|
| `resipsc/__init__.py` (28) | Package init & `DATABASE_URL` env strip | `__version__ = "2.0.0"`, `Config`, `default_config` | Pops `DATABASE_URL` / `DATABASE_URL_FILE` at import time (`PART 3.1`) | Still reports `"2.0.0"` while `ensemble.py` reports `"3.0.0"` |
| `resipsc/config.py` (121) | Runtime & training dataclass config | `Config`, `default_config()` | Reads system RAM via `total_ram_gb()` | `Config.master_gene_panel` defaults `[]`; RAM `<8GB` vs `>=8GB` profile branches both set `n_hvg=1500` in v3 |
| `resipsc/cli.py` (59) | Package CLI (`qc`, `audit`) | `main(argv)` | Calls `scripts.qc_fast.run_qc` & `AuditTrail` | **Bug (`:37`)**: assigns tuple `(report, p_final)` to `report`, crashes on `report.get(...)` |
| `resipsc/pipeline.py` (136) | Legacy/smoke training helper | `build_training_matrix()`, `run_pipeline()` | Saves `results/final_model.pkl` | **Bug (`:116-126`)**: passes scaled 1500-col `Xh_scaled` with unaligned `held_out.var_names` into `qc_report_dict()`, causing double preprocessing/column mismatch |
| `resipsc/data/acquisition.py` (85) | Synthetic/test data entry helper | `load_all_datasets()` | Delegates to `synthetic.py` (offline-safe) | Legacy V2 simulated cohort generator |
| `resipsc/data/synthetic.py` (421) | Biologically structured scRNA-seq simulator | `simulate_datasets()`, gene panels (`PLURIPOTENCY_GENES`, `KURODA_GENES`, etc.) | NumPy RNG; used in `smoke_test.py`, `make_large_test.py`, `generate_benchmark_data.py` | Only simulator — not used in `train_drive_all.py` |
| `resipsc/data/preprocessing.py` (315) | Sparse CSR normalization, HVG & Fisher gene selection, scaling | `normalize_anndata()`, `align_to_genes()`, `select_hvgs()`, `select_hvgs_supervised()`, `scale_with()`, `preprocess_anndata()`, `matrix_from_anndata()` | Reads `bio_gate.MASTER_GENE_PANEL`; inverts pre-logged data if non-int `<=16.0` via `expm1` | Assumes pre-logged values are natural log (`ln`); `log2`-transformed inputs would mis-invert under `expm1` |
| `resipsc/data/real_acquisition.py` (187) | **BROKEN/UNWIRED** CZ CELLxGENE downloader | `download_with_resume()`, `fetch_wellington()`, `prepare_training_corpus()` | Uses hardcoded broken/generic CELLxGENE URLs (`heart_atlas.h5ad`, etc.) & HTTP `urllib` | Unused; `NEGATIVE_CONTROLS` URLs are placeholders/non-UUID paths |
| `resipsc/features/markers.py` (107) | Pluripotency & germ-layer marker scoring | `pluripotency_score()`, `biomarker_summary()`, `lineage_marker_scores()`, `assign_lineage()` | Sparse column extraction (`_gene_matrix`) | `assign_lineage` breaks ties / zero-signal cells to `"ectoderm"` (dict insertion order) |
| `resipsc/features/vae_encoder.py` (225) | CPU PyTorch Variational Autoencoder | `_VAEModule`, `VAEEncoder(latent_dim=32, epochs=12, ...)` | PyTorch; pins CPU threads via `enforce_cpu_limits`; early-stopping best-val checkpoint | `LayerNorm` inside encoder/decoder; deterministic `mu` returned at inference |
| `resipsc/features/embedding.py` (122) | Wrapper choosing `VAEEncoder` or TruncatedSVD+MLP | `AutoencoderEmbedder` | Imports `VAEEncoder`; falls back to sklearn `TruncatedSVD` + `MLPRegressor` | Silently falls back to raw SVD on failure |
| `resipsc/models/classical.py` (215) | Calibrated XGBoost + RF + LinearSVC ensemble | `ClassicalEnsemble`, weights `(xgb=0.5, rf=0.25, svm=0.25)` | XGBoost trained on unscaled `X`; RF trained on unscaled `X`; LinearSVC scaled via internal `StandardScaler` + `CalibratedClassifierCV` | Platt fallback (`:167`) computes `sigmoid(a * log(sigmoid(d)) + mu)` instead of `a*d + b`; ignores `n_jobs=-1` fallback constraints cleanly except nested parallelism |
| `resipsc/models/deep.py` (304) | VAE + Evidential Dirichlet MLP head | `_EvidentialMLPNet`, `MLPClassifierModel`, `_evidential_loss()` | Fits `AutoencoderEmbedder` -> `StandardScaler` -> `_EvidentialMLPNet` | `nn.LayerNorm` inside `_EvidentialMLPNet` (`:46, :50`) collapses OOD scale (`u_epist` stays `~0.12–0.25`) |
| `resipsc/models/bio_gate.py` (289) | Bi-directional mature-lineage blocker gate | `MASTER_GENE_PANEL` (60), `STRICT_BLOCKER_GENES` (32), `BiologicalPriorGate` | Sparse column slicing; max inhibition `0.92` | `summary()` (`:281-289`) uses substring `gene in reason` over `ALL_BLOCKER_GENES` rather than `STRICT_BLOCKER_GENES` |
| `resipsc/models/transformer.py` (124) | Optional NumPy self-attention classifier | `MiniSCTransformer` | Disabled in production (`Config.skip_transformer=True`) | **Bug (`:96`)**: 1D `y01` vs 2D `p` subtraction broadcasts `(m, 1) - (m,)` -> `(m, m)` if enabled |
| `resipsc/models/gating_layer.py` (241) | **BROKEN/DORMANT** PyTorch gating head | `InhibitoryGatingLayer`, `HierarchicalGatingNet`, `build_v3_gating_model()` | Expects scVI 32-dim latents; instantiates `Linear(len(self.pluri_indices), ...)` | Fails with 0-dim `Linear` if `pluri_indices` empty (`test` safety absent) |
| `resipsc/models/scvi_trainer.py` (220) | **BROKEN/DORMANT** scVI trainer wrapper | `ResipscSCVI`, `train_v3_foundation_model()` | Requires `scvi-tools` (not installed in `venv`) | Broken under `venv` |
| `resipsc/models/ensemble.py` (1295) | Unified V3 ML engine, report builder, chunk aggregator | `ResipscEnsemble`, `SITE_MAP` (22 sites), `SOFTWARE_VERSION="3.0.0"`, `MODEL_VERSION="resipsc-v3.0.0"` | Loads torch/sklearn; reads first 1 MiB of `input_file` for `input_hash_short`; computes full QC dict | Complex 1295-line god object; Rogan-Gladen clipping (`:453`) zeros `<1.99%` PSCs; teratoma `abs_risk` (`:1193`) ignores lineage count |
| `resipsc/training/benchmark.py` (126) | Legacy LOPO & cross-lineage CV helpers | `run_multisite_cv()`, `run_lineage_cv()` | Calls `preprocess_anndata` independently per dataset | **Bug**: stacks mismatched dataset-specific HVGs (`benchmark.py:51,63`) |
| `resipsc/training/spikein.py` (107) | Legacy spike-in helper | `spikein_sweep()` | Calls undefined function | **Bug (`:39-40`)**: `NameError: matrix_from_anldata_safe` (typo) |
| `resipsc/training/v3_pipeline.py` (197) | **BROKEN/DORMANT** scVI+Gating trainer | `train_v3_complete()`, `train_evidential_gating()`, `calibrate_evt_tail()` | Requires `scvi-tools`, `real_acquisition` | **Bugs**: mis-shaped Dirichlet cross-entropy loss (`:113`) & sign error in KL (`:120`) |
| `resipsc/validation/adaptive_threshold.py` (201) | Clopper-Pearson & PCCP-bounded disposition | `clopper_pearson_upper()`, `AdaptiveDispositionClassifier` | Exact Beta quantile (`scipy.stats.beta.ppf`) | **Bug**: `QUARANTINE` checks only `pct_point > t_quar_eff` (masking `1.0–1.98%` raw PSCs clipped to `0%` by Rogan-Gladen); `t_rel_eff` redundant when `k_eff>0` for `n<474k` and ignored when `k_eff==0` |
| `resipsc/validation/evt.py` (145) | GPD Peak-Over-Threshold tail calibration | `EVTTailCalibrator` | Stores `_sorted_neg` array inside `.pkl`; `scipy.stats.genpareto` | `results/final_model.pkl` hits parameter clamps (`xi=-0.35`, `beta=0.5`, `cutoff=0.65`) |
| `resipsc/validation/calibration.py` (289) | Drift monitoring (KL/JS/Wass/KS) | `CalibrationMonitor` (`db/calibration.db`) | SQLite WAL read/write; auto-migrates/creates tables | Downward/zero shift (`mean<0.08, p95<0.15, wass<0.10`) suppressed as `"STABLE"` (`:195`); 75/78 stored checks are `"DRIFTED"` |
| `resipsc/validation/comparability.py` (99) | ICH Q5E comparability statistics | `bland_altman()`, `ComparabilityEngine` | Compares old vs new probs against `threshold=0.5` | Evaluates fixed cutoff `0.5`, NOT the model's EVT cutoff (`0.65`) |
| `resipsc/compliance/audit.py` (217) | Hash-chained 21 CFR Part 11 event log | `AuditTrail` (`db/audit.db`) | Unkeyed SHA-256 chain; SQLite WAL | **Critical Bug (`:98-121`)**: TOCTOU race between `_head()` and `INSERT` breaks chain under concurrent writes |
| `resipsc/compliance/model_card.py` (96) | Generates `results/model_card.json` | `generate_model_card()` | Writes `results/model_card.json` | Only hashes metadata dict, not `.pkl` weights |
| `resipsc/compliance/{fmea,pccp,comparability_report}.py` | Static regulatory artifact builders | `build_fmea_worksheet()`, `build_pccp_template()`, `build_comparability_report()` | Generates static dicts / markdown / JSON | Text claims features absent in code (e.g., RBAC) |
| `resipsc/jobs/queue.py` (162) | Async SQLite WAL job tracker | `JobQueue` (`db/jobs.db`) | Reads/writes `db/jobs.db` | Detached workers have no heartbeat / stale-RUNNING reaper |
| `resipsc/utils/{io,memory,logging,seed,joblib_utils}.py` | Atomic JSON/pickle IO, Win32/Linux RAM, logging, RNG | `save_json()`, `load_joblib()`, `load_pickle()`, `enforce_cpu_limits()`, `memory_status_mb()`, `seed_everything()` | Writes `.cache/` directories; `load_joblib` runs `joblib.load` (unsafe pickle!) | **Security Bug (`io.py:52`)**: arbitrary code executes during `joblib.load()` *before* `hasattr(obj, "predict")` check |
| `resipsc/visualization/plots.py` (185) | Publication matplotlib/seaborn plots | `generate_all_figures()` | Writes PNGs under `results/` | Uses `np.trapz` (deprecated/removed in NumPy 2.x unless guarded) or legacy plots |

#### Active CLI & HTTP Public APIs

- **Next.js App Router HTTP Endpoints** (all on port `3000`, zero authentication, `dynamic = "force-dynamic"`):
  - `GET /api` -> `{"message": "Hello, world!"}` (template artifact)
  - `GET /api/resipsc` -> `{ status, software: "resipsc v2.0.0", model, benchmarks, model_card, dataset_registry, training }`
  - `POST /api/resipsc` -> Accepts `application/json` `{filePath, batchId}` OR `multipart/form-data` `(file, batchId)`. Returns QC report JSON (`200`), RAM error (`507` — note bug on `parsed.exit_code`), or `400`/`404`/`500`.
  - `GET /api/resipsc/jobs?limit=25` -> Lists jobs from `db/jobs.db`.
  - `POST /api/resipsc/jobs` -> `{file_path, batch_id?, max_cells?, chunk_size?}` -> HTTP `202` `{status: "queued", job}`.
  - `GET /api/resipsc/jobs/[jobId]` -> Regex-validated `^job_[a-zA-Z0-9_-]{4,64}$` job poll.
  - `POST /api/resipsc/chunk` -> Raw binary body (`<=16 MB`), headers `x-upload-id`, `x-chunk-index`, `x-total-chunks`. `GET` lists sessions.
  - `POST /api/resipsc/assemble` -> `{uploadId, fileName, batchId}` -> stitches chunks and runs synchronous QC.
  - `GET /api/resipsc/batches` -> Lists top 50 newest JSON reports from `results/qc_reports/`.
  - `GET /api/resipsc/report-pdf?path=...` -> **VULNERABLE** unvalidated path -> runs `render_qc_pdf.py` -> streams `application/pdf`.
  - `GET /api/audit?entity_type=&entity_id=&action=&from=&to=&limit=200&export_csv=` -> Queries `db/audit.db` + chain verification (**VULNERABLE** `..` in `export_csv`).
  - `POST /api/audit/sign` -> `{batch_id, signer, role?, meaning?, reason?, report_path?}` -> Unauthenticated Part 11 signature.
  - `GET /api/calibration` / `POST /api/calibration` `{filePath, batchId?}` -> Calibration history or drift check on unsanitized `filePath`.
  - `POST /api/comparability` `{old?, new?, trainCandidate?}` -> Unsanitized pickle model paths passed to `comparability_api.py`.

---

### 3. Data Models, Formats, Storage & Sample Data

- **Supported Input File Formats (`scripts/qc_fast.py`)**:
  - `.h5ad` (AnnData HDF5; backed `'r'` CSR slicing, converts CSC->CSR or falls back cleanly)
  - `.h5` (10x Genomics HDF5 CSR `matrix/{indptr,indices,data,barcodes,features/name|gene_names}`)
  - `.zarr` (AnnData Zarr v2/v3 CSR or dense chunks)
  - `.csv`, `.tsv` (Pandas full read + heuristics: transposes if `n_rows < n_cols` **CRITICAL BUG when batch cells < gene count**)
  - `.mtx` / `.mtx.gz` (10x MTX + adjacent `genes.tsv`/`features.tsv` & `barcodes.tsv`)
  - `.parquet` (Pandas parquet + same broken transpose heuristic)
- **Feature Normalization & Gene Mapping (`resipsc/data/preprocessing.py`)**:
  - Ensembl IDs (`ENSG*` >=50% of first 50 vars) mapped from `a.var["feature_name"|"gene_symbol"|"gene_symbols"|"gene_name"]`.
  - Auto-inverts likely log-transformed non-integer positives `0 < max <= 16` via `expm1`, filters cells with `<10` detected genes (unless `<20` remain), filters genes in `<3` cells (protecting `MASTER_GENE_PANEL` + `MARKER_GENES`), normalizes row sum to `10,000` (`CP10k`), applies `log1p`, aligns to 1,500 frozen model genes, scales via `train_mu` / `train_sd`.
- **Sample & Runtime Data on Disk**:
  - `data/pbmc3k_raw.h5ad` (7.42 MB, 2,700 healthy PBMCs)
  - `data/drive_extracted/*.npz` (129 sparse float32 CSR units, 160.64 MB total — subsampled/normalized corpus from 90 studies, 18,979 cells total)
  - `data/uploads/` (7 uploaded/test `.h5ad`s, 15.32 MB) + `data/uploads/assembled/` (1 Wilms `.h5ad`, 71.09 MB)
  - `results/golden_batch.h5ad` (1.50 MB), `results/clean_batch.h5ad` (1.46 MB)
  - `results/final_model.pkl` (3.90 MB `ResipscEnsemble`), `results/v2_backup/final_model.pkl` (4.49 MB, 300 genes), `results/candidates/candidate_seed123.pkl` (6.28 MB, 292 genes, legacy `Config` without `master_gene_panel`)
  - `results/qc_reports/` (69 JSON reports, ~140–181 KB each)
  - `db/`: `audit.db` (254 events, intact chain), `calibration.db` (78 checks: 75 `DRIFTED` / 3 `STABLE`; 1 reference of 4,000 cells set `2026-11-28 11:07:57 UTC`), `jobs.db` (4 `COMPLETED` jobs), `custom.db` (0-row Prisma `User`/`Post` tables).

---

### 4. Configuration Inventory

#### Environment Variables & `.env*` Files

| Variable | File / Source | Default / Value | Required | Purpose & Notes |
|---|---|---|---|---|
| `DATABASE_URL` | `.env` (COMMITTED!), `.env.example`, `prisma/schema.prisma` | Redacted (`file:./db/custom.db` pattern) | Only for Prisma | **Stripped** before Python spawns (`resipsc-server.ts`, `sitecustomize.py`, `__init__.py`) because `anndata`'s `pydantic-settings` crashes parsing SQLite `file:` URLs |
| `DATABASE_URL_FILE` | Stripped defensively | Unset | No | Popped alongside `DATABASE_URL` |
| `RESIPSC_PYTHON` | `.env` (COMMITTED!) | Redacted (`./venv/Scripts/python.exe` pattern) | Optional (auto-detected) | Path to Python executable; falls back to `./venv/{Scripts/python.exe,bin/python3}`, `/home/z/.venv/bin/python3`, `/usr/bin/python3`, PATH |
| `PORT` | `.env.example`, `.zscripts/start.sh` | `3000` | Optional | Next.js listen port |
| `RESIPSC_MAX_CELLS` | `scripts/qc_fast.py:42`, `qc_jobs.py:27` | `100000` | Optional | Max streaming cell cap |
| `RESIPSC_CHUNK_SIZE` | `scripts/qc_fast.py:43`, `qc_jobs.py:28` | `2000` | Optional | Streaming chunk size |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` | `resipsc-server.ts`, `memory.py`, `qc_fast.py` | `"4"` | Optional | CPU thread capping |
| `HDF5_USE_FILE_LOCKING` | `resipsc-server.ts`, `memory.py`, `drive_corpus.py` | `"FALSE"` | Optional | Prevents HDF5 read lock errors across chunked/parallel Windows/Linux runs |
| `TORCH_HOME`, `HF_HOME`, `PIP_CACHE_DIR` | `memory.py` | `.cache/{torch,hf,pip}` | Optional | Redirects caches off system drive (`C:`) |
| **V3 Skeleton Only**: `SERVICE_HOST`, `SERVICE_PORT`, `WORKERS`, `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`, `RESIPSC_*_DIR`, `USE_GPU`, etc. | `.env.v3` | See `.env.v3` | Unused | Only referenced by broken `src/api/*`, `src/streaming/*` (which crashes importing 0-byte `src/config/v3_settings.py`) |

#### Python `Config` Dataclass (`resipsc/config.py:13-84`) & Next/Tooling Configs
- `Config` key defaults (production `results/final_model.pkl` matches): `n_hvg=1500`, `max_cells_per_dataset=800`, `random_state=42`, `xgb_n_estimators=80`, `xgb_max_depth=4`, `xgb_learning_rate=0.1`, `rf_n_estimators=80`, `svm_kernel="linear"`, `mlp_hidden=(64,32)`, `mlp_epochs=60`, `ae_epochs=10`, `ae_latent=32`, `skip_transformer=True`, `use_vae=True`, `use_bio_gate=True`, `use_evidential=True`, `use_evt=True`, `use_adaptive_threshold=True`, `evt_tail_quantile=0.95`, `evt_target_fpr=0.008`, `evt_max_threshold=0.65`, `release_max_pct=0.001`, `hold_min_pct=1.0`, `adaptive_min_cells=1500`, `adaptive_release_floor_pct=0.0002`, `adaptive_quarantine_floor_pct=0.35`, `adaptive_epistemic_crit=0.45`, `adaptive_unc_max_pct=2.0`, `stream_chunk_size=2000`, `stream_max_cells=100000`, `classical_weight=0.6`, `deep_weight=0.4`, `xgb_weight=0.5`, `rf_weight=0.25`, `svm_weight=0.25`, `n_jobs=min(4, max(1, cpu_count-1))`.
- `next.config.ts:4-10`: `output: "standalone"`, `typescript: { ignoreBuildErrors: true }`, `reactStrictMode: false`.
- `eslint.config.mjs`: Disables 29 TypeScript/React/JS rules (`"off"`); ignores `node_modules/**`, `.next/**`, `out/**`, `build/**`, `next-env.d.ts`, `examples/**`, `skills`, but fails to ignore `venv/**` and `.agents/**`.
- `tsconfig.json`: `strict: true`, `noImplicitAny: false`, includes `**/*.ts`, `**/*.tsx`, excludes only `node_modules` (so `examples/` fails typecheck).

---

### 5. Dependencies & External Services

- **Node/JS (`package.json`)**: `next` `16.4.0` (`^16.1.1`), `react` `^19.0.0`, `react-dom` `^19.0.0`, `@prisma/client` / `prisma` `^6.11.1`, `next-auth` `^4.24.11` (unused!), `z-ai-web-dev-sdk` `^0.0.18` (unused in app code!), `recharts`, `zod` `^4.0.2`, `lucide-react`, `@tanstack/react-table`, `@mdxeditor/editor`, `react-syntax-highlighter`, `sharp`, `@radix-ui/*` primitives. Both `package-lock.json` and `bun.lock` are committed.
- **Python (`venv`, 68 packages installed, `pip check` clean)**: Core runtime `torch==2.14.1`, `xgboost==2.1.3`, `scikit-learn==1.9.1`, `anndata==0.13.4`, `scanpy==1.12.4`, `scipy==1.14.1`, `numpy==2.1.3`, `pandas==2.3.3`, `h5py==3.12.1`, `zarr==3.4.1`, `reportlab==4.2.5`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `umap-learn==0.5.12`, `joblib==1.6.0`, `pydantic-settings==2.15.0`.
- **Manifest Skew**:
  - `requirements.txt` pins V2 deps (`scikit-learn==1.5.2`, `matplotlib==3.9.2`), mismatched against `venv` (`1.9.1` / `3.11.2`).
  - `pyproject.toml` declares `harmonypy>=0.0.24` (installed in system Python `0.2.0`, absent in `venv`) and omits `torch`/`zarr`/`umap-learn`/`reportlab`.
  - `requirements-v3.txt` & `requirements-v3-train.txt` use unpinned `>=` ranges for the unwired `src/api/*` stack (`fastapi`, `uvicorn`, `celery`, `redis`, `tiledbsoma`, `scvi-tools`, `cellxgene-census`), none installed in `venv`.
- **External Data / Services**: No runtime calls to external APIs during inference; Nextflow & Web UI are offline-capable. Training corpus (`scripts/drive_corpus.py`) expects local Google Drive mount `G:\My Drive\Datasets P&N Inventory\...` + `G:\My Drive\Datasets Resipsc\...`.

---

### 6. Build, Run, Test & Deploy

- **CI/CD Pipelines**: **None** (`.github/workflows/`, `.gitlab-ci.yml`, etc. do not exist).
- **Local Development (Windows PowerShell — verified runtime tools: Node `v24.14.1`, npm `11.11.0`, `venv` Python `3.13.14`)**:
  ```powershell
  # 1. Start Next.js dev server (use npm because bun is not installed on Windows host & package.json "dev" assumes bash/tee)
  npx next dev -p 3000

  # 2. Run streaming QC directly from CLI (append --no-cal in tests to avoid mutating db/calibration.db!)
  .\venv\Scripts\python.exe scripts/qc_fast.py --input data/pbmc3k_raw.h5ad --batch-id TEST-01 --no-cal

  # 3. Verify hash-chained audit DB
  .\venv\Scripts\python.exe -m resipsc.cli audit verify

  # 4. Run full Python unit/integration suite (uses temp directories; preserves tracked DBs)
  .\venv\Scripts\python.exe -B -m unittest tests/test_v3_suite.py -v

  # 5. Run a single Python test method
  .\venv\Scripts\python.exe -B -m unittest tests.test_v3_suite.TestPhase2AdaptiveEVTAndEvidential.test_adaptive_threshold_classifier_boundaries -v

  # 6. TypeScript check (excluding examples/ or observe 2 missing socket.io errors in examples/websocket/)
  npx tsc --noEmit --incremental false

  # 7. Nextflow pipeline (Linux/Nextflow host; requires Docker image or venv on PATH)
  nextflow run nextflow/main.nf --input data/pbmc3k_raw.h5ad --batch_id NF-001
  ```
- **Platform & Container Notes**:
  - `package.json` `"build"`, `"dev"`, `"start"`, `"db:*"` scripts invoke `bun`, `tee`, `cp -r`, `mkdir -p` — they fail in Windows PowerShell/CMD (`bun` not installed). Use `npx next dev` / `npm run ...` carefully.
  - `Dockerfile` (V2) sets `ENV NODE_ENV=production` then executes `CMD ["bun", "run", "dev"]` as `root` with `db/` and `data/` baked in.
  - `Dockerfile.v3` contains literal escaped quotes `\"` and line-continuations `\\`, plus `ENV PATH=/root/.local/bin:` (missing `:$PATH`, wiping standard binaries), so Docker v3 build will fail.
  - `Caddyfile` listens on `:81` inside Z.ai cloud containers and proxies based on `XTransformPort` query parameter.

---

### 7. Conventions, Glossary, Decisions & Dragons

- **Conventions**:
  - **Last-line JSON stdout IPC**: All worker scripts (`qc_fast.py`, `qc_jobs.py`, `audit_api.py`, `audit_sign.py`, `calibration_api.py`, `comparability_api.py`) may log human/INFO diagnostics to stdout/stderr, ending with a single machine-parseable JSON line parsed by `parseLastJsonLine()` in `src/lib/resipsc-server.ts`.
  - **`DATABASE_URL` Isolation**: Any Python child process spawned alongside Next.js/Prisma must NOT inherit `DATABASE_URL` (`resipsc-server.ts`, `report-pdf/route.ts`, `assemble/route.ts`, `jobs/route.ts`, `sitecustomize.py`, `resipsc/__init__.py`).
  - **RAM Guards**: Both Node (`assertMemory()`, `freemem() >= 400 MB`) and Python (`_available_mb() >= 180 MB` pre-loop / `150 MB` mid-loop) fail with exit code `2` -> intended HTTP `507` (though `resipsc/route.ts:157` reads `parsed.exit_code` instead of `parsed.code`).
- **TODO / FIXME / HACK Scan**: `0` explicit `TODO`/`FIXME`/`HACK`/`XXX`/`WORKAROUND` markers found across 95 Python files and TypeScript source (`src/`, `resipsc/`, `scripts/`, `tests/`, `nextflow/`). However, `src/api/tasks.py`, `src/api/inference_service.py`, `src/streaming/streaming_engine.py:41` (`zarr_streaming_not_fully_implemented`), and `src/migration.py:37` contain explicit stub comments / unimplemented placeholders.
- **Design Decisions (from `worklog.md`, `infrastructure_audit.md`, commits)**:
  - Replaced heavy Redis/Celery + scVI microservice blueprint (`09ebbf7`) with a pragmatic SQLite WAL `JobQueue` + Next.js `spawn` architecture (`99a3245`) due to CPU-only / 16 GB RAM commodity hardware constraints (`infrastructure_audit.md`).
  - Removed `THY1` and `REX1` from stromal blockers after corpus profiling revealed `THY1` expression in `53.8%` of real PSCs (`paper/manuscript_draft.md:22`, `resipsc/models/bio_gate.py:68`).
  - Replaced `BatchNorm1d` with `LayerNorm` in VAE & Evidential MLP so `batch_size=1` inference never crashes (`resipsc/features/vae_encoder.py:5`).

#### Glossary of Domain Terms & Acronyms
- **PSC / hESC / hiPSC**: Pluripotent Stem Cell / Human Embryonic Stem Cell / Human Induced Pluripotent Stem Cell (undifferentiated tumorigenic contaminant).
- **HVG**: Highly Variable Gene (v2 used 300; v3 uses 1,500 Fisher+dispersion union genes + 60-gene panel).
- **CP10k**: Counts Per 10,000 library-size normalization followed by `ln(1 + x)` (`log1p`).
- **VAE**: Variational Autoencoder (`1500 -> 32` bottleneck in `VAEEncoder`).
- **EDL**: Evidential Deep Learning (`_EvidentialMLPNet` outputting Dirichlet `α >= 1`, `S = α₀ + α₁`, aleatoric ambiguity, and epistemic vacuity `u = 2/S`).
- **EVT / GPD / POT**: Extreme Value Theory / Generalized Pareto Distribution / Peak-Over-Threshold tail calibrator (`EVTTailCalibrator`, `cutoff_prob = 0.65`).
- **Rogan-Gladen Estimator**: Prevalence correction `p_true = clip((p_obs - FPR) / (TPR - FPR), 0, 1)` where production `.pkl` stores `sens = 0.695`, `fpr = 0.0199`.
- **Clopper-Pearson UCL95**: Exact one-sided 95% upper confidence bound (`sps.beta.ppf(0.95, k+1, n-k)`) for binomial count uncertainty.
- **PCCP**: FDA Predetermined Change Control Plan (Dec 2024 AI/ML SaMD guidance bounding adaptive parameter shifts).
- **ICH Q5E**: International Council for Harmonisation guideline on manufacturing/analytical comparability after model/process changes.
- **21 CFR Part 11**: FDA regulation on electronic records, audit trails, and electronic signatures.
- **LSO / LOLO**: Leave-Study-Out (4-fold across 90 studies) / Leave-One-Lineage-Out (Ectoderm/Mesoderm/Endoderm cross-validation).
- **Kuroda 3-gene / CellTypist-L2 / SingleR-Spearman / DeLong**: Orthogonal literature baselines (`POU5F1`/`NANOG`/`LIN28A`, logistic regression, Spearman centroid correlation) and correlated ROC-AUC hypothesis test.
- **HEC / ddPCR**: Histological Embryoid-Body Clonogenicity / Droplet Digital PCR wet-lab comparator assays.

#### Fragile Areas ("Where the Dragons Live")
1. **Rogan-Gladen vs `AdaptiveDispositionClassifier` Interaction (`ensemble.py:453` + `adaptive_threshold.py:126`)**: With `fpr = 0.0199`, ANY batch with raw PSC rate `< 1.99%` is clipped to `estimated_psc_fraction = 0.0`, `estimated_psc_count = 0`, and `Risk Tier = T1`, preventing `QUARANTINE` even above the `1.0%` clinical limit (`verify 1` confirmed at `1.98%`).
2. **Untrusted Path & Pickle Endpoints (`report-pdf`, `comparability`, `calibration`, `audit`)**: Passing arbitrary paths hits OS file reads (`report-pdf`), arbitrary CSV write (`audit?export_csv`), or pickle RCE (`comparability` / `calibration` via `load_joblib`).
3. **CSV Transpose Heuristic (`qc_fast.py:345`, `calibration_api.py:63`)**: Valid `.csv`/`.tsv`/`.parquet` batches having fewer cells than genes (`n_cells < n_genes`) silently flip rows and columns, turning cell IDs into gene names.
4. **Concurrent SQLite Audit Writes (`audit.py:98-121`)**: Concurrent jobs/API calls race on `_head()` and silently break the SHA-256 chain.
5. **Chunk Cleanup Sweep (`chunk/route.ts:44-50`)**: Uploading a new chunk >2h after creating `data/uploads/assembled/` deletes `data/uploads/assembled/` recursively!
6. **Tracked Dirty State & Binary Bloat**: Modifying `db/audit.db` or `db/calibration.db` happens automatically on CLI runs unless `--no-cal` is passed and `--db-path` is overridden; `.env` is tracked in git.
