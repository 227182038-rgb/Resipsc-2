# RESiPSC v3.0

> **Computational Residual Pluripotent Stem Cell Detection in scRNA-seq for Cell Therapy Quality Control**  
> *Engineered for FDA 21 CFR Part 11, 21 CFR 1271, GAMP 5 Category 5, ICH Q5E/Q9(R1)/Q10, and FDA PCCP Alignment.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](resipsc/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Next.js 16.5](https://img.shields.io/badge/Next.js-16.5.1-black.svg)](https://nextjs.org/)
[![Regulatory Status](https://img.shields.io/badge/Regulatory-Research%20Use%20Only%20(RUO)-orange.svg)](#%EF%B8%8F-regulatory-status--disclaimer)
[![OOF ROC-AUC](https://img.shields.io/badge/OOF%20ROC--AUC-0.8871%20%7C%20LOLO%200.9958-emerald.svg)](#-benchmark-performance)

---

## 🔬 Overview

Residual undifferentiated pluripotent stem cells (PSCs) in iPSC- and ESC-derived cell therapy products pose direct tumorigenic hazards—a single surviving PSC can seed a teratoma. Conventional wet-lab release assays (clonogenicity, droplet-digital PCR, Kuroda qPCR, and *in vivo* teratoma studies) are slow, costly, bulk-averaged, or ethically burdensome.

**RESiPSC v3.0** (`resipsc-v3.0.0`) is a full-stack, regulatory-grade computational quality control platform that detects, calibrates, and quantifies residual PSCs directly from single-cell RNA sequencing (`scRNA-seq`) data via memory-bounded chunked streaming.

```text
Single-Cell Input (.h5ad / .h5 / .zarr / .csv / .tsv / .txt / .mtx / .parquet)
  ├── 1. Streaming Ingestion & InputQCRules
  │     └── 2,000-cell chunks (up to 100k+ cells), HGNC mapping, log1p(CP10k),
  │         1,500 frozen HVGs + 60-gene curated master panel, z-score standardization
  ├── 2. Dual-Branch Hybrid Ensemble (resipsc-v3.0.0)
  │     ├── Classical Branch (60%): Calibrated XGBoost (0.50) + Random Forest (0.25) + LinearSVC (0.25)
  │     └── Deep Branch (40%): Compact VAE (32-dim latent) + Evidential Dirichlet MLP
  │           └── Closed-form probability, aleatoric ambiguity & epistemic vacuity
  ├── 3. Bi-Directional BiologicalPriorGate
  │     └── 32 strict terminal somatic blockers vs. pluripotency regulon support
  ├── 4. Multimodal FeatureSpaceOODDetector
  │     └── Ledoit-Wolf Mahalanobis + k-NN (VAE, TruncatedSVD-48, 60-gene markers) + recon MSE
  ├── 5. EVTTailCalibrator & Per-Lineage Rogan-Gladen Quantification
  │     └── Generalized Pareto Peak-Over-Threshold (target FPR 0.008, [0.35, 0.65]),
  │         lineage-stratified FPR, <LOQ reporting, binomial p-value & Clopper-Pearson 95% UCL
  └── 6. PCCP-Bounded AdaptiveDispositionClassifier & 21 CFR Part 11 Audit
        ├── Teratoma site priors (22 anatomical sites across 3 germ layers)
        ├── Safety multipliers: sample-power (γ_power), OOD/drift (γ_OOD), site prior (γ_site)
        └── Disposition:
              ├── RELEASE    (≤ 0.001% nominal / 0.0002% floor; N ≥ 1,500; in-distribution)
              ├── HOLD       (0.001% – 1.0%, <LOQ/underpowered N < 1,500, or OOD/drift alert)
              └── QUARANTINE (> 1.0% nominal / 0.35% floor; OOS investigation triggered)
```

---

## ✨ What's New & Key Capabilities (v3.0)

- **Multi-Center Real Human Corpus (90 Studies):** Trained and validated on **129 active curated dataset units** extracted from **229 biological files** (`18,979` cells, `4,180` PSCs) spanning GEO, ArrayExpress (`E-MTAB-6268`), CNGBdb, Human Cell Atlas, Tabula Sapiens v2 (28 organs), and CZ CELLxGENE.
- **Evidential Deep Learning + Classical Ensemble:** Pairs calibrated tree/linear models with a 32-dim VAE and Evidential Dirichlet MLP (`AutoencoderEmbedder` + `_EvidentialMLPNet`), decomposing uncertainty into aleatoric ambiguity and epistemic vacuity.
- **Bi-Directional Biological Prior Gate (`BiologicalPriorGate`):** Uses a 60-gene curated master panel (`10` core pluripotency, `10` extended pluripotency, `40` lineage blockers) and `32` strict terminal blockers to damp ambient-RNA false positives in mature somatic cells without suppressing real PSCs.
- **Extreme Value Theory (EVT) & Per-Lineage Quantification:** Fits a Generalized Pareto Distribution (`EVTTailCalibrator`) above the 95th percentile of out-of-fold real negative controls (`target_fpr = 0.008`, clamped to `[0.35, 0.65]`), paired with lineage-stratified Rogan-Gladen prevalence estimation, `<LOQ` gating, exact binomial p-values, and Clopper-Pearson 95% upper confidence limits.
- **PCCP-Bounded Adaptive Disposition (`AdaptiveDispositionClassifier`):** Tightens nominal FDA 21 CFR 1271 thresholds dynamically based on cell count power (`N < 1,500` enforces conservative `HOLD`), epistemic uncertainty / KL drift, and 22-site teratoma risk priors within locked Predetermined Change Control Plan bounds.
- **Real-Datasets-Only Cloud Discovery & Gated Promotion:**
  - Automated `Homo sapiens` curation from CZ CELLxGENE Discover API and NCBI GEO (`scripts/discover_real_datasets.py`, strictly enforcing `real_only=True` and ambiguity screening).
  - High-RAM / Kaggle 30 GB cloud training and SHA-256-verified release bundling (`scripts/cloud_train_pipeline.py`, `resipsc_cloud_real_train.ipynb`, `Dockerfile.cloud-train`).
  - Gated local model promotion (`scripts/promote_cloud_bundle.py`) requiring SHA-256 manifest verification, `RestrictedNumpyUnpickler` loading, ICH Q5E comparability checks, rollback snapshotting, and Part 11 audit logging.
- **Security-Hardened Full Stack:**
  - Fail-closed HMAC-SHA256 sessions (`resipsc_session`), role-based access control (`operator`, `reviewer`, `admin`), scrypt credential verification, token revocation (`jti`), and API rate limiting (`src/lib/auth.ts`, `src/api/security.py`).
  - `RestrictedNumpyUnpickler` + SHA-256 model digest checks (`resipsc/utils/joblib_utils.py`) blocking arbitrary pickle code execution.
  - Hardened non-root UID 1000 container (`Dockerfile.hardened`), loopback-bound Caddy reverse proxy (`Caddyfile`), and XML-escaped PDF report generation (`scripts/render_qc_pdf.py`).
- **6-Tab Next.js 16.5.1 Dashboard & Part 11 Audit UI:** `Benchmark`, `Sensitivity`, `QC Report` (20-section interactive report + PDF export + sequential chunked uploads + async job queue), `Datasets`, `Calibration`, and `Audit Trail` (live SHA-256 hash-chain verification, electronic signatures, and CSV export).
- **Streaming, Microservices & Nextflow DSL2:** 2,000-cell Apache Arrow / sparse CSR chunked execution (`scripts/qc_fast.py`, `resipsc/streaming/arrow_stream.py`), decoupled FastAPI + Celery + Redis service stack (`docker-compose.v3.yml`), reproducible Nextflow DSL2 pipeline (`nextflow/main.nf`), and GitHub Actions daily QA/QC (`daily-maintenance.yml`).

---

## 📊 Benchmark Performance

All primary benchmarks below are derived from leak-free, study-disjoint evaluations on the real human multi-study corpus (`results/multisite_results.json`, `results/lineage_results.json`, `results/spikein_results.json`, `results/gap_fix_summary.json`, and `MATERIALS AND METHODOLOGY/STAR_Methods_RESiPSC_v3.0.docx`).

### 1. Study-Disjoint Cross-Validation & Cross-Lineage (LOLO)

| Validation Suite | Scope | ROC-AUC | PR-AUC | Sensitivity | Specificity |
|:---|:---|---:|---:|---:|---:|
| **4-Fold Leave-Study-Out (LSO) — Fold Macro** | 4 folds across 90 studies (`@ 0.50` / `@ 0.65 EVT`) | **0.9601 ± 0.0645** | **0.9322** | 0.7956 / 0.7378 | 0.9795 / **0.9838** |
| **4-Fold LSO — Pooled OOF** | All OOF cells (`95% Bootstrap CI [0.8782, 0.8949]`) | **0.8871** | — | 0.6152 | 0.9825 |
| **4-Fold LSO — 90-Study Macro (`@ 0.65 EVT`)** | Per-study macro across 90 studies | **0.9356** | **0.9476** | 0.7278 | **0.9971** (`FPR 0.0029`) |
| **Leave-One-Lineage-Out (LOLO) — Macro** | Ectoderm, Mesoderm, Endoderm (58 test studies, `@ 0.50` / `@ 0.65`) | **0.9958** | **0.9674** | **0.9760** / 0.8762 | 0.9737 / **0.9793** |
| **Training CV (Model Card `resipsc-v3.0.0`)** | Internal CV (`95% CI [0.8901, 0.9051]`) | **0.8978** | **0.8669** | 0.6950 | 0.9801 |

### 2. Paired DeLong Baseline Comparisons (Identical Held-Out Cells)

| Comparator | RESiPSC ΔAUC | DeLong z-score | Two-Sided p-value |
|:---|---:|---:|---:|
| **Kuroda 3-Gene qPCR Panel** (*ESRG*, *CNMD*, *SFRP2*; Fold 1: `0.8484` vs `0.8119`) | **+0.0365** | +5.908 | `3.472 × 10⁻⁹` |
| **SingleR-Equivalent Spearman Reference Scorer** | **+0.0343** | +5.559 | `2.715 × 10⁻⁸` |

### 3. 100,000-Cell Strictly OOF Streaming Spike-In LOD & OOD Detection

- **Rare-Event Sensitivity (`100k` Streaming OOF):** At **0.001%** spike-in (`1` PSC in `100,000` background cells), RESiPSC achieves **0.80 ± 0.40** recall (`<LOQ (0.1468%)`, conservatively routed to `HOLD`).
- **Clean Mature Somatic `100k` Background:** `0.0%` estimated mean (`<LOQ (0.0049%)`) at `0.0%` spike-in; quantitative detection at **0.005%** (`0.0065%` estimated, binomial `p = 0.00191`) and **0.05%–0.1%** (`p ≤ 2.16 × 10⁻¹¹`).
- **Multimodal Feature-Space OOD Detection:** Combined OOD **AUC 0.8317** across partial-differentiation and unseen-tissue/corrupted stress controls (vs. `0.7638` epistemic-only; `0.9943` Mahalanobis AUC on glioblastoma stress controls).

---

## 🏛️ System Architecture

RESiPSC separates presentation, security enforcement, and heavy single-cell computation into an isolated multi-tier topology:

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                Client Browser (Port :3000 or Caddy :81 loopback)          │
│  - 6-Tab Next.js 16.5.1 Dashboard (Benchmark, Sensitivity, QC Report,     │
│    Datasets, Calibration, Audit Trail)                                    │
│  - 20-Section Interactive QC Report + XML-escaped PDF Export              │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │ HTTPS / Auth Cookie / 1 MB Chunks
┌────────────────────────────────────▼──────────────────────────────────────┐
│               Tier 1: Next.js 16.5.1 Gateway & App Server                 │
│  - Fail-closed HMAC-SHA256 Auth & RBAC (operator / reviewer / admin)      │
│  - Rate limiting & strict path/upload sanitization                        │
│  - Sequential chunk assembler + MemoryGuard (RAM floor enforcement)       │
│  - 13 App Router API routes (/api/resipsc/*, /api/audit/*, /api/health,   │
│    /api/calibration, /api/comparability, /api/auth/session)               │
└──────────────┬─────────────────────────────────────────┬──────────────────┘
               │ Subprocess JSON IPC                     │ Optional Queue
┌──────────────▼───────────────────────┐   ┌─────────────▼──────────────────┐
│  Tier 2A: Local Python Runtime       │   │  Tier 2B: V3 Microservice Stack│
│  - scripts/qc_fast.py (2k streaming) │   │  - FastAPI (src/api/main.py)   │
│  - resipsc/ V3.0 ML engine           │   │  - Celery workers + Redis 7    │
│  - 3.9 MB results/final_model.pkl    │   │  - docker-compose.v3.yml       │
│    (RestrictedNumpyUnpickler+SHA256) │   └─────────────┬──────────────────┘
└──────────────┬───────────────────────┘                 │
               └────────────────────┬────────────────────┘
                                    ▼
       ┌──────────────────────────────────────────────────────────┐
       │  Persistence: db/audit.db (Part 11) · db/calibration.db  │
       │               db/jobs.db · results/*.json & qc_reports/  │
       └──────────────────────────────────────────────────────────┘
```

---

## ☁️ Real-Dataset Discovery, Cloud Training & Gated Promotion

RESiPSC v3.0 separates high-RAM model training from local production promotion so only verified, real-human-corpus models enter `results/`:

1. **Discover & curate public `Homo sapiens` datasets (CELLxGENE / GEO, `real_only=True`):**
   ```bash
   python scripts/discover_real_datasets.py --max-datasets 250 --download-approved
   ```
2. **Train & package a SHA-256-verified release bundle (cloud CLI or `resipsc_cloud_real_train.ipynb`):**
   ```bash
   python scripts/cloud_train_pipeline.py --catalog-files catalogs/real_discovery_catalog.csv --archive
   ```
3. **Promote locally through SHA-256 verification, `RestrictedNumpyUnpickler`, and ICH Q5E comparability gating:**
   ```bash
   python scripts/promote_cloud_bundle.py --bundle bundles/latest.tar.gz --eval-npz-dir data/drive_extracted
   ```

---

## 📂 Repository Structure

```text
Resipsc-2/
├── resipsc/                           # Core Python ML & compliance package
│   ├── config.py                      # V3.0 hyperparameters, EVT/PCCP bounds, 2000-dataset scaling
│   ├── pipeline.py                    # End-to-end training & evaluation orchestrator
│   ├── cli.py                         # Package CLI entrypoint
│   ├── data/                          # Preprocessing, synthetic & real corpus acquisition
│   ├── features/                      # Pluripotency markers, SVD embeddings & VAE encoder
│   ├── models/                        # Ensemble, classical, evidential deep, BioPriorGate, transformer
│   ├── streaming/                     # Apache Arrow 1M-cell streaming module (arrow_stream.py)
│   ├── training/                      # V3 pipeline, multi-site benchmark & spike-in sweeps
│   ├── validation/                    # EVT calibrator, adaptive disposition, OOD, quantification, Q5E/Q10
│   ├── compliance/                    # 21 CFR Part 11 audit trail, PKI signatures, FMEA, PCCP, model card
│   ├── jobs/                          # Local SQLite-backed async QC job queue
│   └── utils/                         # RestrictedNumpyUnpickler, SHA-256 verification, memory & seed utils
├── src/                               # Next.js 16.5.1 web app + FastAPI/Celery V3 services
│   ├── app/                           # 6-tab dashboard UI, 20-section QC report, Audit Trail tab & API routes
│   ├── lib/                           # HMAC auth & RBAC (auth.ts), rate-limit, Prisma DB, Python IPC bridge
│   ├── api/                           # FastAPI inference API, Celery worker tasks & security middleware
│   └── streaming/                     # Streaming loader & worker interface
├── scripts/                           # Operational CLI runners (qc_fast.py, cloud_train_pipeline.py,
│                                      # discover_real_datasets.py, promote_cloud_bundle.py, qa_qc_workflow.py, etc.)
├── results/                           # Frozen model (final_model.pkl, 3.9 MB), model_card.json, benchmarks & QA report
├── nextflow/                          # Reproducible Nextflow DSL2 pipeline (main.nf, nextflow.config)
├── MATERIALS AND METHODOLOGY/         # STAR_Methods_RESiPSC_v3.0.docx
├── research/                          # Cell submission requirements & supporting evidence artifacts
├── docs/                              # Security audit findings (AUDIT_FINDINGS.md)
├── tests/                             # Python (v3 suite, cloud workflow, security) & Node.js security tests
├── .github/workflows/                 # Daily automated QA/QC maintenance workflow (daily-maintenance.yml)
├── resipsc_cloud_real_train.ipynb     # Kaggle 30 GB / Cloud discovery, training & bundle notebook
├── Dockerfile / Dockerfile.hardened   # Multi-stage hardened non-root production container (UID 1000)
├── Dockerfile.v3 / docker-compose.v3.yml # FastAPI + Celery + Redis V3 service stack
├── Dockerfile.cloud-train             # High-RAM cloud training container image
├── Caddyfile                          # Loopback-bound (:81) reverse proxy template
├── pyproject.toml & uv.lock           # Python package metadata & locked 70-package uv lockfile
└── package.json & package-lock.json   # Next.js 16.5.1 dependencies & scripts
```

---

## 🚀 Quickstart

### Prerequisites
- **Node.js**: v20+ (or Bun)
- **Python**: v3.10+ (`3.12` / `3.13` supported; optional `uv` for lockfile installs)
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/227182038-rgb/Resipsc-2.git
cd Resipsc-2
```

### 2. Set Up the Python Environment
Using `uv` (recommended, pinned via `uv.lock`):
```bash
uv sync
```
Or using standard `venv` + `pip`:
```bash
python -m venv venv

# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 3. Configure Environment & Start the Next.js Dashboard
Authentication is **fail-closed** (`AUTH_SECRET` and at least one role code are required to sign in to the UI/API):
```bash
cp .env.example .env
# Edit .env and set AUTH_SECRET (e.g. `openssl rand -hex 32`) plus role codes:
# RESIPSC_ADMIN_CODE, RESIPSC_REVIEWER_CODE, RESIPSC_OPERATOR_CODE (or RESIPSC_USERS_JSON)

npm ci
npm run db:push
npm run dev
```
Open `http://localhost:3000` in your browser.

### 4. Headless Streaming QC CLI
Run memory-bounded chunked QC directly on any supported single-cell matrix:
```bash
python scripts/qc_fast.py --input path/to/sample.h5ad --batch-id BATCH-2026-001
```
Key flags: `--max-cells` (default `100000`), `--chunk-size` (default `2000`), `--model` (default `results/final_model.pkl`), `--save 1|0`, `--no-cal`.

### 5. Nextflow DSL2 Pipeline
Run streaming QC, PDF rendering, and Part 11 audit verification in one reproducible pipeline:
```bash
nextflow run nextflow/main.nf --input data/pbmc3k_raw.h5ad --batch_id NF_BATCH_001
```

### 6. Production Docker Deployments
- **Hardened Standalone Web + ML Container (non-root UID 1000):**
  ```bash
  docker build -f Dockerfile.hardened -t resipsc:3.0.0 .
  docker run -p 3000:3000 -e AUTH_SECRET=<secret> -e RESIPSC_ADMIN_CODE=<code> resipsc:3.0.0
  ```
- **Decoupled V3 FastAPI + Celery + Redis Stack:**
  ```bash
  docker compose -f docker-compose.v3.yml up --build
  ```

### 7. Verification & Quality Checks
```bash
npm test                                       # Node security & joblib/auth tests
npm run lint && npm run typecheck              # ESLint & TypeScript check
python -m pytest tests/test_v3_suite.py        # Core v3 Python suite
python scripts/qa_qc_workflow.py --skip-tests  # Full QA/QC & compliance audit
```

---

## 📜 Regulatory Alignment Matrix

| Regulatory Guideline | RESiPSC v3.0 Implementation |
|:---|:---|
| **FDA 21 CFR Part 11** | Append-only SQLite event ledger (`db/audit.db`); SHA-256 forward hash-chaining (`prev_hash`); role-bound RBAC (`operator`/`reviewer`/`admin`); ECDSA P-384 PKI signatures (`resipsc/compliance/pki_signatures.py`); live verification & CSV export in the `Audit Trail` tab. |
| **FDA 21 CFR 1271** | Anchored to nominal `≤ 0.001%` release and `> 1.0%` quarantine purity limits with conservative `<LOQ` reporting and Clopper-Pearson 95% UCL. |
| **GAMP 5 (Category 5)** | Two-tier isolated architecture, memory guards (`MemoryGuard`), bounded streaming (`2,000`-cell chunks), fail-closed auth, and locked dependency manifests (`uv.lock`, `package-lock.json`). |
| **ICH Q5E** | Automated `ComparabilityEngine` testing Bland-Altman agreement, Cohen's $\kappa$, and sensitivity/specificity shifts before promoting cloud-retrained models (`scripts/promote_cloud_bundle.py`). |
| **ICH Q9(R1)** | FMEA module (`resipsc/compliance/fmea.py`) scoring risk priority numbers across input quality, evidential uncertainty, OOD shift, and runtime failures. |
| **ICH Q10** | Continuous batch distribution drift surveillance (`db/calibration.db`) via KL, Jensen-Shannon, Wasserstein-1, and KS metrics triggering CAPA/retraining review. |
| **FDA PCCP (Dec 2024)** | Predetermined Change Control Plan (`resipsc/compliance/pccp.py`) bounding adaptive disposition multipliers (`γ_power`, `γ_OOD`, `γ_site`) and locked retraining promotion gates. |

---

## ⚠️ Regulatory Status & Disclaimer

> **RESEARCH USE ONLY (RUO) — NOT FDA CLEARED OR APPROVED.**  
> RESiPSC v3.0 is a computational decision-support platform designed for process development, research benchmarking, and exploratory quality monitoring in cellular therapy research. It is **not** an approved clinical diagnostic or primary release assay for clinical drug products. Any disposition (`RELEASE`, `HOLD`, or `QUARANTINE`) must be orthogonally confirmed with validated wet-lab assays (such as droplet-digital PCR, flow cytometry, or clonogenicity assays) prior to clinical lot release decisions.

---

## 📄 License, Documentation & Attribution

- **Code License:** [MIT License](resipsc/LICENSE)
- **Methodology & Research Notes:** [STAR_Methods_RESiPSC_v3.0.docx](MATERIALS%20AND%20METHODOLOGY/STAR_Methods_RESiPSC_v3.0.docx) · [cell-submission-requirements-2026-12-11.md](research/final/cell-submission-requirements-2026-12-11.md) · [AUDIT_FINDINGS.md](docs/AUDIT_FINDINGS.md)
- **Maintainer:** Vishal B ([@227182038-rgb](https://github.com/227182038-rgb))
