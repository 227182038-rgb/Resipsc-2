# Open Questions & Assumptions Requiring Owner Confirmation

## Assumptions Made During This Audit
1. **Active vs Abandoned Subsystems**: Based on commit timestamps (`99a3245`, `7aec5bf`), runtime DB activity, and `tests/test_v3_suite.py`, we treated Next.js (`src/app/**`) + `scripts/qc_fast.py`/`qc_jobs.py` + `resipsc/models/ensemble.py` as the **active production system**, and `src/api/*`, `src/streaming/*`, `Dockerfile.v3`, `resipsc/training/v3_pipeline.py` as **unfinished/abandoned microservice scaffolding**.
2. **Pre-Existing Dirty Workspace**: `db/audit.db`, `db/calibration.db`, `results/qc_reports/BATCH-001_91f90e213c01.json`, and `results/qc_reports/vishk_0e6e20ac949d.json` were left untouched, assuming they represent the owner's latest local interactive QA session prior to this audit.
3. **Training Data Absence**: Because `G:\My Drive\Datasets P&N Inventory` and `G:\My Drive\Datasets Resipsc` are external local paths not present in git, corpus ingestion rules in `scripts/drive_corpus.py` could only be audited statically against `data/drive_extracted/*.npz`.

---

## Questions for the Project Owner / Engineering Lead

1. **Architecture Intent (`ARCH-01`)**:
   Should the broken FastAPI + Celery + Redis + `scvi-tools` skeleton (`src/api/*`, `src/streaming/*`, `src/migration.py`, `Dockerfile.v3`, `docker-compose.v3.yml`, `resipsc_v3_train*.ipynb`) be deleted/archived, or is it actively planned to replace Next.js subprocess execution?

2. **Prevalence Quantification vs Quarantine Cutoff Policy (`BUG-01`, `BUG-13`)**:
   Under `results/final_model.pkl`, `quantification = {"sens": 0.695, "fpr": 0.0199}` zeros all detected fractions `< 1.99%` and blocks `QUARANTINE` at the clinical `1.0%` limit (`pct_point = 0.0 < 1.0`). Was `oof_fpr = 0.0199` (driven by Day 11/24 differentiating cells) intentionally applied to production somatic batches, or should production Rogan-Gladen subtraction use the clean somatic FPR (`~0.0`) / raw conservative counts for `QUARANTINE`?

3. **Deployment Model & Security Boundary (`SEC-01`, `SEC-02`, `SEC-03`)**:
   Is RESiPSC strictly a single-user local desktop research tool bound to `127.0.0.1`, or is multi-user/hospital deployment intended? If networked, what identity provider (OIDC/LDAP/NextAuth credentials) should authenticate operators and QA signers for 21 CFR Part 11 signatures?

4. **Leak-Free LOD & Benchmark Claims (`SCI-01`, `SCI-02`, `SCI-03`)**:
   Are out-of-fold 100k-cell spike-in titrations and leak-free Fold-1 gene selections planned prior to submitting `paper/manuscript_draft.md`? And for ICH Q5E comparability (`scripts/comparability_api.py`), why were `old_model` and `new_model` evaluated through asymmetric code paths (`predict_proba` vs `score_chunk`) on synthetic training data?

5. **Corpus Provenance & `ESC-77h` Labeling (`SCI-04`, `REPO-01`)**:
   - Why are `GSE226228` `ESC-77h` (77-hour differentiated) cells labeled `is_psc=1` in `scripts/drive_corpus.py:448-454`?
   - Can public accession downloaders/manifests replace hardcoded `G:\My Drive\...` paths without violating study data-use agreements or privacy limits on human-derived scRNA-seq?

6. **License Choice (`REPO-01`)**:
   `pyproject.toml` and `README.md` reference MIT (with CC-BY-4.0 for benchmarks/figures), yet no root `LICENSE` file exists and `resipsc_code.zip`, `.docx` docs, and `data/drive_extracted/` third-party human datasets are committed/present. Which exact open-source license and dataset redistribution policy applies?

7. **Calibration Baseline Semantics (`OPS-02`, `BUG-05`)**:
   75 of 78 rows in `db/calibration.db` are marked `DRIFTED` (with reference updated `2026-11-28 11:07:57 UTC` over 4,000 cells). Should `CalibrationMonitor` store separate baselines per cell product / reference protocol rather than one global `id=1` row across PBMCs, Embryoid Bodies, and pure H9 PSCs?
