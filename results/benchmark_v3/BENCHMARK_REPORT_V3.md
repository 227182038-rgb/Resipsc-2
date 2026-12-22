# ReSiPSC resipsc-v3.0.0 Real-Corpus Benchmark Report

## 4-Way Real-Study Baseline Comparison (Leave-Study-Out Fold 1)

| Method | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity |
|--------|---------|--------|-----------|--------|-----|-------------|
| resipsc_v3 | 0.8484 | 0.7606 | 0.8702 | 0.5225 | 0.6529 | 0.9661 |
| resipsc_v3_at_evt_065 | 0.8484 | 0.7606 | 0.8614 | 0.364 | 0.5118 | 0.9745 |
| kuroda_3gene | 0.8119 | 0.7781 | 0.8901 | 0.4404 | 0.5892 | 0.9763 |
| celltypist_l2 | 0.8849 | 0.727 | 0.8117 | 0.6449 | 0.7187 | 0.9349 |
| singler_spearman | 0.8141 | 0.7627 | 0.4413 | 0.8368 | 0.5778 | 0.5385 |

## Fold-1 (GSE248497) Reconciliation Note

- Leak-free Fold-1 held-out cells (n=6302, 1912 PSC), seed=42: AUC=0.8484, Recall@0.50=0.5225, Recall@0.65=0.364. Prior leaked full-corpus model.gene_names run (AUC 0.8663, Recall@0.50 0.6506) reused full-corpus HVGs including GSE248497 (380 / 1,500 genes differed).
- Prior leaked full-corpus gene run: AUC=0.8663, Sens@0.50=0.6506 (380 / 1,500 genes differed).
- Reconciled leak-free Fold 1: AUC=0.8484, Sens@0.50=0.5225, Sens@0.65=0.364.

## Hanley-McNeil Statistical Tests (fixed r = 0.5)

- **vs kuroda_3gene**: delta_AUC=0.0365, z=5.908, p=3.459e-09, sig=True
- **vs celltypist_l2**: delta_AUC=-0.0365, z=-6.532, p=6.482e-11, sig=True
- **vs singler_spearman**: delta_AUC=0.0343, z=5.559, p=2.706e-08, sig=True

## Multi-Seed Reproducibility

- Mean Fold-1 AUC across seeds [42, 123, 456]: **0.8289 ± 0.0154** (source: results/gap_fix_summary.json, gap 5)

## Real-Cell Spike-In Titration (LOD)

| Ratio | Mean Recall | Precision | Est. Fraction % | Typical Adaptive Decision |
|-------|-------------|-----------|-----------------|---------------------------|
| ratio_1e-05 | 0.8000 | 0.0009 | 0.02935% | HOLD |
| ratio_5e-05 | 0.6400 | 0.0036 | 0.01876% | HOLD |
| ratio_0.0001 | 0.6000 | 0.0065 | 0.05694% | HOLD |
| ratio_0.0005 | 0.7000 | 0.0373 | 0.12239% | HOLD |
| ratio_0.001 | 0.8400 | 0.0906 | 0.12669% | HOLD |
| ratio_0.005 | 0.6640 | 0.2679 | 0.56381% | HOLD |
| ratio_0.01 | 0.7080 | 0.4396 | 1.16777% | QUARANTINE |
