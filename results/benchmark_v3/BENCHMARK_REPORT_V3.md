# ReSiPSC resipsc-v3.0.0 Real-Corpus Benchmark Report

## 4-Way Real-Study Baseline Comparison (Leave-Study-Out Fold 1)

| Method | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity |
|--------|---------|--------|-----------|--------|-----|-------------|
| resipsc_v3 | 0.8454 | 0.7628 | 0.881 | 0.6156 | 0.7248 | 0.9638 |
| resipsc_v3_at_evt_065 | 0.8454 | 0.7628 | 0.8741 | 0.4686 | 0.6101 | 0.9706 |
| kuroda_3gene | 0.8119 | 0.7781 | 0.8901 | 0.4404 | 0.5892 | 0.9763 |
| celltypist_l2 | 0.8981 | 0.738 | 0.822 | 0.6956 | 0.7535 | 0.9344 |
| singler_spearman | 0.8131 | 0.7686 | 0.444 | 0.8394 | 0.5808 | 0.5421 |

## Fold-1 (GSE248497) Reconciliation Note

- Same Fold-1 held-out cells (n=6,302, 1,912 PSC), seed (42), and cutoff (0.50). Prior benchmark_results_v3.json read model.gene_names (1,500 HVGs selected over all 129 Drive units including GSE248497, swapping 327 genes relative to tr_units-only selection), inflating AUC 0.8454 -> 0.8663 and Recall@0.50 0.6156 -> 0.6506.
- Prior leaked full-corpus gene run: AUC=0.8663, Sens@0.50=0.6506 (327 / 1,500 genes differed).
- Reconciled leak-free Fold 1: AUC=0.8454, Sens@0.50=0.6156, Sens@0.65=0.4686.

## Paired DeLong Statistical Tests

- **vs kuroda_3gene**: delta_AUC=0.0336, z=5.417, p=6.048e-08, sig=True
- **vs celltypist_l2**: delta_AUC=-0.0527, z=-9.547, p=0.0, sig=True
- **vs singler_spearman**: delta_AUC=0.0324, z=5.229, p=1.709e-07, sig=True

## Multi-Seed Reproducibility

- Mean Fold-1 AUC across seeds [42, 123, 456]: **0.8515 +/- 0.0087**

## Real-Cell Spike-In Titration (LOD)

| Ratio | Mean Recall | Precision | Est. Fraction % | Typical Adaptive Decision |
|-------|-------------|-----------|-----------------|---------------------------|
| ratio_1e-05 | 0.8000 | 0.0007 | 0.00000% | HOLD |
| ratio_5e-05 | 0.7200 | 0.0032 | 0.00000% | HOLD |
| ratio_0.0001 | 0.8000 | 0.0070 | 0.00000% | HOLD |
| ratio_0.0005 | 0.6800 | 0.0289 | 0.00000% | HOLD |
| ratio_0.001 | 0.7200 | 0.0599 | 0.00000% | HOLD |
| ratio_0.005 | 0.7680 | 0.2526 | 0.00000% | HOLD |
| ratio_0.01 | 0.7760 | 0.3961 | 0.08805% | HOLD |
