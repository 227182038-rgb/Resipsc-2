# ReSiPSC resipsc-v3.0.0 Real-Corpus Benchmark Report

## 4-Way Real-Study Baseline Comparison (Leave-Study-Out Fold 1)

| Method | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity |
|--------|---------|--------|-----------|--------|-----|-------------|
| resipsc_v3 | 0.8663 | 0.7783 | 0.8785 | 0.6506 | 0.7476 | 0.9608 |
| kuroda_3gene | 0.8119 | 0.7781 | 0.8901 | 0.4404 | 0.5892 | 0.9763 |
| celltypist_l2 | 0.8981 | 0.738 | 0.822 | 0.6956 | 0.7535 | 0.9344 |
| singler_spearman | 0.8131 | 0.7686 | 0.444 | 0.8394 | 0.5808 | 0.5421 |

## Paired DeLong Statistical Tests

- **vs kuroda_3gene**: delta_AUC=0.0544, z=8.989, p=0.0, sig=True
- **vs celltypist_l2**: delta_AUC=-0.0318, z=-6.005, p=1.917e-09, sig=True
- **vs singler_spearman**: delta_AUC=0.0532, z=8.802, p=0.0, sig=True

## Multi-Seed Reproducibility

- Mean Fold-1 AUC across seeds [42, 123, 456]: **0.8515 +/- 0.0087**

## Real-Cell Spike-In Titration (LOD)

| Ratio | Mean Recall | Precision | Est. Fraction % | Typical Adaptive Decision |
|-------|-------------|-----------|-----------------|---------------------------|
| ratio_0.0001 | 1.0000 | 0.1625 | 0.00000% | HOLD |
| ratio_0.001 | 1.0000 | 0.2679 | 0.00000% | HOLD |
| ratio_0.01 | 0.9237 | 0.7200 | 0.00000% | HOLD |
| ratio_0.1 | 0.9719 | 0.9724 | 10.31235% | QUARANTINE |
| ratio_1.0 | 0.9698 | 0.9964 | 68.71785% | QUARANTINE |
