# Pre-v3 Superseded Artifact Notice

`results/kuroda_comparison.json` contains **pre-v3.0.0** benchmark values (`resipsc_auc = 0.906`, `kuroda_auc = 0.8015`, `delong_p = 0.0`).

It is **kept in place only for legacy script compatibility** because `scripts/build_gap_fix_report.py:67` and `resipsc_colab_pipeline.ipynb:183` still read this path directly.

- Do **not** cite these values for RESiPSC v3.0.0.
- Do **not** describe `run_master_benchmark.py`'s Hanley-McNeil (1982) variance approximation as a DeLong test.
- Canonical v3.0.0 Fold-1 baseline comparisons live in `results/benchmark_v3/benchmark_results_v3.json`.
