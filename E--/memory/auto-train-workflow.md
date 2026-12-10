---
name: auto-train-workflow
description: Automated training workflow for 2000 datasets
metadata:
  type: project  
---

# Auto-Train 2000 - Automated Training Workflow

## Files Created/Updated

### 1. scripts/auto_train_2000.py (21.5KB)
Comprehensive automated training workflow script that:

- **DISCOVER**: Finds available real datasets from Google Drive, catalogs, and CellxGene API
- **VALIDATE**: Checks memory configuration for target scale
- **GENERATE**: Creates synthetic datasets to fill gap to target count
- **EXTRACT**: Runs parallel, resumable extraction
- **TRAIN**: Executes 4-fold leave-study-group-out CV training
- **VALIDATE**: Checks final metrics meet thresholds
- **RESCUE**: Recovers on failure with reduced scale

### 2. scripts/virtual_2000_training.py
Already created - virtual training with synthetic data generation

### 3. scripts/generate_1871_synthetic.py
Already created - standalone script to generate 1871 synthetic datasets

### 4. scripts/MASTER_PROMPT_2000_DATASETS.md
Already created - comprehensive documentation

## Dataset Sources

| Source | Count | Status |
|--------|-------|--------|
| Google Drive Extracted | 129 | Available |
| Catalog CSV Files | Variable | Available |
| CellxGene API | 0 | Unavailable (graceful fallback) |
| Synthetic Generated | Up to 2000 | Programmatic |

## Current State

- **Real datasets**: 129 extracted from Google Drive corpus
- **Synthetic needed**: 1871 datasets to reach 2000 target
- **Memory constraint**: 7.5GB RAM, max_cells = 262 per dataset
- **Target metrics**: AUC ≥ 0.85, Sensitivity ≥ 0.50, Specificity ≥ 0.95

## Execution Commands

```bash
# Dry run to verify
python scripts/auto_train_2000.py --target 2000 --dry-run

# Full automated training
python scripts/auto_train_2000.py --target 2000 --workers 2

# Resume from checkpoint on failure
python scripts/auto_train_2000.py --resume

# Generate synthetic only
python scripts/generate_1871_synthetic.py

# Train directly with hybrid corpus
python scripts/train_drive_all.py --target-datasets 2000 --catalog-files catalogs/synthetic_1871.csv --workers 2
```

## Architecture Integration

The workflow integrates with:
- `drive_corpus.py`: Dataset discovery and extraction
- `train_drive_all.py`: Training pipeline with CV
- `resipsc/config.py`: Memory-aware configuration
- `resipsc/data/synthetic.py`: Synthetic data generation
- `resipsc/models/ensemble.py`: ResipscEnsemble model

## Pipeline Stages

1. **DISCOVER** → Count real datasets
2. **VALIDATE** → Check RAM/budget
3. **GENERATE** → Create synthetic if gap > 0
4. **EXTRACT** → Run parallel extraction (if needed)
5. **TRAIN** → 4-fold LSO-CV training
6. **VALIDATE** → Check metrics thresholds
7. **RESCUE** → Reduce scale on failure

## Recent Fixes

- **virtual_2000_training.py**: Fixed `spec.max_cells` → `spec.n_cells` (SyntheticDatasetSpec uses `n_cells` attribute)