# MASTER PROMPT: Scale ResiPSC Training to 2000 Datasets

## Executive Summary

This document provides the complete strategy, commands, and critical considerations for scaling the ResiPSC v3.0 model training from the current ~129 extracted datasets to a maximum of 2000 datasets. Two approaches are available:

1. **Real Data Augmentation** - Use existing + additional real datasets from Google Drive
2. **Virtual/Synthetic Augmentation** - Generate synthetic datasets to simulate scale

---

## Current State Baseline

| Metric | Value |
|--------|-------|
| Extracted Datasets | 129 (from 229 source files) |
| Memory | 7.5 GB RAM |
| Max Cells per Dataset | 262 (40% of RAM) |
| OOF Performance | ROC-AUC 0.8871, Sens 0.6152, Spec 0.9825 |
| Target Datasets | 2000 |
| Dataset Gap | 1871 datasets needed |

---

## DEEP-LEARNING CRITICALITIES & CONSTRAINTS

### 1. Memory Management (Critical)

**Memory Formula (from `resipsc/config.py`):**
```python
# Formula for max_cells_per_dataset based on RAM and dataset count:
# max_cells = (ram_gb * 0.4 * 1024^3) / (target_datasets * n_hvg * 4 bytes)

# For 2000 datasets at 7.5GB RAM:
max_cells = (7.5 * 0.4 * 1024**3) / (2000 * 1500 * 4) = 204 cells/dataset

# RECOMMENDED: Use 262 cells/dataset with 1871 real datasets, then fill remainder synthetically
```

**Memory Budget Calculation:**
| Parameter | Value |
|-----------|-------|
| Total RAM | 7.5 GB |
| Memory Budget | 40% of 7.5GB = 3.0 GB for training matrix |
| Training Matrix Size | n_cells x 1500 genes x 4 bytes |
| Max cells at 2000 datasets | 262 cells/dataset |
| Total cells (2000 x 262) | ~524,000 cells |
| Matrix size | 524k x 1500 x 4B = 3.15 GB |

### 2. Data Leakage Prevention

- **4-fold Leave-Study-Group-Out CV** ensures no gene/scaling leakage
- Each fold uses mu/sd computed ONLY from training set
- Test sets are NEVER used for normalization
- Gene universe (1500 HVG) selected from training data only

### 3. Feature Consistency

- HVG selection: 1500 genes (platform-consistent)
- Gene universe: ~1500 genes including:
  - 12 pluripotency markers (POU5F1, NANOG, SOX2, LIN28A, KLF4, MYC, ZFP42, ESRG, DPPA4, TDGF1, LEFTY1, PODXL)
  - 34 lineage-defining genes (ectoderm: PAX6, NES, DCX, MAP2, TUBB3, SOX1, EMX2, RBFOX3, GFAP, SLC1A3, OLIG2, SYN1, SL C1A3...; mesoderm: TBXT, MESP1, NKX2-5, TNNT2, MYH6, ACTA2, DES, MYOD1, PAX7, RUNX1, KDR, PDGFRA, TCAP, MYL2; endoderm: SOX17, FOXA2, GATA4, GATA6, HNF4A, PDX1, NKX6-1, AFP, ALB, KRT18, CDX2, ONECUT1, HNF1B, PROX1)
  - 12 mitochondrial genes (MT-CO1, MT-ND1, MT-CYB, MT-ATP6)
  - 5 Kuroda genes (ESRG, CNMD, SFRP2)
  - 1400 background genes (BG0000-BG1400)

### 4. Model Architecture Criticalities

**Ensemble Weights (immutable post-training):**
```python
# From resipsc/models/ensemble.py
classical_weight: float = 0.6   # XGB + RF + SVM
deep_weight: float = 0.4        # VAE + Evidential Dirichlet

# Intra-classical weights:
xgb_weight: float = 0.5
rf_weight: float = 0.25
svm_weight: float = 0.25
```

**EVT Calibration Critical Parameters:**
```python
evt_tail_quantile: float = 0.95   # Peak-Over-Threshold for GPD fit
evt_target_fpr: float = 0.008     # Target FPR for release decision
evt_max_threshold: float = 0.65   # Threshold ceiling
evt_min_threshold: float = 0.35   # Threshold floor
```

**Deep Model Architecture (from resipsc/models/deep.py):**

**VAE / Autoencoder:**
```python
ae_latent: int = 32               # Latent dimension
ae_epochs: int = 10               # Training epochs (10 for <8GB, 15 for >=8GB)
use_vae: bool = True              # Use variational autoencoder

# Encoder architecture:
# Input: (n_cells, 1500)
# - Linear(1500, 256) + LayerNorm + SiLU
# - Linear(256, 128) + LayerNorm + SiLU
# - Linear(128, 64) + LayerNorm + SiLU
# Output: (n_cells, 32)
```

**Evidential Dirichlet MLP:**
```python
mlp_hidden: tuple = (64, 32)      # Hidden layer sizes (128, 64 for >=8GB RAM)
mlp_epochs: int = 60              # Training epochs (60 for <8GB, 80 for >=8GB)
use_evidential: bool = True       # Output Dirichlet alphas

# Network architecture:
# - Linear(in_dim, h1) + LayerNorm + SiLU + Dropout(0.15)
# - Linear(h1, h2) + LayerNorm + SiLU + Dropout(0.10)
# - Linear(h2, 2) -> clamped logits -> softplus + 1 -> Dirichlet alphas >= 1.0

# Training hyperparameters:
# - Optimizer: AdamW (lr=2e-3, weight_decay=5e-4)
# - Scheduler: CosineAnnealingLR
# - Gradient clipping: 1.0
# - Batch size: min(256, n_samples)
# - Early stopping: patience=6, validation_fraction=0.15
# - KL annealing: 20% weight, annealed over half epochs
```

**Classical Model Hyperparameters:**
```python
# XGBoost:
xgb_n_estimators: int = 80        # 80 for <8GB, 100 for >=8GB
xgb_max_depth: int = 4
xgb_learning_rate: float = 0.1

# RandomForest:
rf_n_estimators: int = 80         # 80 for <8GB, 100 for >=8GB

# SVM (LinearSVC):
svm_kernel: str = "linear"
```

**EVT Calibration (from EVTTailCalibrator):**
```python
evt_tail_quantile: float = 0.95   # Peak-Over-Threshold for GPD fit
evt_target_fpr: float = 0.008     # Target FPR for release decision
evt_max_threshold: float = 0.65   # Threshold ceiling
evt_min_threshold: float = 0.35   # Threshold floor

# GPD fitting bounds:
gpd_shape_xi: clipped to [-0.35, 0.45]  # Shape parameter
gpd_scale_beta: clipped to [1e-4, 0.5]  # Scale parameter

# Fallback thresholds for <50 negative samples:
# threshold = 0.5 (no EVT calibration)
```

**Ensemble Scoring Pipeline:**
```python
# Step 1: HVG selection (1500 genes) from training data only
# Step 2: VAE encoding: 1500 -> 32-dim latent
# Step 3: Scale latent features with StandardScaler
# Step 4: Evidential Dirichlet MLP: alpha_0, alpha_1 per cell
# Step 5: Probability = alpha_1 / (alpha_0 + alpha_1)
# Step 6: Uncertainty decomposition:
#   - Aleatoric = (alpha_1 * alpha_0) / ((S^2) * (S + 1))
#   - Epistemic = 1 - |2*p - 1| * 0.5
# Step 7: Classical ensemble (XGB+RF+SVM weighted 0.6)
# Step 8: Weighted average: p = 0.6 * p_classical + 0.4 * p_deep
# Step 9: Biological Prior Gate for false positive prevention
# Step 10: EVT GPD calibration on OOF negative probabilities
```

**Evidential Loss Components:**
```python
# Expected MSE Risk:
# err = (y_onehot - probs)^2
# var = probs * (1 - probs) / (S + 1)
# mse_loss = sum(err + var, dim=1)

# Non-target KL regularization (annealed to 20%):
# KL(Dir(alpha_tilde) || Dir([1,1]))
# alpha_tilde = y_onehot + (1 - y_onehot) * alphas
```

### 5. Synthetic Data Realism Constraints

The synthetic simulator (`resipsc/data/synthetic.py`) implements:

**Realistic Features:**
- **Partial reprogramming** (deliberate AUC ceiling ~0.85-0.97) - prevents degenerate AUC=1.0
- **Batch effects** (gene shift + library-size factor)
- **Zero-inflated dropout** (severity scales with batch depth)
- **Ambient RNA contamination** (marker leakage into negatives)
- **Doublets** (co-expression of two lineages, elevated gene counts)
- **Low-quality cells** (low counts, high mitochondrial fraction)

**SyntheticDatasetSpec Parameters:**
```python
@dataclass
class SyntheticDatasetSpec:
    dataset_id: str              # Unique identifier
    publication: str             # Publication source
    country: str                 # Country of origin
    protocol: str                # Sequencing protocol
    lineage: str                 # One of: 'ectoderm', 'mesoderm', 'endoderm'
    n_cells: int                 # Total cells (max_cells_per_dataset cap)
    psc_fraction: float          # Residual PSC fraction (CRITICAL RANGE)
    batch_shift: float = 0.0     # Log-scale shift (-2.0 to +2.0 typical)
    depth_factor: float = 1.0    # Library size multiplier (0.5-2.0 typical)
    dropout_rate: float = 0.15   # Zero-inflation (0.10-0.30 typical)
    partial_reprogramming_rate: float = 0.05  # Ambiguous cells (0.05-0.20)
    seed: int = 0                # Random seed for reproducibility
```

**Parameter Ranges for Safe Generation:**
| Parameter | Safe Range | Critical Bound |
|-----------|------------|----------------|
| psc_fraction | 0.05-0.20 | <= 0.25 (must not exceed) |
| batch_shift | -1.0 to +1.0 | Avoid extreme values |
| depth_factor | 0.75-1.25 | Avoid >1.5 or <0.5 |
| dropout_rate | 0.10-0.25 | Avoid >0.35 |
| partial_reprogramming_rate | 0.05-0.15 | Avoid >0.25 |
| n_cells | 100-300 | Must match max_cells_per_dataset |

**CRITICAL: Do NOT generate synthetic data with PSC fractions > 0.25 as it will bias the model upward.**

**Realistic Base Specifications (`SYNTHETIC_DATASET_SPECS`):**
Existing 6 base specs have PSC fractions ranging from 0.12 to 0.25. When scaling to 1871 datasets:
- Use psc_fraction = 0.05 + 0.15 * random() to span 0.05 to 0.20
- Apply seed offsets to ensure diversity: seed = base_seed + 10000 + i
- Vary batch_shift by +/- 0.3 to simulate multi-site diversity

---

## APPROACH 1: Real Data Augmentation

### Prerequisites

- Access to Google Drive with datasets folder structure
- CSV catalog files with dataset metadata
- 1871+ additional real datasets available

### Step 1: Create Additional Catalog Files

Create `dataset_catalog_large.csv` with this structure:

```csv
dataset_id,source_path,study_id,folder_group,lineage,protocol,psc_mode,max_cells
EXT_001,/path/to/dataset1.h5ad,Study_External_1,Extended Catalog,mesoderm,10x Chromium,neg,262
EXT_002,/path/to/dataset2.h5ad,Study_External_2,Extended Catalog,ectoderm,10x Chromium,neg,262
```

### Step 2: Execute Training with Hybrid Corpus

```bash
# Train with synthetic + real data
python scripts/train_drive_all.py \
  --target-datasets 2000 \
  --catalog-files catalogs/synthetic_1871.csv \
  --workers 2
```

**Command Line Options:**

| Flag | Value | Purpose |
|------|-------|---------|
| `--target-datasets` | 2000 | Maximum dataset count |
| `--catalog-files` | paths | Additional CSV catalogs (supports multiple) |
| `--workers` | 2-4 | Parallel extraction workers |
| `--cellxgene-sample-rate` | 0.1 | CellxGene API sampling (if accessible) |
| `--skip-extract` | (flag) | Skip extraction, use cached only |
| `--extract-only` | (flag) | Only extract, don't train |

---

## APPROACH 2: Virtual/Synthetic Augmentation

### Strategy: Hybrid Training (Recommended)

Combine real extracted data with synthetically generated data to reach 2000 total. This maintains model validity while achieving scale.

### Phase 1: Generate Synthetic Datasets

**Option A: Use the built-in virtual training script (Recommended)**

```bash
# Generate synthetic catalog and files
python scripts/virtual_2000_training.py --dry-run

# Then execute:
python scripts/virtual_2000_training.py
```

The `virtual_2000_training.py` script automatically:
1. Counts real extracted datasets in `data/drive_extracted/`
2. Calculates synthetic count needed (2000 - real_count)
3. Generates synthetic catalog with diverse parameters
4. Creates `.h5ad` files in `data/synthetic_2000/`

**Option B: Manual synthetic generation (for custom parameters)**

```bash
# Generate synthetic datasets and catalog
python -c "
from scripts.virtual_2000_training import generate_synthetic_catalog, create_synthetic_files

# Generate 1871 synthetic datasets
specs = generate_synthetic_catalog(
    n_datasets=1871,
    output_path='catalogs/synthetic_1871.csv',
    max_cells=262,
    base_seed=10000
)
create_synthetic_files(specs, 'data/synthetic_2000', 262, 42)
"
```

### Phase 2: Create Synthetic Catalog

```bash
python -c "
import csv
import os

# Create synthetic catalog CSV
with open('catalogs/synthetic_1871.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['dataset_id', 'source_path', 'study_id', 'folder_group', 'lineage', 'protocol', 'psc_mode', 'max_cells'])
    for i in range(1871):
        lineage = ['ectoderm', 'mesoderm', 'endoderm'][i % 3]
        writer.writerow([
            f'syn_{i:04d}',
            f'data/synthetic_2000/syn_{i:04d}.h5ad',
            f'Study_syn_{i//100}',
            'Virtual_Synthetic',
            lineage,
            '10x Chromium v3',
            'neg',
            262
        ])
print('Created catalogs/synthetic_1871.csv')
"
```

### Phase 3: Execute Training

```bash
python scripts/train_drive_all.py \
  --target-datasets 2000 \
  --catalog-files catalogs/synthetic_1871.csv \
  --workers 2
```

### Alternative: Bulk Synthetic Generation

For generating synthetic data using the existing base specs:

```python
python -c "
from resipsc.data.synthetic import simulate_datasets, SYNTHETIC_DATASET_SPECS
import os

os.makedirs('data/synthetic_2000', exist_ok=True)

# Generate 1871 synthetic datasets by expanding base specs
# Each base spec produces varied outputs with seed variations
specs = []
base_specs = SYNTHETIC_DATASET_SPECS  # 6 base specs

# Replicate and modify to reach 1871
for i in range(311):  # 311 * 6 = 1866
    for base in base_specs:
        new_seed = base.seed + i * 100
        specs.append(SyntheticDatasetSpec(
            dataset_id=f'{i:03d}_{base.dataset_id}',
            publication=base.publication,
            country=base.country,
            protocol=base.protocol,
            lineage=base.lineage,
            n_cells=262,
            psc_fraction=base.psc_fraction * 0.8,  # Reduce to stay under 0.25
            batch_shift=base.batch_shift + (i % 5 - 2) * 0.1,  # Vary batch effects
            depth_factor=base.depth_factor * (0.9 + 0.2 * (i % 10) / 10.0),
            dropout_rate=base.dropout_rate + (i % 10) * 0.01,
            partial_reprogramming_rate=base.partial_reprogramming_rate + (i % 5) * 0.02,
            seed=new_seed,
        ))

# Add 5 more to reach exactly 1871
for i in range(5):
    from resipsc.data.synthetic import SyntheticDatasetSpec
    specs.append(SyntheticDatasetSpec(
        dataset_id=f'ext_{i:03d}_custom',
        publication='Extended Synthetic Batch',
        country='Virtual',
        protocol='10x Chromium v3',
        lineage='mixed',
        n_cells=262,
        psc_fraction=0.12,
        seed=9000+i,
    ))

ads = simulate_datasets(specs, max_cells_per_dataset=262, seed=42)
print(f'Generated {len(ads)} synthetic datasets')
"
```

---

## CRITICAL WARNINGS

### 1. Memory Constraints
- **Do NOT** increase `max_cells_per_dataset` above 262 without RAM upgrade
- Current 3.1GB matrix for 2000x262x1500 fits in 7.5GB RAM
- Increase would cause memory overflow
- Use `cell_multiplier` parameter for fine-tuning:
  ```python
  cfg = config_for_2000_datasets(target_datasets=2000, ram_gb=7.5, cell_multiplier=0.8)
  ```

### 2. Model Validation Required
After any scaling, verify:
- OOF ROC-AUC should remain ≥ 0.85
- Sensitivity: 0.55-0.65 (natural range)
- Specificity: ≥ 0.97 (should not degrade)
- EVT calibration FPR ≤ 0.008

### 3. Regulatory Considerations
- Synthetic data must be documented as such
- FDA 21 CFR 1271 compliance requires traceability
- Use `scripts/train_drive_all.py` audit trail integration
- All training events logged to `db/audit.db` with SHA-256 hash chain (21 CFR Part 11)

### 4. Performance Degradation Indicators
If any occur, stop and reduce dataset scale:
- MemoryError during matrix assembly
- OOF AUC < 0.80
- Sensitivity outside [0.50, 0.70]
- FPR > 0.015

---

## Complete Training Pipeline

### Recommended Execution Order

1. **Validate Configuration First (Dry Run)**
```bash
python scripts/train_drive_all.py --skip-extract --target-datasets 2000
```

2. **Create Output Directories**
```bash
mkdir -p results data/drive_extracted data/synthetic_2000 catalogs db
```

3. **Generate Synthetic Data (if using virtual augmentation)**
```bash
# See Phase 1-2 commands above
```

4. **Extract Real Data (if adding additional real datasets)**
```bash
python scripts/train_drive_all.py \
  --target-datasets 2000 \
  --catalog-files catalogs/additional_real.csv \
  --workers 4 \
  --extract-only
```

5. **Full Training Run**
```bash
python scripts/train_drive_all.py \
  --target-datasets 2000 \
  --catalog-files catalogs/synthetic_1871.csv \
  --workers 2
```

**For quick validation first:**
```bash
python scripts/train_drive_all.py --skip-extract --target-datasets 2000
```

### Monitoring During Execution

**PowerShell (Windows):**
```powershell
# Check RAM
python -c "from resipsc.utils.memory import total_ram_gb; print(f'RAM: {total_ram_gb():.1f}GB')"

# Monitor extracted dataset count
python -c "import os; print(len([f for f in os.listdir('data/drive_extracted') if f.endswith('.npz')]))"

# Check memory usage
Get-Process python* | Select-Object WS,PM,Handles

# Windows tasklist
tasklist /fi "imagename eq python.exe"
```

**Bash/Linux:**
```bash
# Check RAM
python -c "from resipsc.utils.memory import total_ram_gb; print(f'RAM: {total_ram_gb():.1f}GB')"

# Memory usage
ps aux | grep python | head -5
```

---

## Recovery from Failures

If training fails due to memory:

1. **Reduce max_cells_per_dataset:**
```python
from resipsc.config import config_for_2000_datasets

cfg = config_for_2000_datasets(target_datasets=2000, ram_gb=7.5, cell_multiplier=0.5)
# Results in ~131 cells/dataset
# This reduces total memory to ~1.6GB
```

2. **Use streaming pipeline for inference-only scaling:**
```bash
python scripts/streaming_pipeline.py data/corpora/large.h5ad --model results/final_model.pkl
```

3. **Chunked matrix assembly** (built-in for 500+ datasets):
   - The pipeline automatically uses chunked assembly for scale
   - Matrix is assembled in batches to avoid memory overflow

4. **Use fewer workers:**
```bash
python scripts/train_drive_all.py --target-datasets 2000 --workers 1
```

---

## Model Architecture Reference

### ResiPSC Ensemble Pipeline Flow

```
Input: Raw scRNA-seq matrix (cells x genes)
    |
    v
1. Cell QC: filter cells with < 10 genes, genes with < 3 cells
    |
    v
2. Pre-processing: pre-log inversion -> CP10k normalization -> log1p
    |
    v
3. HVG selection: 1500 most variable genes + 60 master markers
    |
    v
4. VAE Encoder: 1500 -> 32-dim latent (LayerNorm + SiLU)
    |
    v
5. Hybrid Scoring:
   - Classical Ensemble (XGB+RF+LinearSVC weighted 0.6): outputs p_classical
   - Evidential Dirichlet MLP (0.4): outputs p_deep, alphas, uncertainty
   |
   v
6. Weighted Average: p = 0.6 * p_classical + 0.4 * p_deep
    |
    v
7. Biological Prior Gate: suppresses mature-lineage false positives
    |
    v
8. EVT GPD Calibration: Peak-Over-Threshold on OOF negatives
    |
    v
9. Adaptive Threshold: Clopper-Pearson + epistemic OOD + site prior
    |
    v
Output: PSC probability, binary decision, uncertainty metrics
```

### VAE Architecture (from resipsc/features/embedding.py)

```python
# Encoder
Input: (n_cells, 1500)
- Linear(1500, 256) + LayerNorm + SiLU
- Linear(256, 128) + LayerNorm + SiLU
- Linear(128, 64) + LayerNorm + SiLU
Output: (n_cells, 32)

# Decoder
- Linear(32, 64) + ReLU
- Linear(64, 128) + ReLU
- Linear(128, 256) + ReLU
- Linear(256, 1500) + Sigmoid
Reconstruction: (n_cells, 1500)
Loss: MSE + KL divergence
```

---

## File Locations

| Purpose | Path |
|---------|------|
| Training Script | `scripts/train_drive_all.py` |
| Config | `resipsc/config.py` |
| Synthetic Generator | `resipsc/data/synthetic.py` |
| Catalog Template | `scripts/catalog_template.csv` |
| Drive Corpus | `scripts/drive_corpus.py` |
| Streaming Pipeline | `scripts/streaming_pipeline.py` |
| Results Directory | `results/` |
| Extracted Data | `data/drive_extracted/` |
| Synthetic Data | `data/synthetic_2000/` |
| Catalogs | `catalogs/` |
| Audit Database | `db/audit.db` |

---

## Contact & Next Steps

1. Ensure `results/` directory exists and is writable
2. Verify `data/drive_extracted/` contains 129 `.npz` files
3. Run with `--skip-extract` first to validate config
4. Add `--extract-only` after extraction to skip training

```bash
# Validation run:
python scripts/train_drive_all.py --skip-extract --target-datasets 2000

# Full training:
python scripts/train_drive_all.py --target-datasets 2000 --workers 2
```

---

## Expected Outputs

After successful training, the following files will be created in `results/`:

| File | Description |
|------|-------------|
| `final_model.pkl` | Trained ResiPSC ensemble model |
| `dataset_registry.csv` | Catalog of all processed datasets |
| `drive_ingestion_manifest.csv` | Extraction manifest with study/group info |
| `drive_cv_results.json` | 4-fold CV results with metrics |
| `model_card.json` | Model card with provenance and metrics |
| `spikein_results.json` | Spike-in validation results |
| `temperature_calibrator.pkl` | EVT calibration parameters |

---

## Regulatory Documentation

### FDA 21 CFR Part 11 Compliance

The pipeline implements:
- **Append-only audit log** in `db/audit.db`
- **SHA-256 hash-chained** event records
- **Electronic signatures** for model promotion
- **Version-controlled** model artifacts

### EMA / ICH Guidelines

- Purity criterion: residual PSC <= 0.001% (with orthogonal confirmation)
- Q9(R1) Quality Risk Management implemented
- Q10 Pharmaceutical Quality System followed

### Quality Control Checkpoints

| Metric | Threshold | Failure Action |
|--------|-----------|----------------|
| OOF ROC-AUC | ≥ 0.85 | Stop and reduce dataset scale if < 0.80 |
| Sensitivity (OOF) | 0.55-0.65 | Investigate if < 0.50 or > 0.70 |
| Specificity (OOF) | ≥ 0.97 | Investigate if < 0.95 |
| EVT FPR | ≤ 0.008 | Investigate if > 0.015 |
| Memory usage | < 4GB | Reduce cell_multiplier or max_cells |
| Training loss | Should decrease steadily | Stop if NaN/Inf |
| Validation accuracy | Stable across folds | Stop if diverging |

**Post-Training Validation Script:**
```python
import joblib
import numpy as np
from resipsc.validation.metrics import evaluate_oof_performance

model = joblib.load('results/final_model.pkl')
metrics = evaluate_oof_performance(model, cv_folds=4)

print(f"ROC-AUC: {metrics['auc']:.4f} (target: ≥ 0.85)")
print(f"Sensitivity: {metrics['sensitivity']:.4f} (target: 0.55-0.65)")
print(f"Specificity: {metrics['specificity']:.4f} (target: ≥ 0.97)")
print(f"FPR: {metrics['fpr']:.4f} (target: ≤ 0.008)")

assert metrics['auc'] >= 0.85, f"AUC below threshold: {metrics['auc']}"
assert 0.50 <= metrics['sensitivity'] <= 0.70, f"Sensitivity out of range: {metrics['sensitivity']}"
assert metrics['specificity'] >= 0.95, f"Specificity below threshold: {metrics['specificity']}"
assert metrics['fpr'] <= 0.015, f"FPR above threshold: {metrics['fpr']}"
```

### Immediate Execution Checklist

1. **Verify environment:**
```bash
python -c "from resipsc.utils.memory import total_ram_gb; print(f'RAM: {total_ram_gb():.1f}GB')"
python -c "from resipsc.config import config_for_2000_datasets; cfg = config_for_2000_datasets(); print(f'max_cells: {cfg.max_cells_per_dataset}')"
```

2. **Create directory structure:**
```bash
mkdir -p results data/drive_extracted data/synthetic_2000 catalogs db
```

3. **Validate config (dry run):**
```bash
python scripts/train_drive_all.py --skip-extract --target-datasets 2000
```

4. **Generate synthetic datasets:**
```bash
python scripts/virtual_2000_training.py
```

5. **Run full training:**
```bash
python scripts/train_drive_all.py --target-datasets 2000 --workers 2
```

6. **Validate results:**
```bash
python scripts/run_phase4_validation.py results/final_model.pkl
```

**Quick OOF validation:**
```bash
python -c "
import joblib
model = joblib.load('results/final_model.pkl')
print('Model loaded successfully')
print('Model type:', type(model).__name__)
"

### Synthetic Data Generation Script (Complete)

Save the following as `scripts/generate_1871_synthetic.py`:

```python
#!/usr/bin/env python3
"""Generate 1871 synthetic datasets to fill the gap to 2000 total.

Run this after verifying 129 real datasets are in data/drive_extracted/
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resipsc.data.synthetic import (
    SyntheticDatasetSpec,
    LINEAGE_GENES,
    simulate_datasets,
)
from resipsc.utils.memory import total_ram_gb
from resipsc.utils.seed import seed_everything

def main():
    # Configuration
    TARGET_TOTAL = 2000
    MAX_CELLS = 262  # Memory-constrained from 7.5GB RAM

    # Count real datasets
    real_dir = "data/drive_extracted"
    real_count = 0
    if os.path.exists(real_dir):
        real_count = len([f for f in os.listdir(real_dir) if f.endswith(".npz")])

    synthetic_needed = TARGET_TOTAL - real_count
    print(f"Real datasets: {real_count}")
    print(f"Synthetic datasets needed: {synthetic_needed}")

    # Create output directories
    os.makedirs("data/synthetic_2000", exist_ok=True)
    os.makedirs("catalogs", exist_ok=True)

    # Generate specs with controlled diversity
    lineages = list(LINEAGE_GENES.keys())

    # Define parameter ranges for diversity
    psc_fractions = np.linspace(0.08, 0.18, 6).tolist()  # 8-18% PSC range (safe)
    depth_factors = np.linspace(0.85, 1.15, 5).tolist()    # Library size variation
    dropout_rates = np.linspace(0.12, 0.25, 5).tolist()    # Dropout variation
    protocols = ["10x Chromium v3", "10x Chromium v2", "Drop-seq"]
    countries = ["China", "Japan", "Germany", "Spain", "USA", "UK", "Sweden", "Canada"]

    specs = []
    for i in range(synthetic_needed):
        lineage = lineages[i % len(lineages)]
        psc_frac = psc_fractions[i % len(psc_fractions)]
        depth = depth_factors[i % len(depth_factors)]
        dropout = dropout_rates[i % len(dropout_rates)]
        protocol = protocols[i % len(protocols)]
        country = countries[i % len(countries)]
        pub_num = (i // 100) + 1

        spec = SyntheticDatasetSpec(
            dataset_id=f"SYN_{i:05d}",
            publication=f"Synthetic Batch {pub_num} (Extended)",
            country=country,
            protocol=protocol,
            lineage=lineage,
            n_cells=MAX_CELLS,
            psc_fraction=psc_frac,
            batch_shift=0.0,  # No batch shift for synthetic uniformity
            depth_factor=depth,
            dropout_rate=dropout,
            partial_reprogramming_rate=0.10 + 0.05 * (i % 5) / 5.0,
            seed=10000 + i,
        )
        specs.append(spec)

    # Generate datasets
    print(f"\nGenerating {len(specs)} synthetic datasets...")
    seed_everything(42)
    ads = simulate_datasets(specs, max_cells_per_dataset=MAX_CELLS, with_artifacts=True)

    # Save datasets
    for adata in ads:
        output_path = f"data/synthetic_2000/{adata.obs['dataset_id'].iloc[0]}.h5ad"
        adata.write_h5ad(output_path)

    print(f"Created {len(ads)} synthetic dataset files")

    # Write catalog CSV
    catalog_path = "catalogs/synthetic_1871.csv"
    with open(catalog_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset_id", "source_path", "study_id", "folder_group",
            "lineage", "protocol", "psc_mode", "max_cells"
        ])
        for spec in specs:
            writer.writerow([
                spec.dataset_id,
                f"data/synthetic_2000/{spec.dataset_id}.h5ad",
                f"Study_{spec.dataset_id[:8]}",
                "Virtual_Synthetic",
                spec.lineage,
                spec.protocol,
                "neg",
                spec.max_cells,
            ])

    print(f"Catalog written to: {catalog_path}")
    print("\nNext steps:")
    print(f"  python scripts/train_drive_all.py --target-datasets {TARGET_TOTAL} --catalog-files catalogs/synthetic_1871.csv --workers 2")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

### Execute the Complete Workflow

```bash
# 1. Verify environment
python -c "from resipsc.utils.memory import total_ram_gb; print(f'RAM: {total_ram_gb():.1f}GB')"

# 2. Create directories
python -c "import os; os.makedirs('results', exist_ok=True); os.makedirs('data/synthetic_2000', exist_ok=True); os.makedirs('catalogs', exist_ok=True); os.makedirs('db', exist_ok=True)"

# 3. Count existing real datasets
python -c "import os; print('Real datasets:', len([f for f in os.listdir('data/drive_extracted') if f.endswith('.npz')]))"

# 4. Generate synthetic data
python scripts/generate_1871_synthetic.py

# 5. Validate configuration
python scripts/train_drive_all.py --skip-extract --target-datasets 2000

# 6. Train with hybrid corpus
python scripts/train_drive_all.py --target-datasets 2000 --catalog-files catalogs/synthetic_1871.csv --workers 2

# 7. Verify outputs
python scripts/run_phase4_validation.py results/final_model.pkl
```