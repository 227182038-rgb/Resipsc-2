import os
import json

def count_bio(root, skip_dirs=None):
    bio_exts = {'.h5ad', '.h5', '.csv', '.tsv', '.txt', '.tar', '.gz'}
    datasets = {}
    for dirpath, dirs, files in os.walk(root):
        if skip_dirs:
            dirs[:] = [d for d in dirs if d not in skip_dirs]
        subfolder = os.path.relpath(dirpath, root)
        for f in files:
            if f.lower().endswith('.ini'):
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext in bio_exts:
                full = os.path.join(dirpath, f)
                size = os.path.getsize(full)
                datasets.setdefault(subfolder, []).append({
                    'name': f, 'ext': ext, 'size_mb': round(size / 1e6, 2)
                })
    return datasets

# P&N Positive
pos = count_bio(r'G:\My Drive\Datasets P&N Inventory\Positive')
print('=== POSITIVE DATASETS (P&N Inventory) ===')
pos_total = 0
for sub, files in sorted(pos.items()):
    print(f'  [{sub}] -> {len(files)} files')
    pos_total += len(files)
    for f in files:
        print(f'    {f["name"]} ({f["ext"]}, {f["size_mb"]} MB)')
print(f'  TOTAL POSITIVE FILES: {pos_total}')
print()

# P&N Negative
neg = count_bio(r'G:\My Drive\Datasets P&N Inventory\Negative')
print('=== NEGATIVE DATASETS (P&N Inventory) ===')
neg_total = 0
for sub, files in sorted(neg.items()):
    print(f'  [{sub}] -> {len(files)} files')
    neg_total += len(files)
    for f in files:
        print(f'    {f["name"]} ({f["ext"]}, {f["size_mb"]} MB)')
print(f'  TOTAL NEGATIVE FILES: {neg_total}')
print()

# Resipsc main
res = count_bio(r'G:\My Drive\Datasets Resipsc', skip_dirs={'Metadata'})
print('=== DATASETS RESIPSC (by tissue/lineage) ===')
total_h5ad = 0
total_other = 0
for sub, files in sorted(res.items()):
    h5ad_count = sum(1 for f in files if f['ext'] == '.h5ad')
    other_count = len(files) - h5ad_count
    total_h5ad += h5ad_count
    total_other += other_count
    print(f'  [{sub}] -> {h5ad_count} .h5ad, {other_count} other')
print(f'  TOTAL .h5ad: {total_h5ad}')
print(f'  TOTAL other data files: {total_other}')
print(f'  GRAND TOTAL Resipsc files: {total_h5ad + total_other}')
print()

# Combined summary
print('=' * 60)
print('COMBINED SUMMARY')
print(f'  P&N Positive: {pos_total} data files')
print(f'  P&N Negative: {neg_total} data files')
print(f'  Datasets Resipsc: {total_h5ad + total_other} data files ({total_h5ad} .h5ad)')
print(f'  GRAND TOTAL: {pos_total + neg_total + total_h5ad + total_other} data files')
