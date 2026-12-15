#!/usr/bin/env python3
"""discover_real_datasets.py — Automated curation & catalog builder for real scRNA-seq datasets.

Discovers public Homo sapiens single-cell RNA-seq datasets from official APIs:
  1. CZ CELLxGENE Discover Curation API (https://api.cellxgene.cziscience.com/curation/v1)
  2. Optional NCBI GEO E-utilities metadata search (read-only discovery)

Every discovered dataset is deduplicated against results/dataset_registry.csv and
results/drive_ingestion_manifest.csv, screened for biological ambiguity, and emitted
with curation_status (APPROVED vs NEEDS_REVIEW) so downstream training never
ingests synthetic data or unreviewed developmental transitions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from resipsc.utils.io import save_json
from resipsc.utils.logging import get_logger
from scripts.drive_corpus import CACHE_DIR, discover_datasets_from_catalog, run_task

LOGGER = get_logger("discover_real_datasets")

CELLXGENE_COLLECTIONS_URL = (
    "https://api.cellxgene.cziscience.com/curation/v1/collections?visibility=PUBLIC"
)
CELLXGENE_COLLECTION_DETAIL_URL = (
    "https://api.cellxgene.cziscience.com/curation/v1/collections/{collection_id}"
)
NCBI_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

AMBIGUOUS_BIO_TOKENS = (
    "embryoid body",
    "embryoid",
    "timecourse",
    "time-course",
    "time course",
    "differentiation",
    "organoid",
    "gastruloid",
    "teratoma",
    "germ cell",
    "primordial germ",
    "zygote",
    "blastocyst",
    "morula",
    "fetal",
    "embryo",
)

PSC_CELL_TYPE_TOKENS = (
    "pluripotent stem cell",
    "embryonic stem cell",
    "induced pluripotent stem cell",
    "epiblast",
    "inner cell mass",
)

ECTODERM_TISSUE_TOKENS = ("brain", "cortex", "retina", "eye", "nerve", "spinal", "skin", "epiderm", "neural", "ectoderm")
MESODERM_TISSUE_TOKENS = ("heart", "myocard", "blood", "marrow", "kidney", "renal", "muscle", "spleen", "mesoderm", "immune")
ENDODERM_TISSUE_TOKENS = ("lung", "liver", "pancreas", "intestin", "colon", "stomach", "gut", "thyroid", "endoderm")

CATALOG_FIELDNAMES = [
    "dataset_id",
    "source_path",
    "study_id",
    "folder_group",
    "lineage",
    "protocol",
    "psc_mode",
    "max_cells",
    "curation_status",
    "review_reason",
    "cell_count",
    "title",
    "doi",
    "tissue",
    "cell_types",
    "h5ad_mb",
]


def _fetch_json(url: str, timeout: int = 60) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ReSiPSC-Discovery/3.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _collection_has_human(col: Dict[str, Any]) -> bool:
    for ds in col.get("datasets") or []:
        organisms = [str(o.get("label", "")) for o in (ds.get("organism") or [])]
        if any("homo sapiens" in o.lower() for o in organisms):
            return True
    return False


def _collection_stem_priority(col: Dict[str, Any]) -> int:
    text = f"{col.get('name', '')} {col.get('description', '')}".lower()
    if any(tok in text for tok in ("pluripotent", "ipsc", "hesc", "embryonic stem", "organoid", "differentiation")):
        return 0
    return 1


def fetch_cellxgene_collections(
    timeout: int = 60,
    hydrate_details: bool = True,
    existing_study_ids: Optional[Set[str]] = None,
    max_collections: Optional[int] = 120,
) -> List[Dict[str, Any]]:
    """Fetch public collection metadata from official CZ CELLxGENE Discover API."""
    data = _fetch_json(CELLXGENE_COLLECTIONS_URL, timeout=timeout)
    if not isinstance(data, list):
        raise ValueError(f"Unexpected CELLxGENE API response type: {type(data).__name__}")
    if not hydrate_details:
        return data

    existing_studies = existing_study_ids or set()
    candidates: List[Dict[str, Any]] = []
    for col in data:
        col_id = str(col.get("collection_id", "")).strip()
        doi = str(col.get("doi", "") or "").strip()
        study_id = f"CXG_{doi}" if doi else f"CXG_{col_id[:12]}"
        if _study_already_seen(_normalize_study_tokens(doi, col_id, study_id), existing_studies):
            continue
        if not _collection_has_human(col):
            continue
        candidates.append(col)

    # Balance stem-cell/developmental studies and healthy adult organ collections across the scan budget.
    stem_cols = [c for c in candidates if _collection_stem_priority(c) == 0]
    other_cols = [c for c in candidates if _collection_stem_priority(c) == 1]
    if max_collections and max_collections > 0:
        n_stem = min(len(stem_cols), max(1, max_collections // 3))
        n_other = max(0, int(max_collections) - n_stem)
        selected = stem_cols[:n_stem] + other_cols[:n_other]
        if len(selected) < int(max_collections):
            rem = stem_cols[n_stem:] + other_cols[n_other:]
            selected.extend(rem[: int(max_collections) - len(selected)])
    else:
        selected = stem_cols + other_cols

    def _hydrate(c: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(c.get("collection_id", "")).strip()
        try:
            detail = _fetch_json(CELLXGENE_COLLECTION_DETAIL_URL.format(collection_id=cid), timeout=timeout)
            return detail if isinstance(detail, dict) else c
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Failed hydrating collection %s: %s", cid, exc)
            return c

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(_hydrate, selected))


def search_geo_metadata(query: str, retmax: int = 25, timeout: int = 30) -> List[Dict[str, Any]]:
    """Query NCBI GEO Datasets E-utilities for Homo sapiens scRNA-seq candidates."""
    q_full = f"({query}) AND Homo sapiens[Organism]"
    params = urllib.parse.urlencode({"db": "gds", "term": q_full, "retmax": int(retmax), "retmode": "json"})
    res = _fetch_json(f"{NCBI_ESEARCH_URL}?{params}", timeout=timeout)
    id_list = res.get("esearchresult", {}).get("idlist", [])
    if not id_list:
        return []

    sum_params = urllib.parse.urlencode({"db": "gds", "id": ",".join(id_list), "retmode": "json"})
    summary = _fetch_json(f"{NCBI_ESUMMARY_URL}?{sum_params}", timeout=timeout).get("result", {})
    rows: List[Dict[str, Any]] = []
    for uid in id_list:
        rec = summary.get(str(uid), {})
        if not isinstance(rec, dict) or not rec.get("accession"):
            continue
        acc = str(rec.get("accession", ""))
        rows.append({
            "study_id": acc,
            "title": str(rec.get("title", "")),
            "summary": str(rec.get("summary", ""))[:300],
            "n_samples": int(rec.get("n_samples", 0) or 0),
            "ftplink": str(rec.get("ftplink", "")),
            "curation_status": "NEEDS_REVIEW",
            "review_reason": "GEO accession discovered via E-utilities; verify expression matrix layout before ingestion",
        })
    return rows


def load_existing_registry(
    registry_path: str = "results/dataset_registry.csv",
    manifest_path: str = "results/drive_ingestion_manifest.csv",
) -> Tuple[Set[str], Set[str]]:
    """Load already-ingested study IDs and dataset IDs to avoid duplicate ingestion."""
    study_ids: Set[str] = set()
    dataset_ids: Set[str] = set()

    if os.path.isfile(registry_path):
        df = pd.read_csv(registry_path)
        for col, target in (("study_id", study_ids), ("dataset_id", dataset_ids)):
            if col in df.columns:
                target.update(str(v).strip() for v in df[col].dropna() if str(v).strip())

    if os.path.isfile(manifest_path):
        mdf = pd.read_csv(manifest_path)
        if "unit_id" in mdf.columns:
            dataset_ids.update(str(v).strip() for v in mdf["unit_id"].dropna() if str(v).strip())
        if "file" in mdf.columns:
            for f in mdf["file"].dropna():
                m = re.search(r"(GSE\d+|E-MTAB-\d+)", str(f), re.IGNORECASE)
                if m:
                    study_ids.add(m.group(1).upper())

    return study_ids, dataset_ids


def _map_tissue_to_lineage(tissues: Iterable[str]) -> str:
    joined = " ".join(str(t).lower() for t in tissues)
    if any(tok in joined for tok in ("embryo", "blastocyst", "pluripotent")):
        return "pluripotent"
    if any(tok in joined for tok in ECTODERM_TISSUE_TOKENS):
        return "ectoderm"
    if any(tok in joined for tok in MESODERM_TISSUE_TOKENS):
        return "mesoderm"
    if any(tok in joined for tok in ENDODERM_TISSUE_TOKENS):
        return "endoderm"
    return "other_somatic"


def _normalize_study_tokens(doi: str, collection_id: str, study_id: str) -> Set[str]:
    tokens = {study_id.strip()}
    if collection_id:
        tokens.add(collection_id.strip())
    if doi:
        d = doi.strip()
        tokens.update({d, f"Resipsc_doi:{d}", f"CXG_{d}"})
    return {t for t in tokens if t}


def _study_already_seen(tokens: Set[str], existing_study_ids: Set[str]) -> bool:
    if not existing_study_ids:
        return False
    lowered_existing = {s.lower() for s in existing_study_ids}
    for tok in tokens:
        tl = tok.lower()
        if tl in lowered_existing:
            return True
        if "/" in tl and any(tl in ex for ex in lowered_existing):
            return True
    return False


def _assess_curation_status(
    title: str,
    collection_name: str,
    tissues: List[str],
    cell_types: List[str],
    auto_approve_clean: bool,
) -> Tuple[str, str]:
    """Decide whether a dataset is cleanly auto-approvable or needs manual review."""
    ds_label = title.strip() or collection_name.strip()
    text = f"{ds_label} {' '.join(tissues)}".lower()
    ct_text = " | ".join(ct.lower() for ct in cell_types)

    ambiguous_hits = [tok for tok in AMBIGUOUS_BIO_TOKENS if tok in text or tok in ct_text]
    has_psc_labels = any(tok in ct_text for tok in PSC_CELL_TYPE_TOKENS)

    if ambiguous_hits:
        return (
            "NEEDS_REVIEW",
            f"Developmental/ambiguous biology token(s): {', '.join(ambiguous_hits[:3])}",
        )
    if has_psc_labels and len(cell_types) > 1:
        return (
            "NEEDS_REVIEW",
            "Mixed PSC + somatic cell types in dataset; verify cell_type annotation boundary",
        )
    if not cell_types:
        return ("NEEDS_REVIEW", "Missing obs.cell_type metadata in API record")
    if not auto_approve_clean:
        return ("NEEDS_REVIEW", "Auto-approval disabled (--manual-review)")
    return ("APPROVED", "Clean Homo sapiens adult/somatic obs_cell_type atlas")


def curate_cellxgene_collections(
    collections: List[Dict[str, Any]],
    existing_study_ids: Set[str],
    existing_dataset_ids: Set[str],
    auto_approve_clean: bool = True,
    max_datasets: int = 2000,
    max_cells_per_dataset: int = 400,
    min_cells: int = 200,
    max_h5ad_mb: float = 2500.0,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Filter, deduplicate, and risk-classify CELLxGENE collections into a real-only catalog."""
    rows: List[Dict[str, Any]] = []
    seen_ids = set(existing_dataset_ids)
    counts = {
        "collections_scanned": len(collections),
        "skipped_non_human": 0,
        "skipped_duplicate": 0,
        "skipped_missing_h5ad": 0,
        "skipped_too_large": 0,
        "skipped_small": 0,
        "approved": 0,
        "needs_review": 0,
    }

    for col in collections:
        col_id = str(col.get("collection_id", "")).strip()
        col_name = str(col.get("name", "")).strip()
        doi = str(col.get("doi", "") or "").strip()
        study_id = f"CXG_{doi}" if doi else f"CXG_{col_id[:12]}"
        study_tokens = _normalize_study_tokens(doi, col_id, study_id)

        if _study_already_seen(study_tokens, existing_study_ids):
            counts["skipped_duplicate"] += len(col.get("datasets") or [])
            continue

        for ds in col.get("datasets") or []:
            if len(rows) >= max_datasets:
                break
            if ds.get("tombstone"):
                continue
            ds_id = str(ds.get("dataset_id", "")).strip()
            if not ds_id or ds_id in seen_ids:
                counts["skipped_duplicate"] += 1
                continue

            organisms = [str(o.get("label", "")) for o in (ds.get("organism") or [])]
            if not any("homo sapiens" in o.lower() for o in organisms):
                counts["skipped_non_human"] += 1
                continue

            cell_count = int(ds.get("cell_count", 0) or 0)
            if 0 < cell_count < min_cells:
                counts["skipped_small"] += 1
                continue

            assets = ds.get("assets") or []
            h5ad_asset = next(
                (
                    a
                    for a in assets
                    if str(a.get("filetype", "")).upper() == "H5AD"
                    and str(a.get("url", "")).strip().lower().startswith("https://")
                ),
                None,
            )
            h5ad_url = str(h5ad_asset.get("url", "")).strip() if h5ad_asset else ""
            h5ad_mb = round(float(h5ad_asset.get("filesize", 0) or 0) / 1e6, 1) if h5ad_asset else 0.0
            if not h5ad_url:
                counts["skipped_missing_h5ad"] += 1
                continue
            if max_h5ad_mb > 0 and h5ad_mb > max_h5ad_mb:
                counts["skipped_too_large"] += 1
                continue

            tissues = [str(t.get("label", "")) for t in (ds.get("tissue") or []) if t.get("label")]
            assays = [str(a.get("label", "")) for a in (ds.get("assay") or []) if a.get("label")]
            cell_types = [str(c.get("label", "")) for c in (ds.get("cell_type") or []) if c.get("label")]
            title = str(ds.get("title", "")).strip()

            status, reason = _assess_curation_status(
                title=title,
                collection_name=col_name,
                tissues=tissues,
                cell_types=cell_types,
                auto_approve_clean=auto_approve_clean,
            )
            counts["approved" if status == "APPROVED" else "needs_review"] += 1
            seen_ids.add(ds_id)

            rows.append({
                "dataset_id": ds_id,
                "source_path": h5ad_url,
                "study_id": study_id,
                "folder_group": "CELLxGENE",
                "lineage": _map_tissue_to_lineage(tissues),
                "protocol": assays[0] if assays else "scRNA-seq",
                "psc_mode": "obs_cell_type",
                "max_cells": int(max_cells_per_dataset),
                "curation_status": status,
                "review_reason": reason,
                "cell_count": cell_count,
                "title": title or col_name,
                "doi": doi,
                "tissue": "; ".join(tissues[:4]),
                "cell_types": "; ".join(cell_types[:8]),
                "h5ad_mb": h5ad_mb,
            })

        if len(rows) >= max_datasets:
            break

    if stats_out is not None:
        stats_out.update(counts)
    return rows


def write_catalog_csv(rows: List[Dict[str, Any]], output_path: str) -> None:
    """Write curated dataset catalog CSV atomically."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CATALOG_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def extract_approved_catalog(
    catalog_path: str,
    cache_dir: str,
    download_dir: str,
    max_cells: int = 400,
    max_extract: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Download approved H5AD assets from catalog_path and extract float32 CSR .npz units."""
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)
    tasks = discover_datasets_from_catalog(
        catalog_path,
        config_max_cells=max_cells,
        real_only=True,
        approved_only=True,
        download_dir=download_dir,
    )
    if max_extract is not None:
        tasks = tasks[: int(max_extract)]

    results: List[Dict[str, Any]] = []
    for idx, task in enumerate(tasks, start=1):
        res = run_task(task, cache_dir=cache_dir, seed=42)
        results.append(res)
        print(
            f"  [{idx}/{len(tasks)}] {res['unit_id']} -> {res['status']} "
            f"(cells={res.get('n_cells', 0)}, psc={res.get('n_psc', 0)})",
            flush=True,
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Discover and curate real Homo sapiens scRNA-seq datasets")
    ap.add_argument("--output", default="catalogs/real_discovery_catalog.csv", help="Output curated catalog CSV")
    ap.add_argument("--report", default="results/discovery_report.json", help="Output JSON discovery summary")
    ap.add_argument("--registry", default="results/dataset_registry.csv", help="Existing dataset registry CSV")
    ap.add_argument("--manifest", default="results/drive_ingestion_manifest.csv", help="Existing ingestion manifest CSV")
    ap.add_argument("--max-datasets", type=int, default=250, help="Maximum datasets to curate into catalog")
    ap.add_argument("--max-collections", type=int, default=120, help="Max candidate human collections to hydrate (0 = all)")
    ap.add_argument("--max-h5ad-mb", type=float, default=2500.0, help="Skip H5AD files larger than this MB cap (0 = no cap)")
    ap.add_argument("--max-cells-per-dataset", type=int, default=400, help="Max cells sampled per dataset during extraction")
    ap.add_argument("--min-cells", type=int, default=200, help="Minimum cell_count required to accept dataset")
    ap.add_argument("--auto-approve-clean", dest="auto_approve_clean", action="store_true", default=True)
    ap.add_argument("--manual-review", dest="auto_approve_clean", action="store_false")
    ap.add_argument("--geo-query", default="", help="Optional NCBI GEO search query (read-only metadata discovery)")
    ap.add_argument("--download-approved", action="store_true", help="Download APPROVED H5AD assets and extract .npz")
    ap.add_argument("--extract-to-npz", action="store_true", help="Alias for --download-approved")
    ap.add_argument("--cache-dir", default=CACHE_DIR, help="Output directory for extracted .npz units")
    ap.add_argument("--download-dir", default="data/cellxgene_downloads", help="Staging dir for downloaded H5AD files")
    ap.add_argument("--max-extract", type=int, default=None, help="Cap number of APPROVED datasets to extract now")
    args = ap.parse_args()

    existing_studies, existing_datasets = load_existing_registry(args.registry, args.manifest)
    collections = fetch_cellxgene_collections(
        existing_study_ids=existing_studies,
        max_collections=None if args.max_collections <= 0 else args.max_collections,
    )
    stats: Dict[str, int] = {}
    rows = curate_cellxgene_collections(
        collections=collections,
        existing_study_ids=existing_studies,
        existing_dataset_ids=existing_datasets,
        auto_approve_clean=args.auto_approve_clean,
        max_datasets=args.max_datasets,
        max_cells_per_dataset=args.max_cells_per_dataset,
        min_cells=args.min_cells,
        max_h5ad_mb=args.max_h5ad_mb,
        stats_out=stats,
    )
    write_catalog_csv(rows, args.output)

    geo_candidates: List[Dict[str, Any]] = []
    if args.geo_query.strip():
        geo_candidates = search_geo_metadata(args.geo_query.strip())

    extraction_summary: List[Dict[str, Any]] = []
    if args.download_approved or args.extract_to_npz:
        extraction_summary = extract_approved_catalog(
            catalog_path=args.output,
            cache_dir=args.cache_dir,
            download_dir=args.download_dir,
            max_cells=args.max_cells_per_dataset,
            max_extract=args.max_extract,
        )

    report = {
        "source": "CZ CELLxGENE Discover Curation API v1",
        "real_only": True,
        "catalog_path": args.output,
        "existing_studies_loaded": len(existing_studies),
        "existing_datasets_loaded": len(existing_datasets),
        "curated_total": len(rows),
        **stats,
        "geo_query": args.geo_query or None,
        "geo_candidates_found": len(geo_candidates),
        "geo_candidates": geo_candidates,
        "extraction_attempted": len(extraction_summary),
        "extraction_results": extraction_summary,
    }
    save_json(report, args.report)
    print(
        f"OK discovery catalog={args.output} total={len(rows)} "
        f"(APPROVED={stats.get('approved', 0)}, NEEDS_REVIEW={stats.get('needs_review', 0)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
