#!/usr/bin/env python3
"""
Phase 1 Data Integrity Script.
Calculates SHA-256 hashes, file sizes, and record counts for core data files.
"""

import hashlib
import json
from pathlib import Path
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[2]

FILES_TO_CHECK = [
    {
        "name": "seoul_sales_admin_2025.zip",
        "path": PROJ_ROOT / "data/raw/seoul_sales_admin_2025.zip",
        "type": "raw_zip",
    },
    {
        "name": "seoul_stores_admin_latest.zip",
        "path": PROJ_ROOT / "data/raw/seoul_stores_admin_latest.zip",
        "type": "raw_zip",
    },
    {
        "name": "rag_corpus_basic.jsonl",
        "path": PROJ_ROOT / "data/processed/rag_corpus_basic.jsonl",
        "type": "jsonl",
    },
    {
        "name": "rag_corpus_multilevel.jsonl",
        "path": PROJ_ROOT / "data/processed/rag_corpus_multilevel.jsonl",
        "type": "jsonl",
    },
    {
        "name": "experiment_questions.csv",
        "path": PROJ_ROOT / "data/processed/experiment_questions.csv",
        "type": "csv",
    },
    {
        "name": "experiment_ground_truth.csv",
        "path": PROJ_ROOT / "data/processed/experiment_ground_truth.csv",
        "type": "csv",
    },
]

def get_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with filepath.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def count_lines(filepath: Path) -> int:
    count = 0
    with filepath.open("rb") as f:
        for _ in f:
            count += 1
    return count

def main():
    results = []
    print("Computing SHA-256 hashes and record counts...")
    
    for item in FILES_TO_CHECK:
        p = item["path"]
        if not p.exists():
            print(f"File missing: {p}")
            results.append({
                "name": item["name"],
                "path": str(p),
                "exists": False
            })
            continue
            
        file_size = p.stat().st_size
        sha256 = get_sha256(p)
        record_count = None
        
        if item["type"] == "jsonl":
            record_count = count_lines(p)
        elif item["type"] == "csv":
            df = pd.read_csv(p)
            record_count = len(df)
        elif item["type"] == "raw_zip":
            # For raw zip, we can record the zip size
            record_count = "N/A (ZIP archive)"
            
        res = {
            "name": item["name"],
            "relative_path": str(p.relative_to(PROJ_ROOT)).replace("\\", "/"),
            "size_bytes": file_size,
            "sha256": sha256,
            "record_count": record_count
        }
        results.append(res)
        print(f"  {item['name']}: {file_size:,} bytes | SHA-256: {sha256[:12]}... | Records: {record_count}")

    out_file = PROJ_ROOT / ".runtime-tmp/data_integrity_audit.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved data integrity audit results to {out_file}")

if __name__ == "__main__":
    main()
