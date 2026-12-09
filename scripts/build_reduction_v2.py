#!/usr/bin/env python3
"""
Build and validate reduced v2 RAG corpora under data/reduction_v2/.

Scope:
- Areas: Gongdeok-dong (11440565) and Daeheung-dong (11440600)
- Period: All four quarters of 2025 (20251-20254; year 2025 for multi-quarter summaries)
- Data: Estimated sales and store statistics
- Industries: All observed industries in Gongdeok-dong and Daeheung-dong (retains 100%
  of industries required by the 30 experimental questions including Q020's 62 common
  industries, preserves summary consistency, and retains non-target distractors).

Preserves all original source data, corpora, and experimental question/GT CSVs untouched.
Does not use SQL, SQLite, DuckDB, embeddings, or Pinecone.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
ORIG_BASIC = PROJ_ROOT / "data/processed/rag_corpus_basic.jsonl"
ORIG_MULTI = PROJ_ROOT / "data/processed/rag_corpus_multilevel.jsonl"
Q_CSV = PROJ_ROOT / "data/processed/experiment_questions.csv"
GT_CSV = PROJ_ROOT / "data/processed/experiment_ground_truth.csv"

OUT_DIR = PROJ_ROOT / "data/reduction_v2"
V2_BASIC = OUT_DIR / "rag_corpus_basic_v2.jsonl"
V2_MULTI = OUT_DIR / "rag_corpus_multilevel_v2.jsonl"
V2_STATS = OUT_DIR / "reduction_stats_v2.json"

ALLOWED_REGIONS = {"11440565": "공덕동", "11440600": "대흥동"}
ALLOWED_QUARTERS = {"20251", "20252", "20253", "20254"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def parse_codes(val: str) -> list[str]:
    return [x.strip() for x in val.split(";") if x.strip() and x.strip() != "해당 없음"]


def in_v2_scope(doc: dict[str, Any]) -> tuple[bool, str]:
    m = doc["metadata"]
    dt = m["doc_type"]
    rc = m.get("region_code")
    qc = m.get("quarter_code")
    yr = m.get("year")

    if dt in ("sales_region_ranking", "stores_region_ranking"):
        return False, "excluded_citywide_region_ranking"
    if rc not in ALLOWED_REGIONS:
        return False, "excluded_region_out_of_scope"
    if qc is not None:
        if qc not in ALLOWED_QUARTERS:
            return False, "excluded_quarter_out_of_scope"
        return True, "retained"
    # Multi-quarter aggregate summaries have quarter_code=None:
    # - matched_sales_store_comparison has year=2025
    # - sales_time_series / stores_time_series have year=None; verify source_key quarters
    if yr is not None and yr != 2025:
        return False, "excluded_year_out_of_scope"
    source_quarters = {part.split("|", 1)[0] for part in m["source_key"].split(",") if "|" in part}
    if not source_quarters or not source_quarters.issubset(ALLOWED_QUARTERS):
        return False, "excluded_quarter_out_of_scope"
    return True, "retained"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    orig_basic_hashes_before = sha256_file(ORIG_BASIC)
    orig_multi_hashes_before = sha256_file(ORIG_MULTI)
    orig_q_hash_before = sha256_file(Q_CSV)
    orig_gt_hash_before = sha256_file(GT_CSV)

    # 1. Stream Basic corpus -> V2_BASIC (preserving exact original bytes per retained line)
    basic_orig_counts: Counter[str] = Counter()
    basic_v2_counts: Counter[str] = Counter()
    basic_excluded_counts: Counter[str] = Counter()
    basic_v2_ids: set[str] = set()
    basic_v2_by_key: dict[tuple[str, str], str] = {}
    basic_v2_industries: dict[str, set[str]] = {"sales_row": set(), "stores_row": set()}

    with ORIG_BASIC.open("rb") as fin, V2_BASIC.open("wb") as fout:
        for raw_line in fin:
            doc = json.loads(raw_line)
            m = doc["metadata"]
            dt = m["doc_type"]
            basic_orig_counts[dt] += 1
            keep, reason = in_v2_scope(doc)
            if keep:
                if doc["id"] in basic_v2_ids:
                    raise ValueError(f"Duplicate ID in basic_v2: {doc['id']}")
                basic_v2_ids.add(doc["id"])
                basic_v2_counts[dt] += 1
                basic_v2_by_key[(dt, m["source_key"])] = doc["id"]
                basic_v2_industries[dt].add(m["industry_code"])
                fout.write(raw_line)
            else:
                basic_excluded_counts[f"{dt}:{reason}"] += 1

    # 2. Stream Multilevel corpus -> V2_MULTI (preserving exact original bytes per retained line)
    multi_orig_counts: Counter[str] = Counter()
    multi_v2_counts: Counter[str] = Counter()
    multi_excluded_counts: Counter[str] = Counter()
    multi_v2_ids: set[str] = set()

    with ORIG_MULTI.open("rb") as fin, V2_MULTI.open("wb") as fout:
        for raw_line in fin:
            doc = json.loads(raw_line)
            m = doc["metadata"]
            dt = m["doc_type"]
            multi_orig_counts[dt] += 1
            keep, reason = in_v2_scope(doc)
            if keep:
                if doc["id"] in multi_v2_ids:
                    raise ValueError(f"Duplicate ID in multilevel_v2: {doc['id']}")
                multi_v2_ids.add(doc["id"])
                multi_v2_counts[dt] += 1
                fout.write(raw_line)
            else:
                multi_excluded_counts[f"{dt}:{reason}"] += 1

    # 3. Validate byte-for-byte prefix identity between basic_v2 and multilevel_v2
    v2_basic_lines = sum(basic_v2_counts.values())
    prefix_match = True
    with V2_BASIC.open("rb") as fb, V2_MULTI.open("rb") as fm:
        for idx in range(v2_basic_lines):
            if fb.readline() != fm.readline():
                prefix_match = False
                raise AssertionError(f"Basic v2 vs Multilevel v2 prefix mismatch at line {idx + 1}")
        if fb.readline() != b"":
            raise AssertionError("Unexpected trailing data in basic_v2")

    # 4. Validate 30-question coverage against reduced v2 corpora
    q_df = pd.read_csv(Q_CSV, keep_default_na=False)
    gt_df = pd.read_csv(GT_CSV, keep_default_na=False)
    gt_by_id = {r["question_id"]: r for _, r in gt_df.iterrows()}

    q_coverage: list[dict[str, Any]] = []
    coverage_summary: Counter[str] = Counter()

    for _, qr in q_df.iterrows():
        qid = qr["question_id"]
        gtr = gt_by_id[qid]
        ans = qr["answerability"]
        regs = parse_codes(qr["region_codes"])
        inds = parse_codes(qr["industry_codes"])
        ev_values = json.loads(gtr["evidence_values_json"])

        if ans == "insufficient_evidence":
            coverage_summary["insufficient_evidence_preserved"] += 1
            q_coverage.append({
                "qid": qid,
                "question_type": qr["question_type"],
                "answerability": ans,
                "v2_status": "PRESERVED_ABSTENTION",
                "regions": regs,
                "required_evidence_items": 0,
                "retained_evidence_items": 0,
                "missing_evidence_items": 0,
            })
            continue

        retained_items = 0
        missing_items = []
        for ev in ev_values:
            dt = "sales_row" if "seoul_sales" in ev["source_file"] else "stores_row"
            k = ev["key"]
            sk = f"{k['기준_년분기_코드']}|{k['행정동_코드']}|{k['서비스_업종_코드']}"
            doc_id = basic_v2_by_key.get((dt, sk))
            if doc_id and doc_id in multi_v2_ids:
                retained_items += 1
            else:
                missing_items.append({"doc_type": dt, "source_key": sk, "region_code": k["행정동_코드"]})

        if not missing_items:
            status = "FULLY_SUPPORTED"
            coverage_summary["answerable_fully_supported"] += 1
        elif retained_items > 0:
            status = "PARTIALLY_SUPPORTED_AREA_EXCLUDED"
            coverage_summary["answerable_partially_excluded_by_area_scope"] += 1
        else:
            status = "EXCLUDED_BY_AREA_SCOPE"
            coverage_summary["answerable_excluded_by_area_scope"] += 1

        q_coverage.append({
            "qid": qid,
            "question_type": qr["question_type"],
            "answerability": ans,
            "v2_status": status,
            "regions": regs,
            "industries": inds,
            "required_evidence_items": len(ev_values),
            "retained_evidence_items": retained_items,
            "missing_evidence_items": len(missing_items),
            "excluded_regions": sorted({m["region_code"] for m in missing_items}),
        })

    # Verify original files untouched
    assert sha256_file(ORIG_BASIC) == orig_basic_hashes_before
    assert sha256_file(ORIG_MULTI) == orig_multi_hashes_before
    assert sha256_file(Q_CSV) == orig_q_hash_before
    assert sha256_file(GT_CSV) == orig_gt_hash_before

    stats = {
        "scope": {
            "areas": ALLOWED_REGIONS,
            "quarters": sorted(ALLOWED_QUARTERS),
            "datasets": ["sales", "stores", "sales_stores"],
            "industries_retained": {
                "sales_industries_count": len(basic_v2_industries["sales_row"]),
                "stores_industries_count": len(basic_v2_industries["stores_row"]),
                "policy": "All observed industries in Gongdeok-dong and Daeheung-dong (includes 100% of explicit question industries and all 62 Q020 common industries, plus non-target industry distractors).",
            },
        },
        "before_vs_after": {
            "basic": {
                "original_path": str(ORIG_BASIC.relative_to(PROJ_ROOT)).replace("\\", "/"),
                "original_docs": sum(basic_orig_counts.values()),
                "original_bytes": ORIG_BASIC.stat().st_size,
                "original_sha256": orig_basic_hashes_before,
                "original_by_doc_type": dict(basic_orig_counts),
                "v2_path": str(V2_BASIC.relative_to(PROJ_ROOT)).replace("\\", "/"),
                "v2_docs": sum(basic_v2_counts.values()),
                "v2_bytes": V2_BASIC.stat().st_size,
                "v2_sha256": sha256_file(V2_BASIC),
                "v2_by_doc_type": dict(basic_v2_counts),
                "excluded_breakdown": dict(basic_excluded_counts),
            },
            "multilevel": {
                "original_path": str(ORIG_MULTI.relative_to(PROJ_ROOT)).replace("\\", "/"),
                "original_docs": sum(multi_orig_counts.values()),
                "original_bytes": ORIG_MULTI.stat().st_size,
                "original_sha256": orig_multi_hashes_before,
                "original_by_doc_type": dict(multi_orig_counts),
                "v2_path": str(V2_MULTI.relative_to(PROJ_ROOT)).replace("\\", "/"),
                "v2_docs": sum(multi_v2_counts.values()),
                "v2_bytes": V2_MULTI.stat().st_size,
                "v2_sha256": sha256_file(V2_MULTI),
                "v2_by_doc_type": dict(multi_v2_counts),
                "excluded_breakdown": dict(multi_excluded_counts),
            },
        },
        "integrity_checks": {
            "basic_v2_is_byte_identical_prefix_of_multilevel_v2": prefix_match,
            "basic_v2_unique_ids": len(basic_v2_ids),
            "multilevel_v2_unique_ids": len(multi_v2_ids),
            "original_files_preserved_unchanged": True,
        },
        "question_coverage_summary": dict(coverage_summary),
        "question_coverage_details": q_coverage,
    }

    V2_STATS.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Basic:     ", stats["before_vs_after"]["basic"]["original_docs"], "->", stats["before_vs_after"]["basic"]["v2_docs"],
          f"({stats['before_vs_after']['basic']['original_bytes']:,} -> {stats['before_vs_after']['basic']['v2_bytes']:,} bytes)")
    print("Multilevel:", stats["before_vs_after"]["multilevel"]["original_docs"], "->", stats["before_vs_after"]["multilevel"]["v2_docs"],
          f"({stats['before_vs_after']['multilevel']['original_bytes']:,} -> {stats['before_vs_after']['multilevel']['v2_bytes']:,} bytes)")
    print("Coverage summary:", dict(coverage_summary))
    print("Saved stats:", V2_STATS)


if __name__ == "__main__":
    main()
