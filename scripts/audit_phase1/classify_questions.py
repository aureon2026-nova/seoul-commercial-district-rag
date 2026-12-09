#!/usr/bin/env python3
"""
Phase 1 Question Classification Script.
Classifies all 30 questions into:
INDIVIDUAL_ROW, SUMMARY_DIRECT, MULTI_DOCUMENT, MIXED, INSUFFICIENT_EVIDENCE.
Maps source keys, supporting Basic document IDs, supporting Multilevel document IDs,
and whether individual rows are sufficient, multiple documents must be combined,
or arithmetic is required.
"""

import json
from pathlib import Path
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[2]
Q_CSV = PROJ_ROOT / "data/processed/experiment_questions.csv"
GT_CSV = PROJ_ROOT / "data/processed/experiment_ground_truth.csv"
DETAILED_MAP_JSON = PROJ_ROOT / ".runtime-tmp/question_evidence_detailed_map.json"

df_q = pd.read_csv(Q_CSV, keep_default_na=False)
df_gt = pd.read_csv(GT_CSV, keep_default_na=False)

with DETAILED_MAP_JSON.open(encoding="utf-8") as f:
    ev_map = {item["qid"]: item for item in json.load(f)}

classifications = []

for idx, r in df_q.iterrows():
    qid = r["question_id"]
    qtext = r["question"]
    qtype = r["question_type"]
    ans = r["answerability"]
    ev = ev_map[qid]
    
    source_keys = ev["source_keys"]
    basic_docs = ev["basic_matching_docs"]
    multi_summaries = ev["multi_matching_summaries"]
    
    # Classify
    if ans == "insufficient_evidence":
        category = "INSUFFICIENT_EVIDENCE"
        summary_direct = False
        indiv_sufficient = False
        multi_doc_required = False
        arithmetic_required = False
    elif qtype == "단일 수치 확인": # Q001 - Q006
        category = "INDIVIDUAL_ROW"
        summary_direct = False # Although present in summary series, raw row directly answers it
        indiv_sufficient = True
        multi_doc_required = False
        arithmetic_required = False
    elif qtype == "지역 간 비교": # Q007 - Q012
        category = "MULTI_DOCUMENT"
        summary_direct = False # Pairwise arbitrary region subtraction is NOT precomputed in summaries
        indiv_sufficient = False # Requires at least 2 rows (Region A and Region B)
        multi_doc_required = True
        arithmetic_required = True
    elif qtype == "분기별 변화 및 시계열": # Q013 - Q018
        # In Basic RAG: requires 4 raw rows + arithmetic.
        # In Multilevel RAG: sales_time_series / stores_time_series has precomputed delta and percentage!
        category = "SUMMARY_DIRECT" # Multilevel has precomputed answer directly
        summary_direct = True
        indiv_sufficient = False # In basic, individual row is NOT sufficient; requires 4 rows
        multi_doc_required = True # In basic RAG, requires 4 docs
        arithmetic_required = True # In basic RAG, requires arithmetic
    elif qtype == "복합 정보 분석": # Q019 - Q024
        if qid == "Q020":
            # Gongdeok 20254 Top 5 common industry sales & stores
            category = "SUMMARY_DIRECT" # sales_industry_ranking has Top 10 precomputed
            summary_direct = True
            indiv_sufficient = False
            multi_doc_required = True # In basic RAG, requires 50+ candidate rows
            arithmetic_required = True # In basic RAG, requires sorting
        elif qid in ("Q019", "Q021", "Q024"):
            category = "MIXED" # matched_sales_store_comparison provides cross-dataset pair, but multiple points/arithmetic involved
            summary_direct = True if qid == "Q021" else False
            indiv_sufficient = False
            multi_doc_required = True
            arithmetic_required = True
        else: # Q022 (ratio), Q023 (flow sum)
            category = "MULTI_DOCUMENT"
            summary_direct = False
            indiv_sufficient = False
            multi_doc_required = True
            arithmetic_required = True
    else:
        category = "UNKNOWN"

    classifications.append({
        "question_id": qid,
        "question_type": qtype,
        "question": qtext,
        "answerability": ans,
        "category": category,
        "source_keys": source_keys,
        "supporting_basic_doc_ids": [x[2] for x in basic_docs],
        "supporting_multilevel_summary_doc_ids": list({x[2] for x in multi_summaries}),
        "summary_directly_contains_answer": summary_direct,
        "individual_rows_alone_sufficient": indiv_sufficient,
        "multiple_documents_must_be_combined": multi_doc_required,
        "arithmetic_or_comparison_required": arithmetic_required
    })

out_path = PROJ_ROOT / ".runtime-tmp" / "question_classifications.json"
out_path.write_text(json.dumps(classifications, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Classified {len(classifications)} questions. Output saved to {out_path}")

cat_counts = pd.Series([c["category"] for c in classifications]).value_counts()
print("\nCategory Distribution:")
for cat, count in cat_counts.items():
    print(f"  {cat}: {count}")
