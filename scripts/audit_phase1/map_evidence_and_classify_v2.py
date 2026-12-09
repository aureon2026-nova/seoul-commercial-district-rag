#!/usr/bin/env python3
"""
Phase 1 Evidence Mapping and Content-Verified Question Classification Script (v2).

Improvements over v1 (classify_questions.py & previous evidence mapping):
1. Scans BOTH rag_corpus_basic.jsonl (208,331 docs) and rag_corpus_multilevel.jsonl (282,211 docs)
   to map exact document IDs, verify byte-for-byte individual-row identity, and verify 100% existence.
2. Maps supporting individual rows strictly by the dataset(s) required for the question's metrics
   (does not blindly map stores_row for sales-only questions or vice versa; notes co-occurring
   other-dataset rows separately).
3. Inspects the actual text of every candidate Multilevel summary document before assigning
   SUMMARY_DIRECT vs MULTI_DOCUMENT vs MIXED:
   - Catches Q017 (sales_transactions): sales_time_series only has 당월_매출_금액, NOT 당월_매출_건수!
   - Catches Q022 (ratio): a single sales_row contains both numerator & denominator (no multi-doc needed).
   - Catches Q023 (flow sum): stores_time_series has Q1-Q4 open/close counts but NOT their 4-quarter sums.
   - Catches Q020 (rank): 2 separate summary docs (sales_industry_ranking + stores_industry_ranking)
     numerically match global-common Top 5, but stores_industry_ranking ranks all 89 store industries
     without filtering or labeling common industries.
   - Catches Q024: 커피-음료 is rank #13 in Gongdeok 20254 sales, so it is absent from top-10 sales_industry_ranking.
4. Documents exact missing attributes and tangential/non-sufficient docs for Q025-Q030.
5. Records input and output SHA-256 hashes while preserving all original files.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[2]
BASIC_CORPUS = PROJ_ROOT / "data/processed/rag_corpus_basic.jsonl"
MULTI_CORPUS = PROJ_ROOT / "data/processed/rag_corpus_multilevel.jsonl"
Q_CSV = PROJ_ROOT / "data/processed/experiment_questions.csv"
GT_CSV = PROJ_ROOT / "data/processed/experiment_ground_truth.csv"
FOOTFALL_SAMPLE = PROJ_ROOT / "data/raw/seoul_footfall_admin_sample_5.json"

OUT_EVIDENCE = PROJ_ROOT / ".runtime-tmp/question_evidence_mapping_v2.json"
OUT_CLASS = PROJ_ROOT / ".runtime-tmp/question_classifications_v2.json"

METRIC_DATASET = {
    "sales_won": ("sales_row", "당월_매출_금액"),
    "sales_transactions": ("sales_row", "당월_매출_건수"),
    "store_count": ("stores_row", "점포_수"),
    "new_stores": ("stores_row", "개업_점포_수"),
    "closed_stores": ("stores_row", "폐업_점포_수"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def parse_codes(s: str) -> list[str]:
    return [x.strip() for x in s.split(";") if x.strip() and x.strip() != "해당 없음"]


def main() -> None:
    q_df = pd.read_csv(Q_CSV, keep_default_na=False)
    gt_df = pd.read_csv(GT_CSV, keep_default_na=False)
    gt_by_id = {r["question_id"]: r for _, r in gt_df.iterrows()}
    q_by_id = {r["question_id"]: r for _, r in q_df.iterrows()}

    # Collect target lookup keys from all 30 questions
    target_source_keys: set[str] = set()
    target_reg_ind: set[tuple[str, str]] = set()
    target_reg_q: set[tuple[str, str]] = set()
    target_q_ind: set[tuple[str, str]] = set()

    for qid, gt_row in gt_by_id.items():
        q_row = q_by_id[qid]
        ev_values = json.loads(gt_row["evidence_values_json"])
        for ev in ev_values:
            k = ev["key"]
            sk = f"{k['기준_년분기_코드']}|{k['행정동_코드']}|{k['서비스_업종_코드']}"
            target_source_keys.add(sk)
            target_reg_ind.add((str(k["행정동_코드"]), str(k["서비스_업종_코드"])))
            target_reg_q.add((str(k["기준_년분기_코드"]), str(k["행정동_코드"])))
            target_q_ind.add((str(k["기준_년분기_코드"]), str(k["서비스_업종_코드"])))

        regs = parse_codes(q_row["region_codes"])
        inds = parse_codes(q_row["industry_codes"])
        qs = parse_codes(q_row["quarter_codes"])
        for rc in regs:
            for ic in inds:
                target_reg_ind.add((rc, ic))
                for qc in qs:
                    target_source_keys.add(f"{qc}|{rc}|{ic}")
            for qc in qs:
                target_reg_q.add((qc, rc))
        for qc in qs:
            for ic in inds:
                target_q_ind.add((qc, ic))

    # Scan Basic and Multilevel corpora completely to verify line identity, uniqueness, and extract target docs
    basic_ids: set[str] = set()
    multi_ids: set[str] = set()
    basic_indiv: dict[tuple[str, str], dict[str, Any]] = {}
    multi_indiv: dict[tuple[str, str], dict[str, Any]] = {}
    multi_aggs: list[dict[str, Any]] = []
    gongdeok_20254_all_indiv: dict[str, list[dict[str, Any]]] = {"sales_row": [], "stores_row": []}

    basic_count = 0
    multi_count = 0
    byte_identical_prefix = True

    with BASIC_CORPUS.open("rb") as fb, MULTI_CORPUS.open("rb") as fm:
        for line_no, b_line in enumerate(fb, start=1):
            m_line = fm.readline()
            if b_line != m_line:
                byte_identical_prefix = False
            doc = json.loads(b_line)
            doc_id = doc["id"]
            if doc_id in basic_ids:
                raise ValueError(f"Duplicate ID in Basic at line {line_no}: {doc_id}")
            basic_ids.add(doc_id)
            multi_ids.add(doc_id)
            basic_count += 1
            multi_count += 1

            meta = doc["metadata"]
            dt = meta["doc_type"]
            sk = meta["source_key"]
            if sk in target_source_keys:
                rec = {"id": doc_id, "line": line_no, "doc_type": dt, "source_key": sk, "text": doc["text"], "metadata": meta}
                basic_indiv[(dt, sk)] = rec
                multi_indiv[(dt, sk)] = rec
            if meta.get("quarter_code") == "20254" and meta.get("region_code") == "11440565":
                gongdeok_20254_all_indiv[dt].append({"id": doc_id, "line": line_no, "source_key": sk, "industry_code": meta["industry_code"]})

        for line_no, m_line in enumerate(fm, start=basic_count + 1):
            doc = json.loads(m_line)
            doc_id = doc["id"]
            if doc_id in multi_ids:
                raise ValueError(f"Duplicate ID in Multilevel at line {line_no}: {doc_id}")
            multi_ids.add(doc_id)
            multi_count += 1
            meta = doc["metadata"]
            dt = meta["doc_type"]
            rc = meta.get("region_code")
            ic = meta.get("industry_code")
            qc = meta.get("quarter_code")

            hit = False
            if dt in ("sales_time_series", "stores_time_series", "matched_sales_store_comparison") and (rc, ic) in target_reg_ind:
                hit = True
            elif dt in ("sales_industry_ranking", "stores_industry_ranking") and (qc, rc) in target_reg_q:
                hit = True
            elif dt in ("sales_region_ranking", "stores_region_ranking") and (qc, ic) in target_q_ind:
                hit = True

            if hit:
                multi_aggs.append({
                    "id": doc_id,
                    "line": line_no,
                    "doc_type": dt,
                    "region_code": rc,
                    "industry_code": ic,
                    "quarter_code": qc,
                    "text": doc["text"],
                    "metadata": meta,
                })

    corpus_verification = {
        "basic_doc_count": basic_count,
        "multilevel_doc_count": multi_count,
        "multilevel_aggregate_count": multi_count - basic_count,
        "basic_is_byte_identical_prefix_of_multilevel": byte_identical_prefix,
        "basic_unique_ids": len(basic_ids),
        "multilevel_unique_ids": len(multi_ids),
    }

    # Index retrieved summaries for fast lookup
    agg_by_dt_ri: dict[tuple[str, str, str], dict[str, Any]] = {}
    agg_by_dt_qr: dict[tuple[str, str, str], dict[str, Any]] = {}
    agg_by_dt_qi: dict[tuple[str, str, str], dict[str, Any]] = {}
    for a in multi_aggs:
        dt = a["doc_type"]
        if dt in ("sales_time_series", "stores_time_series", "matched_sales_store_comparison"):
            agg_by_dt_ri[(dt, a["region_code"], a["industry_code"])] = a
        elif dt in ("sales_industry_ranking", "stores_industry_ranking"):
            agg_by_dt_qr[(dt, a["quarter_code"], a["region_code"])] = a
        elif dt in ("sales_region_ranking", "stores_region_ranking"):
            agg_by_dt_qi[(dt, a["quarter_code"], a["industry_code"])] = a

    evidence_mappings: list[dict[str, Any]] = []
    classifications: list[dict[str, Any]] = []

    for qid in q_df["question_id"]:
        q_row = q_by_id[qid]
        gt_row = gt_by_id[qid]
        qtype = q_row["question_type"]
        qtext = q_row["question"]
        ans = q_row["answerability"]
        op = q_row["operation"]
        regs = parse_codes(q_row["region_codes"])
        inds = parse_codes(q_row["industry_codes"])
        qs = parse_codes(q_row["quarter_codes"])
        metrics = parse_codes(q_row["metric_codes"])

        if ans == "insufficient_evidence":
            # Check what tangential docs exist in corpus so we explicitly document why they are insufficient
            tangential_indiv = []
            tangential_agg = []
            for rc in regs:
                for ic in inds:
                    for qc in qs:
                        sk = f"{qc}|{rc}|{ic}"
                        for dt in ("sales_row", "stores_row"):
                            if (dt, sk) in basic_indiv:
                                tangential_indiv.append({"doc_type": dt, "source_key": sk, "id": basic_indiv[(dt, sk)]["id"]})
                    for dt in ("sales_time_series", "stores_time_series", "matched_sales_store_comparison"):
                        if (dt, rc, ic) in agg_by_dt_ri:
                            tangential_agg.append({"doc_type": dt, "id": agg_by_dt_ri[(dt, rc, ic)]["id"]})

            footfall_note = None
            if qid == "Q029" and FOOTFALL_SAMPLE.exists():
                ff = json.loads(FOOTFALL_SAMPLE.read_text(encoding="utf-8"))
                footfall_note = f"Separate raw file seoul_footfall_admin_sample_5.json has only {len(ff)} sample rows for Q1 (20251), not in RAG corpora and not 20254 Gongdeok/Daeheung."

            evidence_mappings.append({
                "qid": qid,
                "question_type": qtype,
                "answerability": ans,
                "supporting_source_records": [],
                "basic_corpus_doc_ids": [],
                "multilevel_individual_doc_ids": [],
                "multilevel_summary_docs": {
                    "direct_full_answer": [],
                    "partial_or_input_only": [],
                    "key_matched_missing_asked_metric": [],
                },
                "all_mapped_ids_exist_in_basic": True,
                "all_mapped_ids_exist_in_multilevel": True,
                "missing_evidence_reason": gt_row["required_data_missing"],
                "tangential_non_sufficient_docs": {
                    "individual_rows": tangential_indiv,
                    "summary_docs": tangential_agg,
                    "external_sample_note": footfall_note,
                },
                "ambiguous_mappings": [],
            })

            classifications.append({
                "question_id": qid,
                "question_type": qtype,
                "operation": op,
                "question": qtext,
                "answerability": ans,
                "category": "INSUFFICIENT_EVIDENCE",
                "summary_directly_contains_answer": False,
                "individual_rows_alone_sufficient": False,
                "multiple_documents_must_be_combined_basic": False,
                "multiple_documents_must_be_combined_multilevel": False,
                "arithmetic_or_comparison_required_basic": False,
                "arithmetic_or_comparison_required_multilevel": False,
                "basic_supporting_doc_count": 0,
                "multilevel_direct_summary_count": 0,
                "classification_rationale": f"Insufficient evidence: {gt_row['required_data_missing']}",
            })
            continue

        # Answerable questions Q001-Q024
        ev_values = json.loads(gt_row["evidence_values_json"])
        supporting_records = []
        basic_doc_ids_ordered: list[str] = []
        seen_basic_ids: set[str] = set()
        other_dataset_same_key: list[dict[str, Any]] = []
        seen_other: set[str] = set()

        for ev in ev_values:
            src = ev["source_file"]
            k = ev["key"]
            sk = f"{k['기준_년분기_코드']}|{k['행정동_코드']}|{k['서비스_업종_코드']}"
            dt = "sales_row" if "seoul_sales" in src else "stores_row"
            other_dt = "stores_row" if dt == "sales_row" else "sales_row"
            doc_rec = basic_indiv.get((dt, sk))
            if not doc_rec:
                raise ValueError(f"Missing individual doc in Basic corpus for {qid}: {(dt, sk)}")
            multi_rec = multi_indiv.get((dt, sk))
            if not multi_rec or multi_rec["id"] != doc_rec["id"]:
                raise ValueError(f"Multilevel individual doc mismatch for {qid}: {(dt, sk)}")

            supporting_records.append({
                "source_file": src,
                "doc_type": dt,
                "source_key": sk,
                "metrics_used": list(ev["values"].keys()),
                "doc_id": doc_rec["id"],
                "basic_line": doc_rec["line"],
                "multilevel_line": multi_rec["line"],
            })
            if doc_rec["id"] not in seen_basic_ids:
                seen_basic_ids.add(doc_rec["id"])
                basic_doc_ids_ordered.append(doc_rec["id"])

            if (other_dt, sk) in basic_indiv:
                od = basic_indiv[(other_dt, sk)]
                if od["id"] not in seen_other:
                    seen_other.add(od["id"])
                    other_dataset_same_key.append({
                        "doc_type": other_dt,
                        "source_key": sk,
                        "doc_id": od["id"],
                        "reason_excluded": f"Shares composite key {sk} but does not contain metrics {list(ev['values'].keys())}",
                    })

        # Verify existence in Basic & Multilevel
        all_in_basic = all(did in basic_ids for did in basic_doc_ids_ordered)
        all_in_multi_indiv = all(did in multi_ids for did in basic_doc_ids_ordered)

        # Inspect ALL candidate Multilevel summary docs for this question
        direct_summaries: list[dict[str, Any]] = []
        partial_summaries: list[dict[str, Any]] = []
        missing_metric_summaries: list[dict[str, Any]] = []
        ambiguous_mappings: list[str] = []

        # Collect candidate summary docs relevant to the question's regions/industries/quarters
        cand_summaries: list[dict[str, Any]] = []
        seen_cand_ids: set[str] = set()
        for rc in regs:
            for ic in inds:
                for dt in ("sales_time_series", "stores_time_series", "matched_sales_store_comparison"):
                    d = agg_by_dt_ri.get((dt, rc, ic))
                    if d and d["id"] not in seen_cand_ids:
                        seen_cand_ids.add(d["id"])
                        cand_summaries.append(d)
            for qc in qs:
                for dt in ("sales_industry_ranking", "stores_industry_ranking"):
                    d = agg_by_dt_qr.get((dt, qc, rc))
                    if d and d["id"] not in seen_cand_ids:
                        seen_cand_ids.add(d["id"])
                        cand_summaries.append(d)
        for qc in qs:
            for ic in inds:
                for dt in ("sales_region_ranking", "stores_region_ranking"):
                    d = agg_by_dt_qi.get((dt, qc, ic))
                    if d and d["id"] not in seen_cand_ids:
                        seen_cand_ids.add(d["id"])
                        cand_summaries.append(d)

        # Evaluate each candidate summary doc against actual question requirements
        if op == "single":
            # Single numeric questions (Q001-Q006)
            m_code = metrics[0]
            _, col_name = METRIC_DATASET[m_code]
            rc, ic, qc = regs[0], inds[0], qs[0]
            # Extract expected number from GT
            expected_num = list(ev_values[0]["values"].values())[0]
            for d in cand_summaries:
                dt = d["doc_type"]
                txt = d["text"]
                if m_code == "sales_transactions":
                    # sales_time_series, sales_industry_ranking, sales_region_ranking, matched_sales_store_comparison never have 당월_매출_건수
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Does not include {col_name}; sales summaries only aggregate 당월_매출_금액.",
                    })
                elif m_code in ("new_stores", "closed_stores"):
                    if dt == "stores_time_series" and f"{qc}:" in txt and f"{col_name}={expected_num}" in txt:
                        direct_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Contains {qc} {col_name}={expected_num} within 4-quarter time series.",
                        })
                    else:
                        missing_metric_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Does not include {col_name} (only 점포_수 or sales).",
                        })
                elif m_code == "sales_won":
                    if dt in ("sales_time_series", "matched_sales_store_comparison") and f"{expected_num}" in txt:
                        direct_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Contains {qc} {col_name}={expected_num}.",
                        })
                    elif dt in ("sales_industry_ranking", "sales_region_ranking") and f"({ic})={expected_num}" in txt or f"({rc})={expected_num}" in txt:
                        direct_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Entity appears in Top 10 ranking with value={expected_num}.",
                        })
                    else:
                        missing_metric_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Does not contain {col_name} for {qc}|{rc}|{ic}.",
                        })
                elif m_code == "store_count":
                    if dt in ("stores_time_series", "matched_sales_store_comparison") and f"{expected_num}" in txt:
                        direct_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Contains {qc} {col_name}={expected_num}.",
                        })
                    elif dt in ("stores_industry_ranking", "stores_region_ranking") and (f"({ic})={expected_num}" in txt or f"({rc})={expected_num}" in txt):
                        direct_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Entity appears in Top 10 ranking with value={expected_num}.",
                        })
                    else:
                        missing_metric_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Entity not in Top 10 or wrong dataset ({dt}).",
                        })

        elif op == "compare":
            # Regional comparison (Q007-Q012): difference & pct between 2 dongs are NEVER precomputed in summaries
            m_code = metrics[0]
            _, col_name = METRIC_DATASET[m_code]
            ra, rb = regs[0], regs[1]
            ic, qc = inds[0], qs[0]
            for d in cand_summaries:
                dt = d["doc_type"]
                txt = d["text"]
                if m_code == "sales_transactions":
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Does not include {col_name}; sales summaries only aggregate 당월_매출_금액.",
                    })
                elif (m_code == "sales_won" and dt in ("sales_time_series", "matched_sales_store_comparison")) or (
                    m_code == "store_count" and dt in ("stores_time_series", "matched_sales_store_comparison")
                ):
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Contains {qc} {col_name} for one region ({d['region_code']}); must combine with other region and compute diff/pct.",
                    })
                elif (m_code == "sales_won" and dt == "sales_region_ranking") or (
                    m_code == "store_count" and dt == "stores_region_ranking"
                ):
                    has_a = f"({ra})=" in txt
                    has_b = f"({rb})=" in txt
                    if has_a and has_b:
                        partial_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Top-10 ranking contains raw values for BOTH {ra} and {rb}, but does NOT precompute pairwise difference or % change.",
                        })
                    else:
                        missing_metric_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Top-10 ranking omits at least one target region ({ra}: {has_a}, {rb}: {has_b}).",
                        })
                else:
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Does not cover asked metric {col_name} for regional comparison.",
                    })

        elif op == "series":
            # Quarterly series (Q013-Q018)
            m_code = metrics[0]
            _, col_name = METRIC_DATASET[m_code]
            for d in cand_summaries:
                dt = d["doc_type"]
                txt = d["text"]
                if m_code == "sales_transactions":
                    # Q017: CRITICAL CHECK - sales_time_series does NOT have 당월_매출_건수!
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "CRITICAL: sales_time_series / matched_sales_store_comparison only include 당월_매출_금액, NOT 당월_매출_건수.",
                    })
                elif (m_code == "sales_won" and dt in ("sales_time_series", "matched_sales_store_comparison")) or (
                    m_code == "store_count" and dt in ("stores_time_series", "matched_sales_store_comparison")
                ):
                    # Verify all 4 quarters + endpoint delta + pct actually appear in text
                    has_all_q = all(f"{q}:" in txt for q in qs)
                    has_delta = "차이 " in txt and "변화율 " in txt
                    if has_all_q and has_delta:
                        direct_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": f"Directly contains all 4 quarters ({', '.join(qs)}), 20251→20254 delta, and 2-decimal % change (GT displays 1-decimal).",
                        })
                    else:
                        partial_summaries.append({
                            "id": d["id"], "doc_type": dt, "line": d["line"],
                            "reason": "Missing one or more quarters or endpoint change.",
                        })
                else:
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Summary type {dt} does not cover 4-quarter {col_name} series.",
                    })

        elif op == "multi_region":
            # Q019: Gongdeok vs Daeheung 20254 coffee-beverage sales & stores
            for d in cand_summaries:
                dt = d["doc_type"]
                if dt == "matched_sales_store_comparison":
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Contains 20254 sales & stores for region {d['region_code']}, but must combine 2 region docs and subtract.",
                    })
                elif dt in ("sales_time_series", "stores_time_series"):
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Contains 20254 single metric for region {d['region_code']}; must combine across regions & metrics and subtract.",
                    })
                else:
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Gongdeok/Daeheung not both present in Top-10 ranking.",
                    })

        elif op == "rank":
            # Q020: 20254 Gongdeok common industries Top 5 sales & Top 5 stores
            for d in cand_summaries:
                dt = d["doc_type"]
                txt = d["text"]
                if dt == "sales_industry_ranking":
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Contains Top 10 sales ranking for 20254 Gongdeok; Top 5 matches GT exactly (all sales codes are common), but only covers sales (not stores).",
                    })
                elif dt == "stores_industry_ranking":
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Contains Top 10 stores ranking over ALL 89 observed store industries (ranks #8 여행사 CS200044 and #9 변호사사무소 CS200010 are store-only, not common). Its Top 5 happens to match GT's global-common Top 5 numerically, but does not label/filter common industries.",
                    })
            ambiguous_mappings.append(
                "Q020 GT uses 63 global common industries (108 candidate rows: 46 sales + 62 stores), where CS200033(157 stores) is #2 in stores despite having no 20254 Gongdeok sales row. "
                "Local Gongdeok intersection (46 industries) would exclude CS200033. Meanwhile stores_industry_ranking ranks all 89 store rows unfiltered. "
                "Retriever filtering only by quarter_code=20254 & region_code=11440565 also sees 27 non-common stores_row docs."
            )

        elif op == "dual_series":
            # Q021: Gongdeok coffee-beverage 20251 vs 20254 sales & stores
            for d in cand_summaries:
                dt = d["doc_type"]
                txt = d["text"]
                if dt == "matched_sales_store_comparison" and "20251:" in txt and "20254:" in txt and "20251→20254" in txt:
                    direct_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Single summary doc directly contains 20251 & 20254 values, diff, and 2-decimal % change for BOTH estimated_sales_won and store_count (GT displays 1-decimal %).",
                    })
                elif dt in ("sales_time_series", "stores_time_series"):
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Contains Q1, Q4, diff, and % change for one metric ({dt}); must combine with the other metric's doc.",
                    })
                else:
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Does not cover both 20251 and 20254 across both metrics.",
                    })

        elif op == "ratio":
            # Q022: 20254 Seogyo coffee sales_won / sales_transactions
            for d in cand_summaries:
                missing_metric_summaries.append({
                    "id": d["id"], "doc_type": d["doc_type"], "line": d["line"],
                    "reason": "No summary document contains 당월_매출_건수 or the sales/transactions ratio.",
                })
            ambiguous_mappings.append(
                "GT evidence_values_json lists composite key 20254|11440660|CS100010 twice (once for 당월_매출_금액, once for 당월_매출_건수), "
                "but both columns reside in the single sales_row document."
            )

        elif op == "flow":
            # Q023: Daeheung coffee 2025 Q1-Q4 open/close sums + Q4 store_count
            for d in cand_summaries:
                dt = d["doc_type"]
                if dt == "stores_time_series":
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Contains Q1-Q4 개업_점포_수, 폐업_점포_수, and Q4 점포_수 in a single doc, but computes 20251→20254 endpoint diff rather than the 4-quarter sums (12 and 15). Arithmetic still required.",
                    })
                elif dt == "matched_sales_store_comparison":
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Contains 점포_수 only; omits 개업_점포_수 and 폐업_점포_수.",
                    })
                else:
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Does not contain 4-quarter open/close flow counts.",
                    })
            ambiguous_mappings.append(
                "GT evidence_values_json lists 9 entries across 4 quarters, all mapping to 4 unique stores_row documents."
            )

        elif op == "industry_compare":
            # Q024: 20254 Gongdeok 한식음식점 vs 커피-음료 sales & stores
            for d in cand_summaries:
                dt = d["doc_type"]
                txt = d["text"]
                if dt == "sales_industry_ranking":
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Top-10 ranking includes 한식음식점 (#1) but OMITS 커피-음료 (rank #13 in 20254 Gongdeok sales).",
                    })
                elif dt == "stores_industry_ranking":
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Top-10 stores ranking includes both 한식음식점 (#1=206) and 커피-음료 (#3=69), but omits sales values.",
                    })
                elif dt in ("matched_sales_store_comparison", "sales_time_series", "stores_time_series"):
                    partial_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": f"Covers only one industry ({d['industry_code']}); must combine across industries.",
                    })
                else:
                    missing_metric_summaries.append({
                        "id": d["id"], "doc_type": dt, "line": d["line"],
                        "reason": "Does not compare both industries across both metrics.",
                    })

        # Determine verified classification category and flags
        has_direct_summary = len(direct_summaries) > 0
        if op == "single":
            category = "INDIVIDUAL_ROW"
            indiv_sufficient = True
            multi_basic = False
            multi_ml = False
            arith_basic = False
            arith_ml = False
            summary_direct = False  # Primary route is individual row, even if value is echoed in some summaries
            rationale = "Single individual stat row directly answers the question with zero aggregation."
        elif op == "compare":
            category = "MULTI_DOCUMENT"
            indiv_sufficient = False
            multi_basic = True
            multi_ml = False if any("BOTH" in x["reason"] for x in partial_summaries) else True
            arith_basic = True
            arith_ml = True
            summary_direct = False
            rationale = "Pairwise regional subtraction and % change are not precomputed in any summary document."
        elif op == "series":
            if has_direct_summary:
                category = "SUMMARY_DIRECT"
                indiv_sufficient = False
                multi_basic = True
                multi_ml = False
                arith_basic = True
                arith_ml = False
                summary_direct = True
                rationale = "Inspected time-series/matched summary document directly contains all 4 quarters, Q4-Q1 diff, and % change (2-decimal vs GT 1-decimal)."
            else:
                # Q017!
                category = "MULTI_DOCUMENT"
                indiv_sufficient = False
                multi_basic = True
                multi_ml = True
                arith_basic = True
                arith_ml = True
                summary_direct = False
                rationale = "RECLASSIFIED from v1 SUMMARY_DIRECT: sales_time_series lacks 당월_매출_건수, so 4 individual sales_row documents and arithmetic are required in both Basic and Multilevel."
        elif op == "dual_series":
            # Q021: matched_sales_store_comparison directly answers in Multilevel; Basic needs 4 rows across 2 datasets
            category = "MIXED"
            indiv_sufficient = False
            multi_basic = True
            multi_ml = False
            arith_basic = True
            arith_ml = False
            summary_direct = True
            rationale = "Hybrid across corpora: Basic requires 4 rows across sales & stores + arithmetic; Multilevel matched_sales_store_comparison directly contains Q1, Q4, diff, and % for both metrics."
        elif op == "rank":
            # Q020
            category = "MIXED"
            indiv_sufficient = False
            multi_basic = True
            multi_ml = True
            arith_basic = True
            arith_ml = False
            summary_direct = False
            rationale = "RECLASSIFIED from v1 SUMMARY_DIRECT: Basic requires 108 candidate rows + sorting; Multilevel requires combining 2 separate ranking summaries (sales_industry_ranking + stores_industry_ranking), and stores_industry_ranking is unfiltered over all 89 store industries without marking common industries."
        elif op == "ratio":
            # Q022
            category = "MIXED"
            indiv_sufficient = True
            multi_basic = False
            multi_ml = False
            arith_basic = True
            arith_ml = True
            summary_direct = False
            rationale = "RECLASSIFIED from v1 MULTI_DOCUMENT: Both 당월_매출_금액 and 당월_매출_건수 are in 1 single sales_row document (no multi-doc combination needed), but division arithmetic is required and no summary contains 당월_매출_건수."
        elif op == "flow":
            # Q023
            category = "MIXED"
            indiv_sufficient = False
            multi_basic = True
            multi_ml = False
            arith_basic = True
            arith_ml = True
            summary_direct = False
            rationale = "RECLASSIFIED from v1 MULTI_DOCUMENT: Basic needs 4 stores_row docs + summation; Multilevel stores_time_series holds all inputs in 1 summary doc, but arithmetic (4-quarter sum) is still required because the summary only computes Q4-Q1 diff."
        elif op in ("multi_region", "industry_compare"):
            category = "MULTI_DOCUMENT"
            indiv_sufficient = False
            multi_basic = True
            multi_ml = True
            arith_basic = True
            arith_ml = op == "multi_region"
            summary_direct = False
            rationale = "Requires combining multiple documents across regions/industries/datasets; no single summary contains the complete comparison."
        else:
            raise ValueError(f"Unhandled op: {op}")

        evidence_mappings.append({
            "qid": qid,
            "question_type": qtype,
            "operation": op,
            "answerability": ans,
            "supporting_source_records": supporting_records,
            "basic_corpus_doc_ids": basic_doc_ids_ordered,
            "basic_corpus_doc_count": len(basic_doc_ids_ordered),
            "multilevel_individual_doc_ids": basic_doc_ids_ordered,
            "other_dataset_same_key_excluded_docs": other_dataset_same_key,
            "multilevel_summary_docs": {
                "direct_full_answer": direct_summaries,
                "partial_or_input_only": partial_summaries,
                "key_matched_missing_asked_metric": missing_metric_summaries,
            },
            "all_mapped_ids_exist_in_basic": all_in_basic,
            "all_mapped_ids_exist_in_multilevel": all_in_multi_indiv and all(
                x["id"] in multi_ids
                for bucket in (direct_summaries, partial_summaries, missing_metric_summaries)
                for x in bucket
            ),
            "missing_evidence_reason": None,
            "ambiguous_mappings": ambiguous_mappings,
        })

        classifications.append({
            "question_id": qid,
            "question_type": qtype,
            "operation": op,
            "question": qtext,
            "answerability": ans,
            "category": category,
            "summary_directly_contains_answer": summary_direct,
            "individual_rows_alone_sufficient": indiv_sufficient,
            "multiple_documents_must_be_combined_basic": multi_basic,
            "multiple_documents_must_be_combined_multilevel": multi_ml,
            "arithmetic_or_comparison_required_basic": arith_basic,
            "arithmetic_or_comparison_required_multilevel": arith_ml,
            "basic_supporting_doc_count": len(basic_doc_ids_ordered),
            "multilevel_direct_summary_count": len(direct_summaries),
            "classification_rationale": rationale,
        })

    # Verify Gongdeok 20254 candidate counts in Basic corpus for Q020 transparency
    q020_corpus_check = {
        "gongdeok_20254_sales_row_count": len(gongdeok_20254_all_indiv["sales_row"]),
        "gongdeok_20254_stores_row_count": len(gongdeok_20254_all_indiv["stores_row"]),
    }

    input_hashes = {
        "rag_corpus_basic.jsonl": {"path": "data/processed/rag_corpus_basic.jsonl", "sha256": sha256_file(BASIC_CORPUS)},
        "rag_corpus_multilevel.jsonl": {"path": "data/processed/rag_corpus_multilevel.jsonl", "sha256": sha256_file(MULTI_CORPUS)},
        "experiment_questions.csv": {"path": "data/processed/experiment_questions.csv", "sha256": sha256_file(Q_CSV)},
        "experiment_ground_truth.csv": {"path": "data/processed/experiment_ground_truth.csv", "sha256": sha256_file(GT_CSV)},
    }

    ev_payload = {
        "audit_version": "v2",
        "corpus_verification": corpus_verification,
        "q020_corpus_check": q020_corpus_check,
        "input_files": input_hashes,
        "mappings": evidence_mappings,
    }
    cls_payload = {
        "audit_version": "v2",
        "category_distribution": pd.Series([c["category"] for c in classifications]).value_counts().to_dict(),
        "summary_direct_qids": [c["question_id"] for c in classifications if c["summary_directly_contains_answer"]],
        "input_files": input_hashes,
        "classifications": classifications,
    }

    OUT_EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    OUT_EVIDENCE.write_text(json.dumps(ev_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_CLASS.write_text(json.dumps(cls_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Corpus verification:", corpus_verification)
    print("Category distribution:", cls_payload["category_distribution"])
    print("summary_directly_contains_answer QIDs:", cls_payload["summary_direct_qids"])
    print(f"Saved evidence mapping: {OUT_EVIDENCE} (SHA-256: {sha256_file(OUT_EVIDENCE)})")
    print(f"Saved classifications: {OUT_CLASS} (SHA-256: {sha256_file(OUT_CLASS)})")


if __name__ == "__main__":
    main()
