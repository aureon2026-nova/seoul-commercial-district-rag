#!/usr/bin/env python3
"""
Phase 1 Independent Ground-Truth Recalculation & CSV Comparison Script (v2).

Improvements over recalculate_ground_truth.py (v1):
1. Zero hardcoded expected values: reads data/processed/experiment_ground_truth.csv
   and data/processed/experiment_questions.csv directly and compares every calculated
   value against parsed CSV fields (evidence_values_json, calculations_json, expected_answer).
2. Validates all 30 questions (Q001-Q024 answerable + Q025-Q030 insufficient_evidence).
3. Distinguishes exact unrounded numeric matches from matches after documented rounding.
4. Explicitly investigates Q020 (global common vs local intersection vs all observed)
   and Q022 (exact Decimal/float division vs CSV stored 8-decimal vs v1 hardcoded typo).
5. Checks raw ZIP integrity (nulls, duplicate composite keys) without replacing missing data with 0.
6. Does not import src/aggregation.py, src/data_loader.py, or use SQL/DuckDB/SQLite.
7. Records input and output SHA-256 hashes while preserving all original files.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[2]
SALES_ZIP = PROJ_ROOT / "data/raw/seoul_sales_admin_2025.zip"
STORES_ZIP = PROJ_ROOT / "data/raw/seoul_stores_admin_latest.zip"
FOOTFALL_SAMPLE = PROJ_ROOT / "data/raw/seoul_footfall_admin_sample_5.json"
Q_CSV = PROJ_ROOT / "data/processed/experiment_questions.csv"
GT_CSV = PROJ_ROOT / "data/processed/experiment_ground_truth.csv"
OUT_JSON = PROJ_ROOT / ".runtime-tmp/phase1_recalculation_results_v2.json"

KEY_COLS = ["기준_년분기_코드", "행정동_코드", "서비스_업종_코드"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def read_zip_csv(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected 1 CSV in {path}, found {csv_names}")
        with z.open(csv_names[0]) as f:
            df = pd.read_csv(
                f,
                encoding="cp949",
                dtype={c: str for c in KEY_COLS},
                low_memory=False,
            )
    for c in KEY_COLS:
        df[c] = df[c].astype(str)
    return df


def get_unique_row(df: pd.DataFrame, quarter: str, dong: str, industry: str) -> pd.Series:
    sub = df[
        (df["기준_년분기_코드"] == str(quarter))
        & (df["행정동_코드"] == str(dong))
        & (df["서비스_업종_코드"] == str(industry))
    ]
    if len(sub) != 1:
        raise ValueError(f"Expected 1 row for {quarter}|{dong}|{industry}, got {len(sub)}")
    return sub.iloc[0]


def verify_evidence_values(
    sales_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    ev_values: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    checks = []
    all_ok = True
    for item in ev_values:
        src = item["source_file"]
        key = item["key"]
        vals = item["values"]
        q = str(key["기준_년분기_코드"])
        d = str(key["행정동_코드"])
        ind = str(key["서비스_업종_코드"])
        if src == "data/raw/seoul_sales_admin_2025.zip":
            row = get_unique_row(sales_df, q, d, ind)
        elif src == "data/raw/seoul_stores_admin_latest.zip":
            row = get_unique_row(stores_df, q, d, ind)
        else:
            raise ValueError(f"Unexpected source_file in CSV: {src}")

        name_match = (
            str(row["행정동_코드_명"]) == str(key["행정동_코드_명"])
            and str(row["서비스_업종_코드_명"]) == str(key["서비스_업종_코드_명"])
        )
        col_checks = {}
        for col, csv_val in vals.items():
            raw_val = int(row[col])
            col_checks[col] = {
                "raw": raw_val,
                "gt_csv": csv_val,
                "exact_match": raw_val == csv_val,
            }
            if raw_val != csv_val:
                all_ok = False
        if not name_match:
            all_ok = False
        checks.append({
            "source_file": src,
            "composite_key": f"{q}|{d}|{ind}",
            "name_match": name_match,
            "columns": col_checks,
        })
    return all_ok, checks


def pct_from_decimal(diff: int, base: int) -> tuple[Decimal, float, float]:
    exact = (Decimal(diff) / Decimal(base)) * Decimal(100)
    float_val = (diff / base) * 100.0
    return exact, round(float_val, 6), round(float_val, 1)


def main() -> None:
    sales_df = read_zip_csv(SALES_ZIP)
    stores_df = read_zip_csv(STORES_ZIP)

    raw_integrity = {
        "sales_shape": list(sales_df.shape),
        "stores_shape": list(stores_df.shape),
        "sales_dup_composite_keys": int(sales_df.duplicated(KEY_COLS).sum()),
        "stores_dup_composite_keys": int(stores_df.duplicated(KEY_COLS).sum()),
        "sales_nulls_in_keys": int(sales_df[KEY_COLS].isna().sum().sum()),
        "stores_nulls_in_keys": int(stores_df[KEY_COLS].isna().sum().sum()),
        "sales_quarters": sorted(sales_df["기준_년분기_코드"].unique().tolist()),
        "stores_quarters": sorted(stores_df["기준_년분기_코드"].unique().tolist()),
        "sales_dong_count": int(sales_df["행정동_코드"].nunique()),
        "stores_dong_count": int(stores_df["행정동_코드"].nunique()),
        "sales_industry_count": int(sales_df["서비스_업종_코드"].nunique()),
        "stores_industry_count": int(stores_df["서비스_업종_코드"].nunique()),
    }

    q_df = pd.read_csv(Q_CSV, keep_default_na=False)
    gt_df = pd.read_csv(GT_CSV, keep_default_na=False)
    gt_by_id = {r["question_id"]: r for _, r in gt_df.iterrows()}
    q_by_id = {r["question_id"]: r for _, r in q_df.iterrows()}

    # Build region/industry name -> code maps strictly from raw datasets
    dong_map_sales = (
        sales_df[["행정동_코드_명", "행정동_코드"]].drop_duplicates().set_index("행정동_코드_명")["행정동_코드"].to_dict()
    )
    ind_map_stores = (
        stores_df[["서비스_업종_코드_명", "서비스_업종_코드"]].drop_duplicates().set_index("서비스_업종_코드_명")["서비스_업종_코드"].to_dict()
    )

    question_results: list[dict[str, Any]] = []

    for qid in q_df["question_id"]:
        q_row = q_by_id[qid]
        gt_row = gt_by_id[qid]
        ev_values = json.loads(gt_row["evidence_values_json"])
        ev_keys = json.loads(gt_row["evidence_keys_json"])
        csv_calcs = json.loads(gt_row["calculations_json"])
        answerability = gt_row["answerability"]

        if answerability == "insufficient_evidence":
            # Verify no numeric GT fabricated and check raw attribute absence
            no_ev = (len(ev_values) == 0 and len(ev_keys) == 0)
            abstain_decision = (len(csv_calcs) == 1 and csv_calcs[0].get("decision") == "abstain")
            footfall_info = None
            if qid == "Q029" and FOOTFALL_SAMPLE.exists():
                ff_data = json.loads(FOOTFALL_SAMPLE.read_text(encoding="utf-8"))
                footfall_info = {
                    "sample_rows": len(ff_data),
                    "quarters_present": sorted({str(x.get("STDR_YYQU_CD")) for x in ff_data}),
                }
            question_results.append({
                "qid": qid,
                "question_type": gt_row["question_type"],
                "answerability_in_csv": answerability,
                "status": "PASSED" if (no_ev and abstain_decision) else "FAILED",
                "exact_numeric_match": None,
                "documented_rounding_match": None,
                "evidence_rows_verified": no_ev,
                "abstention_verified": abstain_decision,
                "required_data_missing": gt_row["required_data_missing"],
                "footfall_sample_check": footfall_info,
            })
            continue

        # Answerable questions Q001-Q024
        ev_ok, ev_checks = verify_evidence_values(sales_df, stores_df, ev_values)

        # Parse question metadata from CSV columns
        reg_codes = [x.strip() for x in gt_row["region_codes"].split(";") if x.strip() and x.strip() != "해당 없음"]
        reg_names = [x.strip() for x in gt_row["region_names"].split(";") if x.strip() and x.strip() != "해당 없음"]
        ind_codes = [x.strip() for x in gt_row["industry_codes"].split(";") if x.strip() and x.strip() != "해당 없음"]
        ind_names = [x.strip() for x in gt_row["industry_names"].split(";") if x.strip() and x.strip() != "해당 없음"]
        q_codes = [x.strip() for x in gt_row["quarter_codes"].split(";") if x.strip() and x.strip() != "해당 없음"]
        metric_codes = [x.strip() for x in gt_row["metric_codes"].split(";") if x.strip() and x.strip() != "해당 없음"]
        op = q_row["operation"]

        metric_def = {
            "sales_won": (sales_df, "당월_매출_금액"),
            "sales_transactions": (sales_df, "당월_매출_건수"),
            "store_count": (stores_df, "점포_수"),
            "new_stores": (stores_df, "개업_점포_수"),
            "closed_stores": (stores_df, "폐업_점포_수"),
        }

        exact_match = ev_ok
        rounding_match = ev_ok
        calc_comparison: dict[str, Any] = {}

        if op == "single":
            df_src, col = metric_def[metric_codes[0]]
            val = int(get_unique_row(df_src, q_codes[0], reg_codes[0], ind_codes[0])[col])
            csv_res = csv_calcs[0]["result"]
            exact_match = exact_match and (val == csv_res) and (f"{val:,}" in gt_row["expected_answer"])
            rounding_match = exact_match
            calc_comparison = {"independent": val, "csv_result": csv_res, "exact_match": val == csv_res}

        elif op == "compare":
            df_src, col = metric_def[metric_codes[0]]
            v_a = int(get_unique_row(df_src, q_codes[0], reg_codes[0], ind_codes[0])[col])
            v_b = int(get_unique_row(df_src, q_codes[0], reg_codes[1], ind_codes[0])[col])
            diff = v_b - v_a
            pct_dec, pct_r6, pct_r1 = pct_from_decimal(diff, v_a)
            csv_diff = csv_calcs[0]["result"]
            csv_pct_r6 = csv_calcs[1]["result_pct"]
            csv_pct_r1 = csv_calcs[1]["display_pct"]
            diff_ok = (diff == csv_diff)
            r6_ok = (pct_r6 == csv_pct_r6)
            r1_ok = (pct_r1 == csv_pct_r1) and (f"{pct_r1:+.1f}%" in gt_row["expected_answer"])
            # Unrounded exact pct differs from rounded 6-decimal CSV value because pct is irrational/non-terminating
            exact_pct_identical = (float(pct_dec) == csv_pct_r6)
            exact_match = exact_match and diff_ok and exact_pct_identical
            rounding_match = rounding_match and diff_ok and r6_ok and r1_ok
            calc_comparison = {
                "a": v_a,
                "b": v_b,
                "diff_independent": diff,
                "diff_csv": csv_diff,
                "diff_exact_match": diff_ok,
                "pct_exact_decimal": str(pct_dec.quantize(Decimal("0.000000000001"))),
                "pct_round6_independent": pct_r6,
                "pct_round6_csv": csv_pct_r6,
                "pct_round6_match": r6_ok,
                "pct_round1_independent": pct_r1,
                "pct_round1_csv": csv_pct_r1,
                "pct_round1_match": r1_ok,
                "exact_unrounded_pct_equals_csv_pct": exact_pct_identical,
            }

        elif op == "series":
            df_src, col = metric_def[metric_codes[0]]
            vals = {q: int(get_unique_row(df_src, q, reg_codes[0], ind_codes[0])[col]) for q in q_codes}
            diff = vals[q_codes[-1]] - vals[q_codes[0]]
            pct_dec, pct_r6, pct_r1 = pct_from_decimal(diff, vals[q_codes[0]])
            csv_by_q = csv_calcs[0]["results_by_quarter"]
            csv_diff = csv_calcs[0]["result"]
            csv_pct_r6 = csv_calcs[1]["result_pct"]
            csv_pct_r1 = csv_calcs[1]["display_pct"]
            q_ok = (vals == csv_by_q)
            diff_ok = (diff == csv_diff)
            r6_ok = (pct_r6 == csv_pct_r6)
            r1_ok = (pct_r1 == csv_pct_r1) and (f"{pct_r1:+.1f}%" in gt_row["expected_answer"])
            exact_pct_identical = (float(pct_dec) == csv_pct_r6)
            exact_match = exact_match and q_ok and diff_ok and exact_pct_identical
            rounding_match = rounding_match and q_ok and diff_ok and r6_ok and r1_ok
            calc_comparison = {
                "by_quarter_independent": vals,
                "by_quarter_csv": csv_by_q,
                "by_quarter_exact_match": q_ok,
                "diff_independent": diff,
                "diff_csv": csv_diff,
                "diff_exact_match": diff_ok,
                "pct_exact_decimal": str(pct_dec.quantize(Decimal("0.000000000001"))),
                "pct_round6_independent": pct_r6,
                "pct_round6_csv": csv_pct_r6,
                "pct_round6_match": r6_ok,
                "pct_round1_independent": pct_r1,
                "pct_round1_csv": csv_pct_r1,
                "pct_round1_match": r1_ok,
                "exact_unrounded_pct_equals_csv_pct": exact_pct_identical,
            }

        elif op == "multi_region":
            # Q019
            per_metric = {}
            all_m_ok = True
            for idx, m_code in enumerate(metric_codes):
                df_src, col = metric_def[m_code]
                va = int(get_unique_row(df_src, q_codes[0], reg_codes[0], ind_codes[0])[col])
                vb = int(get_unique_row(df_src, q_codes[0], reg_codes[1], ind_codes[0])[col])
                diff = vb - va
                c_csv = csv_calcs[idx]
                ok = (va == c_csv["a"] and vb == c_csv["b"] and diff == c_csv["result"])
                all_m_ok = all_m_ok and ok
                per_metric[m_code] = {"a": va, "b": vb, "diff": diff, "csv": c_csv, "exact_match": ok}
            exact_match = exact_match and all_m_ok
            rounding_match = exact_match
            calc_comparison = per_metric

        elif op == "rank":
            # Q020 explicit investigation: global common vs local intersection vs all observed
            q = q_codes[0]
            r = reg_codes[0]
            global_common = sorted(set(sales_df["서비스_업종_코드"]) & set(stores_df["서비스_업종_코드"]))
            s_reg_q = sales_df[(sales_df["기준_년분기_코드"] == q) & (sales_df["행정동_코드"] == r)].copy()
            st_reg_q = stores_df[(stores_df["기준_년분기_코드"] == q) & (stores_df["행정동_코드"] == r)].copy()
            s_reg_q["당월_매출_금액"] = pd.to_numeric(s_reg_q["당월_매출_금액"])
            st_reg_q["점포_수"] = pd.to_numeric(st_reg_q["점포_수"])

            local_common = sorted(set(s_reg_q["서비스_업종_코드"]) & set(st_reg_q["서비스_업종_코드"]))

            def top5_list(frame: pd.DataFrame, col: str) -> list[list[Any]]:
                srt = frame.sort_values([col, "서비스_업종_코드"], ascending=[False, True], kind="stable").head(5)
                return [[str(row["서비스_업종_코드_명"]), str(row["서비스_업종_코드"]), int(row[col])] for _, row in srt.iterrows()]

            # 1) Global common 63
            s_gc = s_reg_q[s_reg_q["서비스_업종_코드"].isin(global_common)]
            st_gc = st_reg_q[st_reg_q["서비스_업종_코드"].isin(global_common)]
            top5_sales_gc = top5_list(s_gc, "당월_매출_금액")
            top5_stores_gc = top5_list(st_gc, "점포_수")

            # 2) Local Gongdeok 20254 intersection
            s_lc = s_reg_q[s_reg_q["서비스_업종_코드"].isin(local_common)]
            st_lc = st_reg_q[st_reg_q["서비스_업종_코드"].isin(local_common)]
            top5_sales_lc = top5_list(s_lc, "당월_매출_금액")
            top5_stores_lc = top5_list(st_lc, "점포_수")

            # 3) All observed (no common-industry filter)
            top5_sales_all = top5_list(s_reg_q, "당월_매출_금액")
            top5_stores_all = top5_list(st_reg_q, "점포_수")

            csv_sales_calc = csv_calcs[0]
            csv_stores_calc = csv_calcs[1]

            gc_match = (
                len(s_gc) == csv_sales_calc["eligible_observed_rows"]
                and len(st_gc) == csv_stores_calc["eligible_observed_rows"]
                and top5_sales_gc == csv_sales_calc["top5"]
                and top5_stores_gc == csv_stores_calc["top5"]
            )
            exact_match = exact_match and gc_match
            rounding_match = exact_match

            missing_in_local_sales = sorted((set(st_gc["서비스_업종_코드"]) - set(s_gc["서비스_업종_코드"])))
            calc_comparison = {
                "global_common_rule_in_csv": csv_sales_calc["eligible_rule"],
                "global_common_counts": {"sales_rows": len(s_gc), "stores_rows": len(st_gc), "total": len(s_gc) + len(st_gc)},
                "csv_eligible_counts": {
                    "sales_rows": csv_sales_calc["eligible_observed_rows"],
                    "stores_rows": csv_stores_calc["eligible_observed_rows"],
                },
                "global_common_exact_match": gc_match,
                "top5_sales_global_common": top5_sales_gc,
                "top5_stores_global_common": top5_stores_gc,
                "local_intersection_counts": {"common_industries": len(local_common), "sales_rows": len(s_lc), "stores_rows": len(st_lc)},
                "top5_sales_local_intersection": top5_sales_lc,
                "top5_stores_local_intersection": top5_stores_lc,
                "local_vs_global_stores_top5_differs": (top5_stores_lc != top5_stores_gc),
                "stores_in_global_common_but_unobserved_in_gongdeok_sales": missing_in_local_sales,
                "note_cs200033": "CS200033(부동산중개업, 157개) is in global 63 common industries and ranks #2 in stores, but has no sales row in 20254 Gongdeok.",
                "all_observed_counts": {"sales_rows": len(s_reg_q), "stores_rows": len(st_reg_q)},
                "top5_sales_all_observed": top5_sales_all,
                "top5_stores_all_observed": top5_stores_all,
                "all_observed_top5_happens_to_match_global_common": (
                    top5_sales_all == top5_sales_gc and top5_stores_all == top5_stores_gc
                ),
            }

        elif op == "dual_series":
            # Q021
            per_metric = {}
            all_exact = True
            all_round = True
            for idx, m_code in enumerate(metric_codes):
                df_src, col = metric_def[m_code]
                v1 = int(get_unique_row(df_src, q_codes[0], reg_codes[0], ind_codes[0])[col])
                v4 = int(get_unique_row(df_src, q_codes[1], reg_codes[0], ind_codes[0])[col])
                diff = v4 - v1
                pct_dec, pct_r6, pct_r1 = pct_from_decimal(diff, v1)
                c_csv = csv_calcs[idx]
                base_ok = (v1 == c_csv["q1"] and v4 == c_csv["q4"] and diff == c_csv["result"])
                r6_ok = (pct_r6 == c_csv["change_pct"])
                r1_ok = (f"{pct_r1:+.1f}%" in gt_row["expected_answer"])
                exact_pct_identical = (float(pct_dec) == c_csv["change_pct"])
                all_exact = all_exact and base_ok and exact_pct_identical
                all_round = all_round and base_ok and r6_ok and r1_ok
                per_metric[m_code] = {
                    "q1": v1,
                    "q4": v4,
                    "diff": diff,
                    "pct_exact_decimal": str(pct_dec.quantize(Decimal("0.000000000001"))),
                    "pct_round6_independent": pct_r6,
                    "pct_round6_csv": c_csv["change_pct"],
                    "pct_round6_match": r6_ok,
                    "pct_round1_display": pct_r1,
                    "pct_round1_in_expected_answer": r1_ok,
                }
            exact_match = exact_match and all_exact
            rounding_match = rounding_match and all_round
            calc_comparison = per_metric

        elif op == "ratio":
            # Q022 explicit investigation
            row = get_unique_row(sales_df, q_codes[0], reg_codes[0], ind_codes[0])
            amount = int(row["당월_매출_금액"])
            tx = int(row["당월_매출_건수"])
            exact_dec = Decimal(amount) / Decimal(tx)
            ratio_float = amount / tx
            ratio_r8 = round(ratio_float, 8)
            ratio_r2 = round(ratio_float, 2)
            c_csv = csv_calcs[0]
            csv_ratio_r8 = c_csv["result_won_per_transaction"]
            num_ok = (amount == c_csv["numerator_won"] and tx == c_csv["denominator_count"])
            r8_ok = (ratio_r8 == csv_ratio_r8)
            r2_ok = (f"{ratio_r2:,.2f}" in gt_row["expected_answer"])
            exact_unrounded_identical = (float(exact_dec) == csv_ratio_r8)
            exact_match = exact_match and num_ok and exact_unrounded_identical
            rounding_match = rounding_match and num_ok and r8_ok and r2_ok
            calc_comparison = {
                "numerator_won": amount,
                "denominator_count": tx,
                "exact_decimal_ratio": str(exact_dec.quantize(Decimal("0.000000000001"))),
                "float_ratio": ratio_float,
                "round8_independent": ratio_r8,
                "round8_csv": csv_ratio_r8,
                "round8_match": r8_ok,
                "round2_display": ratio_r2,
                "round2_in_expected_answer": r2_ok,
                "v1_hardcoded_buggy_expected": 9263.58572115,
                "v1_hardcoded_diff_from_csv": round(9263.58572115 - csv_ratio_r8, 8),
                "exact_unrounded_equals_csv_round8": exact_unrounded_identical,
            }

        elif op == "flow":
            # Q023
            new_by_q = {q: int(get_unique_row(stores_df, q, reg_codes[0], ind_codes[0])["개업_점포_수"]) for q in q_codes}
            closed_by_q = {q: int(get_unique_row(stores_df, q, reg_codes[0], ind_codes[0])["폐업_점포_수"]) for q in q_codes}
            q4_stock = int(get_unique_row(stores_df, "20254", reg_codes[0], ind_codes[0])["점포_수"])
            new_sum = sum(new_by_q.values())
            closed_sum = sum(closed_by_q.values())
            ok = (
                new_by_q == csv_calcs[0]["values"]
                and new_sum == csv_calcs[0]["result"]
                and closed_by_q == csv_calcs[1]["values"]
                and closed_sum == csv_calcs[1]["result"]
                and q4_stock == csv_calcs[2]["result"]
            )
            exact_match = exact_match and ok
            rounding_match = exact_match
            calc_comparison = {
                "new_by_q": new_by_q,
                "new_sum": new_sum,
                "closed_by_q": closed_by_q,
                "closed_sum": closed_sum,
                "q4_stock": q4_stock,
                "csv_exact_match": ok,
            }

        elif op == "industry_compare":
            # Q024
            res = {}
            for ind_name, ind_code in zip(ind_names, ind_codes):
                s_val = int(get_unique_row(sales_df, q_codes[0], reg_codes[0], ind_code)["당월_매출_금액"])
                st_val = int(get_unique_row(stores_df, q_codes[0], reg_codes[0], ind_code)["점포_수"])
                res[ind_name] = {"sales_won": s_val, "store_count": st_val}
            csv_res = csv_calcs[0]["results"]
            ok = (res == csv_res)
            exact_match = exact_match and ok
            rounding_match = exact_match
            calc_comparison = {"independent": res, "csv": csv_res, "exact_match": ok}

        else:
            raise ValueError(f"Unknown operation: {op}")

        if exact_match:
            status = "EXACT_MATCH"
        elif rounding_match:
            status = "MATCH_AFTER_DOCUMENTED_ROUNDING"
        else:
            status = "FAILED"

        question_results.append({
            "qid": qid,
            "question_type": gt_row["question_type"],
            "operation": op,
            "answerability_in_csv": answerability,
            "status": status,
            "evidence_rows_verified": ev_ok,
            "evidence_checks_count": len(ev_checks),
            "exact_numeric_match": exact_match,
            "documented_rounding_match": rounding_match,
            "calculation_comparison": calc_comparison,
        })

    summary_counts = pd.Series([r["status"] for r in question_results]).value_counts().to_dict()
    output_payload = {
        "audit_version": "v2",
        "methodology": {
            "raw_source_only": True,
            "reuses_src_aggregation": False,
            "uses_sql_duckdb_sqlite": False,
            "compares_directly_to_ground_truth_csv": True,
            "hardcoded_expected_values": False,
        },
        "input_files": {
            "seoul_sales_admin_2025.zip": {"path": "data/raw/seoul_sales_admin_2025.zip", "sha256": sha256_file(SALES_ZIP)},
            "seoul_stores_admin_latest.zip": {"path": "data/raw/seoul_stores_admin_latest.zip", "sha256": sha256_file(STORES_ZIP)},
            "experiment_questions.csv": {"path": "data/processed/experiment_questions.csv", "sha256": sha256_file(Q_CSV)},
            "experiment_ground_truth.csv": {"path": "data/processed/experiment_ground_truth.csv", "sha256": sha256_file(GT_CSV)},
        },
        "raw_integrity": raw_integrity,
        "summary_counts": summary_counts,
        "results": question_results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_hash = sha256_file(OUT_JSON)
    print(f"Validation complete across {len(question_results)} questions.")
    print("Status counts:", summary_counts)
    print(f"Saved: {OUT_JSON} (SHA-256: {out_hash})")


if __name__ == "__main__":
    main()
