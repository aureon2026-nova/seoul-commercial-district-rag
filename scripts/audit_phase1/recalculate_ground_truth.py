#!/usr/bin/env python3
"""
Phase 1 Independent Ground-Truth Recalculation Audit Script.
Reads raw ZIP files directly, performs independent calculations without importing
src/aggregation.py or existing ground truth generators, and compares against
data/processed/experiment_ground_truth.csv.
"""

import json
import zipfile
from pathlib import Path
import pandas as pd
import numpy as np

PROJ_ROOT = Path(__file__).resolve().parents[2]
SALES_ZIP = PROJ_ROOT / "data/raw/seoul_sales_admin_2025.zip"
STORES_ZIP = PROJ_ROOT / "data/raw/seoul_stores_admin_latest.zip"
GT_CSV = PROJ_ROOT / "data/processed/experiment_ground_truth.csv"

def read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        csv_name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, encoding="cp949", dtype={"기준_년분기_코드": str, "행정동_코드": str, "서비스_업종_코드": str})
    return df

print("Loading raw ZIP data directly...")
sales_df = read_zip(SALES_ZIP)
stores_df = read_zip(STORES_ZIP)
print(f"Raw Sales shape: {sales_df.shape}, Raw Stores shape: {stores_df.shape}")

gt_df = pd.read_csv(GT_CSV, keep_default_na=False)
gt_by_id = {r["question_id"]: r for _, r in gt_df.iterrows()}

def get_row(df: pd.DataFrame, q: str, dong: str, ind: str) -> pd.Series:
    sub = df[(df["기준_년분기_코드"] == str(q)) & (df["행정동_코드"] == str(dong)) & (df["서비스_업종_코드"] == str(ind))]
    if len(sub) != 1:
        raise ValueError(f"Expected 1 row for {q}|{dong}|{ind}, got {len(sub)}")
    return sub.iloc[0]

results = []

# --- Q001 to Q006: Single Numeric Verification ---
# Q001: 20254 공덕동(11440565) 한식음식점(CS100001) 당월_매출_금액
r1 = get_row(sales_df, "20254", "11440565", "CS100001")
val_q1 = int(r1["당월_매출_금액"])
results.append({
    "qid": "Q001",
    "formula": "raw_sales['당월_매출_금액'] at 20254|11440565|CS100001",
    "independent_value": val_q1,
    "expected_in_gt": 14389309744,
    "match": val_q1 == 14389309744,
    "unit": "원"
})

# Q002: 20254 대흥동(11440600) 커피-음료(CS100010) 점포_수
r2 = get_row(stores_df, "20254", "11440600", "CS100010")
val_q2 = int(r2["점포_수"])
results.append({
    "qid": "Q002",
    "formula": "raw_stores['점포_수'] at 20254|11440600|CS100010",
    "independent_value": val_q2,
    "expected_in_gt": 78,
    "match": val_q2 == 78,
    "unit": "개"
})

# Q003: 20253 서교동(11440660) 커피-음료(CS100010) 당월_매출_건수
r3 = get_row(sales_df, "20253", "11440660", "CS100010")
val_q3 = int(r3["당월_매출_건수"])
results.append({
    "qid": "Q003",
    "formula": "raw_sales['당월_매출_건수'] at 20253|11440660|CS100010",
    "independent_value": val_q3,
    "expected_in_gt": 3421440,
    "match": val_q3 == 3421440,
    "unit": "건"
})

# Q004: 20254 역삼1동(11680640) 일반교습학원(CS200001) 개업_점포_수
r4 = get_row(stores_df, "20254", "11680640", "CS200001")
val_q4 = int(r4["개업_점포_수"])
results.append({
    "qid": "Q004",
    "formula": "raw_stores['개업_점포_수'] at 20254|11680640|CS200001",
    "independent_value": val_q4,
    "expected_in_gt": 7,
    "match": val_q4 == 7,
    "unit": "개"
})

# Q005: 20252 명동(11140550) 편의점(CS300002) 폐업_점포_수
r5 = get_row(stores_df, "20252", "11140550", "CS300002")
val_q5 = int(r5["폐업_점포_수"])
results.append({
    "qid": "Q005",
    "formula": "raw_stores['폐업_점포_수'] at 20252|11140550|CS300002",
    "independent_value": val_q5,
    "expected_in_gt": 0,
    "match": val_q5 == 0,
    "unit": "개"
})

# Q006: 20251 종로1·2·3·4가동(11110615) 슈퍼마켓(CS300001) 점포_수
r6 = get_row(stores_df, "20251", "11110615", "CS300001")
val_q6 = int(r6["점포_수"])
results.append({
    "qid": "Q006",
    "formula": "raw_stores['점포_수'] at 20251|11110615|CS300001",
    "independent_value": val_q6,
    "expected_in_gt": 104,
    "match": val_q6 == 104,
    "unit": "개"
})

# --- Q007 to Q012: Regional Comparison ---
# Q007: 20254 커피-음료(CS100010) 당월_매출_금액: 공덕동(11440565) vs 대흥동(11440600)
q7_gong = int(get_row(sales_df, "20254", "11440565", "CS100010")["당월_매출_금액"])
q7_dae = int(get_row(sales_df, "20254", "11440600", "CS100010")["당월_매출_금액"])
q7_diff = q7_dae - q7_gong
q7_pct = round((q7_diff / q7_gong) * 100, 1)
results.append({
    "qid": "Q007",
    "formula": "대흥동(1,180,180,788) - 공덕동(885,631,770), diff/공덕동*100",
    "independent_value": {"gongdeok": q7_gong, "daeheung": q7_dae, "diff": q7_diff, "pct": q7_pct},
    "expected_in_gt": {"gongdeok": 885631770, "daeheung": 1180180788, "diff": 294549018, "pct": 33.3},
    "match": q7_gong == 885631770 and q7_dae == 1180180788 and q7_diff == 294549018 and q7_pct == 33.3,
    "unit": "원, %"
})

# Q008: 20254 커피-음료(CS100010) 점포_수: 서교동(11440660) vs 역삼1동(11680640)
q8_seo = int(get_row(stores_df, "20254", "11440660", "CS100010")["점포_수"])
q8_yeok = int(get_row(stores_df, "20254", "11680640", "CS100010")["점포_수"])
q8_diff = q8_yeok - q8_seo
q8_pct = round((q8_diff / q8_seo) * 100, 1)
results.append({
    "qid": "Q008",
    "formula": "역삼1동(400) - 서교동(621), diff/서교동*100",
    "independent_value": {"seogyo": q8_seo, "yeoksam1": q8_yeok, "diff": q8_diff, "pct": q8_pct},
    "expected_in_gt": {"seogyo": 621, "yeoksam1": 400, "diff": -221, "pct": -35.6},
    "match": q8_seo == 621 and q8_yeok == 400 and q8_diff == -221 and q8_pct == -35.6,
    "unit": "개, %"
})

# Q009: 20254 한식음식점(CS100001) 당월_매출_금액: 공덕동(11440565) vs 서교동(11440660)
q9_gong = int(get_row(sales_df, "20254", "11440565", "CS100001")["당월_매출_금액"])
q9_seo = int(get_row(sales_df, "20254", "11440660", "CS100001")["당월_매출_금액"])
q9_diff = q9_seo - q9_gong
q9_pct = round((q9_diff / q9_gong) * 100, 1)
results.append({
    "qid": "Q009",
    "formula": "서교동(74,113,431,470) - 공덕동(14,389,309,744), diff/공덕동*100",
    "independent_value": {"gongdeok": q9_gong, "seogyo": q9_seo, "diff": q9_diff, "pct": q9_pct},
    "expected_in_gt": {"gongdeok": 14389309744, "seogyo": 74113431470, "diff": 59724121726, "pct": 415.1},
    "match": q9_gong == 14389309744 and q9_seo == 74113431470 and q9_diff == 59724121726 and q9_pct == 415.1,
    "unit": "원, %"
})

# Q010: 20253 커피-음료(CS100010) 당월_매출_건수: 명동(11140550) vs 여의동(11560540)
q10_myeong = int(get_row(sales_df, "20253", "11140550", "CS100010")["당월_매출_건수"])
q10_yeoui = int(get_row(sales_df, "20253", "11560540", "CS100010")["당월_매출_건수"])
q10_diff = q10_yeoui - q10_myeong
q10_pct = round((q10_diff / q10_myeong) * 100, 1)
results.append({
    "qid": "Q010",
    "formula": "여의동(2,792,953) - 명동(2,600,850), diff/명동*100",
    "independent_value": {"myeongdong": q10_myeong, "yeouidong": q10_yeoui, "diff": q10_diff, "pct": q10_pct},
    "expected_in_gt": {"myeongdong": 2600850, "yeouidong": 2792953, "diff": 192103, "pct": 7.4},
    "match": q10_myeong == 2600850 and q10_yeoui == 2792953 and q10_diff == 192103 and q10_pct == 7.4,
    "unit": "건, %"
})

# Q011: 20254 편의점(CS300002) 점포_수: 서교동(11440660) vs 역삼1동(11680640)
q11_seo = int(get_row(stores_df, "20254", "11440660", "CS300002")["점포_수"])
q11_yeok = int(get_row(stores_df, "20254", "11680640", "CS300002")["점포_수"])
q11_diff = q11_yeok - q11_seo
q11_pct = round((q11_diff / q11_seo) * 100, 1)
results.append({
    "qid": "Q011",
    "formula": "역삼1동(43) - 서교동(41), diff/서교동*100",
    "independent_value": {"seogyo": q11_seo, "yeoksam1": q11_yeok, "diff": q11_diff, "pct": q11_pct},
    "expected_in_gt": {"seogyo": 41, "yeoksam1": 43, "diff": 2, "pct": 4.9},
    "match": q11_seo == 41 and q11_yeok == 43 and q11_diff == 2 and q11_pct == 4.9,
    "unit": "개, %"
})

# Q012: 20252 제과점(CS100005) 당월_매출_금액: 종로1·2·3·4가동(11110615) vs 역삼1동(11680640)
q12_jong = int(get_row(sales_df, "20252", "11110615", "CS100005")["당월_매출_금액"])
q12_yeok = int(get_row(sales_df, "20252", "11680640", "CS100005")["당월_매출_금액"])
q12_diff = q12_yeok - q12_jong
q12_pct = round((q12_diff / q12_jong) * 100, 1)
results.append({
    "qid": "Q012",
    "formula": "역삼1동(3,310,127,014) - 종로(4,215,009,731), diff/종로*100",
    "independent_value": {"jongno": q12_jong, "yeoksam1": q12_yeok, "diff": q12_diff, "pct": q12_pct},
    "expected_in_gt": {"jongno": 4215009731, "yeoksam1": 3310127014, "diff": -904882717, "pct": -21.5},
    "match": q12_jong == 4215009731 and q12_yeok == 3310127014 and q12_diff == -904882717 and q12_pct == -21.5,
    "unit": "원, %"
})

# --- Q013 to Q018: Quarterly Time Series ---
# Helper for 4 quarters
def series_vals(df: pd.DataFrame, dong: str, ind: str, col: str) -> list[int]:
    return [int(get_row(df, q, dong, ind)[col]) for q in ["20251", "20252", "20253", "20254"]]

# Q013: 공덕동(11440565) 한식음식점(CS100001) 당월_매출_금액 1~4분기
q13_vals = series_vals(sales_df, "11440565", "CS100001", "당월_매출_금액")
q13_delta = q13_vals[3] - q13_vals[0]
q13_pct = round((q13_delta / q13_vals[0]) * 100, 1)
results.append({
    "qid": "Q013",
    "formula": "Q4(14,389,309,744) - Q1(13,390,253,565), delta/Q1*100",
    "independent_value": {"q1": q13_vals[0], "q2": q13_vals[1], "q3": q13_vals[2], "q4": q13_vals[3], "delta": q13_delta, "pct": q13_pct},
    "expected_in_gt": {"q1": 13390253565, "q2": 13165253787, "q3": 13085703329, "q4": 14389309744, "delta": 999056179, "pct": 7.5},
    "match": q13_vals == [13390253565, 13165253787, 13085703329, 14389309744] and q13_delta == 999056179 and q13_pct == 7.5,
    "unit": "원, %"
})

# Q014: 대흥동(11440600) 커피-음료(CS100010) 점포_수 1~4분기
q14_vals = series_vals(stores_df, "11440600", "CS100010", "점포_수")
q14_delta = q14_vals[3] - q14_vals[0]
q14_pct = round((q14_delta / q14_vals[0]) * 100, 1)
results.append({
    "qid": "Q014",
    "formula": "Q4(78) - Q1(74), delta/Q1*100",
    "independent_value": {"q1": q14_vals[0], "q2": q14_vals[1], "q3": q14_vals[2], "q4": q14_vals[3], "delta": q14_delta, "pct": q14_pct},
    "expected_in_gt": {"q1": 74, "q2": 73, "q3": 72, "q4": 78, "delta": 4, "pct": 5.4},
    "match": q14_vals == [74, 73, 72, 78] and q14_delta == 4 and q14_pct == 5.4,
    "unit": "개, %"
})

# Q015: 서교동(11440660) 커피-음료(CS100010) 당월_매출_금액 1~4분기
q15_vals = series_vals(sales_df, "11440660", "CS100010", "당월_매출_금액")
q15_delta = q15_vals[3] - q15_vals[0]
q15_pct = round((q15_delta / q15_vals[0]) * 100, 1)
results.append({
    "qid": "Q015",
    "formula": "Q4(27,768,312,903) - Q1(28,096,001,924), delta/Q1*100",
    "independent_value": {"q1": q15_vals[0], "q2": q15_vals[1], "q3": q15_vals[2], "q4": q15_vals[3], "delta": q15_delta, "pct": q15_pct},
    "expected_in_gt": {"q1": 28096001924, "q2": 30174494750, "q3": 29849741180, "q4": 27768312903, "delta": -327689021, "pct": -1.2},
    "match": q15_vals == [28096001924, 30174494750, 29849741180, 27768312903] and q15_delta == -327689021 and q15_pct == -1.2,
    "unit": "원, %"
})

# Q016: 역삼1동(11680640) 제과점(CS100005) 점포_수 1~4분기
q16_vals = series_vals(stores_df, "11680640", "CS100005", "점포_수")
q16_delta = q16_vals[3] - q16_vals[0]
q16_pct = round((q16_delta / q16_vals[0]) * 100, 1)
results.append({
    "qid": "Q016",
    "formula": "Q4(57) - Q1(54), delta/Q1*100",
    "independent_value": {"q1": q16_vals[0], "q2": q16_vals[1], "q3": q16_vals[2], "q4": q16_vals[3], "delta": q16_delta, "pct": q16_pct},
    "expected_in_gt": {"q1": 54, "q2": 56, "q3": 58, "q4": 57, "delta": 3, "pct": 5.6},
    "match": q16_vals == [54, 56, 58, 57] and q16_delta == 3 and q16_pct == 5.6,
    "unit": "개, %"
})

# Q017: 명동(11140550) 커피-음료(CS100010) 당월_매출_건수 1~4분기
q17_vals = series_vals(sales_df, "11140550", "CS100010", "당월_매출_건수")
q17_delta = q17_vals[3] - q17_vals[0]
q17_pct = round((q17_delta / q17_vals[0]) * 100, 1)
results.append({
    "qid": "Q017",
    "formula": "Q4(2,331,878) - Q1(2,326,402), delta/Q1*100",
    "independent_value": {"q1": q17_vals[0], "q2": q17_vals[1], "q3": q17_vals[2], "q4": q17_vals[3], "delta": q17_delta, "pct": q17_pct},
    "expected_in_gt": {"q1": 2326402, "q2": 2553095, "q3": 2600850, "q4": 2331878, "delta": 5476, "pct": 0.2},
    "match": q17_vals == [2326402, 2553095, 2600850, 2331878] and q17_delta == 5476 and q17_pct == 0.2,
    "unit": "건, %"
})

# Q018: 여의동(11560540) 한식음식점(CS100001) 점포_수 1~4분기
q18_vals = series_vals(stores_df, "11560540", "CS100001", "점포_수")
q18_delta = q18_vals[3] - q18_vals[0]
q18_pct = round((q18_delta / q18_vals[0]) * 100, 1)
results.append({
    "qid": "Q018",
    "formula": "Q4(831) - Q1(805), delta/Q1*100",
    "independent_value": {"q1": q18_vals[0], "q2": q18_vals[1], "q3": q18_vals[2], "q4": q18_vals[3], "delta": q18_delta, "pct": q18_pct},
    "expected_in_gt": {"q1": 805, "q2": 807, "q3": 820, "q4": 831, "delta": 26, "pct": 3.2},
    "match": q18_vals == [805, 807, 820, 831] and q18_delta == 26 and q18_pct == 3.2,
    "unit": "개, %"
})

# --- Q019 to Q024: Composite Analysis ---
# Q019: 20254 커피-음료(CS100010): 공덕동(11440565) vs 대흥동(11440600) (매출, 점포)
q19_gong_s = int(get_row(sales_df, "20254", "11440565", "CS100010")["당월_매출_금액"])
q19_dae_s = int(get_row(sales_df, "20254", "11440600", "CS100010")["당월_매출_금액"])
q19_gong_st = int(get_row(stores_df, "20254", "11440565", "CS100010")["점포_수"])
q19_dae_st = int(get_row(stores_df, "20254", "11440600", "CS100010")["점포_수"])
results.append({
    "qid": "Q019",
    "formula": "대흥동 - 공덕동 for sales_won and store_count",
    "independent_value": {
        "sales_won": {"gong": q19_gong_s, "dae": q19_dae_s, "diff": q19_dae_s - q19_gong_s},
        "store_count": {"gong": q19_gong_st, "dae": q19_dae_st, "diff": q19_dae_st - q19_gong_st}
    },
    "expected_in_gt": {
        "sales_won": {"gong": 885631770, "dae": 1180180788, "diff": 294549018},
        "store_count": {"gong": 69, "dae": 78, "diff": 9}
    },
    "match": (q19_gong_s == 885631770 and q19_dae_s == 1180180788 and
              q19_gong_st == 69 and q19_dae_st == 78),
    "unit": "원, 개"
})

# Q020: 20254 공덕동(11440565) 공통 업종 중 당월_매출_금액 Top 5, 점포_수 Top 5
common_ind = sorted(set(sales_df["서비스_업종_코드"]) & set(stores_df["서비스_업종_코드"]))
s_sub = sales_df[(sales_df["행정동_코드"] == "11440565") & (sales_df["기준_년분기_코드"] == "20254") & (sales_df["서비스_업종_코드"].isin(common_ind))].copy()
st_sub = stores_df[(stores_df["행정동_코드"] == "11440565") & (stores_df["기준_년분기_코드"] == "20254") & (stores_df["서비스_업종_코드"].isin(common_ind))].copy()

s_sub["당월_매출_금액"] = pd.to_numeric(s_sub["당월_매출_금액"])
st_sub["점포_수"] = pd.to_numeric(st_sub["점포_수"])

top5_sales = s_sub.sort_values(["당월_매출_금액", "서비스_업종_코드"], ascending=[False, True]).head(5)
top5_stores = st_sub.sort_values(["점포_수", "서비스_업종_코드"], ascending=[False, True]).head(5)

q20_sales_top5 = [(r["서비스_업종_코드_명"], r["서비스_업종_코드"], int(r["당월_매출_금액"])) for _, r in top5_sales.iterrows()]
q20_stores_top5 = [(r["서비스_업종_코드_명"], r["서비스_업종_코드"], int(r["점포_수"])) for _, r in top5_stores.iterrows()]

expected_q20_sales = [
    ("한식음식점", "CS100001", 14389309744),
    ("일반의원", "CS200006", 5452632119),
    ("의약품", "CS300018", 3001666858),
    ("가구", "CS300031", 2947926780),
    ("일반의류", "CS300011", 2799851606)
]
expected_q20_stores = [
    ("한식음식점", "CS100001", 206),
    ("부동산중개업", "CS200033", 157),
    ("커피-음료", "CS100010", 69),
    ("미용실", "CS200028", 63),
    ("전자상거래업", "CS300043", 60)
]
results.append({
    "qid": "Q020",
    "formula": "Sort 20254 Gongdeok observed common industries by sales_won desc and store_count desc",
    "independent_value": {"top5_sales": q20_sales_top5, "top5_stores": q20_stores_top5},
    "expected_in_gt": {"top5_sales": expected_q20_sales, "top5_stores": expected_q20_stores},
    "match": q20_sales_top5 == expected_q20_sales and q20_stores_top5 == expected_q20_stores,
    "unit": "원, 개"
})

# Q021: 공덕동(11440565) 커피-음료(CS100010): 20251 vs 20254 (매출, 점포)
q21_s1 = int(get_row(sales_df, "20251", "11440565", "CS100010")["당월_매출_금액"])
q21_s4 = int(get_row(sales_df, "20254", "11440565", "CS100010")["당월_매출_금액"])
q21_st1 = int(get_row(stores_df, "20251", "11440565", "CS100010")["점포_수"])
q21_st4 = int(get_row(stores_df, "20254", "11440565", "CS100010")["점포_수"])
q21_s_diff = q21_s4 - q21_s1
q21_s_pct = round((q21_s_diff / q21_s1) * 100, 1)
q21_st_diff = q21_st4 - q21_st1
q21_st_pct = round((q21_st_diff / q21_st1) * 100, 1)
results.append({
    "qid": "Q021",
    "formula": "Q4 - Q1 and (Q4 - Q1)/Q1*100 for sales_won and store_count",
    "independent_value": {
        "sales": {"q1": q21_s1, "q4": q21_s4, "diff": q21_s_diff, "pct": q21_s_pct},
        "stores": {"q1": q21_st1, "q4": q21_st4, "diff": q21_st_diff, "pct": q21_st_pct}
    },
    "expected_in_gt": {
        "sales": {"q1": 768423540, "q4": 885631770, "diff": 117208230, "pct": 15.3},
        "stores": {"q1": 65, "q4": 69, "diff": 4, "pct": 6.2}
    },
    "match": (q21_s1 == 768423540 and q21_s4 == 885631770 and q21_s_diff == 117208230 and q21_s_pct == 15.3 and
              q21_st1 == 65 and q21_st4 == 69 and q21_st_diff == 4 and q21_st_pct == 6.2),
    "unit": "원, %, 개, %"
})

# Q022: 20254 서교동(11440660) 커피-음료(CS100010): 당월_매출_금액 / 당월_매출_건수
q22_sales = int(get_row(sales_df, "20254", "11440660", "CS100010")["당월_매출_금액"])
q22_tx = int(get_row(sales_df, "20254", "11440660", "CS100010")["당월_매출_건수"])
q22_ratio = q22_sales / q22_tx
q22_disp = round(q22_ratio, 2)
results.append({
    "qid": "Q022",
    "formula": "당월_매출_금액(27,768,312,903) / 당월_매출_건수(2,997,577)",
    "independent_value": {"amount": q22_sales, "tx": q22_tx, "ratio": round(q22_ratio, 6), "display": q22_disp},
    "expected_in_gt": {"amount": 27768312903, "tx": 2997577, "ratio": 9263.58572115, "display": 9263.59},
    "match": q22_sales == 27768312903 and q22_tx == 2997577 and q22_disp == 9263.59,
    "unit": "원/건"
})

# Q023: 대흥동(11440600) 커피-음료(CS100010): 2025 개업_점포_수 합, 폐업_점포_수 합, 20254 점포_수 스냅샷
q23_new = [int(get_row(stores_df, q, "11440600", "CS100010")["개업_점포_수"]) for q in ["20251", "20252", "20253", "20254"]]
q23_closed = [int(get_row(stores_df, q, "11440600", "CS100010")["폐업_점포_수"]) for q in ["20251", "20252", "20253", "20254"]]
q23_stock = int(get_row(stores_df, "20254", "11440600", "CS100010")["점포_수"])
results.append({
    "qid": "Q023",
    "formula": "sum(new_stores Q1-Q4), sum(closed_stores Q1-Q4), Q4 stock",
    "independent_value": {
        "new": dict(zip(["20251", "20252", "20253", "20254"], q23_new)), "new_sum": sum(q23_new),
        "closed": dict(zip(["20251", "20252", "20253", "20254"], q23_closed)), "closed_sum": sum(q23_closed),
        "q4_stock": q23_stock
    },
    "expected_in_gt": {
        "new": {"20251": 1, "20252": 3, "20253": 3, "20254": 5}, "new_sum": 12,
        "closed": {"20251": 3, "20252": 6, "20253": 5, "20254": 1}, "closed_sum": 15,
        "q4_stock": 78
    },
    "match": (q23_new == [1, 3, 3, 5] and sum(q23_new) == 12 and
              q23_closed == [3, 6, 5, 1] and sum(q23_closed) == 15 and
              q23_stock == 78),
    "unit": "개"
})

# Q024: 20254 공덕동(11440565): 한식음식점(CS100001) vs 커피-음료(CS100010) (매출, 점포)
q24_han_s = int(get_row(sales_df, "20254", "11440565", "CS100001")["당월_매출_금액"])
q24_han_st = int(get_row(stores_df, "20254", "11440565", "CS100001")["점포_수"])
q24_cof_s = int(get_row(sales_df, "20254", "11440565", "CS100010")["당월_매출_금액"])
q24_cof_st = int(get_row(stores_df, "20254", "11440565", "CS100010")["점포_수"])
results.append({
    "qid": "Q024",
    "formula": "Direct raw retrieval of Han-sik vs Coffee-beverage sales and stores at 20254 Gongdeok",
    "independent_value": {
        "hansik": {"sales": q24_han_s, "stores": q24_han_st},
        "coffee": {"sales": q24_cof_s, "stores": q24_cof_st}
    },
    "expected_in_gt": {
        "hansik": {"sales": 14389309744, "stores": 206},
        "coffee": {"sales": 885631770, "stores": 69}
    },
    "match": (q24_han_s == 14389309744 and q24_han_st == 206 and
              q24_cof_s == 885631770 and q24_cof_st == 69),
    "unit": "원, 개"
})

matches = sum(1 for r in results if r["match"])
print(f"\nRecalculation Complete: {matches}/{len(results)} exact matches with ground truth!")

out_file = PROJ_ROOT / ".runtime-tmp" / "phase1_recalculation_results.json"
out_file.parent.mkdir(parents=True, exist_ok=True)
out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved full recalculation audit to {out_file}")
