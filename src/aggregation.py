from __future__ import annotations

import hashlib

import pandas as pd

from src.document_builder import KEYS, VERSION, WARN


def _endpoint_changes(series, metric_cols):
    if len(series) < 2:
        return []
    first, last = series[0], series[-1]
    changes = []
    for metric in metric_cols:
        start, end = first.get(metric), last.get(metric)
        if start is None or end is None:
            continue
        delta = end - start
        if start != 0:
            pct = delta / start * 100
            changes.append(f"{metric} {first['quarter_code']}→{last['quarter_code']} 차이 {delta:+,}, 변화율 {pct:+.2f}% (계산식: (끝값-시작값)/시작값×100)")
        else:
            changes.append(f"{metric} {first['quarter_code']}→{last['quarter_code']} 차이 {delta:+,}; 시작값 0이므로 변화율 계산 생략")
    return changes


def _doc(doc_type, dataset, group, measures, source_file, source_keys, text):
    q = str(group.get("기준_년분기_코드", ""))
    region_code = str(group["행정동_코드"]) if group.get("행정동_코드") is not None else None
    industry_code = str(group["서비스_업종_코드"]) if group.get("서비스_업종_코드") is not None else None
    region_name = group.get("행정동_코드_명")
    industry_name = group.get("서비스_업종_코드_명")
    source_key = ",".join(source_keys)
    digest = hashlib.sha256(f"{VERSION}|{doc_type}|{dataset}|{source_key}".encode()).hexdigest()
    metadata = {
        "doc_type": doc_type, "dataset": dataset,
        "region_code": region_code, "region_name": region_name,
        "industry_code": industry_code, "industry_name": industry_name,
        "year": int(q[:4]) if len(q) == 5 else group.get("year"),
        "quarter": int(q[-1]) if len(q) == 5 else None,
        "quarter_code": q or None, "source_file": source_file,
        "source_key": source_key[:1000], "representation": "aggregate",
        "aggregation_level": doc_type, "document_date": q or None,
        "version": VERSION,
    }
    return {"id": f"agg-{digest}", "text": text, "metadata": metadata}


def _time_series(frame, dataset, file_name, metric_cols):
    for (region, industry), g in frame.sort_values(KEYS[0]).groupby([KEYS[1], KEYS[2]], sort=True):
        if g[KEYS[0]].nunique() < 2:
            continue
        first = g.iloc[0]
        region_name, industry_name = str(first["행정동_코드_명"]), str(first["서비스_업종_코드_명"])
        series = [{"quarter_code": str(r[KEYS[0]]), **{m: int(r[m]) if pd.notna(r[m]) else None for m in metric_cols}}
                   for _, r in g.iterrows()]
        line = "; ".join(f"{x['quarter_code']}:" + ", ".join(f"{k}={v}" for k,v in x.items() if k != "quarter_code") for x in series)
        changes = "; ".join(_endpoint_changes(series, metric_cols))
        text = (f"서울시 {dataset} 분기별 관측 시계열. 행정동 {region_name}({region}), 업종 {industry_name}({industry}). "
                f"실제 관측 분기와 값: {line}. 첫·마지막 관측값 비교(단순 기술 통계): {changes or '계산 가능한 두 관측값 없음'}. "
                f"출처 {file_name}. {WARN}")
        group = {"행정동_코드": str(region), "행정동_코드_명": region_name,
                 "서비스_업종_코드": str(industry), "서비스_업종_코드_명": industry_name}
        keys = ["|".join(str(r[k]) for k in KEYS) for _, r in g.iterrows()]
        yield _doc(f"{dataset}_time_series", dataset, group, {"series": series}, file_name, keys, text)


def _rankings(frame, dataset, file_name, metric, direction="desc"):
    for (q, region), g in frame.groupby([KEYS[0], KEYS[1]], sort=True):
        g = g.sort_values(metric, ascending=(direction == "asc"), kind="stable")
        vals = [{"industry_code": str(r["서비스_업종_코드"]), "industry_name": str(r["서비스_업종_코드_명"]),
                 "value": int(r[metric]) if pd.notna(r[metric]) else None,
                 "source_key": "|".join(str(r[k]) for k in KEYS)} for _, r in g.iterrows()]
        if not vals:
            continue
        top = vals[:10]
        line = "; ".join(f"{i+1}. {x['industry_name']}({x['industry_code']})={x['value']}" for i,x in enumerate(top))
        name = str(g.iloc[0]["행정동_코드_명"])
        unit = "원" if metric == "당월_매출_금액" else "개"
        text = f"서울시 {dataset} 상위 10 업종 순위. 기준 분기 {q}, 행정동 {name}({region}), 지표 {metric}. {line}. 단위 {unit}. 출처 {file_name}. {WARN}"
        group = {KEYS[0]: str(q), "행정동_코드": str(region), "행정동_코드_명": name}
        yield _doc(f"{dataset}_industry_ranking", dataset, group,
                   {"metric": metric, "top10": top}, file_name,
                   [x["source_key"] for x in top], text)


def _region_rankings(frame, dataset, file_name, metric):
    for (q, industry), g in frame.groupby([KEYS[0], KEYS[2]], sort=True):
        g = g.sort_values(metric, ascending=False, kind="stable")
        vals = [{"region_code": str(r["행정동_코드"]), "region_name": str(r["행정동_코드_명"]),
                 "value": int(r[metric]) if pd.notna(r[metric]) else None,
                 "source_key": "|".join(str(r[k]) for k in KEYS)} for _, r in g.iterrows()]
        top = vals[:10]
        if not top:
            continue
        industry_name = str(g.iloc[0]["서비스_업종_코드_명"])
        unit = "원" if metric == "당월_매출_금액" else "개"
        line = "; ".join(f"{i+1}. {x['region_name']}({x['region_code']})={x['value']}" for i,x in enumerate(top))
        text = (f"서울시 {dataset} 행정동 상위 10 지역 순위. 기준 분기 {q}, 업종 {industry_name}({industry}), "
                f"지표 {metric}. {line}. 단위 {unit}. 출처 {file_name}. {WARN}")
        group = {KEYS[0]: str(q), "서비스_업종_코드": str(industry), "서비스_업종_코드_명": industry_name}
        yield _doc(f"{dataset}_region_ranking", dataset, group,
                   {"metric": metric, "top10": top}, file_name,
                   [x["source_key"] for x in top], text)


def build_aggregate_documents(sales, stores):
    sales_file = "data/raw/seoul_sales_admin_2025.zip"
    store_file = "data/raw/seoul_stores_admin_latest.zip"
    sales_metrics = [c for c in sales.columns if c.endswith("매출_금액")][:1]
    store_metrics = [c for c in ["점포_수", "개업_점포_수", "폐업_점포_수"] if c in stores]
    yield from _time_series(sales, "sales", sales_file, sales_metrics)
    yield from _time_series(stores, "stores", store_file, store_metrics)
    yield from _rankings(sales, "sales", sales_file, "당월_매출_금액")
    yield from _rankings(stores, "stores", store_file, "점포_수")
    yield from _region_rankings(sales, "sales", sales_file, "당월_매출_금액")
    yield from _region_rankings(stores, "stores", store_file, "점포_수")
    # Cross-dataset comparisons are limited to exact observed composite-key matches.
    joined = sales.merge(stores, on=KEYS, how="inner", suffixes=("_sales", "_stores"), validate="one_to_one")
    for (region, industry), g in joined.groupby([KEYS[1], KEYS[2]], sort=True):
        g = g.sort_values(KEYS[0], kind="stable")
        region_name = str(g.iloc[0]["행정동_코드_명_sales"])
        industry_name = str(g.iloc[0]["서비스_업종_코드_명_sales"])
        series = []
        keys = []
        for _, r in g.iterrows():
            q = str(r[KEYS[0]])
            series.append({"quarter_code": q, "estimated_sales_won": int(r["당월_매출_금액"]),
                           "store_count": int(r["점포_수"])})
            keys.append("|".join([q, str(region), str(industry)]))
        values = "; ".join(f"{x['quarter_code']}: 추정매출={x['estimated_sales_won']}원, 점포 수={x['store_count']}개" for x in series)
        changes = "; ".join(_endpoint_changes(series, ["estimated_sales_won", "store_count"]))
        text = (f"서울시 행정동·업종별 매출·점포 관측 비교 시계열. 행정동 {region_name}({region}); 업종 {industry_name}({industry}). "
                f"정확한 복합키 조인으로 관측된 분기와 실제 값만 포함: {values}. 끝점 변화(계산식: 끝값-시작값; 변화율=(끝값-시작값)/시작값×100): {changes or '계산 가능한 값 없음'}. "
                f"점포당 평균/순이익으로 환산하지 않음. "
                f"매출은 집계 추정치이고 점포 수는 분기 스냅샷이다. {WARN}")
        yield _doc("matched_sales_store_comparison", "sales_stores", {
            "year": 2025, "행정동_코드": str(region), "행정동_코드_명": region_name,
            "서비스_업종_코드": str(industry), "서비스_업종_코드_명": industry_name,
        }, {"series": series}, f"{sales_file}; {store_file}", keys, text)
