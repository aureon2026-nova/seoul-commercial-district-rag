from __future__ import annotations

import hashlib
import json
import itertools
from pathlib import Path

import pandas as pd

from src.config import SETTINGS, ROOT
from src.data_loader import load_sources

VERSION = "seoul-admin-2025-v1"
KEYS = ["기준_년분기_코드", "행정동_코드", "서비스_업종_코드"]
WARN = "행정동·업종 집계 통계이며 개별 점포 매출, 순이익 또는 창업 성공률을 뜻하지 않습니다. 관측되지 않은 조합은 0으로 간주하지 않습니다."


def _json_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (int, float, bool, str)):
        return value
    return str(value)


def _stable_id(prefix: str, source_key: str, representation="row") -> str:
    digest = hashlib.sha256(f"{VERSION}|{prefix}|{representation}|{source_key}".encode()).hexdigest()
    return f"{prefix}-{digest}"


def _record(dataset, row, source_file):
    d = row.to_dict()
    q = str(d[KEYS[0]])
    year, quarter = int(q[:4]), int(q[-1])
    region_code, region_name = str(d[KEYS[1]]), str(d["행정동_코드_명"])
    industry_code, industry_name = str(d[KEYS[2]]), str(d["서비스_업종_코드_명"])
    key_payload = {k: str(d[k]) for k in KEYS}
    key = "|".join(key_payload[k] for k in KEYS)
    measures = {k: _json_value(v) for k, v in d.items() if k not in KEYS + ["행정동_코드_명", "서비스_업종_코드_명"]}
    if dataset == "sales":
        title = "추정매출"
        note = WARN
    else:
        title = "점포 통계"
        note = "점포 수는 해당 분기의 집계 스냅샷이고 개업·폐업 수는 기간 흐름값입니다. 관측되지 않은 조합은 0으로 간주하지 않습니다."
    facts = "; ".join(f"{name}={value}" for name, value in measures.items() if value is not None)
    text = (f"서울시 상권분석서비스 {title}. 기준 분기 {q}; 행정동 {region_name}({region_code}); "
            f"서비스 업종 {industry_name}({industry_code}). 실제 원본 측정값: {facts}. "
            f"출처 파일 {source_file}. 원본 복합키 {key}. 해석 주의: {note}")
    metadata = {
        "doc_type": f"{dataset}_row", "dataset": dataset,
        "region_code": region_code, "region_name": region_name,
        "industry_code": industry_code, "industry_name": industry_name,
        "year": year, "quarter": quarter, "quarter_code": q,
        "source_file": source_file, "source_key": key,
        "representation": "individual_row", "aggregation_level": "administrative_dong_industry_quarter",
        "document_date": q, "version": VERSION,
    }
    return {"id": _stable_id(dataset, key), "text": text, "metadata": metadata}


def rows_to_docs(frame, dataset):
    source = "data/raw/seoul_sales_admin_2025.zip" if dataset == "sales" else "data/raw/seoul_stores_admin_latest.zip"
    for _, row in frame.iterrows():
        yield _record(dataset, row, source)


def write_jsonl(path: Path, docs, *, overwrite=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for doc in docs:
            out.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_basic_documents(*, overwrite=False):
    sales, stores = load_sources()
    if sales.duplicated(KEYS).any() or stores.duplicated(KEYS).any():
        raise ValueError("Source composite keys are not unique; refusing to create colliding row IDs.")
    count = len(sales) + len(stores)
    write_jsonl(SETTINGS.path("basic_corpus"), itertools.chain(rows_to_docs(sales, "sales"), rows_to_docs(stores, "stores")), overwrite=overwrite)
    return count, sales, stores


def build_documents(*, overwrite=False):
    basic_path, multi_path = SETTINGS.path("basic_corpus"), SETTINGS.path("multilevel_corpus")
    if not overwrite and (basic_path.exists() or multi_path.exists()):
        if basic_path.exists() and multi_path.exists():
            return {"basic_path": str(basic_path.relative_to(ROOT)),
                    "multilevel_path": str(multi_path.relative_to(ROOT)), "reused_existing": True}
        raise FileExistsError("One corpus file already exists; refusing a partial overwrite. Back it up or rerun with --force.")
    sales, stores = load_sources()
    if sales.duplicated(KEYS).any() or stores.duplicated(KEYS).any():
        raise ValueError("Source composite keys are not unique; refusing to create colliding row IDs.")
    individual_count = len(sales) + len(stores)
    basic_tmp = basic_path.with_suffix(".tmp.jsonl")
    write_jsonl(basic_tmp, itertools.chain(rows_to_docs(sales, "sales"), rows_to_docs(stores, "stores")), overwrite=True)
    from src.aggregation import build_aggregate_documents
    multilevel_path = SETTINGS.path("multilevel_corpus")
    # Copy B's serialized lines byte-for-byte, then append C-only summaries.
    temp_path = multilevel_path.with_suffix(".tmp.jsonl")
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    with temp_path.open("w", encoding="utf-8", newline="\n") as out:
        with basic_tmp.open(encoding="utf-8") as basic:
            for line in basic:
                out.write(line)
        aggregate_count = 0
        for doc in build_aggregate_documents(sales, stores):
            out.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")
            aggregate_count += 1
    if multilevel_path.exists() and not overwrite:
        temp_path.unlink(missing_ok=True)
        basic_tmp.unlink(missing_ok=True)
        raise FileExistsError(f"Refusing to overwrite existing artifact: {multilevel_path}")
    if basic_path.exists() and not overwrite:
        temp_path.unlink(missing_ok=True)
        basic_tmp.unlink(missing_ok=True)
        raise FileExistsError(f"Refusing to overwrite existing artifact: {basic_path}")
    if basic_path.exists() and overwrite:
        basic_path.unlink()
    if multilevel_path.exists() and overwrite:
        multilevel_path.unlink()
    basic_tmp.replace(basic_path)
    temp_path.replace(multilevel_path)
    return {"basic": individual_count, "multilevel": individual_count + aggregate_count,
            "individual": individual_count, "aggregates": aggregate_count,
            "basic_path": str(SETTINGS.path("basic_corpus").relative_to(ROOT)),
            "multilevel_path": str(multilevel_path.relative_to(ROOT))}
