#!/usr/bin/env python3
"""Run the three approved retrieval-only checks against the Multilevel v2 index."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retriever import Retriever, classify_query_intent
from src.answer_generator import GeminiAnswerer
from src.usage import FreeTierQuotaExceeded, usage_context


QUESTIONS = [
    "공덕동 2025년 4분기 한식 매출은 얼마야?",
    "대흥동 2025년 4분기 점포 수는 얼마야?",
    "공덕동과 대흥동의 2025년 4분기 매출을 비교해줘.",
]
OUTPUT_PATH = ROOT / "data/results/multilevel_v2_retrieval_tests.jsonl"
GENERATED_OUTPUT_PATH = ROOT / "data/results/multilevel_v2_generated_answers.jsonl"


def _measure(text: str, key: str) -> int | None:
    match = re.search(rf"{re.escape(key)}=(-?\d+)", text)
    return int(match.group(1)) if match else None


def _evaluate(question: str, intent: dict, matches: list[dict]) -> dict:
    regions = intent["region_codes"]
    industries = intent["industry_codes"]
    quarters = intent["quarter_codes"]
    metric = intent["metric"]
    retrieved_ids = [m["id"] for m in matches]
    result = {
        "intent": intent["intent"],
        "status": "insufficient_evidence",
        "answer": None,
        "calculation": None,
        "supporting_document_ids": [],
        "retrieved_document_ids": retrieved_ids,
        "candidate_count": len(matches),
        "reason": None,
    }

    if intent["intent"] == "single_statistic":
        if len(regions) != 1 or len(industries) != 1 or len(quarters) != 1 or not metric:
            result["reason"] = "정확한 행 단위 조회에 필요한 지역·업종·분기·지표 중 하나가 지정되지 않았습니다."
            return result
        exact = [m for m in matches if
                 m["metadata"].get("region_code") == regions[0]
                 and m["metadata"].get("industry_code") == industries[0]
                 and m["metadata"].get("quarter_code") == quarters[0]
                 and m["metadata"].get("doc_type") in {"sales_row", "stores_row"}]
        by_source_key = {m["metadata"].get("source_key"): m for m in exact}
        if len(by_source_key) != 1:
            result["reason"] = "동일 복합키의 고유 원본행을 하나로 확인하지 못했습니다."
            return result
        doc = next(iter(by_source_key.values()))
        value = _measure(doc["text"], metric)
        if value is None:
            result["reason"] = f"근거 문서에서 지표 {metric}을 확인할 수 없습니다."
            return result
        result.update({
            "status": "answered",
            "answer": value,
            "calculation": {"method": "원본 복합키 행의 직접 조회", "metric": metric, "value": value},
            "supporting_document_ids": [doc["id"]],
            "supporting_documents": [doc],
            "reason": None,
        })
        return result

    if intent["intent"] == "total_aggregation":
        unique_keys = {m["metadata"].get("source_key") for m in matches}
        result["candidate_unique_source_keys"] = len(unique_keys)
        result["reason"] = (
            "v2 corpus에는 행정동 전체 점포 합계 문서가 없습니다. 검색된 행은 업종별 분기 스냅샷이며, "
            "기존 aggregation 로직은 업종별 시계열·순위와 정확키 매칭 자료만 생성합니다. "
            "미관측 업종 조합을 0으로 보정하거나 일부 업종행만 합산할 근거가 없어 총계를 계산하지 않았습니다."
        )
        return result

    if intent["intent"] == "regional_comparison":
        if len(regions) != 2 or len(quarters) != 1 or not metric:
            result["reason"] = "같은 분기의 두 지역과 비교 지표를 확인할 수 없습니다."
            return result
        if len(industries) != 1:
            result["reason"] = (
                "지역 총매출 집계 문서는 없고 질문에 업종이 지정되지 않았습니다. "
                "서로 다른 업종 행을 비교하거나 업종별 매출을 임의 합산하지 않았습니다. 비교할 업종을 지정해 주세요."
            )
            return result
        expected = {"region_code": set(regions), "industry_code": industries[0], "quarter_code": quarters[0]}
        exact = [m for m in matches if
                 m["metadata"].get("region_code") in expected["region_code"]
                 and m["metadata"].get("industry_code") == expected["industry_code"]
                 and m["metadata"].get("quarter_code") == expected["quarter_code"]]
        by_region: dict[str, dict] = {}
        for doc in exact:
            region = doc["metadata"]["region_code"]
            if region in by_region:
                result["reason"] = f"지역 코드 {region}에서 같은 조건의 중복행을 확인했습니다."
                return result
            by_region[region] = doc
        if set(by_region) != set(regions):
            result["reason"] = "같은 분기·업종의 두 지역 원본행이 모두 검색되지 않았습니다."
            return result
        values = {region: _measure(doc["text"], metric) for region, doc in by_region.items()}
        if any(value is None for value in values.values()):
            result["reason"] = f"두 근거행에서 지표 {metric}을 모두 확인할 수 없습니다."
            return result
        left, right = regions
        difference = values[right] - values[left]
        result.update({
            "status": "answered",
            "answer": {left: values[left], right: values[right], "difference_second_minus_first": difference},
            "calculation": {
                "metric": metric,
                "quarter_code": quarters[0],
                "industry_code": industries[0],
                "region_order": regions,
                "formula": "second_region_value - first_region_value",
                "operands": values,
                "difference": difference,
            },
            "supporting_document_ids": [by_region[left]["id"], by_region[right]["id"]],
            "supporting_documents": [by_region[left], by_region[right]],
            "reason": None,
        })
        return result

    result["reason"] = "지원하지 않는 query intent입니다."
    return result


def _generation_evidence(assessment: dict) -> list[dict]:
    """Build a compact, audited context only from rows accepted by _evaluate."""
    evidence = []
    calc = assessment.get("calculation") or {}
    for doc in assessment.get("supporting_documents", []):
        meta = doc["metadata"]
        metric = calc.get("metric")
        value = _measure(doc["text"], metric) if metric else None
        if value is None:
            continue
        evidence.append({
            "id": doc["id"],
            "text": (
                "검증 유형: 원본행에서 직접 조회한 통계(계산값 아님). "
                f"지역={meta.get('region_name')}({meta.get('region_code')}), "
                f"업종={meta.get('industry_name')}({meta.get('industry_code')}), "
                f"기준분기={meta.get('quarter_code')}, 지표={metric}, 값={value}. "
                f"원본 근거 문서 ID={doc['id']}. 원문: {doc['text']}"
            ),
        })
    calculation = assessment.get("calculation") or {}
    if evidence and calculation.get("formula"):
        operands = calculation.get("operands", {})
        source_ids = assessment.get("supporting_document_ids", [])
        evidence[0]["text"] += (
            "\n검증된 계산 결과(직접 관측값과 구분): "
            f"계산식={calculation['formula']}, 지역별 원값={json.dumps(operands, ensure_ascii=False)}, "
            f"계산된 차이={calculation.get('difference')}. "
            f"이 계산은 아래 원본 문서 ID들만 사용: {', '.join(source_ids)}."
        )
    return evidence


def main() -> None:
    retriever = Retriever("multilevel_v2")
    answerer = None
    for question in QUESTIONS:
        intent = classify_query_intent(question)
        top_k = 5 if intent["intent"] == "single_statistic" else 1000
        matches = retriever.retrieve(question, top_k=top_k)
        assessment = _evaluate(question, intent, matches)
        generated_answer = None
        generation_error = None
        generation_evidence = _generation_evidence(assessment) if assessment["status"] == "answered" else []
        if generation_evidence:
            try:
                if answerer is None:
                    answerer = GeminiAnswerer()
                with usage_context(f"multilevel-v2-answer:{intent['intent']}:{question}"):
                    generated_answer = answerer.answer(question, generation_evidence)
            except FreeTierQuotaExceeded as exc:
                generation_error = str(exc)
            except Exception as exc:
                generation_error = f"{type(exc).__name__} (details omitted)"
        elif assessment["status"] == "insufficient_evidence":
            generated_answer = "근거가 충분하지 않아 답변을 유보합니다. " + (assessment.get("reason") or "")
        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "index": retriever.index_name,
            "namespace": "__default__",
            "question": question,
            "top_k": top_k,
            "intent_details": intent,
            **assessment,
            "results": matches,
            "metadata_preserved": all(
                bool(m["metadata"].get("doc_type"))
                and bool(m["metadata"].get("source_file"))
                and bool(m["metadata"].get("source_key"))
                for m in matches
            ),
        }
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        answer_result = {
            "timestamp_utc": result["timestamp_utc"],
            "index": retriever.index_name,
            "question": question,
            "intent": assessment["intent"],
            "status": assessment["status"],
            "answer": generated_answer,
            "answer_type": "directly_retrieved_statistic" if assessment["intent"] == "single_statistic" and assessment["status"] == "answered" else "insufficient_evidence",
            "calculation": assessment["calculation"],
            "supporting_document_ids": assessment["supporting_document_ids"],
            "evidence": generation_evidence,
            "insufficient_evidence_reason": assessment["reason"] if assessment["status"] == "insufficient_evidence" else None,
            "generation_error": generation_error,
        }
        GENERATED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with GENERATED_OUTPUT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(answer_result, ensure_ascii=False) + "\n")
        print(json.dumps({
            "index": result["index"],
            "namespace": result["namespace"],
            "question": question,
            "intent": result["intent"],
            "status": result["status"],
            "answer": result["answer"],
            "calculation": result["calculation"],
            "supporting_document_ids": result["supporting_document_ids"],
            "candidate_count": result["candidate_count"],
            "reason": result["reason"],
            "generated_answer": generated_answer,
            "generation_error": generation_error,
            "answer_result_jsonl": str(GENERATED_OUTPUT_PATH.relative_to(ROOT)).replace("\\", "/"),
            "metadata_preserved": result["metadata_preserved"],
            "retrieved_document_ids": result["retrieved_document_ids"],
            "full_results_jsonl": str(OUTPUT_PATH.relative_to(ROOT)).replace("\\", "/"),
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
