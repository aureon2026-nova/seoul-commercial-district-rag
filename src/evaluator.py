from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.config import ROOT


def _numbers(text):
    return {match.replace(",", "") for match in re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")}


def evaluate_run(answer_file: Path):
    answers = [json.loads(line) for line in answer_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    gt = pd.read_csv(ROOT / "data/processed/experiment_ground_truth.csv", dtype=str, keep_default_na=False)
    questions = pd.read_csv(ROOT / "data/processed/experiment_questions.csv", dtype=str, keep_default_na=False)
    gmap = gt.set_index("question_id").to_dict(orient="index")
    qmap = questions.set_index("question_id").to_dict(orient="index")
    rows = []
    for item in answers:
        qid = item.get("question_id")
        expected = gmap.get(qid, {}).get("expected_answer", "")
        answer = item.get("answer") or ""
        expected_nums, answer_nums = _numbers(expected), _numbers(answer)
        answerability = qmap.get(qid, {}).get("answerability", "")
        abstained = any(s in answer for s in ("확인할 수 없", "알 수 없", "근거가 부족", "근거가 없",
                                               "답변을 유보", "자료가 없", "판단하기 어렵", "추정할 수 없"))
        cited_ids = re.findall(r"\[출처:\s*([^\]]+)\]", answer)
        retrieved_ids = item.get("retrieved_document_ids", [])
        rows.append({"run_id": item.get("run_id"), "question_id": qid,
                     "experiment_group": item.get("experiment_group"), "question": item.get("question"),
                     "expected_answer": expected, "answer": answer,
                     "expected_numeric_tokens": json.dumps(sorted(expected_nums), ensure_ascii=False),
                     "answer_numeric_tokens": json.dumps(sorted(answer_nums), ensure_ascii=False),
                     "expected_numbers_all_present": bool(expected_nums) and expected_nums.issubset(answer_nums),
                     "abstention_expected": answerability == "unanswerable",
                     "abstention_detected_heuristic": abstained,
                     "citation_count": len(cited_ids),
                     "citations_supported_by_retrieval": (all(doc_id in retrieved_ids for doc_id in cited_ids)
                                                           if cited_ids else None),
                     "retrieved_document_count": len(retrieved_ids),
                     "retrieved_document_ids": json.dumps(retrieved_ids, ensure_ascii=False),
                     "source_metadata": json.dumps(item.get("source_metadata", []), ensure_ascii=False),
                     "error_message": item.get("error_message"), "manual_review_required": True})
    return pd.DataFrame(rows)
