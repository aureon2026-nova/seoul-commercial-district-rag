from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone

import pandas as pd

from src.answer_generator import GeminiAnswerer, classify_answerability
from src.config import ROOT, SETTINGS
from src.rag_pipeline import RAGPipeline
from src.usage import FreeTierQuotaExceeded, usage_context


def run_experiments():
    questions = pd.read_csv(ROOT / "data/processed/experiment_questions.csv", dtype=str, keep_default_na=False)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out_dir = SETTINGS.path("run_dir") / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    output = out_dir / "answers.jsonl"
    pipelines = {}
    modes = {"A": "vanilla", "B": "basic", "C": "multilevel"}
    stopped = False
    with output.open("w", encoding="utf-8") as f:
        for _, row in questions.iterrows():
            for group, mode in modes.items():
                question = row["question"]
                with usage_context(f"{run_id}:{row['question_id']}:{group}"):
                    try:
                        if group not in pipelines:
                            pipelines[group] = GeminiAnswerer() if group == "A" else RAGPipeline(mode)
                        pipeline = pipelines[group]
                        started = time.perf_counter()
                        if group == "A":
                            answer = pipeline.answer(question, baseline=True)
                            result = {"mode": "vanilla", "question": question, "answer": answer,
                                      "retrieved_document_ids": [], "retrieved_document_types": [],
                                      "retrieved_scores": [], "source_metadata": [], "evidence_text": [],
                                      "execution_time_seconds": time.perf_counter() - started,
                                      "answerability": classify_answerability(answer), "error_message": None}
                        else:
                            result = pipeline.ask(question)
                        result.update({"run_id": run_id, "question_id": row["question_id"],
                                       "experiment_group": group, "question_type": row.get("question_type", ""),
                                       "expected_answerability": row.get("answerability", "")})
                    except FreeTierQuotaExceeded as exc:
                        result = {"run_id": run_id, "question_id": row["question_id"], "question": question,
                                  "experiment_group": group, "answer": None, "error_message": str(exc),
                                  "answerability": "quota_stopped",
                                  "expected_answerability": row.get("answerability", "")}
                        stopped = True
                    except Exception as exc:
                        result = {"run_id": run_id, "question_id": row["question_id"], "question": question,
                                  "experiment_group": group, "answer": None,
                                  "error_message": f"{type(exc).__name__} (details intentionally omitted from logs)",
                                  "answerability": "error", "expected_answerability": row.get("answerability", "")}
                        stopped = True
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                if stopped:
                    break
            if stopped:
                break
    with output.open(encoding="utf-8") as f:
        completed = sum(1 for _ in f)
    return {"run_id": run_id, "output": str(output.relative_to(ROOT)),
            "quota_stopped": stopped, "completed_question_mode_rows": completed}
