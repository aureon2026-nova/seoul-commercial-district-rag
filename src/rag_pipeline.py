from __future__ import annotations

import time

from src.answer_generator import GeminiAnswerer, classify_answerability
from src.retriever import Retriever


class RAGPipeline:
    def __init__(self, mode: str):
        self.mode = mode
        self.retriever = None if mode == "vanilla" else Retriever(mode)
        self.answerer = GeminiAnswerer()

    def ask(self, question: str):
        started = time.perf_counter()
        evidence = self.retriever.retrieve(question) if self.mode != "vanilla" else []
        answer = self.answerer.answer(question, evidence, baseline=self.mode == "vanilla")
        return {"mode": self.mode, "question": question, "answer": answer,
                "retrieved_document_ids": [x["id"] for x in evidence],
                "retrieved_document_types": [x["metadata"].get("doc_type") for x in evidence],
                "retrieved_scores": [x["score"] for x in evidence],
                "source_metadata": [x["metadata"] for x in evidence],
                "evidence_text": [x["text"] for x in evidence],
                "execution_time_seconds": time.perf_counter() - started,
                "answerability": classify_answerability(answer), "error_message": None}
