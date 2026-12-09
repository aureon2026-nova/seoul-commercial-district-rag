import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SETTINGS
from src.rag_pipeline import RAGPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["vanilla", "basic", "multilevel"], required=True)
parser.add_argument("--question", required=True)
args = parser.parse_args()
try:
    pipeline = RAGPipeline(args.mode)
    result = pipeline.ask(args.question)
except Exception as exc:
    result = {"mode": args.mode, "question": args.question, "answer": None,
              "retrieved_document_ids": [], "retrieved_document_types": [], "retrieved_scores": [],
              "source_metadata": [], "execution_time_seconds": None,
              "answerability": "error", "error_message": f"{type(exc).__name__} (details omitted)"}
result["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
path = SETTINGS.path("run_dir") / "single_queries.jsonl"
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("a", encoding="utf-8") as f:
    f.write(json.dumps(result, ensure_ascii=False) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
