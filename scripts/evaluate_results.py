import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT
from src.evaluator import evaluate_run

parser = argparse.ArgumentParser()
parser.add_argument("answer_file", type=Path)
args = parser.parse_args()
source = args.answer_file if args.answer_file.is_absolute() else ROOT / args.answer_file
frame = evaluate_run(source)
output = source.parent / "evaluation.csv"
frame.to_csv(output, index=False, encoding="utf-8-sig")
print(f"Saved {len(frame)} rows to {output}")
print(frame.groupby("experiment_group", dropna=False)[["expected_numbers_all_present", "abstention_detected_heuristic"]].mean())
