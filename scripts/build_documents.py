import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.document_builder import build_documents

parser = argparse.ArgumentParser(description="Build local RAG corpora from existing original ZIP files.")
parser.add_argument("--force", action="store_true", help="Overwrite only the generated corpus files.")
args = parser.parse_args()
print(build_documents(overwrite=args.force))
