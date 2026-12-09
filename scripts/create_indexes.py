import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pinecone_manager import ensure_indexes, index_names

_, created = ensure_indexes()
for mode, name in index_names().items():
    print(f"{mode}: {name} ({'created' if name in created else 'exists'})")
print("No indexes were deleted or recreated.")
