import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vector_uploader import upload_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-day vector embedding and Pinecone uploader")
    parser.add_argument("--dry-run", action="store_true",
                        help="Simulate adaptive batching and request pacing without external API or Pinecone calls")
    parser.add_argument("--daily-cap", type=int, default=None,
                        help="Override daily request cap (default from settings: 900)")
    parser.add_argument("--interval", type=float, default=None,
                        help="Override request interval in seconds (default from settings: 62.0)")
    args = parser.parse_args()

    result = upload_all(dry_run=args.dry_run, daily_cap=args.daily_cap, interval=args.interval)
    print("\nIngestion execution summary:")
    for k, v in result.items():
        if k != "day_by_day_schedule":
            print(f"  {k}: {v}")
