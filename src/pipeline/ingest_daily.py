"""CLI entrypoint: scrape and append the latest trading day (FR-2).

Usage::

    python -m src.pipeline.ingest_daily

Used both manually and by the scheduler / GitHub Actions daily job.
"""
from __future__ import annotations

from src.config import seed_everything
from src.db.repository import count_rows
from src.db.schema import init_db
from src.ingestion.daily_scraper import ingest_all_daily


def main() -> int:
    seed_everything()
    init_db()

    summaries = ingest_all_daily()

    print("=" * 60)
    print("Layer 2 daily ingest (all symbols)")
    print("-" * 60)
    total_in = 0
    for s in summaries:
        total_in += s["inserted"]
        print(f"  {s['symbol']:<7} fetched={s['fetched']} inserted={s['inserted']} "
              f"rejected={s['rejected']}")
    print("-" * 60)
    print(f"  total inserted    : {total_in}")
    print(f"  prices table total: {count_rows('prices')}")
    print("=" * 60)
    if total_in == 0:
        print("NOTE: nothing fetched (source unreachable or JS-rendered). "
              "System degrades to last cached data (NFR-2).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
