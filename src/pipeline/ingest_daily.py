"""CLI entrypoint: scrape and append the latest trading day (FR-2).

Usage::

    python -m src.pipeline.ingest_daily

Used both manually and by the scheduler / GitHub Actions daily job.
"""
from __future__ import annotations

from src.config import seed_everything
from src.db.repository import count_rows
from src.db.schema import init_db
from src.ingestion.daily_scraper import ingest_daily


def main() -> int:
    seed_everything()
    init_db()

    summary = ingest_daily()

    print("=" * 60)
    print("Layer 2 daily ingest complete")
    print("-" * 60)
    print(f"  fetched  : {summary['fetched']}")
    print(f"  inserted : {summary['inserted']}")
    print(f"  rejected : {summary['rejected']}")
    print(f"  prices table total: {count_rows('prices')}")
    print("=" * 60)
    if summary["fetched"] == 0:
        print("NOTE: no data fetched (source unreachable or JS-rendered). "
              "System degrades to last cached data (NFR-2).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
