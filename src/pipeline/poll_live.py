"""CLI entrypoint: poll the live KSE-100 value once and store it (FR-3).

Used by the scheduler's 60-second job and by the cloud GitHub Actions live job.

Usage::

    python -m src.pipeline.poll_live
"""
from __future__ import annotations

from src.config import seed_everything
from src.db.schema import init_db
from src.ingestion.live_scraper import poll_all


def main() -> int:
    seed_everything()
    init_db()
    summaries = poll_all()
    stored = sum(s["stored"] for s in summaries)
    if stored:
        print(f"live quotes stored for {stored}/{len(summaries)} symbols")
    else:
        print("no live quotes stored (market closed / source unreachable) — "
              "dashboard uses last cached values (NFR-2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
