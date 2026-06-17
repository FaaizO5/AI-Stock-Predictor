"""CLI entrypoint: load the Layer 1 bulk CSV into the database (Phase 0 DoD).

Usage::

    python -m src.pipeline.load_bulk [path/to/investing_kse100.csv]

One command takes the Investing.com export, runs it through the validation guard,
and lands clean rows in SQLite. Bad rows are logged to ``validation_rejects``.
"""
from __future__ import annotations

import sys

from src.config import seed_everything
from src.db.repository import count_rows
from src.db.schema import init_db
from src.ingestion.bulk_loader import load_bulk


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    csv_path = argv[0] if argv else None

    seed_everything()
    init_db()

    report = load_bulk(csv_path)

    print("=" * 60)
    print("Layer 1 bulk load complete")
    print("-" * 60)
    print(f"  rows read     : {report.rows_read}")
    print(f"  valid rows    : {report.rows_ok}")
    print(f"  rejected rows : {report.rows_rejected}")
    print(f"  newly inserted: {report.rows_inserted}")
    print("-" * 60)
    print(f"  prices table total      : {count_rows('prices')}")
    print(f"  validation_rejects total: {count_rows('validation_rejects')}")
    print("=" * 60)
    if report.rows_rejected:
        print("NOTE: rejected rows were logged and skipped (not stored as data).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
