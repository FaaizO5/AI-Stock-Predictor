"""CLI entrypoint: load every symbol's Layer 1 bulk CSV into the database (P1 DoD).

Usage::

    python -m src.pipeline.load_bulk            # load the whole universe
    python -m src.pipeline.load_bulk OGDC       # load a single symbol

Each CSV passes through the validation guard; bad rows land in validation_rejects.
"""
from __future__ import annotations

import sys

from src.config import seed_everything
from src.db.repository import count_rows
from src.db.schema import init_db
from src.ingestion.bulk_loader import load_all, load_bulk


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    seed_everything()
    init_db()

    print("=" * 60)
    print("Layer 1 bulk load")
    print("-" * 60)
    if argv:
        symbol = argv[0]
        rep = load_bulk(symbol)
        print(f"  {symbol:<7} read={rep.rows_read} ok={rep.rows_ok} "
              f"rejected={rep.rows_rejected} inserted={rep.rows_inserted}")
    else:
        reports = load_all()
        for sym, rep in reports.items():
            print(f"  {sym:<7} read={rep.rows_read} ok={rep.rows_ok} "
                  f"rejected={rep.rows_rejected} inserted={rep.rows_inserted}")
        print("-" * 60)
        print(f"  symbols loaded          : {len(reports)}")
    print(f"  prices table total      : {count_rows('prices')}")
    print(f"  validation_rejects total: {count_rows('validation_rejects')}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
