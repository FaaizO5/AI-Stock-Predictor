"""CLI: backfill REAL per-symbol history from the PSX DataPortal EOD endpoint.

This is the real-data counterpart to ``load_bulk`` (which loads local CSVs). It
pulls genuine daily close+volume history for every universe symbol straight from
``dps.psx.com.pk`` through the validation guard.

Usage::

    python -m src.pipeline.load_history            # whole universe
    python -m src.pipeline.load_history OGDC       # one symbol
"""
from __future__ import annotations

import sys

from src.config import seed_everything
from src.db.repository import count_rows
from src.db.schema import init_db
from src.ingestion.eod_loader import load_all_history, load_symbol_history


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    seed_everything()
    init_db()

    print("=" * 60)
    print("REAL PSX EOD backfill")
    print("-" * 60)
    if argv:
        sym = argv[0]
        rep = load_symbol_history(sym)
        print(f"  {sym:<7} read={rep.rows_read} ok={rep.rows_ok} "
              f"rejected={rep.rows_rejected} inserted={rep.rows_inserted}")
    else:
        for sym, rep in load_all_history().items():
            flag = "" if rep.rows_read else "  <- no data (check ticker)"
            print(f"  {sym:<7} read={rep.rows_read} ok={rep.rows_ok} "
                  f"rejected={rep.rows_rejected} inserted={rep.rows_inserted}{flag}")
    print("-" * 60)
    print(f"  prices table total      : {count_rows('prices')}")
    print(f"  validation_rejects total: {count_rows('validation_rejects')}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
