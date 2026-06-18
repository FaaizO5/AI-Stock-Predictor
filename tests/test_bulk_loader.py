"""End-to-end test for the Layer 1 bulk loader through a temp database (FR-1, FR-13).

Confirms that clean rows land in ``prices`` and that the yfinance-style 0.0000 row
is rejected into ``validation_rejects`` rather than stored.
"""
from __future__ import annotations

from sqlalchemy import create_engine, text

from src.db.repository import count_rows
from src.db.schema import init_db
from src.ingestion.bulk_loader import load_bulk

CSV = """\"Date\",\"Price\",\"Open\",\"High\",\"Low\",\"Vol.\",\"Change %\"
06/12/2026,\"54,922.53\",\"54,123.98\",\"55,119.71\",\"54,085.30\",120.02M,2.02%
06/11/2026,\"53,834.51\",\"52,593.87\",\"53,909.26\",\"52,478.00\",130.23M,1.77%
06/10/2026,\"0.0000\",\"0.0000\",\"0.0000\",\"0.0000\",0,0.00%
06/09/2026,\"51,895.13\",\"52,136.57\",\"52,201.87\",\"51,595.56\",203.11M,-0.61%
"""


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def test_bulk_load_inserts_clean_and_rejects_bad(tmp_path):
    csv_path = tmp_path / "investing_kse100.csv"
    csv_path.write_text(CSV, encoding="utf-8")
    engine = _temp_engine(tmp_path)

    report = load_bulk("TEST", csv_path, engine=engine)

    assert report.rows_read == 4
    assert report.rows_ok == 3          # one 0.0000 row rejected
    assert report.rows_rejected == 1
    assert report.rows_inserted == 3

    assert count_rows("prices", engine) == 3
    assert count_rows("validation_rejects", engine) == 1

    # No zero/negative close ever made it into prices.
    with engine.connect() as conn:
        bad = conn.execute(text("SELECT COUNT(*) FROM prices WHERE close <= 0")).scalar_one()
    assert bad == 0


def test_bulk_load_is_idempotent(tmp_path):
    csv_path = tmp_path / "investing_kse100.csv"
    csv_path.write_text(CSV, encoding="utf-8")
    engine = _temp_engine(tmp_path)

    first = load_bulk("TEST", csv_path, engine=engine)
    second = load_bulk("TEST", csv_path, engine=engine)

    assert first.rows_inserted == 3
    assert second.rows_inserted == 0      # duplicate dates ignored on re-run
    assert count_rows("prices", engine) == 3
