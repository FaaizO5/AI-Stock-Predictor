"""Multi-stock (symbol dimension) tests — isolation + market overview."""
from __future__ import annotations

from sqlalchemy import create_engine

from src.config import index_symbol
from src.db.repository import (
    insert_prices,
    read_market_overview,
    read_prices,
    read_symbols,
    recent_close,
)
from src.db.schema import init_db


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def test_universe_seeded_on_init(tmp_path):
    engine = _temp_engine(tmp_path)
    syms = read_symbols(engine=engine)
    # Index + 12 pilot stocks from config.
    assert index_symbol() in syms["symbol"].values
    assert (syms["is_index"] == 1).sum() == 1
    assert len(syms) >= 13


def test_prices_are_isolated_per_symbol(tmp_path):
    engine = _temp_engine(tmp_path)
    insert_prices([{"date": "2026-06-10", "close": 100.0}], symbol="OGDC", engine=engine)
    insert_prices([{"date": "2026-06-10", "close": 500.0},
                   {"date": "2026-06-11", "close": 510.0}], symbol="HBL", engine=engine)

    assert len(read_prices("OGDC", engine)) == 1
    assert len(read_prices("HBL", engine)) == 2
    assert recent_close("OGDC", engine) == 100.0
    assert recent_close("HBL", engine) == 510.0


def test_same_date_different_symbols_coexist(tmp_path):
    # The (symbol, date) unique key must allow the same date across symbols.
    engine = _temp_engine(tmp_path)
    n1 = insert_prices([{"date": "2026-06-10", "close": 100.0}], symbol="OGDC", engine=engine)
    n2 = insert_prices([{"date": "2026-06-10", "close": 500.0}], symbol="HBL", engine=engine)
    assert n1 == 1 and n2 == 1


def test_market_overview_lists_symbols(tmp_path):
    engine = _temp_engine(tmp_path)
    insert_prices([{"date": "2026-06-10", "close": 123.0}], symbol="OGDC", engine=engine)
    ov = read_market_overview(engine=engine)
    assert not ov.empty
    ogdc = ov[ov["symbol"] == "OGDC"].iloc[0]
    assert ogdc["last_close"] == 123.0
    # The index row is present and flagged.
    assert (ov["is_index"] == 1).sum() == 1
