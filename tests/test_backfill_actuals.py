"""Tests for the actuals backfill (src.pipeline.backfill_actuals).

The critical case is multi-symbol: a prediction's actual_close and realized
direction must come from the SAME symbol's price row, never another symbol's
price on the same date. Two symbols share dates here but move in opposite
directions, so a cross-symbol join would flip both the matched close and the
realized direction.
"""
from __future__ import annotations

from sqlalchemy import create_engine

from src.db.repository import insert_predictions, insert_prices, read_predictions
from src.db.schema import init_db
from src.pipeline.backfill_actuals import backfill_actuals


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def _pred(symbol, target_date, predicted_close, predicted_pct):
    return {
        "symbol": symbol, "target_date": target_date, "model_name": "lstm",
        "model_version": "v1", "predicted_close": predicted_close,
        "predicted_pct": predicted_pct, "signal": "Buy",
        "actual_close": None, "abs_error": None, "correct_direction": None,
    }


def test_backfill_uses_same_symbol_prices(tmp_path):
    engine = _temp_engine(tmp_path)
    d1, d2 = "2026-01-01", "2026-01-02"

    # FFC rises (100 -> 110); OGDC falls (100 -> 90) on the SAME dates.
    insert_prices([{"date": d1, "close": 100.0}, {"date": d2, "close": 110.0}],
                  symbol="FFC", engine=engine)
    insert_prices([{"date": d1, "close": 100.0}, {"date": d2, "close": 90.0}],
                  symbol="OGDC", engine=engine)

    # FFC predicted up, OGDC predicted down — each correct against its own series.
    insert_predictions([
        _pred("FFC", d2, predicted_close=109.0, predicted_pct=9.0),
        _pred("OGDC", d2, predicted_close=91.0, predicted_pct=-9.0),
    ], engine=engine)

    updated = backfill_actuals(engine=engine)
    assert updated == 2

    ffc = read_predictions(symbol="FFC", engine=engine).iloc[0]
    ogdc = read_predictions(symbol="OGDC", engine=engine).iloc[0]

    # Each actual_close must match the symbol's own close on the target date.
    assert ffc["actual_close"] == 110.0
    assert ogdc["actual_close"] == 90.0

    # abs_error is recomputed against the same-symbol close.
    assert ffc["abs_error"] == abs(110.0 - 109.0)
    assert ogdc["abs_error"] == abs(90.0 - 91.0)

    # Realized direction uses the same symbol's prior close (100 -> up / down),
    # so both predictions are scored correct. A cross-symbol join would flip these.
    assert ffc["correct_direction"] == 1
    assert ogdc["correct_direction"] == 1


def test_backfill_skips_unmatured_predictions(tmp_path):
    engine = _temp_engine(tmp_path)
    insert_prices([{"date": "2026-01-01", "close": 100.0}], symbol="FFC", engine=engine)
    # target_date has no price row yet -> nothing to backfill.
    insert_predictions([_pred("FFC", "2026-01-02", 101.0, 1.0)], engine=engine)

    assert backfill_actuals(engine=engine) == 0
    assert read_predictions(symbol="FFC", engine=engine).iloc[0]["actual_close"] is None
