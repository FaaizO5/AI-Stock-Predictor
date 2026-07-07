"""Tests for the prediction-QA agent (src.pipeline.qa_predictions).

Verifies that the gate (a) passes a genuinely accurate, integrity-clean symbol,
(b) FAILs when the stored accuracy loop disagrees with reality, when forecasts are
NULL, or when direction is worse than chance, and (c) SKIPs without matured data.
"""
from __future__ import annotations

import numpy as np
from sqlalchemy import create_engine

from src.db.repository import insert_predictions, insert_prices
from src.db.schema import init_db
from src.pipeline.qa_predictions import run_qa
from src.signal.rules import derive_signal

SYM = "OGDC"


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def _dates(n: int) -> list[str]:
    return [f"2026-0{1 + (i // 28)}-{1 + (i % 28):02d}" for i in range(n)]


def _seed(engine, correct_flags, *, mismatch_stored=False, null_forecast=False,
         mismatch_pct=False, mismatch_signal=False):
    """Seed a price series + one prediction per day whose direction correctness
    follows ``correct_flags``. Stored fields mirror real generation/backfill
    (fractional ``predicted_pct``, ``derive_signal``-derived ``signal``, recomputed
    ``abs_error``/``correct_direction``) unless a ``mismatch_*`` flag corrupts one."""
    n = len(correct_flags) + 1
    dates = _dates(n)
    # Gentle ~1%/day alternating-up trend so each day has a clear direction.
    closes = [100.0]
    for i in range(1, n):
        step = 1.0 if i % 2 else 1.4          # always up, but varying magnitude
        closes.append(round(closes[-1] + step, 2))
    insert_prices([{"date": d, "close": c} for d, c in zip(dates, closes)],
                  symbol=SYM, engine=engine)

    records = []
    for i, want_correct in enumerate(correct_flags, start=1):
        prev, actual = closes[i - 1], closes[i]
        true_move = (actual - prev) / prev            # fraction, like generation
        pred_close = round(prev * (1 + (true_move if want_correct else -true_move)), 4)
        pred_pct = pred_close / prev - 1.0            # the generation invariant
        signal = derive_signal(pred_pct)

        stored_abs = abs(actual - pred_close)
        stored_correct = int(np.sign(actual - prev) == np.sign(pred_pct))
        if mismatch_stored:                    # corrupt the stored accuracy loop
            stored_correct = 1 - stored_correct
            stored_abs = stored_abs + 5.0
        if mismatch_pct:                       # corrupt predicted_pct vs predicted_close
            pred_pct = pred_pct + 0.5
        if mismatch_signal:                    # corrupt the Buy/Hold/Sell label
            signal = "Sell" if signal != "Sell" else "Buy"

        records.append({
            "symbol": SYM, "target_date": dates[i], "model_name": "lstm",
            "model_version": "v1",
            "predicted_close": None if null_forecast else pred_close,
            "predicted_pct": None if null_forecast else pred_pct,
            "signal": signal, "actual_close": actual,
            "abs_error": None if null_forecast else stored_abs,
            "correct_direction": None if null_forecast else stored_correct,
        })
    insert_predictions(records, engine=engine)


def _status(report, name):
    sr = next(s for s in report.symbols if s.symbol == SYM)
    return next(c.status for c in sr.checks if c.name == name)


def test_accurate_symbol_passes(tmp_path):
    engine = _temp_engine(tmp_path)
    # 8 correct / 4 wrong over 12 days -> 0.667 dir_acc, within the honest band.
    _seed(engine, [True] * 8 + [False] * 4)
    report = run_qa(symbol=SYM, engine=engine)

    assert _status(report, "abs_error_integrity") == "PASS"
    assert _status(report, "direction_integrity") == "PASS"
    assert _status(report, "pct_integrity") == "PASS"
    assert _status(report, "signal_integrity") == "PASS"
    assert _status(report, "directional_accuracy") == "PASS"
    assert _status(report, "mape") == "PASS"
    assert report.status != "FAIL"


def test_corrupted_accuracy_loop_fails(tmp_path):
    engine = _temp_engine(tmp_path)
    _seed(engine, [True] * 8 + [False] * 4, mismatch_stored=True)
    report = run_qa(symbol=SYM, engine=engine)

    assert _status(report, "abs_error_integrity") == "FAIL"
    assert _status(report, "direction_integrity") == "FAIL"
    assert report.status == "FAIL"


def test_pct_inconsistent_with_close_fails(tmp_path):
    engine = _temp_engine(tmp_path)
    # predicted_pct no longer equals predicted_close/prev_close - 1 -> generation bug.
    _seed(engine, [True] * 12, mismatch_pct=True)
    report = run_qa(symbol=SYM, engine=engine)
    assert _status(report, "pct_integrity") == "FAIL"
    assert report.status == "FAIL"


def test_signal_inconsistent_with_pct_fails(tmp_path):
    engine = _temp_engine(tmp_path)
    # Stored Buy/Hold/Sell label disagrees with derive_signal(predicted move).
    _seed(engine, [True] * 12, mismatch_signal=True)
    report = run_qa(symbol=SYM, engine=engine)
    assert _status(report, "signal_integrity") == "FAIL"
    assert report.status == "FAIL"


def test_flat_day_is_not_a_direction_mismatch(tmp_path):
    engine = _temp_engine(tmp_path)
    # A zero-move day: actual close equals the previous close to float32 precision.
    # Generation calls a flat day "up"; the QA recompute must not flip it to "down"
    # on sub-cent rounding noise and report a false integrity FAIL.
    insert_prices([{"date": "2026-03-02", "close": 590.04},
                   {"date": "2026-03-03", "close": 590.0399780273438}],  # == 590.04 in float32
                  symbol=SYM, engine=engine)
    insert_predictions([{
        "symbol": SYM, "target_date": "2026-03-03", "model_name": "arima",
        "model_version": "v1", "predicted_close": 590.4, "predicted_pct": 0.0006,
        "signal": "Hold", "actual_close": 590.0399780273438,
        "abs_error": abs(590.0399780273438 - 590.4),
        "correct_direction": 1,   # generation's flat-as-up
    }], engine=engine)
    report = run_qa(symbol=SYM, engine=engine)
    assert _status(report, "direction_integrity") == "PASS"


def test_null_forecasts_fail(tmp_path):
    engine = _temp_engine(tmp_path)
    _seed(engine, [True] * 12, null_forecast=True)
    report = run_qa(symbol=SYM, engine=engine)
    assert _status(report, "null_forecasts") == "FAIL"
    assert report.status == "FAIL"


def test_worse_than_chance_direction_fails(tmp_path):
    engine = _temp_engine(tmp_path)
    # 3 correct / 9 wrong -> 0.25 dir_acc, below the chance floor.
    _seed(engine, [True] * 3 + [False] * 9)
    report = run_qa(symbol=SYM, engine=engine)
    assert _status(report, "directional_accuracy") == "FAIL"
    assert report.status == "FAIL"


def test_no_matured_predictions_skips(tmp_path):
    engine = _temp_engine(tmp_path)
    insert_prices([{"date": "2026-06-10", "close": 100.0}], symbol=SYM, engine=engine)
    insert_predictions([{  # future forecast, no actual yet (101/100 - 1 = +1%)
        "symbol": SYM, "target_date": "2026-06-30", "model_name": "lstm",
        "model_version": "v1", "predicted_close": 101.0, "predicted_pct": 0.01,
        "signal": "Buy", "actual_close": None, "abs_error": None,
        "correct_direction": None,
    }], engine=engine)
    report = run_qa(symbol=SYM, engine=engine)
    sr = next(s for s in report.symbols if s.symbol == SYM)
    assert sr.status in ("SKIP", "PASS")     # nothing matured -> not judged
    assert report.status != "FAIL"
