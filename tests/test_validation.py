"""Tests for the ingest validation guard (FR-13, R-9).

The guard is the single most important safety mechanism: it must reject the exact
failure mode that motivated the whole data redesign (yfinance 0.0000) plus other
anomalies, while accepting legitimate rows.
"""
from __future__ import annotations

import pytest

from src.ingestion.validation import (
    parse_date,
    parse_number,
    validate_batch,
    validate_price_row,
)

GOOD = {
    "date": "06/12/2026", "open": "54,123.98", "high": "55,119.71",
    "low": "54,085.30", "close": "54,922.53", "volume": "120.02M", "source": "test",
}


def test_parse_number_handles_separators_and_suffixes():
    assert parse_number("172,400.50") == pytest.approx(172400.50)
    assert parse_number("125.5M") == pytest.approx(125_500_000)
    assert parse_number("2.3B") == pytest.approx(2_300_000_000)
    assert parse_number("1.25%") == pytest.approx(1.25)
    assert parse_number(None) is None
    assert parse_number("N/A") is None
    assert parse_number("abc") is None


def test_parse_date_normalizes_formats():
    assert parse_date("06/12/2026") == "2026-06-12"
    assert parse_date("2026-06-12") == "2026-06-12"
    assert parse_date('"06/12/2026"') == "2026-06-12"
    assert parse_date("garbage") is None


def test_accepts_clean_row():
    clean, reason = validate_price_row(GOOD)
    assert reason is None
    assert clean is not None
    assert clean.close == pytest.approx(54922.53)
    assert clean.date == "2026-06-12"


def test_rejects_zero_close_the_yfinance_failure_mode():
    bad = {**GOOD, "close": "0.0000"}
    clean, reason = validate_price_row(bad)
    assert clean is None
    assert "non-positive" in reason


def test_rejects_null_and_negative():
    assert validate_price_row({**GOOD, "close": None})[0] is None
    assert validate_price_row({**GOOD, "close": "-5"})[0] is None


def test_rejects_out_of_band():
    # Way above the plausibility ceiling.
    clean, reason = validate_price_row({**GOOD, "close": "9999999"})
    assert clean is None
    assert "band" in reason


def test_rejects_implausible_daily_move():
    # Previous close 50,000 -> a jump to 90,000 is +80%, beyond max_daily_move.
    clean, reason = validate_price_row({**GOOD, "close": "90,000"}, prev_close=50000.0)
    assert clean is None
    assert "move" in reason


def test_rejects_inconsistent_ohlc():
    bad = {**GOOD, "high": "100", "low": "200", "close": "150", "open": "150"}
    clean, reason = validate_price_row(bad)
    assert clean is None


def test_batch_detects_duplicate_dates():
    rows = [GOOD, {**GOOD}]  # same date twice
    result = validate_batch(rows)
    assert result.n_ok == 1
    assert result.n_rejected == 1
    assert "duplicate" in result.rejects[0]["reason"]


def test_batch_mixes_good_and_bad():
    rows = [
        GOOD,
        {**GOOD, "date": "06/13/2026", "close": "0.0000"},      # rejected: zero
        {**GOOD, "date": "06/16/2026", "close": "55,100.00"},   # ok
    ]
    result = validate_batch(rows)
    assert result.n_ok == 2
    assert result.n_rejected == 1
