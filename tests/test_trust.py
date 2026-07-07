"""Tests for trust classification + confidence band (src.evaluation.trust) and the
sector column plumbing (schema migration + repository)."""
from __future__ import annotations

from sqlalchemy import create_engine

from src.db.repository import (
    insert_predictions,
    insert_prices,
    read_market_overview,
    read_matured_predictions,
    read_symbols,
    read_watchlist,
    set_watchlist,
    upsert_sectors,
)
from src.db.schema import init_db
from src.evaluation.trust import forecast_band, resolve_band, trust_level


def _engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


# --- trust_level -------------------------------------------------------------

def test_unknown_when_no_accuracy():
    t = trust_level(None)
    assert t.tier == "unknown" and t.show_signal is False


def test_coin_flip_hides_signal():
    t = trust_level(0.47)
    assert t.tier == "coin_flip" and t.show_signal is False


def test_weak_below_target_hides_signal():
    t = trust_level(0.52)
    assert t.tier == "weak" and t.show_signal is False


def test_reliable_within_band_shows_signal():
    t = trust_level(0.58)
    assert t.tier == "reliable" and t.show_signal is True


def test_suspicious_above_alarm_shows_but_flags():
    t = trust_level(0.72)
    assert t.tier == "suspicious" and t.show_signal is True


def test_significance_note_included():
    assert "significant" in trust_level(0.58, p_value=0.01).reason
    assert "not significant" in trust_level(0.58, p_value=0.40).reason


# --- forecast_band -----------------------------------------------------------

def test_band_none_without_inputs():
    assert forecast_band(None, 5.0) == (None, None)
    assert forecast_band(100.0, None) == (None, None)


def test_band_is_symmetric_around_prediction():
    lo, hi = forecast_band(100.0, 10.0, z=2.0)
    assert lo == 80.0 and hi == 120.0
    assert (hi + lo) / 2 == 100.0


def test_resolve_band_prefers_stored_interval():
    # A genuine ARIMA interval is used verbatim, not the ±RMSE fallback.
    assert resolve_band(97.0, 103.0, 100.0, 10.0) == (97.0, 103.0)


def test_resolve_band_falls_back_to_empirical():
    lo, hi = resolve_band(None, None, 100.0, 10.0, z=2.0)
    assert (lo, hi) == (80.0, 120.0)


# --- watchlist + track record ------------------------------------------------

def test_watchlist_round_trip(tmp_path):
    engine = _engine(tmp_path)
    assert read_watchlist("alice", engine=engine) == []
    set_watchlist("alice", ["OGDC", "HBL", "OGDC"], engine=engine)   # de-dupes
    assert read_watchlist("alice", engine=engine) == ["OGDC", "HBL"]
    set_watchlist("alice", ["LUCK"], engine=engine)                  # replaces
    assert read_watchlist("alice", engine=engine) == ["LUCK"]


def test_matured_predictions_only_returns_realized(tmp_path):
    engine = _engine(tmp_path)
    insert_prices([{"date": "2026-06-10", "close": 100.0}], symbol="OGDC", engine=engine)
    insert_predictions([
        {"symbol": "OGDC", "target_date": "2026-06-10", "model_name": "arima",
         "model_version": "v1", "predicted_close": 101.0, "predicted_pct": 0.01,
         "signal": "Buy", "actual_close": 100.5, "abs_error": 0.5, "correct_direction": 1},
        {"symbol": "OGDC", "target_date": "2026-06-30", "model_name": "arima",
         "model_version": "v1", "predicted_close": 102.0, "predicted_pct": 0.01,
         "signal": "Buy", "actual_close": None, "abs_error": None, "correct_direction": None},
    ], engine=engine)
    got = read_matured_predictions(engine=engine)
    assert list(got["target_date"]) == ["2026-06-10"]   # pending row excluded


# --- sector plumbing ---------------------------------------------------------

def test_sector_column_exists_and_upserts(tmp_path):
    engine = _engine(tmp_path)
    syms = read_symbols(engine=engine)
    assert "sector" in syms.columns          # migration/DDL added it

    touched = upsert_sectors({"OGDC": "Oil & Gas", "HBL": "Commercial Banks"}, engine=engine)
    assert touched == 2
    after = read_symbols(engine=engine).set_index("symbol")
    assert after.loc["OGDC", "sector"] == "Oil & Gas"


def test_market_overview_exposes_trust_and_band_columns(tmp_path):
    engine = _engine(tmp_path)
    ov = read_market_overview(engine=engine)
    for col in ("sector", "dir_acc", "rmse", "p_value"):
        assert col in ov.columns
