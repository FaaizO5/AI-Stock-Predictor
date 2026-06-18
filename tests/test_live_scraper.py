"""Tests for the Layer 3 live scraper (FR-3) — offline, no live network."""
from __future__ import annotations

import json

from sqlalchemy import create_engine

from src.db.repository import count_rows, read_latest_live
from src.db.schema import init_db
from src.ingestion import live_scraper
from src.ingestion.live_scraper import parse_timeseries_json, poll_once


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def test_parse_timeseries_json():
    payload = json.dumps({"status": 1, "data": [
        [1718000000, 121000.0, 1000000],
        [1718000600, 121500.5, 1200000],
        [1718001200, 120800.0, 900000],
    ]})
    q = parse_timeseries_json(payload)
    assert q["value"] == 120800.0          # latest tick
    assert q["day_high"] == 121500.5
    assert q["day_low"] == 120800.0


def test_parse_timeseries_json_bad_input():
    assert parse_timeseries_json("not json") is None
    assert parse_timeseries_json(json.dumps({"data": []})) is None


def test_poll_once_stores_quote(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    monkeypatch.setattr(live_scraper, "fetch_live",
                        lambda *a, **k: {"value": 121234.0, "day_high": 121500.0,
                                         "day_low": 120000.0, "volume": 5,
                                         "ts": "2026-06-12T10:00:00+00:00",
                                         "source": "test"})
    summary = poll_once("TEST", engine=engine)
    assert summary == {"symbol": "TEST", "fetched": 1, "stored": 1}
    assert count_rows("live_quotes", engine) == 1
    assert read_latest_live("TEST", engine)["value"] == 121234.0


def test_poll_once_graceful_on_failure(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    monkeypatch.setattr(live_scraper, "fetch_live", lambda *a, **k: None)
    summary = poll_once("TEST", engine=engine)   # must not raise
    assert summary == {"symbol": "TEST", "fetched": 0, "stored": 0}
    assert count_rows("live_quotes", engine) == 0
