"""Tests for the Layer 2 PSX daily scraper (FR-2) — all offline (no live network)."""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine

from src.db.repository import count_rows
from src.db.schema import init_db
from src.ingestion import daily_scraper
from src.ingestion.daily_scraper import ingest_daily, parse_daily_html

FIXTURE = Path(__file__).parent / "fixtures" / "psx_daily.html"


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def test_parse_daily_html_extracts_rows():
    rows = parse_daily_html(FIXTURE.read_text(encoding="utf-8"))
    assert len(rows) == 3
    newest = rows[0]
    assert newest["date"] == "Jun 12, 2026"
    assert newest["close"] == "122,400.75"
    assert newest["open"] == "121,540.00"
    assert newest["volume"] == "312,500,000"


def test_parse_handles_missing_table():
    assert parse_daily_html("<html><body>no table here</body></html>") == []


def test_ingest_daily_inserts_validated_row(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    rows = parse_daily_html(FIXTURE.read_text(encoding="utf-8"))
    newest = sorted(rows, key=lambda r: r["date"])[-1]

    # Avoid the live network: feed the parsed fixture row.
    monkeypatch.setattr(daily_scraper, "fetch_latest_day", lambda *a, **k: newest)

    summary = ingest_daily("TEST", engine=engine)
    assert summary["symbol"] == "TEST"
    assert summary["fetched"] == 1
    assert summary["inserted"] == 1
    assert summary["rejected"] == 0
    assert count_rows("prices", engine) == 1


def test_ingest_daily_graceful_on_network_failure(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    # Simulate a network/JS-render failure: fetch returns None.
    monkeypatch.setattr(daily_scraper, "fetch_latest_day", lambda *a, **k: None)

    summary = ingest_daily("TEST", engine=engine)  # must NOT raise
    assert summary == {"symbol": "TEST", "fetched": 0, "inserted": 0, "rejected": 0}
    assert count_rows("prices", engine) == 0


def test_ingest_daily_rejects_bad_scraped_row(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    bad = {"date": "Jun 12, 2026", "open": "0", "high": "0",
           "low": "0", "close": "0.0000", "volume": "0"}
    monkeypatch.setattr(daily_scraper, "fetch_latest_day", lambda *a, **k: bad)

    summary = ingest_daily("TEST", engine=engine)
    assert summary["inserted"] == 0
    assert summary["rejected"] == 1
    assert count_rows("prices", engine) == 0
    assert count_rows("validation_rejects", engine) == 1
