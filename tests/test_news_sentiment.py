"""Tests for the news scraper (FR-4) + VADER sentiment (§7.6) — all offline."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from src.db.repository import count_rows, read_sentiment
from src.db.schema import init_db
from src.features.sentiment import (
    aggregate_daily,
    classify,
    run_sentiment,
    score_text,
)
from src.ingestion import news_scraper
from src.ingestion.news_scraper import parse_news_html, scrape_and_store

FIXTURE = Path(__file__).parent / "fixtures" / "news_brecorder.html"


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


# --- news scraper -------------------------------------------------------------

def test_parse_news_html_extracts_headlines():
    items = parse_news_html(FIXTURE.read_text(encoding="utf-8"),
                            source="business_recorder",
                            base_url="https://www.brecorder.com/business-economy",
                            on_date="2026-06-12")
    headlines = [i["headline"] for i in items]
    assert any("KSE-100 surges" in h for h in headlines)
    assert all(len(h) >= 25 for h in headlines)         # nav links filtered out
    assert all(i["url"].startswith("http") for i in items)
    assert all(i["source"] == "business_recorder" for i in items)


def test_scrape_and_store_inserts_news(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    items = parse_news_html(FIXTURE.read_text(encoding="utf-8"),
                            source="business_recorder", on_date="2026-06-12")
    monkeypatch.setattr(news_scraper, "fetch_headlines", lambda **k: items)

    summary = scrape_and_store(engine=engine)
    assert summary["inserted"] == summary["fetched"] > 0
    assert count_rows("news", engine) == summary["inserted"]


def test_scrape_graceful_on_failure(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    monkeypatch.setattr(news_scraper, "fetch_headlines", lambda **k: [])
    summary = scrape_and_store(engine=engine)  # must not raise
    assert summary == {"fetched": 0, "inserted": 0}


# --- sentiment ----------------------------------------------------------------

def test_score_text_polarity():
    assert score_text("surges to record high on strong earnings") > 0.05
    assert score_text("profits decline sharply on weak demand and losses") < 0.05
    assert score_text("") == 0.0


def test_classify_bands():
    assert classify(0.5) == "pos"
    assert classify(-0.5) == "neg"
    assert classify(0.0) == "neu"


def test_aggregate_daily_counts():
    df = pd.DataFrame({
        "date": ["2026-06-12", "2026-06-12", "2026-06-12"],
        "headline": ["great gains and strong profit surge",
                     "terrible crash losses and decline",
                     "the meeting was held today"],
    })
    out = aggregate_daily(df)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["n_headlines"] == 3
    assert row["n_pos"] >= 1 and row["n_neg"] >= 1
    assert -1.0 <= row["mean_score"] <= 1.0


def test_aggregate_daily_empty():
    out = aggregate_daily(pd.DataFrame(columns=["date", "headline"]))
    assert out.empty


def test_run_sentiment_end_to_end(tmp_path, monkeypatch):
    engine = _temp_engine(tmp_path)
    items = parse_news_html(FIXTURE.read_text(encoding="utf-8"),
                            source="business_recorder", on_date="2026-06-12")
    monkeypatch.setattr(news_scraper, "fetch_headlines", lambda **k: items)
    scrape_and_store(engine=engine)

    n = run_sentiment(engine=engine)
    assert n == 1                                  # one date aggregated
    sent = read_sentiment(engine=engine)
    assert len(sent) == 1
    assert sent.iloc[0]["n_headlines"] >= 3
