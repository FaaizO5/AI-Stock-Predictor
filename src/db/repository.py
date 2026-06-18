"""Typed read/write helpers over the database.

This is the single data-access layer. The Streamlit dashboard uses ONLY the
``read_*`` helpers here (never the writers) so the rerun model can never trigger
a scrape or write (plan §4, R-8). Writers are used by the ingestion pipeline and
the background scheduler.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

import pandas as pd
from sqlalchemy import Engine, text

from src.db.connection import get_engine
from src.db.schema import init_db


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_ready_engine(engine: Engine | None = None) -> Engine:
    """Return an engine with the schema guaranteed to exist."""
    engine = engine or get_engine()
    init_db(engine)
    return engine


# --- prices (Layer 1/2) -------------------------------------------------------

def insert_prices(rows: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Insert validated price rows. Skips rows whose date already exists.

    Returns the number of rows actually inserted.
    """
    engine = get_ready_engine(engine)
    rows = list(rows)
    if not rows:
        return 0
    stmt = text(
        """
        INSERT OR IGNORE INTO prices (date, open, high, low, close, volume, source, ingested_at)
        VALUES (:date, :open, :high, :low, :close, :volume, :source, :ingested_at)
        """
    )
    ts = _utcnow()
    payload = [{**r, "ingested_at": r.get("ingested_at", ts)} for r in rows]
    with engine.begin() as conn:
        before = conn.execute(text("SELECT COUNT(*) FROM prices")).scalar_one()
        conn.execute(stmt, payload)
        after = conn.execute(text("SELECT COUNT(*) FROM prices")).scalar_one()
    return int(after - before)


def read_prices(engine: Engine | None = None) -> pd.DataFrame:
    """Read the full price history ordered by date (read-only helper)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT date, open, high, low, close, volume, source FROM prices ORDER BY date"),
            conn,
            parse_dates=["date"],
        )


def latest_price_date(engine: Engine | None = None) -> str | None:
    """Return the most recent date in ``prices`` (ISO string) or None if empty."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return conn.execute(text("SELECT MAX(date) FROM prices")).scalar_one_or_none()


def recent_close(engine: Engine | None = None) -> float | None:
    """Most recent stored close — used as the plausibility reference (FR-13)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT close FROM prices ORDER BY date DESC LIMIT 1")
        ).scalar_one_or_none()


# --- live quotes (Layer 3, written by the scheduler) -------------------------

def insert_live_quote(quote: Mapping[str, Any], engine: Engine | None = None) -> None:
    """Append one live quote row (Layer 3). Written by the background scheduler."""
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO live_quotes (ts, value, day_high, day_low, volume, source)
                   VALUES (:ts, :value, :day_high, :day_low, :volume, :source)"""
            ),
            {"ts": quote.get("ts", _utcnow()), "value": quote["value"],
             "day_high": quote.get("day_high"), "day_low": quote.get("day_low"),
             "volume": quote.get("volume"), "source": quote.get("source", "")},
        )


def read_latest_live(engine: Engine | None = None) -> dict[str, Any] | None:
    """Most recent live quote (read-only helper for the dashboard)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT ts, value, day_high, day_low, volume, source FROM live_quotes "
                 "ORDER BY ts DESC LIMIT 1")
        ).mappings().first()
    return dict(row) if row else None


# --- news + sentiment (Layer: news) ------------------------------------------

def insert_news(items: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Insert scraped headlines, ignoring duplicates by URL. Returns inserted count."""
    engine = get_ready_engine(engine)
    items = list(items)
    if not items:
        return 0
    ts = _utcnow()
    payload = [
        {"date": it.get("date"), "source": it.get("source"),
         "headline": it.get("headline"), "url": it.get("url"),
         "fetched_at": it.get("fetched_at", ts)}
        for it in items
    ]
    with engine.begin() as conn:
        before = conn.execute(text("SELECT COUNT(*) FROM news")).scalar_one()
        conn.execute(
            text(
                """INSERT OR IGNORE INTO news (date, source, headline, url, fetched_at)
                   VALUES (:date, :source, :headline, :url, :fetched_at)"""
            ),
            payload,
        )
        after = conn.execute(text("SELECT COUNT(*) FROM news")).scalar_one()
    return int(after - before)


def read_news(engine: Engine | None = None) -> pd.DataFrame:
    """Read all headlines ordered by date (read-only helper)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT date, source, headline, url, fetched_at FROM news ORDER BY date"),
            conn,
        )


def upsert_sentiment(rows: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Upsert daily aggregated sentiment rows keyed by date. Returns affected count."""
    engine = get_ready_engine(engine)
    rows = list(rows)
    if not rows:
        return 0
    with engine.begin() as conn:
        for r in rows:
            conn.execute(
                text(
                    """INSERT INTO sentiment (date, model, mean_score, n_headlines, n_pos, n_neg, n_neu)
                       VALUES (:date, :model, :mean_score, :n_headlines, :n_pos, :n_neg, :n_neu)
                       ON CONFLICT(date) DO UPDATE SET
                         model=excluded.model, mean_score=excluded.mean_score,
                         n_headlines=excluded.n_headlines, n_pos=excluded.n_pos,
                         n_neg=excluded.n_neg, n_neu=excluded.n_neu"""
                ),
                {"date": r["date"], "model": r.get("model", "vader"),
                 "mean_score": r.get("mean_score"), "n_headlines": r.get("n_headlines"),
                 "n_pos": r.get("n_pos"), "n_neg": r.get("n_neg"), "n_neu": r.get("n_neu")},
            )
    return len(rows)


def read_sentiment(engine: Engine | None = None) -> pd.DataFrame:
    """Read the daily sentiment series ordered by date (read-only helper)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT date, model, mean_score, n_headlines, n_pos, n_neg, n_neu "
                 "FROM sentiment ORDER BY date"),
            conn,
            parse_dates=["date"],
        )


# --- model metrics + predictions ---------------------------------------------

def insert_model_metrics(records: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Insert evaluation metric rows. Each record: model_name, model_version, split,
    regime, rmse, mae, mape, dir_acc, p_value."""
    engine = get_ready_engine(engine)
    records = list(records)
    if not records:
        return 0
    ts = _utcnow()
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO model_metrics
                   (model_name, model_version, split, regime, rmse, mae, mape, dir_acc, p_value, created_at)
                   VALUES (:model_name, :model_version, :split, :regime, :rmse, :mae, :mape, :dir_acc, :p_value, :created_at)"""
            ),
            [{"model_name": r.get("model_name"), "model_version": r.get("model_version"),
              "split": r.get("split"), "regime": r.get("regime"),
              "rmse": r.get("rmse"), "mae": r.get("mae"), "mape": r.get("mape"),
              "dir_acc": r.get("dir_acc"), "p_value": r.get("p_value"), "created_at": ts}
             for r in records],
        )
    return len(records)


def read_model_metrics(engine: Engine | None = None) -> pd.DataFrame:
    """Read all logged model metrics (read-only helper for the dashboard)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT model_name, model_version, split, regime, rmse, mae, mape, "
                 "dir_acc, p_value, created_at FROM model_metrics ORDER BY created_at"),
            conn,
        )


def insert_predictions(records: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Insert/replace logged predictions (FR-12). Keyed by (target_date, model_version)."""
    engine = get_ready_engine(engine)
    records = list(records)
    if not records:
        return 0
    ts = _utcnow()
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT OR REPLACE INTO predictions
                   (predicted_at, target_date, model_name, model_version,
                    predicted_close, predicted_pct, signal, actual_close, abs_error, correct_direction)
                   VALUES (:predicted_at, :target_date, :model_name, :model_version,
                           :predicted_close, :predicted_pct, :signal, :actual_close, :abs_error, :correct_direction)"""
            ),
            [{"predicted_at": r.get("predicted_at", ts), "target_date": r.get("target_date"),
              "model_name": r.get("model_name"), "model_version": r.get("model_version"),
              "predicted_close": r.get("predicted_close"), "predicted_pct": r.get("predicted_pct"),
              "signal": r.get("signal"), "actual_close": r.get("actual_close"),
              "abs_error": r.get("abs_error"), "correct_direction": r.get("correct_direction")}
             for r in records],
        )
    return len(records)


def insert_backtest(record: Mapping[str, Any], engine: Engine | None = None) -> None:
    """Store one backtest result row (FR-14)."""
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO backtests
                   (model_version, period_start, period_end, strategy_return, buyhold_return,
                    sharpe, max_drawdown, cost_per_side, created_at)
                   VALUES (:model_version, :period_start, :period_end, :strategy_return,
                           :buyhold_return, :sharpe, :max_drawdown, :cost_per_side, :created_at)"""
            ),
            {"model_version": record.get("model_version"),
             "period_start": record.get("period_start"), "period_end": record.get("period_end"),
             "strategy_return": record.get("strategy_return"),
             "buyhold_return": record.get("buyhold_return"),
             "sharpe": record.get("sharpe"), "max_drawdown": record.get("max_drawdown"),
             "cost_per_side": record.get("cost_per_side"),
             "created_at": _utcnow()},
        )


def read_predictions(engine: Engine | None = None) -> pd.DataFrame:
    """Read logged predictions ordered by target date (read-only helper)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT predicted_at, target_date, model_name, model_version, "
                 "predicted_close, predicted_pct, signal, actual_close, abs_error, "
                 "correct_direction FROM predictions ORDER BY target_date"),
            conn,
        )


# --- audit / rejects (FR-13) --------------------------------------------------

def log_ingestion(layer: str, status: str, rows_ok: int, rows_rejected: int,
                  message: str = "", engine: Engine | None = None) -> None:
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO ingestion_log (ts, layer, status, rows_ok, rows_rejected, message)
                   VALUES (:ts, :layer, :status, :rows_ok, :rows_rejected, :message)"""
            ),
            {"ts": _utcnow(), "layer": layer, "status": status,
             "rows_ok": rows_ok, "rows_rejected": rows_rejected, "message": message[:1000]},
        )


def log_rejects(layer: str, rejects: Iterable[Mapping[str, Any]],
                engine: Engine | None = None) -> int:
    """Persist rejected rows + reasons. ``rejects`` items: {raw_payload, reason}."""
    engine = get_ready_engine(engine)
    rejects = list(rejects)
    if not rejects:
        return 0
    ts = _utcnow()
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO validation_rejects (ts, layer, raw_payload, reason)
                   VALUES (:ts, :layer, :raw_payload, :reason)"""
            ),
            [{"ts": ts, "layer": layer,
              "raw_payload": str(r.get("raw_payload", "")), "reason": r.get("reason", "")}
             for r in rejects],
        )
    return len(rejects)


def count_rows(table: str, engine: Engine | None = None) -> int:
    """Row count for a table (used by tests and pipeline summaries)."""
    if table not in {  # guard against injection; table is internal-only anyway
        "prices", "live_quotes", "news", "sentiment", "predictions",
        "model_metrics", "backtests", "users", "ingestion_log", "validation_rejects",
    }:
        raise ValueError(f"Unknown table: {table}")
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one())
