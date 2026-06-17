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
