"""Typed read/write helpers over the database.

This is the single data-access layer. The Streamlit dashboard uses ONLY the
``read_*`` helpers here (never the writers) so the rerun model can never trigger
a scrape or write (plan §4, R-8). Writers are used by the ingestion pipeline and
the background scheduler.

Every market table is keyed by ``symbol`` (multi-stock). Helpers default ``symbol``
to the configured index symbol so index-only call sites keep working.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

import pandas as pd
from sqlalchemy import Engine, text

from src.config import index_symbol, universe_symbols
from src.db.connection import get_engine
from src.db.schema import init_db


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sym(symbol: str | None) -> str:
    return symbol or index_symbol()


def get_ready_engine(engine: Engine | None = None) -> Engine:
    """Return an engine with the schema guaranteed to exist."""
    engine = engine or get_engine()
    init_db(engine)
    return engine


# --- symbols (universe) -------------------------------------------------------

def upsert_symbols(rows: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Upsert universe rows: {symbol, name, is_index, active}."""
    engine = get_ready_engine(engine)
    rows = list(rows)
    if not rows:
        return 0
    with engine.begin() as conn:
        for r in rows:
            conn.execute(
                text(
                    """INSERT INTO symbols (symbol, name, is_index, active)
                       VALUES (:symbol, :name, :is_index, :active)
                       ON CONFLICT(symbol) DO UPDATE SET
                         name=excluded.name, is_index=excluded.is_index, active=excluded.active"""
                ),
                {"symbol": r["symbol"], "name": r.get("name", r["symbol"]),
                 "is_index": int(r.get("is_index", 0)), "active": int(r.get("active", 1))},
            )
    return len(rows)


def seed_symbols_from_config(engine: Engine | None = None) -> int:
    """Seed the symbols table from config.yaml's universe (idempotent)."""
    return upsert_symbols(universe_symbols(include_index=True), engine=engine)


def read_symbols(active_only: bool = True, include_index: bool = True,
                 engine: Engine | None = None) -> pd.DataFrame:
    engine = get_ready_engine(engine)
    clauses = []
    if active_only:
        clauses.append("active = 1")
    if not include_index:
        clauses.append("is_index = 0")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with engine.connect() as conn:
        return pd.read_sql(
            text(f"SELECT symbol, name, is_index, active, sector FROM symbols{where} "
                 "ORDER BY is_index DESC, symbol"),
            conn,
        )


def upsert_sectors(sector_by_symbol: Mapping[str, str], engine: Engine | None = None) -> int:
    """Set the ``sector`` for known symbols (used by the market-page sector filter).
    Only updates existing rows; unknown symbols are ignored. Returns rows touched."""
    engine = get_ready_engine(engine)
    touched = 0
    with engine.begin() as conn:
        for sym, sector in sector_by_symbol.items():
            if not sector:
                continue
            res = conn.execute(
                text("UPDATE symbols SET sector = :sec WHERE symbol = :s"),
                {"sec": sector, "s": sym},
            )
            touched += res.rowcount or 0
    return touched


# --- prices (Layer 1/2) -------------------------------------------------------

def insert_prices(rows: Iterable[Mapping[str, Any]], symbol: str | None = None,
                  engine: Engine | None = None) -> int:
    """Insert validated price rows for ``symbol`` (or each row's own 'symbol').
    Skips rows whose (symbol, date) already exists. Returns inserted count."""
    engine = get_ready_engine(engine)
    rows = list(rows)
    if not rows:
        return 0
    default = _sym(symbol)
    ts = _utcnow()
    payload = [{"symbol": r.get("symbol", default), "date": r["date"],
                "open": r.get("open"), "high": r.get("high"), "low": r.get("low"),
                "close": r["close"], "volume": r.get("volume"), "source": r.get("source"),
                "ingested_at": r.get("ingested_at", ts)} for r in rows]
    stmt = text(
        """INSERT OR IGNORE INTO prices (symbol, date, open, high, low, close, volume, source, ingested_at)
           VALUES (:symbol, :date, :open, :high, :low, :close, :volume, :source, :ingested_at)"""
    )
    with engine.begin() as conn:
        before = conn.execute(text("SELECT COUNT(*) FROM prices")).scalar_one()
        conn.execute(stmt, payload)
        after = conn.execute(text("SELECT COUNT(*) FROM prices")).scalar_one()
    return int(after - before)


def read_prices(symbol: str | None = None, engine: Engine | None = None) -> pd.DataFrame:
    """Read one symbol's price history ordered by date (read-only helper)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT date, open, high, low, close, volume, source FROM prices "
                 "WHERE symbol = :s ORDER BY date"),
            conn, params={"s": _sym(symbol)}, parse_dates=["date"],
        )


def latest_price_date(symbol: str | None = None, engine: Engine | None = None) -> str | None:
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return conn.execute(text("SELECT MAX(date) FROM prices WHERE symbol = :s"),
                            {"s": _sym(symbol)}).scalar_one_or_none()


def recent_close(symbol: str | None = None, engine: Engine | None = None) -> float | None:
    """Most recent stored close for a symbol — plausibility reference (FR-13)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT close FROM prices WHERE symbol = :s ORDER BY date DESC LIMIT 1"),
            {"s": _sym(symbol)},
        ).scalar_one_or_none()


# --- live quotes (Layer 3, written by the scheduler) -------------------------

def insert_live_quote(quote: Mapping[str, Any], engine: Engine | None = None) -> None:
    """Append one live quote row (Layer 3). ``quote`` must include 'symbol'."""
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO live_quotes (symbol, ts, value, day_high, day_low, volume, source)
                   VALUES (:symbol, :ts, :value, :day_high, :day_low, :volume, :source)"""
            ),
            {"symbol": _sym(quote.get("symbol")), "ts": quote.get("ts", _utcnow()),
             "value": quote["value"], "day_high": quote.get("day_high"),
             "day_low": quote.get("day_low"), "volume": quote.get("volume"),
             "source": quote.get("source", "")},
        )


def read_latest_live(symbol: str | None = None, engine: Engine | None = None) -> dict[str, Any] | None:
    """Most recent live quote for a symbol (read-only helper for the dashboard)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT symbol, ts, value, day_high, day_low, volume, source FROM live_quotes "
                 "WHERE symbol = :s ORDER BY ts DESC LIMIT 1"),
            {"s": _sym(symbol)},
        ).mappings().first()
    return dict(row) if row else None


# --- news + sentiment (market-level for v1) ----------------------------------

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
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT date, model, mean_score, n_headlines, n_pos, n_neg, n_neu "
                 "FROM sentiment ORDER BY date"),
            conn, parse_dates=["date"],
        )


# --- model metrics + predictions ---------------------------------------------

def insert_model_metrics(records: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Insert evaluation metric rows. Each record: symbol, model_name, model_version,
    split, regime, rmse, mae, mape, dir_acc, p_value."""
    engine = get_ready_engine(engine)
    records = list(records)
    if not records:
        return 0
    ts = _utcnow()
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO model_metrics
                   (symbol, model_name, model_version, split, regime, rmse, mae, mape, dir_acc, p_value, created_at)
                   VALUES (:symbol, :model_name, :model_version, :split, :regime, :rmse, :mae, :mape, :dir_acc, :p_value, :created_at)"""
            ),
            [{"symbol": _sym(r.get("symbol")), "model_name": r.get("model_name"),
              "model_version": r.get("model_version"), "split": r.get("split"),
              "regime": r.get("regime"), "rmse": r.get("rmse"), "mae": r.get("mae"),
              "mape": r.get("mape"), "dir_acc": r.get("dir_acc"), "p_value": r.get("p_value"),
              "created_at": ts} for r in records],
        )
    return len(records)


def read_model_metrics(symbol: str | None = None, engine: Engine | None = None) -> pd.DataFrame:
    """Read logged model metrics, optionally filtered to one symbol."""
    engine = get_ready_engine(engine)
    where = " WHERE symbol = :s" if symbol else ""
    params = {"s": symbol} if symbol else {}
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT symbol, model_name, model_version, split, regime, rmse, mae, mape, "
                 f"dir_acc, p_value, created_at FROM model_metrics{where} ORDER BY created_at"),
            conn, params=params,
        )


def insert_predictions(records: Iterable[Mapping[str, Any]], engine: Engine | None = None) -> int:
    """Insert/replace logged predictions (FR-12). Keyed by (symbol, target_date, model_version)."""
    engine = get_ready_engine(engine)
    records = list(records)
    if not records:
        return 0
    ts = _utcnow()
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT OR REPLACE INTO predictions
                   (symbol, predicted_at, target_date, model_name, model_version,
                    predicted_close, predicted_pct, predicted_low, predicted_high,
                    signal, actual_close, abs_error, correct_direction)
                   VALUES (:symbol, :predicted_at, :target_date, :model_name, :model_version,
                           :predicted_close, :predicted_pct, :predicted_low, :predicted_high,
                           :signal, :actual_close, :abs_error, :correct_direction)"""
            ),
            [{"symbol": _sym(r.get("symbol")), "predicted_at": r.get("predicted_at", ts),
              "target_date": r.get("target_date"), "model_name": r.get("model_name"),
              "model_version": r.get("model_version"), "predicted_close": r.get("predicted_close"),
              "predicted_pct": r.get("predicted_pct"), "predicted_low": r.get("predicted_low"),
              "predicted_high": r.get("predicted_high"), "signal": r.get("signal"),
              "actual_close": r.get("actual_close"), "abs_error": r.get("abs_error"),
              "correct_direction": r.get("correct_direction")} for r in records],
        )
    return len(records)


def read_predictions(symbol: str | None = None, engine: Engine | None = None) -> pd.DataFrame:
    """Read logged predictions, optionally filtered to one symbol (read-only)."""
    engine = get_ready_engine(engine)
    where = " WHERE symbol = :s" if symbol else ""
    params = {"s": symbol} if symbol else {}
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT symbol, predicted_at, target_date, model_name, model_version, "
                 "predicted_close, predicted_pct, predicted_low, predicted_high, signal, "
                 f"actual_close, abs_error, correct_direction FROM predictions{where} "
                 "ORDER BY target_date"),
            conn, params=params,
        )


def insert_backtest(record: Mapping[str, Any], engine: Engine | None = None) -> None:
    """Store one backtest result row (FR-14)."""
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO backtests
                   (symbol, model_version, period_start, period_end, strategy_return, buyhold_return,
                    sharpe, max_drawdown, cost_per_side, created_at)
                   VALUES (:symbol, :model_version, :period_start, :period_end, :strategy_return,
                           :buyhold_return, :sharpe, :max_drawdown, :cost_per_side, :created_at)"""
            ),
            {"symbol": _sym(record.get("symbol")), "model_version": record.get("model_version"),
             "period_start": record.get("period_start"), "period_end": record.get("period_end"),
             "strategy_return": record.get("strategy_return"),
             "buyhold_return": record.get("buyhold_return"),
             "sharpe": record.get("sharpe"), "max_drawdown": record.get("max_drawdown"),
             "cost_per_side": record.get("cost_per_side"), "created_at": _utcnow()},
        )


def read_backtests(symbol: str | None = None, engine: Engine | None = None) -> pd.DataFrame:
    engine = get_ready_engine(engine)
    where = " WHERE symbol = :s" if symbol else ""
    params = {"s": symbol} if symbol else {}
    with engine.connect() as conn:
        return pd.read_sql(
            text(f"SELECT * FROM backtests{where} ORDER BY created_at DESC"),
            conn, params=params,
        )


def read_market_overview(engine: Engine | None = None) -> pd.DataFrame:
    """One row per active symbol: latest close + latest forecast (the Binance-style
    market list). Combines the most recent price with the pending (actual NULL)
    forecast prediction, the symbol's sector, and its latest evaluation metrics
    (directional accuracy + RMSE) so the UI can show a trust badge and a confidence
    band without a second query."""
    engine = get_ready_engine(engine)
    syms = read_symbols(active_only=True, include_index=True, engine=engine)
    rows = []
    with engine.connect() as conn:
        for _, s in syms.iterrows():
            sym = s["symbol"]
            last = conn.execute(
                text("SELECT date, close FROM prices WHERE symbol=:s ORDER BY date DESC LIMIT 1"),
                {"s": sym}).mappings().first()
            fc = conn.execute(
                text("SELECT target_date, predicted_close, predicted_pct, predicted_low, "
                     "predicted_high, signal, model_name FROM predictions "
                     "WHERE symbol=:s AND actual_close IS NULL ORDER BY target_date DESC LIMIT 1"),
                {"s": sym}).mappings().first()
            met = conn.execute(
                text("SELECT dir_acc, rmse, mape, p_value FROM model_metrics WHERE symbol=:s "
                     "ORDER BY created_at DESC LIMIT 1"),
                {"s": sym}).mappings().first()
            rows.append({
                "symbol": sym, "name": s["name"], "is_index": int(s["is_index"]),
                "sector": s.get("sector"),
                "last_close": last["close"] if last else None,
                "last_date": last["date"] if last else None,
                "target_date": fc["target_date"] if fc else None,
                "predicted_close": fc["predicted_close"] if fc else None,
                "predicted_pct": fc["predicted_pct"] if fc else None,
                "predicted_low": fc["predicted_low"] if fc else None,
                "predicted_high": fc["predicted_high"] if fc else None,
                "signal": fc["signal"] if fc else None,
                "model": fc["model_name"] if fc else None,
                "dir_acc": met["dir_acc"] if met else None,
                "rmse": met["rmse"] if met else None,
                "mape": met["mape"] if met else None,
                "p_value": met["p_value"] if met else None,
            })
    return pd.DataFrame(rows)


def read_matured_predictions(limit: int | None = None, engine: Engine | None = None) -> pd.DataFrame:
    """All matured forecasts (have a realized actual) across the universe, newest
    first — the live track record of how past calls actually did (FR-12)."""
    engine = get_ready_engine(engine)
    lim = f" LIMIT {int(limit)}" if limit else ""
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT symbol, target_date, predicted_close, predicted_pct, signal, "
                 "actual_close, abs_error, correct_direction FROM predictions "
                 f"WHERE actual_close IS NOT NULL ORDER BY target_date DESC{lim}"),
            conn,
        )


# --- alerts (email de-dupe) ---------------------------------------------------

def users_with_email(engine: Engine | None = None) -> list[dict[str, Any]]:
    """Users who have set an email address (candidates for alerts)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(
            text("SELECT username, email FROM users WHERE email IS NOT NULL AND email != ''")
        ).mappings()]


def was_alerted(username: str, symbol: str, target_date: str,
                engine: Engine | None = None) -> bool:
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT 1 FROM sent_alerts WHERE username=:u AND symbol=:s AND target_date=:d"),
            {"u": username, "s": symbol, "d": target_date},
        ).first() is not None


def record_alert(username: str, symbol: str, target_date: str, signal: str,
                 engine: Engine | None = None) -> None:
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(
            text("""INSERT OR IGNORE INTO sent_alerts (username, symbol, target_date, signal, sent_at)
                    VALUES (:u, :s, :d, :g, :t)"""),
            {"u": username, "s": symbol, "d": target_date, "g": signal, "t": _utcnow()},
        )


# --- watchlist (per user) -----------------------------------------------------

def read_watchlist(username: str, engine: Engine | None = None) -> list[str]:
    """Symbols the user has starred, in insertion order."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT symbol FROM watchlist WHERE username=:u ORDER BY id"),
            {"u": username},
        ).all()
    return [r[0] for r in rows]


def set_watchlist(username: str, symbols: Iterable[str], engine: Engine | None = None) -> int:
    """Replace a user's watchlist with ``symbols``. Returns the new count."""
    engine = get_ready_engine(engine)
    symbols = list(dict.fromkeys(symbols))  # de-dupe, keep order
    ts = _utcnow()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM watchlist WHERE username=:u"), {"u": username})
        for sym in symbols:
            conn.execute(
                text("INSERT OR IGNORE INTO watchlist (username, symbol, created_at) "
                     "VALUES (:u, :s, :t)"),
                {"u": username, "s": sym, "t": ts},
            )
    return len(symbols)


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
    from src.db.schema import TABLE_NAMES
    if table not in TABLE_NAMES:
        raise ValueError(f"Unknown table: {table}")
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one())
