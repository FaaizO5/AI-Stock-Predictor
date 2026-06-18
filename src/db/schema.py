"""SQLite/libSQL schema definition (docs/TECHNICAL_PLAN.md §4).

Tables are created with plain DDL (``CREATE TABLE IF NOT EXISTS``) to stay backend
portable across sqlite and libsql. ``init_db`` is idempotent and safe to call on
every startup.
"""
from __future__ import annotations

from sqlalchemy import Engine, text

from src.db.connection import get_engine

# Ordered DDL statements. prices is created first because other tables reference
# prices.date as a logical foreign key.
DDL_STATEMENTS: list[str] = [
    # Layer 1/2 OHLCV — the canonical price history. prices.date is the natural key.
    """
    CREATE TABLE IF NOT EXISTS prices (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        date        TEXT    NOT NULL UNIQUE,
        open        REAL,
        high        REAL,
        low         REAL,
        close       REAL    NOT NULL,
        volume      INTEGER,
        source      TEXT,
        ingested_at TEXT
    )
    """,
    # Layer 3 live/intraday quotes (written by the background scheduler).
    """
    CREATE TABLE IF NOT EXISTS live_quotes (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        ts       TEXT NOT NULL,
        value    REAL NOT NULL,
        day_high REAL,
        day_low  REAL,
        volume   INTEGER,
        source   TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_live_quotes_ts ON live_quotes(ts)",
    # Scraped news headlines.
    """
    CREATE TABLE IF NOT EXISTS news (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        date       TEXT,
        source     TEXT,
        headline   TEXT,
        url        TEXT UNIQUE,
        fetched_at TEXT
    )
    """,
    # Daily aggregated sentiment score (feature input).
    """
    CREATE TABLE IF NOT EXISTS sentiment (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        date        TEXT UNIQUE,
        model       TEXT,
        mean_score  REAL,
        n_headlines INTEGER,
        n_pos       INTEGER,
        n_neg       INTEGER,
        n_neu       INTEGER
    )
    """,
    # Logged predictions with eventual actuals (FR-12).
    """
    CREATE TABLE IF NOT EXISTS predictions (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        predicted_at      TEXT,
        target_date       TEXT,
        model_name        TEXT,
        model_version     TEXT,
        predicted_close   REAL,
        predicted_pct     REAL,
        signal            TEXT,
        actual_close      REAL,
        abs_error         REAL,
        correct_direction INTEGER,
        UNIQUE (target_date, model_version)
        -- NOTE: target_date is a LOGICAL link to prices.date, intentionally NOT a
        -- DB foreign key: a next-day forecast is logged for a future date that has
        -- no prices row yet (FR-12). backfill_actuals fills the actual once it exists.
    )
    """,
    # Per-model evaluation metrics (per split / regime).
    """
    CREATE TABLE IF NOT EXISTS model_metrics (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name    TEXT,
        model_version TEXT,
        split         TEXT,
        regime        TEXT,
        rmse          REAL,
        mae           REAL,
        mape          REAL,
        dir_acc       REAL,
        p_value       REAL,
        created_at    TEXT
    )
    """,
    # Backtest results vs buy-and-hold.
    """
    CREATE TABLE IF NOT EXISTS backtests (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        model_version   TEXT,
        period_start    TEXT,
        period_end      TEXT,
        strategy_return REAL,
        buyhold_return  REAL,
        sharpe          REAL,
        max_drawdown    REAL,
        cost_per_side   REAL,
        created_at      TEXT
    )
    """,
    # Dashboard users (bcrypt-hashed passwords — NFR-5).
    """
    CREATE TABLE IF NOT EXISTS users (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        username      TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role          TEXT DEFAULT 'retail',
        created_at    TEXT
    )
    """,
    # Ingest audit trail.
    """
    CREATE TABLE IF NOT EXISTS ingestion_log (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        ts            TEXT,
        layer         TEXT,
        status        TEXT,
        rows_ok       INTEGER,
        rows_rejected INTEGER,
        message       TEXT
    )
    """,
    # Rejected rows from the validation guard (FR-13).
    """
    CREATE TABLE IF NOT EXISTS validation_rejects (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        ts          TEXT,
        layer       TEXT,
        raw_payload TEXT,
        reason      TEXT
    )
    """,
]

TABLE_NAMES = [
    "prices", "live_quotes", "news", "sentiment", "predictions",
    "model_metrics", "backtests", "users", "ingestion_log", "validation_rejects",
]


def init_db(engine: Engine | None = None) -> Engine:
    """Create all tables if they do not exist. Idempotent."""
    engine = engine or get_engine()
    with engine.begin() as conn:
        for stmt in DDL_STATEMENTS:
            conn.execute(text(stmt))
    return engine


if __name__ == "__main__":  # pragma: no cover
    init_db()
    print("Schema initialized. Tables:", ", ".join(TABLE_NAMES))
