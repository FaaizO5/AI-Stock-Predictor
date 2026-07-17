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
    # Tradable universe (index + individual stocks).
    """
    CREATE TABLE IF NOT EXISTS symbols (
        symbol   TEXT PRIMARY KEY,
        name     TEXT,
        is_index INTEGER DEFAULT 0,
        active   INTEGER DEFAULT 1,
        sector   TEXT
    )
    """,
    # Layer 1/2 OHLCV — canonical per-symbol price history. (symbol, date) is unique.
    """
    CREATE TABLE IF NOT EXISTS prices (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol      TEXT    NOT NULL,
        date        TEXT    NOT NULL,
        open        REAL,
        high        REAL,
        low         REAL,
        close       REAL    NOT NULL,
        volume      INTEGER,
        source      TEXT,
        ingested_at TEXT,
        UNIQUE (symbol, date)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_prices_symbol_date ON prices(symbol, date)",
    # Layer 3 live/intraday quotes per symbol (written by the background scheduler).
    """
    CREATE TABLE IF NOT EXISTS live_quotes (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol   TEXT NOT NULL,
        ts       TEXT NOT NULL,
        value    REAL NOT NULL,
        day_high REAL,
        day_low  REAL,
        volume   INTEGER,
        source   TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_live_quotes_symbol_ts ON live_quotes(symbol, ts)",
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
        symbol            TEXT,
        predicted_at      TEXT,
        target_date       TEXT,
        model_name        TEXT,
        model_version     TEXT,
        predicted_close   REAL,
        predicted_pct     REAL,
        predicted_low     REAL,
        predicted_high    REAL,
        signal            TEXT,
        actual_close      REAL,
        abs_error         REAL,
        correct_direction INTEGER,
        UNIQUE (symbol, target_date, model_version)
        -- NOTE: target_date is a LOGICAL link to prices.date, intentionally NOT a
        -- DB foreign key: a next-day forecast is logged for a future date that has
        -- no prices row yet (FR-12). backfill_actuals fills the actual once it exists.
    )
    """,
    # Per-model evaluation metrics (per split / regime).
    """
    CREATE TABLE IF NOT EXISTS model_metrics (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol        TEXT,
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
        symbol          TEXT,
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
        email         TEXT,
        created_at    TEXT
    )
    """,
    # Brute-force guard: failed-login counter + optional lockout per username.
    """
    CREATE TABLE IF NOT EXISTS login_attempts (
        username     TEXT PRIMARY KEY,
        fails        INTEGER DEFAULT 0,
        locked_until TEXT
    )
    """,
    # De-dupe sent alerts so a user is emailed a given signal at most once.
    """
    CREATE TABLE IF NOT EXISTS sent_alerts (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        username    TEXT NOT NULL,
        symbol      TEXT NOT NULL,
        target_date TEXT NOT NULL,
        signal      TEXT,
        sent_at     TEXT,
        UNIQUE (username, symbol, target_date)
    )
    """,
    # Per-user watchlist (starred symbols).
    """
    CREATE TABLE IF NOT EXISTS watchlist (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        username   TEXT NOT NULL,
        symbol     TEXT NOT NULL,
        created_at TEXT,
        UNIQUE (username, symbol)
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
    "symbols", "prices", "live_quotes", "news", "sentiment", "predictions",
    "model_metrics", "backtests", "users", "login_attempts", "sent_alerts",
    "watchlist", "ingestion_log", "validation_rejects",
]


def init_db(engine: Engine | None = None) -> Engine:
    """Create all tables if they do not exist, and seed the universe. Idempotent."""
    engine = engine or get_engine()
    with engine.begin() as conn:
        for stmt in DDL_STATEMENTS:
            conn.execute(text(stmt))
        _migrate(conn)
        _seed_symbols(conn)
    return engine


def _migrate(conn) -> None:
    """Additive, idempotent column migrations for databases created by an older
    schema. New columns only — never drops or rewrites existing data."""
    cols = {row[1] for row in conn.execute(text("PRAGMA table_info(symbols)"))}
    if "sector" not in cols:
        conn.execute(text("ALTER TABLE symbols ADD COLUMN sector TEXT"))

    pcols = {row[1] for row in conn.execute(text("PRAGMA table_info(predictions)"))}
    for col in ("predicted_low", "predicted_high"):
        if col not in pcols:
            conn.execute(text(f"ALTER TABLE predictions ADD COLUMN {col} REAL"))

    ucols = {row[1] for row in conn.execute(text("PRAGMA table_info(users)"))}
    if "email" not in ucols:
        conn.execute(text("ALTER TABLE users ADD COLUMN email TEXT"))


def _seed_symbols(conn) -> None:
    """Seed/refresh the symbols table from config.yaml's universe (idempotent)."""
    from src.config import universe_symbols  # local import avoids a circular import
    for s in universe_symbols(include_index=True):
        conn.execute(
            text(
                """INSERT INTO symbols (symbol, name, is_index, active)
                   VALUES (:symbol, :name, :is_index, 1)
                   ON CONFLICT(symbol) DO UPDATE SET name=excluded.name, is_index=excluded.is_index"""
            ),
            {"symbol": s["symbol"], "name": s["name"], "is_index": int(s["is_index"])},
        )


if __name__ == "__main__":  # pragma: no cover
    init_db()
    print("Schema initialized. Tables:", ", ".join(TABLE_NAMES))
