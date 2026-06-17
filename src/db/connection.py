"""Database engine factory — local SQLite (default) or hosted Turso/libSQL.

The plan mandates SQLite semantics everywhere (docs/TECHNICAL_PLAN.md §4) while
remaining deployable on Streamlit Cloud, where the filesystem is ephemeral. We
therefore select the backend by ``APP_ENV``:

* ``local``  -> a SQLite file on disk (``data/psx_forecasting.db``).
* ``cloud``  -> Turso/libSQL via ``TURSO_DB_URL`` + ``TURSO_AUTH_TOKEN``.

The Turso SQLAlchemy dialect is still young (see plan §8 "validate first"): if it
is unavailable we raise a clear error rather than silently writing to the wrong
place. All callers go through :func:`get_engine`, so the rest of the codebase is
backend-agnostic.
"""
from __future__ import annotations

from sqlalchemy import Engine, create_engine, event

from src.config import CONFIG, app_env, resolve_path, turso_settings


def _sqlite_url() -> str:
    db_path = resolve_path(CONFIG["data"]["local_db"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path}"


def _turso_url() -> str:
    settings = turso_settings()
    url, token = settings["url"], settings["auth_token"]
    if not url:
        raise RuntimeError(
            "APP_ENV=cloud but TURSO_DB_URL is not set. Set TURSO_DB_URL and "
            "TURSO_AUTH_TOKEN, or run with APP_ENV=local."
        )
    # sqlalchemy-libsql dialect: sqlite+libsql://<host>?authToken=...&secure=true
    host = url.replace("libsql://", "").replace("https://", "").replace("http://", "")
    auth = f"?authToken={token}&secure=true" if token else "?secure=true"
    return f"sqlite+libsql://{host}{auth}"


def database_url() -> str:
    """Return the SQLAlchemy URL for the active environment."""
    return _turso_url() if app_env() == "cloud" else _sqlite_url()


def get_engine(echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine for the active backend.

    Enforces ``PRAGMA foreign_keys=ON`` on every SQLite connection so the logical
    foreign keys declared in the schema are actually enforced (plan §4).
    """
    url = database_url()
    if url.startswith("sqlite+libsql"):
        try:
            import sqlalchemy_libsql  # noqa: F401  (registers the dialect)
        except ImportError as exc:  # pragma: no cover - cloud-only path
            raise RuntimeError(
                "Turso backend requested but 'sqlalchemy-libsql' is not installed. "
                "Install it (see requirements-app.txt) or use APP_ENV=local."
            ) from exc

    engine = create_engine(url, echo=echo, future=True)

    if url.startswith("sqlite:///"):
        @event.listens_for(engine, "connect")
        def _fk_pragma(dbapi_conn, _record):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    return engine
