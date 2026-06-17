"""Layer 1 bulk loader — Investing.com KSE-100 historical CSV (FR-1).

Reads the one-time manual export (Investing.com -> Karachi 100 -> Historical Data
-> export CSV), normalizes its columns, runs every row through the validation
guard, and inserts clean rows into ``prices``. Anomalies are logged to
``validation_rejects`` and skipped (never stored).

The Investing.com export header is typically::

    "Date","Price","Open","High","Low","Vol.","Change %"

where ``Price`` is the close. We map flexibly so minor header variations (e.g.
``Close/Last``) still load.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from src.config import CONFIG, resolve_path
from src.db.repository import (
    insert_prices,
    log_ingestion,
    log_rejects,
    recent_close,
)
from src.ingestion.validation import CleanRow, validate_batch

# Map possible source headers (lowercased) -> canonical field.
_COLUMN_MAP = {
    "date": "date",
    "price": "close",
    "close": "close",
    "close/last": "close",
    "open": "open",
    "high": "high",
    "low": "low",
    "vol.": "volume",
    "volume": "volume",
    "vol": "volume",
}


@dataclass
class IngestReport:
    rows_read: int
    rows_ok: int
    rows_rejected: int
    rows_inserted: int

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return (
            f"read={self.rows_read} valid={self.rows_ok} "
            f"rejected={self.rows_rejected} inserted={self.rows_inserted}"
        )


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        key = str(col).strip().lower().strip('"')
        if key in _COLUMN_MAP:
            renamed[col] = _COLUMN_MAP[key]
    df = df.rename(columns=renamed)
    # Keep only known canonical columns that are present.
    keep = [c for c in ("date", "open", "high", "low", "close", "volume") if c in df.columns]
    return df[keep]


def load_bulk(
    csv_path: str | Path | None = None,
    *,
    source: str = "investing.com",
    engine: Engine | None = None,
) -> IngestReport:
    """Load the Investing.com bulk CSV into ``prices`` via the validation guard."""
    path = Path(csv_path) if csv_path else resolve_path(CONFIG["data"]["raw_csv"])
    if not path.exists():
        raise FileNotFoundError(
            f"Bulk CSV not found at {path}. Export it from Investing.com "
            f"(Karachi 100 -> Historical Data -> max range) and place it there."
        )

    df = pd.read_csv(path, dtype=str)  # parse as strings; the guard coerces types
    df = _normalize_columns(df)
    if "close" not in df.columns or "date" not in df.columns:
        raise ValueError(
            f"CSV at {path} missing required Date/Price columns. Found: {list(df.columns)}"
        )

    raw_rows: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        rec["source"] = source
        raw_rows.append(rec)

    result = validate_batch(raw_rows, prev_close=recent_close(engine))

    clean_dicts = [_to_dict(c, source) for c in result.clean]
    inserted = insert_prices(clean_dicts, engine=engine)

    log_rejects("L1_bulk", result.rejects, engine=engine)
    status = "ok" if result.n_rejected == 0 else "ok_with_rejects"
    log_ingestion(
        "L1_bulk", status, result.n_ok, result.n_rejected,
        message=f"file={path.name}; inserted={inserted}", engine=engine,
    )

    return IngestReport(
        rows_read=len(raw_rows),
        rows_ok=result.n_ok,
        rows_rejected=result.n_rejected,
        rows_inserted=inserted,
    )


def _to_dict(row: CleanRow, source: str) -> dict[str, Any]:
    return {
        "date": row.date,
        "open": row.open,
        "high": row.high,
        "low": row.low,
        "close": row.close,
        "volume": row.volume,
        "source": row.source or source,
    }
