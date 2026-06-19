"""Real historical backfill — PSX DataPortal EOD timeseries (FR-1, real-data path).

Replaces the synthetic bulk CSV with genuine per-symbol daily history pulled from
the verified PSX DataPortal endpoint::

    GET https://dps.psx.com.pk/timeseries/eod/<SYMBOL>
    -> {"status":1, "data": [[unix_ts, close, volume, open], ...]}  (newest first)

Returns ~5 years of daily close + volume (+ best-effort open) per symbol. No
high/low are provided, which is fine: every technical indicator we use is
close-based. Each row passes the validation guard before storage; failures are
logged and skipped (NFR-2). Network/parse errors degrade gracefully to ``[]``.
"""
from __future__ import annotations

import datetime as dt
import json

import requests
from sqlalchemy import Engine

from src.config import CONFIG, universe_symbols
from src.ingestion.bulk_loader import IngestReport
from src.ingestion.validation import CleanRow, validate_batch
from src.db.repository import insert_prices, log_ingestion, log_rejects, recent_close

LAYER = "L1_eod"


def _psx_cfg() -> dict:
    return CONFIG.get("sources", {}).get("psx", {})


def parse_eod_json(payload: str) -> list[dict]:
    """Parse the EOD timeseries JSON into raw price-row dicts.

    Row shape ``[ts, close, volume, open]``. We keep close + volume (reliable) and
    open (best-effort); high/low are absent. Returns chronological raw dicts.
    """
    try:
        obj = json.loads(payload)
    except (ValueError, TypeError):
        return []
    data = obj.get("data") if isinstance(obj, dict) else None
    if not data:
        return []
    rows: list[dict] = []
    for row in data:
        if len(row) < 3 or row[1] is None:
            continue
        ts, close, volume = row[0], row[1], row[2]
        open_ = row[3] if len(row) >= 4 else None
        date = dt.datetime.utcfromtimestamp(int(ts)).strftime("%Y-%m-%d")
        rows.append({"date": date, "open": open_, "high": None, "low": None,
                     "close": close, "volume": volume})
    return rows


def fetch_eod(symbol: str, session: requests.Session | None = None) -> list[dict]:
    """Fetch + parse a symbol's EOD history. Returns ``[]`` on any failure (logged)."""
    cfg = _psx_cfg()
    base = cfg.get("eod_url", "https://dps.psx.com.pk/timeseries/eod")
    url = f"{base}/{symbol}"
    ua = CONFIG.get("sources", {}).get("user_agent", "Mozilla/5.0")
    timeout = cfg.get("request_timeout", 20)
    sess = session or requests.Session()
    try:
        resp = sess.get(url, headers={"User-Agent": ua}, timeout=timeout)
        resp.raise_for_status()
        rows = parse_eod_json(resp.text)
        if not rows:
            log_ingestion(f"{LAYER}:{symbol}", "error", 0, 0, message=f"no EOD data from {url}")
        return rows
    except Exception as exc:  # noqa: BLE001 - graceful degradation (NFR-2)
        log_ingestion(f"{LAYER}:{symbol}", "error", 0, 0, message=f"eod fetch failed: {exc}")
        return []


def load_symbol_history(symbol: str, engine: Engine | None = None) -> IngestReport:
    """Pull a symbol's real EOD history through the validation guard into ``prices``."""
    raw_rows = fetch_eod(symbol)
    for r in raw_rows:
        r["source"] = "psx_eod"
        r["symbol"] = symbol
    result = validate_batch(raw_rows, prev_close=recent_close(symbol, engine))
    clean = [{**_to_dict(c), "symbol": symbol} for c in result.clean]
    inserted = insert_prices(clean, symbol=symbol, engine=engine)
    log_rejects(f"{LAYER}:{symbol}", result.rejects, engine=engine)
    log_ingestion(f"{LAYER}:{symbol}", "ok" if not result.rejects else "ok_with_rejects",
                  result.n_ok, result.n_rejected, message=f"inserted={inserted}", engine=engine)
    return IngestReport(len(raw_rows), result.n_ok, result.n_rejected, inserted)


def load_all_history(engine: Engine | None = None) -> dict[str, IngestReport]:
    """Backfill real EOD history for every universe symbol."""
    return {s["symbol"]: load_symbol_history(s["symbol"], engine=engine)
            for s in universe_symbols(include_index=True)}


def _to_dict(row: CleanRow) -> dict:
    return {"date": row.date, "open": row.open, "high": row.high, "low": row.low,
            "close": row.close, "volume": row.volume, "source": row.source or "psx_eod"}
