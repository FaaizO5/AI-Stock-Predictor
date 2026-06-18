"""Layer 2 daily scraper — PSX DataPortal (FR-2).

Scrapes the latest trading day's KSE-100 OHLCV from the PSX DataPortal
(``dps.psx.com.pk``) and appends it to ``prices`` through the validation guard.

Design (NFR-2 / NFR-3):
  * The pure parser ``parse_daily_html`` is separated from network I/O so it is
    unit-testable offline against a saved fixture.
  * ``fetch_latest_day`` wraps all network access in try/except: on any failure
    (timeout, non-200, empty/JS-rendered page) it logs and returns ``None`` so the
    rest of the system degrades gracefully to the last cached data — it never
    crashes the app.
  * URLs/selectors come from ``config.yaml`` (``sources.psx``), so a page change
    only needs a config edit.

If PSX serves the historical table via JavaScript (so ``requests`` sees no
``<table>``), ``fetch_latest_day`` returns ``None`` and the documented fallback is
to swap in a Selenium/Playwright fetcher behind this same interface.
"""
from __future__ import annotations

from typing import Any

import requests
from bs4 import BeautifulSoup

from src.config import CONFIG
from src.db.repository import (
    insert_prices,
    log_ingestion,
    log_rejects,
    recent_close,
)
from src.ingestion.validation import CleanRow, validate_batch

LAYER = "L2_daily"

# Header tokens (lowercased substrings) mapped to canonical fields.
_HEADER_MAP = {
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "price": "close",
    "ldcp": "open",        # last day close price sometimes used as open ref
    "volume": "volume",
    "vol": "volume",
}


def _psx_cfg() -> dict[str, Any]:
    return CONFIG.get("sources", {}).get("psx", {})


def parse_daily_html(html: str) -> list[dict]:
    """Parse a PSX DataPortal historical/market-summary HTML table.

    Returns a list of raw row dicts with keys ``date, open, high, low, close,
    volume`` (values kept as stripped strings; the validation guard coerces and
    range-checks them). Column mapping is header-name-driven so extra or renamed
    columns are tolerated.
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    if table is None:
        return []

    # Resolve header -> column index.
    headers: list[str] = []
    head = table.find("thead")
    header_cells = (head.find_all(["th", "td"]) if head else
                    (table.find("tr").find_all(["th", "td"]) if table.find("tr") else []))
    for cell in header_cells:
        headers.append(cell.get_text(strip=True).lower())

    col_field: dict[int, str] = {}
    for idx, h in enumerate(headers):
        for token, field in _HEADER_MAP.items():
            if token in h:
                col_field.setdefault(idx, field)
                break

    body = table.find("tbody") or table
    rows: list[dict] = []
    for tr in body.find_all("tr"):
        cells = tr.find_all("td")
        if not cells:
            continue  # skip header row inside tbody-less tables
        rec: dict[str, str] = {}
        for idx, td in enumerate(cells):
            field = col_field.get(idx)
            if field:
                rec[field] = td.get_text(strip=True)
        if rec.get("date") and rec.get("close"):
            rows.append(rec)
    return rows


def fetch_latest_day(symbol: str, session: requests.Session | None = None) -> dict | None:
    """Fetch + parse the most recent trading day for ``symbol`` from PSX DataPortal.

    Returns the newest raw row dict, or ``None`` on any failure (logged). Never
    raises. The DataPortal historical endpoint is queried per ticker.
    """
    cfg = _psx_cfg()
    base = cfg.get("historical_url", "https://dps.psx.com.pk/historical")
    url = f"{base}/{symbol}"
    timeout = cfg.get("request_timeout", 15)
    ua = CONFIG.get("sources", {}).get("user_agent", "PSX-FYP-Research/1.0")
    sess = session or requests.Session()

    try:
        resp = sess.get(url, headers={"User-Agent": ua}, timeout=timeout)
        resp.raise_for_status()
        rows = parse_daily_html(resp.text)
        if not rows:
            log_ingestion(f"{LAYER}:{symbol}", "error", 0, 0,
                          message=f"no table rows parsed from {url} (JS-rendered?)")
            return None
        from src.ingestion.validation import parse_date
        rows_sorted = sorted(rows, key=lambda r: parse_date(r.get("date")) or "")
        return rows_sorted[-1]
    except Exception as exc:  # noqa: BLE001 - graceful degradation (NFR-2)
        log_ingestion(f"{LAYER}:{symbol}", "error", 0, 0, message=f"fetch failed: {exc}")
        return None


def ingest_daily(symbol: str, engine=None) -> dict:
    """Fetch the latest day for ``symbol``, validate, and append to ``prices``.

    Returns ``{symbol, fetched, inserted, rejected}``. Never raises on scrape failure.
    """
    raw = fetch_latest_day(symbol)
    if raw is None:
        return {"symbol": symbol, "fetched": 0, "inserted": 0, "rejected": 0}

    raw = {**raw, "source": "psx_dataportal", "symbol": symbol}
    result = validate_batch([raw], prev_close=recent_close(symbol, engine))

    clean_dicts = [{**_to_dict(c), "symbol": symbol} for c in result.clean]
    inserted = insert_prices(clean_dicts, symbol=symbol, engine=engine)

    log_rejects(f"{LAYER}:{symbol}", result.rejects, engine=engine)
    status = "ok" if result.n_rejected == 0 else "ok_with_rejects"
    log_ingestion(f"{LAYER}:{symbol}", status, result.n_ok, result.n_rejected,
                  message=f"inserted={inserted}", engine=engine)

    return {"symbol": symbol, "fetched": 1, "inserted": inserted, "rejected": result.n_rejected}


def ingest_all_daily(engine=None) -> list[dict]:
    """Ingest the latest day for every active universe symbol."""
    from src.config import universe_symbols
    return [ingest_daily(s["symbol"], engine=engine)
            for s in universe_symbols(include_index=True)]


def _to_dict(row: CleanRow) -> dict[str, Any]:
    return {
        "date": row.date, "open": row.open, "high": row.high, "low": row.low,
        "close": row.close, "volume": row.volume, "source": row.source or "psx_dataportal",
    }
