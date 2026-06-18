"""Layer 3 live scraper — current KSE-100 value (FR-3).

Scrapes the live index value, day high/low, and volume from the PSX DataPortal on
a 60-second cadence (driven by the background scheduler, never by Streamlit). Like
the other scrapers, the pure parser is separated from network I/O and ``fetch_live``
degrades gracefully (returns ``None`` on any failure) so the live view falls back
to the last cached quote (NFR-2).

PSX exposes an intraday timeseries JSON endpoint; we try that first and fall back
to parsing the landing page. URLs come from ``config.yaml`` (``sources.psx``).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import requests

from src.config import CONFIG
from src.db.repository import insert_live_quote, log_ingestion

LAYER = "L3_live"


def _psx_cfg() -> dict:
    return CONFIG.get("sources", {}).get("psx", {})


def parse_timeseries_json(payload: str) -> dict | None:
    """Parse the PSX intraday timeseries JSON into a live quote.

    Expected shape: ``{"status":..., "data": [[epoch, value, volume], ...]}`` with
    the latest tick last. Returns ``{value, day_high, day_low, volume}`` or None.
    """
    try:
        obj = json.loads(payload)
    except (ValueError, TypeError):
        return None
    data = obj.get("data") if isinstance(obj, dict) else None
    if not data:
        return None
    values = [row[1] for row in data if len(row) >= 2 and row[1] is not None]
    if not values:
        return None
    last = data[-1]
    volume = last[2] if len(last) >= 3 else None
    return {
        "value": float(values[-1]),
        "day_high": float(max(values)),
        "day_low": float(min(values)),
        "volume": int(volume) if volume is not None else None,
    }


def fetch_live(symbol: str, session: requests.Session | None = None) -> dict | None:
    """Fetch the current quote for ``symbol``. Returns a quote dict or None (logged)."""
    cfg = _psx_cfg()
    base = cfg.get("timeseries_url", "https://dps.psx.com.pk/timeseries/int/KSE100")
    # The timeseries endpoint is per-ticker; swap the trailing symbol segment.
    url = base.rsplit("/", 1)[0] + f"/{symbol}"
    timeout = cfg.get("request_timeout", 15)
    ua = CONFIG.get("sources", {}).get("user_agent", "PSX-FYP-Research/1.0")
    sess = session or requests.Session()
    try:
        resp = sess.get(url, headers={"User-Agent": ua}, timeout=timeout)
        resp.raise_for_status()
        quote = parse_timeseries_json(resp.text)
        if quote is None:
            log_ingestion(f"{LAYER}:{symbol}", "error", 0, 0, message=f"no live data from {url}")
            return None
        quote["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        quote["source"] = "psx_dataportal"
        quote["symbol"] = symbol
        return quote
    except Exception as exc:  # noqa: BLE001 - graceful degradation (NFR-2)
        log_ingestion(f"{LAYER}:{symbol}", "error", 0, 0, message=f"live fetch failed: {exc}")
        return None


def poll_once(symbol: str, engine=None) -> dict:
    """Fetch one live quote for ``symbol`` and store it. Returns ``{symbol, fetched, stored}``."""
    quote = fetch_live(symbol)
    if quote is None or quote.get("value", 0) <= 0:
        return {"symbol": symbol, "fetched": 0, "stored": 0}
    quote = {**quote, "symbol": symbol}   # ensure symbol is stamped
    insert_live_quote(quote, engine=engine)
    log_ingestion(f"{LAYER}:{symbol}", "ok", 1, 0, message=f"value={quote['value']}", engine=engine)
    return {"symbol": symbol, "fetched": 1, "stored": 1}


def poll_all(engine=None) -> list[dict]:
    """Poll a live quote for every active universe symbol."""
    from src.config import universe_symbols
    return [poll_once(s["symbol"], engine=engine)
            for s in universe_symbols(include_index=True)]
