"""CLI: populate each universe symbol's sector from the PSX symbol directory.

The PSX DataPortal exposes a full listing at ``/symbols`` as JSON
(``[{symbol, name, sectorName, isETF, isDebt}, ...]``). We fetch it once and set
the ``sector`` column for every symbol already in our universe, so the dashboard
market page can filter/group by sector. Read-only against PSX; degrades gracefully
if the endpoint is unreachable (leaves sectors untouched).

Usage::

    python -m src.pipeline.load_sectors
"""
from __future__ import annotations

import json

import requests

from src.config import CONFIG, symbol_list
from src.db.repository import upsert_sectors
from src.db.schema import init_db


def fetch_sector_map(session: requests.Session | None = None) -> dict[str, str]:
    """Return ``{symbol: sectorName}`` from the PSX symbol directory ({} on failure)."""
    cfg = CONFIG.get("sources", {}).get("psx", {})
    base = cfg.get("eod_url", "https://dps.psx.com.pk/timeseries/eod").rsplit("/", 2)[0]
    url = f"{base}/symbols"
    ua = CONFIG.get("sources", {}).get("user_agent", "Mozilla/5.0")
    timeout = cfg.get("request_timeout", 20)
    sess = session or requests.Session()
    try:
        resp = sess.get(url, headers={"User-Agent": ua}, timeout=timeout)
        resp.raise_for_status()
        data = json.loads(resp.text)
    except Exception:  # noqa: BLE001 - graceful degradation (NFR-2)
        return {}
    out: dict[str, str] = {}
    for row in data if isinstance(data, list) else []:
        sym, sector = row.get("symbol"), row.get("sectorName")
        if sym and sector:
            out[sym] = sector.title()
    return out


def load_sectors() -> int:
    """Set sectors for the current universe. Returns rows updated."""
    init_db()
    sector_map = fetch_sector_map()
    if not sector_map:
        return 0
    universe = set(symbol_list(include_index=True))
    scoped = {s: sector_map[s] for s in universe if s in sector_map}
    return upsert_sectors(scoped)


def main() -> int:
    n = load_sectors()
    print(f"updated sector for {n} symbol(s)" if n else
          "no sectors updated (PSX unreachable or no matches)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
