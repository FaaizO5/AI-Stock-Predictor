"""News scraper — Business Recorder / Dawn Business headlines (FR-4).

Scrapes financial-news headlines for sentiment analysis. Like the price scrapers,
the pure parser ``parse_news_html`` is separated from network I/O so it is
testable offline, and ``fetch_headlines`` degrades gracefully (returns ``[]`` on
any failure) so a news-site change never crashes the app (NFR-2, NFR-3, R-3).

History caveat (FSD §3.4): headline archives are shallow (~1-2 years), so the
sentiment series will cover only recent dates. Sentiment is an enhancement, never
a hard dependency.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from src.config import CONFIG
from src.db.repository import insert_news

LAYER = "news"


def _news_cfg() -> dict:
    return CONFIG.get("sources", {}).get("news", {})


def parse_news_html(html: str, source: str, base_url: str = "",
                    on_date: str | None = None) -> list[dict]:
    """Extract headlines from a news listing page.

    Returns dicts with keys ``date, source, headline, url``. Heuristic and
    resilient: collects anchor tags whose text looks like a headline (reasonably
    long), which works across Business Recorder / Dawn list markup without
    brittle per-site selectors.
    """
    soup = BeautifulSoup(html, "lxml")
    on_date = on_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    seen: set[str] = set()
    items: list[dict] = []

    # Prefer headings, then fall back to anchors with substantial text.
    candidates = soup.find_all(["h1", "h2", "h3"]) + soup.find_all("a")
    for el in candidates:
        a = el if el.name == "a" else el.find("a")
        text = (a.get_text(strip=True) if a else el.get_text(strip=True))
        href = a.get("href") if a and a.has_attr("href") else ""
        if not text or len(text) < 25:  # filter nav/boilerplate
            continue
        url = urljoin(base_url, href) if href else ""
        key = url or text
        if key in seen:
            continue
        seen.add(key)
        items.append({"date": on_date, "source": source,
                      "headline": text, "url": url or f"{source}:{text[:60]}"})
    return items


def fetch_headlines(session: requests.Session | None = None,
                    on_date: str | None = None) -> list[dict]:
    """Fetch headlines from all configured news sources. Never raises; returns the
    combined list (possibly empty on failure)."""
    cfg = _news_cfg()
    ua = CONFIG.get("sources", {}).get("user_agent", "PSX-FYP-Research/1.0")
    timeout = cfg.get("request_timeout", 15)
    sess = session or requests.Session()
    sources = {
        "business_recorder": cfg.get("business_recorder"),
        "dawn_business": cfg.get("dawn_business"),
    }

    all_items: list[dict] = []
    for source, url in sources.items():
        if not url:
            continue
        try:
            resp = sess.get(url, headers={"User-Agent": ua}, timeout=timeout)
            resp.raise_for_status()
            all_items.extend(parse_news_html(resp.text, source, base_url=url, on_date=on_date))
        except Exception:  # noqa: BLE001 - graceful degradation (NFR-2)
            continue
    return all_items


def scrape_and_store(engine=None, on_date: str | None = None) -> dict:
    """Fetch headlines and store new ones. Returns ``{fetched, inserted}``."""
    items = fetch_headlines(on_date=on_date)
    inserted = insert_news(items, engine=engine)
    return {"fetched": len(items), "inserted": inserted}
