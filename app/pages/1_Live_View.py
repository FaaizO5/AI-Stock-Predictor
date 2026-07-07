"""Live View — near real-time value that fetches itself (FR-21, R-8-relaxed).

This page fetches a live quote on its own 60-second refresh — no separate scheduler
process required. The fetch is cached (ttl ≈ live cadence) so reruns never hammer the
source, degrades to the last stored quote on any failure, and stores each fresh quote
so the rest of the app benefits. It is the ONLY page that reaches the network; the
market/forecast tables remain read-only.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from _bootstrap import DISCLAIMER, pick_symbol
from _theme import apply_theme, brand_header, theme_toggle
from app.auth import logout_button, require_login
from src.db.repository import insert_live_quote, read_latest_live
from src.ingestion.live_scraper import fetch_live

st.set_page_config(page_title="Sarmaya — Live", page_icon="🔴", layout="wide")

require_login(st)
apply_theme(st)
theme_toggle(st)
logout_button(st)
st_autorefresh(interval=60_000, key="live_refresh")   # 60s (NFR-1)

brand_header(st, "Live · near real-time")
st.caption(DISCLAIMER)


@st.cache_data(ttl=55, show_spinner=False)
def _live_quote(symbol: str) -> dict | None:
    """Fetch (and cache-store) a fresh quote once per ~live cadence; None on failure."""
    quote = fetch_live(symbol)
    if quote and quote.get("value", 0) > 0:
        try:
            insert_live_quote(quote)
        except Exception:  # noqa: BLE001 - never let a store failure break the view
            pass
    return quote


symbol = pick_symbol(st, key="live_symbol")
quote = _live_quote(symbol)
is_live = quote is not None
if not is_live:
    quote = read_latest_live(symbol=symbol)   # graceful fallback to last stored

if not quote:
    st.info("No live quote available yet — the market may be closed or the source "
            "unreachable. This page retries automatically every 60 seconds.")
else:
    dot = "🔴 Live · refreshes every 60s" if is_live else "⚪ Last known · source unreachable, retrying"
    st.markdown(
        f'<div class="sx-hero"><div class="sx-dot">{symbol} · {dot}</div>'
        f'<div class="lvl">{quote["value"]:,.0f}</div>'
        f'<div class="sx-dot">day high <b style="color:var(--text)">{quote.get("day_high") or 0:,.0f}</b>'
        f' &nbsp;·&nbsp; day low <b style="color:var(--text)">{quote.get("day_low") or 0:,.0f}</b>'
        f' &nbsp;·&nbsp; vol <b style="color:var(--text)">{quote.get("volume") or 0:,.0f}</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Last updated: {quote.get('ts','—')} · source: {quote.get('source','')}")

st.info("This is the only page that fetches from the network. It fetches its own live "
        "quote (cached, auto-retrying) — no separate scheduler command needed.")
