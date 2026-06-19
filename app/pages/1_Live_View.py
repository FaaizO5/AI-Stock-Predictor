"""Live View — current KSE-100 value, 60s auto-refresh, reads DB only (FR-10, R-8)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from _bootstrap import DISCLAIMER, pick_symbol
from app.auth import require_login
from src.db.repository import read_latest_live

require_login(st)
st.set_page_config(page_title="Live View", page_icon="🔴")
st_autorefresh(interval=60_000, key="live_refresh")   # 60s (NFR-1)

st.title("🔴 Live View (near real-time)")
st.caption(DISCLAIMER)

symbol = pick_symbol(st, key="live_symbol")
quote = read_latest_live(symbol=symbol)
if not quote:
    st.info("No live quote yet. Start the scheduler in a separate process: "
            "`python -m src.scheduler.runner` (writes to the DB; this page only reads).")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Value", f"{quote['value']:,.0f}")
    c2.metric("Day high", f"{quote.get('day_high') or 0:,.0f}")
    c3.metric("Day low", f"{quote.get('day_low') or 0:,.0f}")
    st.caption(f"Last updated: {quote['ts']} · source: {quote.get('source','')}")

st.info("This page only **reads** the DB. The 60-second scraping loop runs in a "
        "separate scheduler process (or GitHub Actions on Cloud), never inside Streamlit.")
