"""Dashboard home — Binance-style market overview (FR-10).

Shows the KSE-100 index card plus a sortable table of every stock in the universe
with its last close, next-day predicted % and Buy/Hold/Sell signal. Selecting a
stock jumps to the Stock Detail page. Read-only: all values come from the DB via
``src.db.repository``; the app never scrapes or trains.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  (sys.path + DISCLAIMER)
import streamlit as st

from _bootstrap import DISCLAIMER
from app.auth import logout_button, require_login
from src.db.repository import read_market_overview

st.set_page_config(page_title="PSX Stock Forecast", page_icon="📈", layout="wide")

user = require_login(st)
logout_button(st)

st.title("📈 PSX Market — Forecasts & Signals")
st.caption(DISCLAIMER)
st.sidebar.success(f"Signed in as {user['username']} ({user['role']})")

overview = read_market_overview()
if overview.empty:
    st.warning("No data yet. Run `python -m src.pipeline.load_bulk` then "
               "`python -m src.pipeline.predict_eod`.")
    st.stop()

index_row = overview[overview["is_index"] == 1]
stocks = overview[overview["is_index"] == 0].copy()

# --- index overview card -----------------------------------------------------
if not index_row.empty:
    r = index_row.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{r['name']} ({r['symbol']})",
              f"{r['last_close']:,.0f}" if r["last_close"] else "—")
    if r["predicted_pct"] is not None:
        c2.metric("Next-day forecast", f"{r['predicted_close']:,.0f}",
                  f"{r['predicted_pct']*100:+.2f}%")
        c3.metric("Signal", r["signal"] or "—")

st.divider()
st.subheader("Stocks")

# --- helpers for display -----------------------------------------------------
def _fmt_signal(s: str | None) -> str:
    return {"Buy": "🟢 Buy", "Hold": "🟡 Hold", "Sell": "🔴 Sell"}.get(s, "—")


if stocks.empty:
    st.info("No stocks loaded. Check the universe in config.yaml.")
else:
    disp = stocks.copy()
    disp["pred_%"] = disp["predicted_pct"].map(
        lambda v: f"{v*100:+.2f}%" if v is not None else "—")
    disp["signal"] = disp["signal"].map(_fmt_signal)
    disp["last_close"] = disp["last_close"].map(
        lambda v: f"{v:,.2f}" if v is not None else "—")
    disp = disp.rename(columns={"symbol": "Symbol", "name": "Name",
                                "last_close": "Last", "pred_%": "Pred Δ",
                                "signal": "Signal", "model": "Model"})
    st.dataframe(disp[["Symbol", "Name", "Last", "Pred Δ", "Signal", "Model"]],
                 use_container_width=True, hide_index=True)

    st.caption("Open the **Stock Detail** page (sidebar) to see a company's chart, "
               "forecast, accuracy, and backtest.")
