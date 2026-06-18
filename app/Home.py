"""Dashboard home — today's forecast, direction, and Buy/Hold/Sell signal (FR-10).

Read-only: every value comes from the SQLite DB via ``src.db.repository``. The app
never scrapes or trains — the background scheduler / pipeline own those writes.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401  (sys.path + DISCLAIMER)
import streamlit as st

from _bootstrap import DISCLAIMER
from app.auth import logout_button, require_login
from src.db.repository import read_predictions, read_prices

st.set_page_config(page_title="PSX KSE-100 Forecast", page_icon="📈", layout="wide")

user = require_login(st)
logout_button(st)

st.title("📈 PSX KSE-100 — Daily Forecast")
st.caption(DISCLAIMER)
st.sidebar.success(f"Signed in as {user['username']} ({user['role']})")

prices = read_prices()
preds = read_predictions()

if prices.empty:
    st.warning("No price data yet. Run `python -m src.pipeline.load_bulk`.")
    st.stop()

last_close = float(prices.iloc[-1]["close"])
last_date = str(prices.iloc[-1]["date"])[:10]

col1, col2, col3 = st.columns(3)
col1.metric("Last close", f"{last_close:,.0f}", help=f"as of {last_date}")

if not preds.empty:
    latest = preds.iloc[-1]
    pct = (latest["predicted_pct"] or 0.0) * 100
    direction = "▲ Up" if pct >= 0 else "▼ Down"
    col2.metric("Next-day forecast", f"{latest['predicted_close']:,.0f}",
                f"{pct:+.2f}%  {direction}")
    signal = latest["signal"] or "Hold"
    color = {"Buy": "🟢", "Hold": "🟡", "Sell": "🔴"}.get(signal, "🟡")
    col3.metric("Signal", f"{color} {signal}",
                help=f"model: {latest['model_name']} ({latest['model_version']})")
else:
    col2.info("No forecast logged yet — run `python -m src.pipeline.predict_eod` "
              "(wired in Step 6).")

st.subheader("KSE-100 history")
st.line_chart(prices.set_index("date")["close"], height=320)

st.caption("Pages: Live View · Sentiment · Accuracy · (analyst) Backtest · Model Compare")
