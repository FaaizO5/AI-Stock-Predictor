"""Stock Detail — per-company chart, forecast, signal, accuracy, backtest (FR-10/11/14)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import streamlit as st

from _bootstrap import DISCLAIMER
from app.auth import require_login
from src.db.repository import (
    read_backtests,
    read_predictions,
    read_prices,
    read_symbols,
)

user = require_login(st)
st.set_page_config(page_title="Stock Detail", page_icon="🔎", layout="wide")

st.title("🔎 Stock Detail")
st.caption(DISCLAIMER)

syms = read_symbols(active_only=True, include_index=True)
if syms.empty:
    st.warning("No symbols configured.")
    st.stop()

labels = {f"{r['symbol']} — {r['name']}": r["symbol"] for _, r in syms.iterrows()}
choice = st.selectbox("Symbol", list(labels.keys()))
symbol = labels[choice]

prices = read_prices(symbol=symbol)
preds = read_predictions(symbol=symbol)

if prices.empty:
    st.info(f"No price history for {symbol} yet.")
    st.stop()

last_close = float(prices.iloc[-1]["close"])
forecast = preds[preds["actual_close"].isna()]
c1, c2, c3 = st.columns(3)
c1.metric("Last close", f"{last_close:,.2f}")
if not forecast.empty:
    f = forecast.iloc[-1]
    pct = (f["predicted_pct"] or 0.0) * 100
    c2.metric("Next-day forecast", f"{f['predicted_close']:,.2f}", f"{pct:+.2f}%")
    c3.metric("Signal", {"Buy": "🟢 Buy", "Hold": "🟡 Hold", "Sell": "🔴 Sell"}.get(f["signal"], "—"),
              help=f"model: {f['model_name']}")
else:
    c2.info("No forecast yet — run `python -m src.pipeline.predict_eod`.")

st.subheader(f"{symbol} price history")
st.line_chart(prices.set_index("date")["close"], height=320)

# Predicted vs actual on the matured test predictions.
matured = preds[preds["actual_close"].notna()]
if not matured.empty:
    st.subheader("Predicted vs actual (test period)")
    dir_acc = matured["correct_direction"].dropna().mean()
    mape = (matured["abs_error"] / matured["actual_close"]).mean() * 100
    a, b = st.columns(2)
    a.metric("Directional accuracy", f"{dir_acc:.1%}")
    b.metric("MAPE", f"{mape:.2f}%")
    st.line_chart(matured.set_index("target_date")[["predicted_close", "actual_close"]],
                  height=300)

# Backtest (analyst only).
if user["role"] == "analyst":
    bt = read_backtests(symbol=symbol)
    if not bt.empty:
        st.subheader("Backtest vs buy-and-hold (after costs)")
        r = bt.iloc[0]
        x, y, z = st.columns(3)
        x.metric("Strategy return", f"{r['strategy_return']*100:.1f}%",
                 f"{(r['strategy_return']-r['buyhold_return'])*100:+.1f}% vs B&H")
        y.metric("Sharpe", f"{r['sharpe']:.2f}")
        z.metric("Max drawdown", f"{r['max_drawdown']*100:.1f}%")
