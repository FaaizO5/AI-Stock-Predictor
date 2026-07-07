"""Stock Detail — per-company chart, forecast range, signal, accuracy, backtest
(FR-10/11/14), in the modern glass theme with interactive Plotly charts."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from _bootstrap import DISCLAIMER
from _theme import (
    ACCENT_B,
    ACCENT_C,
    apply_theme,
    brand_header,
    chart_layout,
    theme_toggle,
)
from app.auth import logout_button, require_login
from src.db.repository import (
    read_backtests,
    read_model_metrics,
    read_predictions,
    read_prices,
    read_symbols,
)
from src.evaluation.trust import resolve_band, trust_level

st.set_page_config(page_title="Sarmaya — Stock Detail", page_icon="🔎", layout="wide")

require_login(st)
apply_theme(st)
theme_toggle(st)
logout_button(st)

brand_header(st, "Company detail")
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
last_date = str(prices.iloc[-1]["date"])[:10]

_met = read_model_metrics(symbol=symbol)
_latest = _met.iloc[-1] if not _met.empty else None
rmse = float(_latest["rmse"]) if _latest is not None else None
dir_acc = float(_latest["dir_acc"]) if _latest is not None else None
p_value = float(_latest["p_value"]) if _latest is not None else None

forecast = preds[preds["actual_close"].isna()]
c1, c2, c3 = st.columns(3)
c1.metric("Last close", f"{last_close:,.2f}", help=f"as of {last_date}")
frow = None
flo = fhi = None
if not forecast.empty:
    frow = forecast.iloc[-1]
    pct = (frow["predicted_pct"] or 0.0) * 100
    flo, fhi = resolve_band(frow.get("predicted_low"), frow.get("predicted_high"),
                            frow["predicted_close"], rmse)
    band = f"{flo:,.2f} – {fhi:,.2f}" if flo is not None else f"{frow['predicted_close']:,.2f}"
    c2.metric("Next-day forecast range", band, f"{pct:+.2f}%",
              help="ARIMA 80% prediction interval (genuine model uncertainty)")
    t = trust_level(dir_acc, p_value)
    sig_txt = {"Buy": "🟢 Buy", "Hold": "🟡 Hold", "Sell": "🔴 Sell"}.get(frow["signal"], "—")
    c3.metric("Signal", sig_txt if t.show_signal else "🔒 hidden")
    st.caption(f"Model trust: {t.emoji} **{t.label}** — {t.reason}")
else:
    c2.info("No forecast yet — run `python -m src.pipeline.predict_eod`.")

# --- interactive price history + forecast band -------------------------------
st.markdown(f"#### {symbol} price history")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=pd.to_datetime(prices["date"]), y=prices["close"], mode="lines",
    line=dict(color=ACCENT_B, width=2), name="Close",
    hovertemplate="%{x|%b %d, %Y}<br><b>%{y:,.2f}</b><extra></extra>"))
if frow is not None and flo is not None:
    fdate = pd.to_datetime(frow["target_date"])
    fc = float(frow["predicted_close"])
    fig.add_trace(go.Scatter(
        x=[fdate], y=[fc], mode="markers",
        marker=dict(color=ACCENT_C, size=10, line=dict(color="white", width=1)),
        error_y=dict(type="data", symmetric=False, array=[fhi - fc], arrayminus=[fc - flo],
                     color=ACCENT_C, thickness=2, width=6),
        name="Next-day forecast (ARIMA 80% interval)",
        hovertemplate="%{x|%b %d}<br>forecast <b>%{y:,.2f}</b><extra></extra>"))
fig.update_layout(**chart_layout(st, 380))
fig.update_xaxes(rangeslider_visible=True, showspikes=True, spikethickness=1)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# --- predicted vs actual (matured test predictions) --------------------------
matured = preds[preds["actual_close"].notna()]
if not matured.empty:
    st.markdown("#### Predicted vs actual (test period)")
    a, b = st.columns(2)
    a.metric("Directional accuracy", f"{matured['correct_direction'].dropna().mean():.1%}")
    b.metric("MAPE", f"{(matured['abs_error'] / matured['actual_close']).mean() * 100:.2f}%")
    pv = go.Figure()
    md = pd.to_datetime(matured["target_date"])
    pv.add_trace(go.Scatter(x=md, y=matured["actual_close"], mode="lines",
                            line=dict(color=ACCENT_B, width=2), name="Actual"))
    pv.add_trace(go.Scatter(x=md, y=matured["predicted_close"], mode="lines",
                            line=dict(color=ACCENT_C, width=2, dash="dot"), name="Predicted"))
    pv.update_layout(**chart_layout(st, 320))
    st.plotly_chart(pv, use_container_width=True, config={"displayModeBar": False})

# --- backtest ----------------------------------------------------------------
bt = read_backtests(symbol=symbol)
if not bt.empty:
    st.markdown("#### Backtest vs buy-and-hold (after costs)")
    r = bt.iloc[0]
    x, y, z = st.columns(3)
    x.metric("Strategy return", f"{r['strategy_return']*100:.1f}%",
             f"{(r['strategy_return']-r['buyhold_return'])*100:+.1f}% vs B&H")
    y.metric("Sharpe", f"{r['sharpe']:.2f}")
    z.metric("Max drawdown", f"{r['max_drawdown']*100:.1f}%")
