"""Backtest (analyst) — cumulative signal return vs buy-and-hold, after costs (FR-14)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import pandas as pd
import streamlit as st

from app.auth import require_login
from src.db.repository import read_model_metrics
from sqlalchemy import text
from src.db.repository import get_ready_engine

user = require_login(st)
st.set_page_config(page_title="Backtest", page_icon="💹")

if user["role"] != "analyst":
    st.warning("The backtest view is for analyst accounts. Log in as an analyst to view it.")
    st.stop()

st.title("💹 Signal backtest vs buy-and-hold")
st.caption("Cost-adjusted. A model can be directionally accurate yet still lose money after costs.")

engine = get_ready_engine()
with engine.connect() as conn:
    bt = pd.read_sql(text("SELECT * FROM backtests ORDER BY created_at DESC"), conn)

if bt.empty:
    st.info("No backtest results yet. Step 6 wires `src.pipeline` to run the backtest "
            "and store results here (table `backtests`).")
else:
    latest = bt.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Strategy return", f"{latest['strategy_return']*100:.1f}%",
              f"{(latest['strategy_return']-latest['buyhold_return'])*100:+.1f}% vs B&H")
    c2.metric("Sharpe", f"{latest['sharpe']:.2f}")
    c3.metric("Max drawdown", f"{latest['max_drawdown']*100:.1f}%")
    st.dataframe(bt, use_container_width=True)
