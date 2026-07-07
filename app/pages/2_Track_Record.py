"""Track Record — how Sarmaya's past forecasts actually did (FR-12, honesty).

Turns "trust us" into "here is our real record": every matured forecast across the
universe, its realized directional-accuracy over time, and the most recent calls with
a plain hit/miss. Read-only.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from _bootstrap import DISCLAIMER
from _theme import ACCENT_B, apply_theme, brand_header, chart_layout, theme_toggle
from app.auth import logout_button, require_login
from src.db.repository import read_matured_predictions

st.set_page_config(page_title="Sarmaya — Track Record", page_icon="📊", layout="wide")

require_login(st)
apply_theme(st)
theme_toggle(st)
logout_button(st)

brand_header(st, "Track record · how our calls actually did")
st.caption(DISCLAIMER)

df = read_matured_predictions()
df = df.dropna(subset=["correct_direction"]) if not df.empty else df
if df.empty:
    st.info("No matured forecasts yet. Once logged forecasts reach their target date and "
            "`backfill_actuals` runs, the realized track record appears here.")
    st.stop()

overall = float(df["correct_direction"].mean())
n = len(df)
mape = float((df["abs_error"] / df["actual_close"]).mean() * 100)

c1, c2, c3 = st.columns(3)
c1.metric("Realized directional accuracy", f"{overall:.1%}", help="over all matured calls")
c2.metric("Forecasts scored", f"{n:,}")
c3.metric("Average MAPE", f"{mape:.2f}%")

verdict = ("above a coin flip" if overall > 0.5 else "no better than a coin flip")
st.caption(f"Across **{n:,}** realized next-day calls the model was directionally correct "
           f"**{overall:.1%}** of the time — {verdict}. We show this openly rather than "
           "headlining a cherry-picked number.")

# --- realized accuracy over time --------------------------------------------
daily = (df.groupby("target_date")["correct_direction"].mean().sort_index())
roll = daily.rolling(10, min_periods=3).mean()
fig = go.Figure()
fig.add_trace(go.Scatter(x=pd.to_datetime(roll.index), y=roll.values, mode="lines",
                         line=dict(color=ACCENT_B, width=2), name="10-day rolling accuracy"))
fig.add_hline(y=0.5, line=dict(color="rgba(148,163,184,0.5)", width=1, dash="dash"),
              annotation_text="coin flip", annotation_position="top left")
fig.update_layout(**chart_layout(st, 320))
fig.update_yaxes(tickformat=".0%")
st.markdown("#### Realized directional accuracy over time")
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# --- most recent calls -------------------------------------------------------
st.markdown("#### Most recent calls")
recent = df.head(40).copy()
recent["hit"] = recent["correct_direction"].map({1: "✅ hit", 0: "❌ miss"})
recent["predicted %"] = (recent["predicted_pct"] * 100).map(lambda v: f"{v:+.2f}%")
recent["predicted"] = recent["predicted_close"].map(lambda v: f"{v:,.2f}")
recent["actual"] = recent["actual_close"].map(lambda v: f"{v:,.2f}")
st.dataframe(
    recent[["symbol", "target_date", "predicted", "actual", "predicted %", "signal", "hit"]]
    .rename(columns={"target_date": "date"}),
    use_container_width=True, hide_index=True,
)
