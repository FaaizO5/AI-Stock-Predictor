"""Accuracy — historical predicted-vs-actual + running directional accuracy (FR-11)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import pandas as pd
import streamlit as st

from _bootstrap import pick_symbol
from app.auth import require_login
from src.db.repository import read_predictions

require_login(st)
st.set_page_config(page_title="Accuracy", page_icon="🎯")

st.title("🎯 Model accuracy over time")

symbol = pick_symbol(st, key="acc_symbol")
preds = read_predictions(symbol=symbol)
matured = preds[preds["actual_close"].notna()] if not preds.empty else preds

if matured is None or matured.empty:
    st.info("No matured predictions yet. Predictions get their actuals filled by "
            "`python -m src.pipeline.backfill_actuals` once each target day closes.")
    st.stop()

dir_acc = matured["correct_direction"].dropna().mean()
mape = (matured["abs_error"] / matured["actual_close"]).mean() * 100
c1, c2 = st.columns(2)
c1.metric("Running directional accuracy", f"{dir_acc:.1%}")
c2.metric("Running MAPE", f"{mape:.2f}%")

st.subheader("Predicted vs actual")
chart_df = matured.set_index("target_date")[["predicted_close", "actual_close"]]
st.line_chart(chart_df, height=320)
st.dataframe(matured.tail(30), use_container_width=True)
