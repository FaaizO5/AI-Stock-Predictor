"""Model Compare (analyst) — naive vs ARIMA vs LSTM vs TimeGAN metrics (§9)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import streamlit as st

from _bootstrap import pick_symbol
from app.auth import require_login
from src.db.repository import read_model_metrics

user = require_login(st)
st.set_page_config(page_title="Model Compare", page_icon="📊")

if user["role"] != "analyst":
    st.warning("The model comparison is for analyst accounts.")
    st.stop()

st.title("📊 Model comparison")
st.caption("Every model is measured against the naive baseline. Honest target: "
           "55–62% directional accuracy; >68% on unseen data signals leakage.")

symbol = pick_symbol(st, key="cmp_symbol")
metrics = read_model_metrics(symbol=symbol)
if metrics.empty:
    st.info("No metrics yet. Run `python -m src.pipeline.train` to populate `model_metrics`.")
    st.stop()

latest = (metrics[metrics["split"] == "test"]
          .sort_values("created_at")
          .groupby("model_name", as_index=False)
          .last())
show = latest[["model_name", "model_version", "rmse", "mae", "mape", "dir_acc", "p_value"]]
st.dataframe(show.style.format({"rmse": "{:.1f}", "mae": "{:.1f}", "mape": "{:.2f}",
                                "dir_acc": "{:.3f}", "p_value": "{:.4f}"}),
             use_container_width=True)
st.bar_chart(latest.set_index("model_name")["dir_acc"], height=300)
