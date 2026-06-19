"""Sentiment — daily news sentiment trend + recent headlines (FR-10)."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import streamlit as st

from app.auth import require_login
from src.db.repository import read_news, read_sentiment

user = require_login(st)
st.set_page_config(page_title="Sentiment", page_icon="📰")

if user["role"] != "analyst":
    st.warning("The sentiment view is for analyst accounts.")
    st.stop()

st.title("📰 News sentiment")
st.caption("Sentiment is an enhancement, not a hard dependency; history is shallow (~1–2 yrs).")

sent = read_sentiment()
if sent.empty:
    st.info("No sentiment yet. Scrape news then score it: the news scraper + "
            "`src.features.sentiment.run_sentiment()` populate this.")
else:
    st.subheader("Daily mean sentiment")
    st.line_chart(sent.set_index("date")["mean_score"], height=300)
    st.dataframe(sent.tail(30), use_container_width=True)

st.subheader("Recent headlines")
news = read_news()
if news.empty:
    st.caption("No headlines stored yet.")
else:
    st.dataframe(news.tail(20)[["date", "source", "headline"]], use_container_width=True)
