"""Sentiment scoring — VADER primary, FinBERT optional (FR-4, §7.6).

Scores scraped headlines and aggregates them into a daily sentiment score that
becomes a model feature (recent-window variant only). VADER is used by default
for fast lexicon scoring; FinBERT is left as an optional finance-tuned upgrade
that runs on Colab (heavy transformer dependency, not required here).

Output per day: mean compound score in [-1, 1] plus positive/negative/neutral
counts, upserted into the ``sentiment`` table.
"""
from __future__ import annotations

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.db.repository import read_news, upsert_sentiment

# VADER classification band on the compound score (standard thresholds).
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05

_analyzer: SentimentIntensityAnalyzer | None = None


def _get_analyzer() -> SentimentIntensityAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


def score_text(text: str) -> float:
    """Return the VADER compound sentiment of a single headline in [-1, 1]."""
    if not text:
        return 0.0
    return _get_analyzer().polarity_scores(text)["compound"]


def classify(compound: float) -> str:
    """Map a compound score to pos/neg/neu."""
    if compound >= POS_THRESHOLD:
        return "pos"
    if compound <= NEG_THRESHOLD:
        return "neg"
    return "neu"


def aggregate_daily(news_df: pd.DataFrame, model: str = "vader") -> pd.DataFrame:
    """Aggregate per-headline sentiment into one row per date.

    ``news_df`` needs columns ``date`` and ``headline``. Returns a DataFrame with
    columns: date, model, mean_score, n_headlines, n_pos, n_neg, n_neu.
    """
    if news_df.empty:
        return pd.DataFrame(
            columns=["date", "model", "mean_score", "n_headlines", "n_pos", "n_neg", "n_neu"]
        )

    df = news_df.copy()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df["compound"] = df["headline"].fillna("").map(score_text)
    df["label"] = df["compound"].map(classify)

    grouped = df.groupby("date")
    out = grouped.agg(
        mean_score=("compound", "mean"),
        n_headlines=("compound", "size"),
        n_pos=("label", lambda s: int((s == "pos").sum())),
        n_neg=("label", lambda s: int((s == "neg").sum())),
        n_neu=("label", lambda s: int((s == "neu").sum())),
    ).reset_index()
    out.insert(1, "model", model)
    return out


def run_sentiment(engine=None) -> int:
    """Score all stored news and upsert the daily aggregate. Returns rows written."""
    news_df = read_news(engine=engine)
    daily = aggregate_daily(news_df)
    if daily.empty:
        return 0
    return upsert_sentiment(daily.to_dict(orient="records"), engine=engine)
