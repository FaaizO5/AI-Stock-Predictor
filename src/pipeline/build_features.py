"""Build the model-ready feature frame: prices (+ indicators, + sentiment).

Pipeline entrypoint (``python -m src.pipeline.build_features``). Produces two
cached variants under ``data/processed/`` (§3.4):
  * ``features_price_only.csv``      — full price history + technical indicators
  * ``features_price_sentiment.csv`` — the above + daily sentiment (recent window)

Indicator warm-up rows containing NaN are dropped so every cached row is complete.
``build_feature_frame`` is also imported directly by the modelling step.
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine

from src.config import resolve_path, seed_everything
from src.db.repository import read_prices, read_sentiment
from src.db.schema import init_db
from src.features.indicators import add_indicators, feature_columns


def _iso(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d")


def build_feature_frame(engine: Engine | None = None,
                        include_sentiment: bool = False) -> pd.DataFrame:
    """Return a clean, indicator-enriched feature frame sorted by date.

    With ``include_sentiment=True`` the daily sentiment ``mean_score`` is merged in
    as a ``sentiment`` column (missing days filled neutral = 0.0), per the
    price+sentiment variant.
    """
    prices = read_prices(engine=engine)
    if prices.empty:
        raise RuntimeError("prices table is empty — run `python -m src.pipeline.load_bulk` first.")

    prices = prices.sort_values("date").reset_index(drop=True)
    prices["date"] = _iso(prices["date"])

    df = add_indicators(prices, price_col="close")

    if include_sentiment:
        sent = read_sentiment(engine=engine)
        if not sent.empty:
            sent = sent[["date", "mean_score"]].copy()
            sent["date"] = _iso(sent["date"])
            df = df.merge(sent, on="date", how="left")
            df["sentiment"] = df["mean_score"].fillna(0.0)
            df = df.drop(columns=["mean_score"])
        else:
            df["sentiment"] = 0.0

    # Drop indicator warm-up rows (leading NaNs). Causal indicators only.
    feat_cols = feature_columns(df, include_sentiment=include_sentiment)
    df = df.dropna(subset=feat_cols).reset_index(drop=True)
    return df


def main() -> int:
    seed_everything()
    init_db()

    out_dir = resolve_path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Feature build")
    print("-" * 60)
    for variant, with_sent in (("price_only", False), ("price_sentiment", True)):
        df = build_feature_frame(include_sentiment=with_sent)
        path = out_dir / f"features_{variant}.csv"
        df.to_csv(path, index=False)
        n_feats = len(feature_columns(df, include_sentiment=with_sent))
        print(f"  {variant:16s}: {len(df):5d} rows x {n_feats} features -> {path.name}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
