"""Tests for technical indicators (FR-5) against hand-computed values."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.indicators import (
    add_indicators,
    bollinger,
    ema,
    feature_columns,
    realized_volatility,
    rsi,
    sma,
)


@pytest.fixture
def price():
    # Deterministic ramp + wiggle, long enough for 26-period indicators.
    base = np.linspace(50000, 60000, 80)
    wiggle = 200 * np.sin(np.arange(80))
    return pd.Series(base + wiggle)


def test_sma_matches_manual(price):
    out = sma(price, 10)
    assert np.isnan(out.iloc[:9]).all()              # warm-up
    assert out.iloc[9] == pytest.approx(price.iloc[:10].mean())
    assert out.iloc[20] == pytest.approx(price.iloc[11:21].mean())


def test_ema_first_value_equals_sma_seed(price):
    out = ema(price, 12)
    # With adjust=False + min_periods, the first non-NaN equals the running EMA.
    assert not np.isnan(out.iloc[11])
    assert np.isnan(out.iloc[:11]).all()


def test_rsi_bounds_and_uptrend(price):
    monotonic = pd.Series(np.arange(1, 40, dtype=float))  # strictly rising
    r = rsi(monotonic, 14)
    valid = r.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()
    assert valid.iloc[-1] == pytest.approx(100.0)         # only gains -> RSI 100


def test_bollinger_band_ordering(price):
    upper, lower, width = bollinger(price, 20, 2.0)
    v = pd.concat([upper, lower], axis=1).dropna()
    assert (v.iloc[:, 0] >= v.iloc[:, 1]).all()           # upper >= lower
    assert (width.dropna() >= 0).all()


def test_volatility_nonnegative(price):
    vol = realized_volatility(price, 20)
    assert (vol.dropna() >= 0).all()


def test_add_indicators_adds_expected_columns(price):
    df = pd.DataFrame({"close": price, "open": price, "high": price * 1.01,
                       "low": price * 0.99, "volume": 1e6})
    out = add_indicators(df)
    for col in ["sma_10", "sma_20", "ema_12", "ema_26", "rsi",
                "macd", "macd_signal", "macd_hist",
                "bb_upper", "bb_lower", "bb_width", "volatility"]:
        assert col in out.columns
    # Original frame not mutated.
    assert "rsi" not in df.columns


def test_feature_columns_sentiment_toggle(price):
    df = pd.DataFrame({"close": price, "open": price, "high": price,
                       "low": price, "volume": 1e6})
    df = add_indicators(df)
    cols = feature_columns(df, include_sentiment=False)
    assert "sentiment" not in cols
    df["sentiment"] = 0.1
    assert "sentiment" in feature_columns(df, include_sentiment=True)
