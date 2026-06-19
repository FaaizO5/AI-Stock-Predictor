"""Technical indicators (FR-5).

All indicators are *causal* (computed only from the current and prior rows) so they
introduce no look-ahead leakage when later combined with windowing and a
chronological split (§7.7). Parameters come from ``config.yaml``.

Indicators: SMA, EMA, RSI, MACD (+ signal + histogram), Bollinger Bands (+ width),
and rolling realized volatility.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONFIG


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI in [0, 100]."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 (only gains), RSI saturates at 100.
    out = out.where(avg_loss != 0.0, 100.0)
    return out


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
         ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (macd_line, signal_line, histogram)."""
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd_line, signal_line, macd_line - signal_line


def bollinger(series: pd.Series, period: int = 20, num_std: float = 2.0
              ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (upper_band, lower_band, band_width)."""
    mid = sma(series, period)
    std = series.rolling(window=period, min_periods=period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid
    return upper, lower, width


def realized_volatility(series: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standard deviation of daily returns."""
    returns = series.pct_change()
    return returns.rolling(window=window, min_periods=window).std()


def add_indicators(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Append all configured indicators as columns to a price DataFrame.

    Input must contain ``price_col`` (and is assumed sorted ascending by date).
    Returns a new DataFrame; the original is not mutated.
    """
    cfg = CONFIG["features"]["indicators"]
    out = df.copy()
    price = out[price_col]

    for w in cfg["sma_windows"]:
        out[f"sma_{w}"] = sma(price, w)
    for s in cfg["ema_windows"]:
        out[f"ema_{s}"] = ema(price, s)

    out["rsi"] = rsi(price, cfg["rsi_period"])

    m = cfg["macd"]
    macd_line, signal_line, hist = macd(price, m["fast"], m["slow"], m["signal"])
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = hist

    b = cfg["bollinger"]
    upper, lower, width = bollinger(price, b["period"], b["num_std"])
    out["bb_upper"] = upper
    out["bb_lower"] = lower
    out["bb_width"] = width

    out["volatility"] = realized_volatility(price, cfg["volatility_window"])
    return out


def feature_columns(df: pd.DataFrame, include_sentiment: bool = False) -> list[str]:
    """Ordered list of model-input feature columns present in ``df``.

    Price (OHLCV) + technical indicators, plus the sentiment score when requested
    and present (the price+sentiment variant; §3.4).

    Columns that are entirely missing (all-NaN) are excluded — e.g. real PSX
    DataPortal EOD data provides close+volume(+open) but no high/low, so those
    columns are dropped rather than wiping every row at the windowing step. ``close``
    is always required.
    """
    base = ["open", "high", "low", "close", "volume",
            "sma_10", "sma_20", "ema_12", "ema_26", "rsi",
            "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_lower", "bb_width", "volatility"]
    cols = [c for c in base if c in df.columns and (c == "close" or df[c].notna().any())]
    if include_sentiment and "sentiment" in df.columns and df["sentiment"].notna().any():
        cols.append("sentiment")
    return cols
