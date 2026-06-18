"""Sliding-window sequence builder (FR-6, §7.1).

Turns a feature DataFrame into ``(X, y, target_dates)`` where each ``X[i]`` is the
last ``N`` trading days of features and ``y[i]`` is the NEXT day's close (1-day-ahead
regression target). Window ``i`` uses rows ``[i, i+N)`` and predicts the close at
row ``i+N`` — so no window ever contains its own target (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONFIG


def make_windows(df: pd.DataFrame,
                 feature_cols: list[str],
                 n: int | None = None,
                 target_col: str | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding-window sequences and 1-day-ahead targets.

    Parameters
    ----------
    df : feature DataFrame, sorted ascending by date, with NaN warm-up rows already
        dropped, and a ``date`` column for target labelling.
    feature_cols : columns used as model inputs.
    n : lookback window (default from config, 30).
    target_col : column to predict next-day (default config target, 'close').

    Returns
    -------
    X : ``(samples, n, len(feature_cols))``
    y : ``(samples,)`` next-day target values
    target_dates : ``(samples,)`` ISO date strings the targets correspond to
    """
    n = n or CONFIG["features"]["window"]
    target_col = target_col or CONFIG["features"]["target_col"]

    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not in DataFrame")
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"feature columns missing: {missing}")

    feats = df[feature_cols].to_numpy(dtype=np.float32)
    target = df[target_col].to_numpy(dtype=np.float32)
    dates = (df["date"].astype(str).to_numpy() if "date" in df.columns
             else np.arange(len(df)).astype(str))

    n_samples = len(df) - n
    if n_samples <= 0:
        raise ValueError(f"not enough rows ({len(df)}) for window size {n}")

    X = np.empty((n_samples, n, feats.shape[1]), dtype=np.float32)
    y = np.empty((n_samples,), dtype=np.float32)
    tdates = np.empty((n_samples,), dtype=object)
    for i in range(n_samples):
        X[i] = feats[i:i + n]          # rows [i, i+n)
        y[i] = target[i + n]           # next-day target at row i+n
        tdates[i] = dates[i + n]
    return X, y, tdates.astype(str)
