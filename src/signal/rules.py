"""Buy / Hold / Sell signal derivation (FR-8, §7.1).

From a predicted next-day close and today's close we compute the predicted percent
change ``p`` and map it to a signal using configurable thresholds:

    p > +buy_threshold   -> Buy
    p < -sell_threshold  -> Sell        (sell_threshold stored negative)
    otherwise            -> Hold

Thresholds (default +/-0.5%) live in ``config.yaml`` and are tuned during
backtesting to trade signal frequency against accuracy.
"""
from __future__ import annotations

import numpy as np

from src.config import CONFIG

BUY, HOLD, SELL = "Buy", "Hold", "Sell"


def thresholds() -> tuple[float, float]:
    s = CONFIG["signal"]
    return s["buy_threshold"], s["sell_threshold"]


def derive_signal(pred_pct: float,
                  buy_threshold: float | None = None,
                  sell_threshold: float | None = None) -> str:
    """Map a single predicted percent change to Buy/Hold/Sell."""
    bt, st = thresholds()
    bt = bt if buy_threshold is None else buy_threshold
    st = st if sell_threshold is None else sell_threshold
    if pred_pct > bt:
        return BUY
    if pred_pct < st:
        return SELL
    return HOLD


def predicted_pct(predicted_close: np.ndarray, last_close: np.ndarray) -> np.ndarray:
    """Vectorized predicted percent change vs today's close."""
    predicted_close = np.asarray(predicted_close, dtype=float)
    last_close = np.asarray(last_close, dtype=float)
    return predicted_close / last_close - 1.0


def signals_from_predictions(predicted_close: np.ndarray, last_close: np.ndarray,
                             buy_threshold: float | None = None,
                             sell_threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pct_change, signals)`` arrays for a batch of predictions."""
    pct = predicted_pct(predicted_close, last_close)
    signals = np.array([derive_signal(p, buy_threshold, sell_threshold) for p in pct])
    return pct, signals
