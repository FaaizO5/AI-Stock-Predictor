"""ARIMA next-day prediction interval (src.models.arima.forecast_interval)."""
from __future__ import annotations

import numpy as np

from src.models.arima import ARIMAPredictor


def test_forecast_interval_is_ordered_and_finite():
    rng = np.random.default_rng(0)
    closes = 100.0 + np.cumsum(rng.normal(0.05, 1.0, 300))
    mean, low, high = ARIMAPredictor(close_index=0).forecast_interval(closes, alpha=0.2)
    assert np.isfinite([mean, low, high]).all()
    assert low <= mean <= high
    assert high - low > 0            # a real, non-degenerate interval


def test_forecast_interval_widens_with_confidence():
    rng = np.random.default_rng(1)
    closes = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 300))
    m = ARIMAPredictor(close_index=0)
    _, lo80, hi80 = m.forecast_interval(closes, alpha=0.2)   # 80%
    _, lo95, hi95 = m.forecast_interval(closes, alpha=0.05)  # 95% — wider
    assert (hi95 - lo95) >= (hi80 - lo80)
