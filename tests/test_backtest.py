"""Tests for the backtest engine (FR-14, §12.2)."""
from __future__ import annotations

import numpy as np

from src.evaluation.backtest import backtest
from src.signal.rules import BUY, HOLD, SELL


def test_always_buy_zero_cost_equals_buyhold():
    close = np.array([100.0, 110.0, 121.0, 133.1])   # +10%/day
    signals = np.array([BUY, BUY, BUY, BUY])
    result, _ = backtest(close, signals, cost_per_side=0.0)
    # Long the whole time with no cost -> identical to buy-and-hold.
    assert np.isclose(result.strategy_return, result.buyhold_return)


def test_always_sell_stays_flat():
    close = np.array([100.0, 110.0, 121.0])
    signals = np.array([SELL, SELL, SELL])
    result, curve = backtest(close, signals, cost_per_side=0.0)
    assert result.strategy_return == 0.0             # never invested
    assert curve["position"].sum() == 0.0


def test_costs_reduce_return():
    close = np.array([100.0, 101.0, 100.0, 101.0, 100.0, 101.0])
    # Alternating in/out incurs turnover costs.
    signals = np.array([BUY, SELL, BUY, SELL, BUY, SELL])
    free, _ = backtest(close, signals, cost_per_side=0.0)
    costly, _ = backtest(close, signals, cost_per_side=0.01)
    assert costly.strategy_return < free.strategy_return
    assert costly.n_trades > 0


def test_sell_signal_avoids_drawdown():
    # Market rises then crashes; selling before the crash beats buy-and-hold.
    close = np.array([100.0, 110.0, 120.0, 60.0, 55.0])
    signals = np.array([BUY, BUY, SELL, SELL, SELL])
    result, _ = backtest(close, signals, cost_per_side=0.0)
    assert result.strategy_return > result.buyhold_return
    assert result.buyhold_max_drawdown < result.max_drawdown  # BH deeper drawdown


def test_metrics_well_formed():
    rng = np.random.default_rng(0)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 300))
    signals = rng.choice([BUY, HOLD, SELL], size=300)
    result, curve = backtest(close, signals)
    assert result.n_days == 300
    assert -1.0 <= result.max_drawdown <= 0.0
    assert len(curve) == 300
    assert "strategy_equity" in curve.columns
