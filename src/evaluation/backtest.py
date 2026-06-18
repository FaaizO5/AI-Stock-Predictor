"""Signal backtest with PSX transaction costs vs buy-and-hold (FR-14, §12.2).

Directional accuracy alone does not prove usefulness — a 58%-accurate signal can
still lose money after costs. This engine simulates trading the daily Buy/Hold/Sell
signal over the held-out test period and reports cumulative return, Sharpe ratio,
and max drawdown against a buy-and-hold benchmark.

Position model (long/flat, no shorting — index, v1 scope):
    Buy  -> go (stay) long  (position 1)
    Sell -> go (stay) flat  (position 0, in cash)
    Hold -> keep yesterday's position
A per-side transaction cost is charged whenever the position changes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.signal.rules import BUY, SELL


@dataclass
class BacktestResult:
    strategy_return: float       # total cumulative return over the period
    buyhold_return: float
    sharpe: float                # annualized, strategy
    buyhold_sharpe: float
    max_drawdown: float          # strategy (negative number)
    buyhold_max_drawdown: float
    n_trades: int
    cost_per_side: float
    n_days: int

    def as_dict(self) -> dict:
        return asdict(self)


def _positions_from_signals(signals: np.ndarray) -> np.ndarray:
    """Translate signals to daily positions (long=1 / flat=0), carrying Hold."""
    pos = np.zeros(len(signals), dtype=float)
    current = 0.0
    for i, sig in enumerate(signals):
        if sig == BUY:
            current = 1.0
        elif sig == SELL:
            current = 0.0
        # Hold -> unchanged
        pos[i] = current
    return pos


def _sharpe(daily_returns: np.ndarray, trading_days: int, rf: float) -> float:
    r = np.asarray(daily_returns, dtype=float)
    if r.std(ddof=1) == 0 or len(r) < 2:
        return 0.0
    excess = r - rf / trading_days
    return float(np.sqrt(trading_days) * excess.mean() / r.std(ddof=1))


def _max_drawdown(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=float)
    running_max = np.maximum.accumulate(eq)
    drawdown = eq / running_max - 1.0
    return float(drawdown.min())


def backtest(close: np.ndarray, signals: np.ndarray,
             cost_per_side: float | None = None) -> tuple[BacktestResult, pd.DataFrame]:
    """Backtest a signal series against buy-and-hold.

    ``close`` and ``signals`` are aligned arrays over the test period: ``signals[i]``
    is the signal produced at the close of day ``i`` (acting on day ``i+1``'s move).
    Returns the metrics plus a per-day curve DataFrame (for the dashboard).
    """
    cfg = CONFIG["backtest"]
    cost = cfg["cost_per_side"] if cost_per_side is None else cost_per_side
    trading_days = cfg["trading_days"]
    rf = cfg["risk_free_rate"]

    close = np.asarray(close, dtype=float)
    signals = np.asarray(signals)
    if len(close) != len(signals):
        raise ValueError("close and signals must align")

    market_ret = np.zeros(len(close))
    market_ret[1:] = close[1:] / close[:-1] - 1.0

    # Position held INTO day i was decided by yesterday's signal -> shift by 1.
    desired = _positions_from_signals(signals)
    position = np.zeros(len(close))
    position[1:] = desired[:-1]

    turnover = np.abs(np.diff(np.concatenate([[0.0], position])))
    cost_series = turnover * cost
    strat_ret = position * market_ret - cost_series

    strat_equity = np.cumprod(1.0 + strat_ret)
    bh_equity = np.cumprod(1.0 + market_ret)

    result = BacktestResult(
        strategy_return=float(strat_equity[-1] - 1.0),
        buyhold_return=float(bh_equity[-1] - 1.0),
        sharpe=_sharpe(strat_ret, trading_days, rf),
        buyhold_sharpe=_sharpe(market_ret, trading_days, rf),
        max_drawdown=_max_drawdown(strat_equity),
        buyhold_max_drawdown=_max_drawdown(bh_equity),
        n_trades=int((turnover > 0).sum()),
        cost_per_side=cost,
        n_days=len(close),
    )
    curve = pd.DataFrame({
        "market_return": market_ret,
        "position": position,
        "strategy_return": strat_ret,
        "strategy_equity": strat_equity,
        "buyhold_equity": bh_equity,
    })
    return result, curve
