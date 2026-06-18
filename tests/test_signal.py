"""Tests for signal derivation (FR-8) at the threshold boundaries."""
from __future__ import annotations

import numpy as np

from src.signal.rules import BUY, HOLD, SELL, derive_signal, signals_from_predictions


def test_buy_above_threshold():
    assert derive_signal(0.01) == BUY        # +1% > +0.5%


def test_sell_below_threshold():
    assert derive_signal(-0.01) == SELL      # -1% < -0.5%


def test_hold_within_band():
    assert derive_signal(0.0) == HOLD
    assert derive_signal(0.004) == HOLD      # just inside +0.5%
    assert derive_signal(-0.004) == HOLD


def test_exact_boundaries_are_hold():
    # Strict inequalities: exactly at the threshold is Hold.
    assert derive_signal(0.005) == HOLD
    assert derive_signal(-0.005) == HOLD


def test_signals_from_predictions_vectorized():
    last_close = np.array([100.0, 100.0, 100.0])
    pred = np.array([101.0, 99.0, 100.2])    # +1% -> Buy, -1% -> Sell, +0.2% -> Hold
    pct, sigs = signals_from_predictions(pred, last_close)
    assert list(sigs) == [BUY, SELL, HOLD]
    assert np.allclose(pct, [0.01, -0.01, 0.002])
