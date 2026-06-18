"""Tests for evaluation metrics (§12.1) and the binomial significance test (§7.7)."""
from __future__ import annotations

import numpy as np

from src.evaluation.metrics import (
    compute_all,
    correct_direction_mask,
    directional_accuracy,
    mae,
    mape,
    rmse,
)
from src.evaluation.significance import binomial_test


def test_error_metrics_known_values():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    assert mae(y_true, y_pred) == np.mean([10, 10, 0])
    assert rmse(y_true, y_pred) == np.sqrt(np.mean([100, 100, 0]))
    # MAPE: |10/100| + |10/200| + 0 -> mean *100
    assert mape(y_true, y_pred) == ((0.1 + 0.05 + 0.0) / 3) * 100


def test_directional_accuracy():
    last_close = np.array([100.0, 100.0, 100.0, 100.0])
    y_true = np.array([110.0, 90.0, 105.0, 95.0])    # up, down, up, down
    y_pred = np.array([101.0, 99.0, 90.0, 99.0])     # up, down, down, down
    # correct: 1,1,0,1 -> 0.75
    assert directional_accuracy(y_true, y_pred, last_close) == 0.75


def test_compute_all_bundles_metrics():
    last_close = np.full(5, 100.0)
    y_true = np.array([101.0, 102.0, 99.0, 98.0, 103.0])
    y_pred = y_true.copy()
    m = compute_all(y_true, y_pred, last_close)
    assert m.dir_acc == 1.0
    assert m.rmse == 0.0
    assert m.n == 5


def test_binomial_significance_perfect_vs_coinflip():
    perfect = np.ones(60, dtype=bool)
    sig = binomial_test(perfect)
    assert sig.significant and sig.p_value < 0.05

    rng = np.random.default_rng(0)
    coin = rng.integers(0, 2, size=60).astype(bool)
    sig2 = binomial_test(coin)
    assert not sig2.significant            # ~50% is not significantly > 50%


def test_correct_direction_mask_matches_accuracy():
    last_close = np.full(4, 100.0)
    y_true = np.array([110.0, 90.0, 105.0, 95.0])
    y_pred = np.array([101.0, 99.0, 90.0, 99.0])
    mask = correct_direction_mask(y_true, y_pred, last_close)
    assert mask.tolist() == [True, True, False, True]
