"""NAIVE-BASELINE SANITY GATE (§7.3, R-10).

The gate: every trained model must beat the naive/persistence baseline on
directional accuracy, and a model scoring suspiciously high (> the leakage alarm
threshold) on unseen data is flagged as probable leakage.

These tests validate the gate *logic* deterministically (no model training, no
TensorFlow). The end-to-end gate over real model_metrics is enforced by
`python -m src.pipeline.train`, which prints PASS/FAIL.
"""
from __future__ import annotations

import numpy as np

from src.config import CONFIG
from src.evaluation.metrics import directional_accuracy
from src.models.naive import NaivePredictor


def _make_windows_from_close(close: np.ndarray, n: int = 3):
    """Tiny helper: build (X, y, last_close) where close is the only feature."""
    samples = len(close) - n
    X = np.empty((samples, n, 1))
    y = np.empty(samples)
    for i in range(samples):
        X[i, :, 0] = close[i:i + n]
        y[i] = close[i + n]
    last_close = X[:, -1, 0]
    return X, y, last_close


def test_naive_predicts_today():
    close = np.array([100, 101, 102, 103, 104, 105], dtype=float)
    X, y, last_close = _make_windows_from_close(close)
    naive = NaivePredictor(close_index=0)
    preds = naive.predict(X)
    assert np.allclose(preds, last_close)        # tomorrow == today


def test_skilled_model_beats_naive_gate():
    # Oscillating series: naive (persistence) always predicts the wrong direction
    # on a mean-reverting saw-tooth, so a direction-aware model easily beats it.
    close = np.array([100, 102, 100, 102, 100, 102, 100, 102, 100], dtype=float)
    X, y, last_close = _make_windows_from_close(close)

    naive = NaivePredictor(close_index=0)
    naive_preds = naive.predict(X)
    naive_acc = directional_accuracy(y, naive_preds, last_close)

    # A "skilled" predictor that knows the series mean-reverts.
    skilled_preds = np.where(last_close > 100.5, 100.0, 102.0)
    skilled_acc = directional_accuracy(y, skilled_preds, last_close)

    assert skilled_acc > naive_acc               # the gate condition
    assert skilled_acc == 1.0


def test_leakage_alarm_threshold_exists():
    # The pipeline flags dir_acc above this on unseen data as probable leakage.
    alarm = CONFIG["evaluation"]["dir_acc_leakage_alarm"]
    assert 0.6 < alarm < 0.8                     # honest targets are 55-62%
