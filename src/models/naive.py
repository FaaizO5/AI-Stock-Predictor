"""Naive / persistence baseline (§7.3) — predicts tomorrow = today.

This is the mandatory skill floor: every other model MUST beat it on directional
accuracy (enforced by the naive-baseline sanity gate). It also exposes how
deceptively low MAPE can be on a near-random-walk index.

It predicts, for each window, today's close — i.e. the close of the window's last
timestep. Works on UNSCALED windows so predictions are already in index points.
"""
from __future__ import annotations

import numpy as np

from src.models.base import Predictor


class NaivePredictor(Predictor):
    name = "naive"

    def __init__(self, close_index: int) -> None:
        self.close_index = close_index

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "NaivePredictor":
        return self  # nothing to learn

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X[:, -1, self.close_index], dtype=float)
