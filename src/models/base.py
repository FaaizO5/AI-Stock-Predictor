"""Shared model interface (§7.2).

The served forecaster (ARIMA) implements ``Predictor`` so the training pipeline,
evaluation, and dashboard treat it through one uniform contract. The interface is
intentionally model-agnostic so an alternative forecaster could be slotted in
later without touching the pipeline.

Contract
--------
A predictor maps a windowed input ``X`` of shape ``(samples, window, n_features)``
to a 1-D array of next-day close predictions in INDEX POINTS (not scaled units).
Models that scale internally must invert before returning, so evaluation/backtest
always compare like-for-like.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class Predictor(ABC):
    #: short stable identifier used in the DB (model_name) and registry
    name: str = "base"

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> "Predictor":
        """Train on chronological train (optionally val for early stopping)."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return next-day close predictions in index points, shape ``(len(X),)``."""

    # Persistence is optional; deep models override. Defaults are no-ops so
    # stateless baselines (naive) need not implement them.
    def save(self, path: str | Path) -> None:  # pragma: no cover - optional
        pass

    def load(self, path: str | Path) -> "Predictor":  # pragma: no cover - optional
        return self


def last_close_from_window(X: np.ndarray, close_feature_index: int) -> np.ndarray:
    """Extract today's close (the last timestep's close feature) from each window.

    Used by signal derivation: the predicted % change is measured against this value.
    """
    return X[:, -1, close_feature_index]
