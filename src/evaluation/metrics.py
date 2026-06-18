"""Forecasting metrics (§7.3, §12.1).

RMSE, MAE, MAPE, and directional accuracy. Directional accuracy compares the
predicted next-day direction (vs today's close) against the realized direction —
this is the metric every model must beat the naive baseline on.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Metrics:
    rmse: float
    mae: float
    mape: float
    dir_acc: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error (%). Ignores zero-truth entries."""
    y_true, y_pred = _align(y_true, y_pred)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                         last_close: np.ndarray) -> float:
    """Fraction of days the predicted up/down direction matches reality.

    ``last_close`` is today's close (the reference each next-day value moves from).
    """
    y_true, y_pred = _align(y_true, y_pred)
    last_close = np.asarray(last_close, dtype=float).ravel()
    if len(last_close) != len(y_true):
        raise ValueError("last_close must align with y_true/y_pred")
    true_dir = np.sign(y_true - last_close)
    pred_dir = np.sign(y_pred - last_close)
    # Treat a flat prediction as 'up' to avoid sign(0)=0 mismatches dominating.
    pred_dir[pred_dir == 0] = 1
    true_dir[true_dir == 0] = 1
    return float(np.mean(true_dir == pred_dir))


def compute_all(y_true: np.ndarray, y_pred: np.ndarray, last_close: np.ndarray) -> Metrics:
    return Metrics(
        rmse=rmse(y_true, y_pred),
        mae=mae(y_true, y_pred),
        mape=mape(y_true, y_pred),
        dir_acc=directional_accuracy(y_true, y_pred, last_close),
        n=len(y_true),
    )


def correct_direction_mask(y_true: np.ndarray, y_pred: np.ndarray,
                           last_close: np.ndarray) -> np.ndarray:
    """Boolean array: True where predicted direction matched (for the binomial test)."""
    y_true, y_pred = _align(y_true, y_pred)
    last_close = np.asarray(last_close, dtype=float).ravel()
    true_dir = np.sign(y_true - last_close)
    pred_dir = np.sign(y_pred - last_close)
    pred_dir[pred_dir == 0] = 1
    true_dir[true_dir == 0] = 1
    return true_dir == pred_dir


def _align(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} vs {len(y_pred)}")
    return y_true, y_pred
