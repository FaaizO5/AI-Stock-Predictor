"""MinMax scaling fit on the TRAIN split only (anti-leakage, §7.7, R-10).

The single most common leakage bug in time-series ML is fitting the scaler on the
whole series (so test-set statistics bleed into training). This wrapper makes that
mistake structurally hard: you ``fit_train_only`` on the training slice and then
``transform`` val/test with those frozen parameters.

A separate scaler is kept for the target column so predictions can be inverted
back to index points for RMSE/MAE/MAPE reporting.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler


class TrainOnlyScaler:
    """Feature + target MinMax scalers, fit exclusively on training data."""

    def __init__(self) -> None:
        self._feature_scaler = MinMaxScaler()
        self._target_scaler = MinMaxScaler()
        self._fitted = False

    @property
    def fitted(self) -> bool:
        return self._fitted

    def fit_train_only(self, X_train: np.ndarray, y_train: np.ndarray) -> "TrainOnlyScaler":
        """Fit both scalers on the TRAINING slice only.

        ``X_train`` may be 2D ``(samples, features)`` or 3D ``(samples, window,
        features)``; 3D input is reshaped to fit per-feature ranges across all
        timesteps. ``y_train`` is 1D.
        """
        X2d = X_train.reshape(-1, X_train.shape[-1]) if X_train.ndim == 3 else X_train
        self._feature_scaler.fit(X2d)
        self._target_scaler.fit(np.asarray(y_train).reshape(-1, 1))
        self._fitted = True
        return self

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        self._check()
        if X.ndim == 3:
            s, w, f = X.shape
            return self._feature_scaler.transform(X.reshape(-1, f)).reshape(s, w, f)
        return self._feature_scaler.transform(X)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        self._check()
        return self._target_scaler.transform(np.asarray(y).reshape(-1, 1)).ravel()

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        """Invert scaled target values back to index points (for metrics)."""
        self._check()
        return self._target_scaler.inverse_transform(
            np.asarray(y_scaled).reshape(-1, 1)
        ).ravel()

    @property
    def feature_min(self) -> np.ndarray:
        self._check()
        return self._feature_scaler.data_min_

    @property
    def feature_max(self) -> np.ndarray:
        self._check()
        return self._feature_scaler.data_max_

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call fit_train_only(X_train, y_train) first.")
