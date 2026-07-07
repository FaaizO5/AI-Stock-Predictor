"""ARIMA classical baseline (§7.3).

Establishes a statistical-method floor. We deliberately use ``statsmodels`` ARIMA
(not ``pmdarima``) — the plan flags pmdarima as install-fragile and prescribes the
statsmodels fallback. Order is chosen by a small AIC grid search on the training
close series; if estimation fails we fall back to a robust (1,1,1).

Forecasting is genuine one-step-ahead with a rolling/expanding history: for each
sample we append the day's observed close (always a PAST value relative to the
target) and forecast the next day. No future information is used (no leakage).
"""
from __future__ import annotations

import warnings

import numpy as np

from src.models.base import Predictor

warnings.filterwarnings("ignore")  # quiet statsmodels convergence chatter


class ARIMAPredictor(Predictor):
    name = "arima"

    def __init__(self, close_index: int,
                 p_range=(0, 1, 2, 3), d_values=(1,), q_range=(0, 1, 2),
                 max_train_points: int = 1500) -> None:
        self.close_index = close_index
        self.p_range = p_range
        self.d_values = d_values
        self.q_range = q_range
        self.max_train_points = max_train_points
        self.order: tuple[int, int, int] = (1, 1, 1)
        self._train_series: np.ndarray | None = None

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "ARIMAPredictor":
        # The train "today close" series — contiguous, one per training sample.
        series = np.asarray(X_train[:, -1, self.close_index], dtype=float)
        self._train_series = series
        self.order = self._select_order(series[-self.max_train_points:])
        return self

    def _select_order(self, series: np.ndarray) -> tuple[int, int, int]:
        from statsmodels.tsa.arima.model import ARIMA

        best_aic = np.inf
        best_order = (1, 1, 1)
        for p in self.p_range:
            for d in self.d_values:
                for q in self.q_range:
                    try:
                        res = ARIMA(series, order=(p, d, q)).fit()
                        if np.isfinite(res.aic) and res.aic < best_aic:
                            best_aic, best_order = res.aic, (p, d, q)
                    except Exception:  # noqa: BLE001 - skip non-converging orders
                        continue
        return best_order

    def forecast_interval(self, closes: np.ndarray, alpha: float = 0.2
                          ) -> tuple[float, float, float]:
        """Next-day forecast as ``(mean, low, high)`` — a GENUINE ARIMA prediction
        interval (default ``alpha=0.2`` → 80% band), not an empirical ±RMSE guess.

        Fits the selected order on the (bounded) close history and reads the interval
        straight from statsmodels. Degrades to a persistence point with a returns-std
        band if estimation fails, so the caller always gets a usable triple.
        """
        from statsmodels.tsa.arima.model import ARIMA

        series = np.asarray(closes, dtype=float).ravel()
        series = series[-self.max_train_points:]
        try:
            res = ARIMA(series, order=self.order).fit()
            fc = res.get_forecast(1)
            mean = float(np.asarray(fc.predicted_mean).ravel()[0])
            ci = np.asarray(fc.conf_int(alpha=alpha), dtype=float).ravel()
            low, high = float(ci[0]), float(ci[1])
            if not all(np.isfinite(v) for v in (mean, low, high)):
                raise ValueError("non-finite forecast")
            return (mean, min(low, high), max(low, high))
        except Exception:  # noqa: BLE001 - robust fallback
            last = float(series[-1])
            std = float(np.std(np.diff(series[-60:]))) if len(series) > 4 else 0.0
            z = 1.2816  # ~80% band
            return last, last - z * std, last + z * std

    def predict(self, X: np.ndarray) -> np.ndarray:
        from statsmodels.tsa.arima.model import ARIMA

        if self._train_series is None:
            raise RuntimeError("ARIMAPredictor.fit must be called before predict")

        obs = np.asarray(X[:, -1, self.close_index], dtype=float)
        # Seed history with (a bounded tail of) the training series for context.
        history = list(self._train_series[-self.max_train_points:])
        preds: list[float] = []

        try:
            res = ARIMA(history, order=self.order).fit()
        except Exception:  # noqa: BLE001 - fall back to persistence if ARIMA dies
            return obs.copy()

        for i in range(len(obs)):
            # Incorporate today's observed close, then forecast tomorrow.
            try:
                res = res.append([obs[i]], refit=False)
                fc = float(np.asarray(res.forecast(1)).ravel()[0])
            except Exception:  # noqa: BLE001 - degrade to persistence for this step
                fc = float(obs[i])
            if not np.isfinite(fc):
                fc = float(obs[i])
            preds.append(fc)
        return np.asarray(preds, dtype=float)
