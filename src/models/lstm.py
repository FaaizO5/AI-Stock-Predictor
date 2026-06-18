"""LSTM baseline — the primary working model (§7.4, FR-7).

Stacked LSTM regressor. It predicts the next-day **return** (not the absolute
level) and reconstructs the close as ``last_close * (1 + return)``. This is
deliberate: KSE-100 trends out of any fixed training range, so a network that
predicts the MinMax-scaled price LEVEL saturates at the train maximum on later
data and collapses to always-"down" (directional accuracy < 50%). Returns are
stationary, so the model stays in-distribution and the prediction tracks the
level via today's close. ``predict`` still returns next-day close in index points,
matching the uniform ``Predictor`` contract.

Architecture (config-driven, defaults from §5.1):
    LSTM(64, return_sequences) -> Dropout -> LSTM(32) -> Dropout
    -> Dense(16, relu) -> Dense(1, linear)
Loss MSE on standardized returns, optimizer Adam, EarlyStopping + ReduceLROnPlateau.
TensorFlow is imported lazily so the light dashboard env does not require it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import CONFIG, seed_everything
from src.features.scaling import TrainOnlyScaler
from src.models.base import Predictor


class LSTMPredictor(Predictor):
    name = "lstm"

    def __init__(self, scaler: TrainOnlyScaler, close_index: int,
                 variant: str = "price_only") -> None:
        self.scaler = scaler
        self.close_index = close_index
        self.variant = variant
        self.name = f"lstm_{variant}"
        self._model = None
        self._cfg = CONFIG["models"]["lstm"]
        self._ret_mean = 0.0     # standardization of the return target (train only)
        self._ret_std = 1.0

    def _last_close(self, X_scaled: np.ndarray) -> np.ndarray:
        """Recover today's close (index points) from the last timestep of a
        feature-scaled window using the train-fit feature scaler."""
        cmin = self.scaler.feature_min[self.close_index]
        cmax = self.scaler.feature_max[self.close_index]
        return X_scaled[:, -1, self.close_index] * (cmax - cmin) + cmin

    def _build(self, window: int, n_features: int):
        import tensorflow as tf
        from tensorflow.keras import layers, models

        seed_everything()
        units = self._cfg["units"]
        model = models.Sequential(name=self.name)
        model.add(layers.Input(shape=(window, n_features)))
        model.add(layers.LSTM(units[0], return_sequences=True))
        model.add(layers.Dropout(self._cfg["dropout"]))
        model.add(layers.LSTM(units[1]))
        model.add(layers.Dropout(self._cfg["dropout"]))
        model.add(layers.Dense(self._cfg["dense"], activation="relu"))
        model.add(layers.Dense(1, activation="linear"))
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self._cfg["learning_rate"]),
            loss="mse",
        )
        return model

    def _returns_target(self, X_scaled: np.ndarray, y_level: np.ndarray) -> np.ndarray:
        """Next-day return implied by a level target and today's close."""
        last_close = self._last_close(X_scaled)
        return np.asarray(y_level, dtype=float) / last_close - 1.0

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "LSTMPredictor":
        """``y_train``/``y_val`` are next-day close LEVELS (index points). The model
        learns standardized returns internally."""
        import tensorflow as tf

        window, n_features = X_train.shape[1], X_train.shape[2]
        self._model = self._build(window, n_features)

        ret_train = self._returns_target(X_train, y_train)
        self._ret_mean = float(ret_train.mean())
        self._ret_std = float(ret_train.std()) or 1.0
        z_train = (ret_train - self._ret_mean) / self._ret_std

        validation_data = None
        if X_val is not None and y_val is not None:
            ret_val = self._returns_target(X_val, y_val)
            z_val = (ret_val - self._ret_mean) / self._ret_std
            validation_data = (X_val, z_val)

        monitor = "val_loss" if validation_data is not None else "loss"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor, patience=self._cfg["early_stopping_patience"],
                restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor, factor=0.5, patience=self._cfg["reduce_lr_patience"]),
        ]
        self._model.fit(
            X_train, z_train,
            validation_data=validation_data,
            epochs=self._cfg["epochs"],
            batch_size=self._cfg["batch_size"],
            callbacks=callbacks,
            verbose=0,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LSTMPredictor.fit must be called before predict")
        z = self._model.predict(X, verbose=0).ravel()
        ret = z * self._ret_std + self._ret_mean
        last_close = self._last_close(X)
        return last_close * (1.0 + ret)

    def save(self, path: str | Path) -> None:
        if self._model is None:
            raise RuntimeError("nothing to save; model not trained")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._model.save(path.with_suffix(".keras"))

    def load(self, path: str | Path) -> "LSTMPredictor":
        import tensorflow as tf

        self._model = tf.keras.models.load_model(Path(path).with_suffix(".keras"))
        return self
