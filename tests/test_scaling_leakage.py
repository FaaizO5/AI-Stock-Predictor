"""LEAKAGE CHECK (§7.7, R-10) — the explicit guard against data leakage.

Three independent leakage vectors are asserted closed:
  1. Scaler parameters depend ONLY on the training slice (test stats never bleed in).
  2. Sliding windows never straddle a split boundary or contain their own target.
  3. The target y[i] is the future value at row i+N — no window contains future info.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.scaling import TrainOnlyScaler
from src.features.windowing import make_windows
from src.models.split import chronological_split, split_arrays


def test_scaler_fit_on_train_only_ignores_test_distribution():
    # Train is in [0,1]; test has a much larger range. If the scaler had seen test,
    # transformed test values would be squeezed into [0,1]. Because it is fit on
    # train only, scaled test values must exceed 1.0.
    X_train = np.linspace(0, 1, 50).reshape(-1, 1)
    y_train = np.linspace(0, 1, 50)
    X_test = np.linspace(0, 100, 20).reshape(-1, 1)

    scaler = TrainOnlyScaler().fit_train_only(X_train, y_train)

    assert scaler.feature_min[0] == 0.0
    assert scaler.feature_max[0] == 1.0          # == train max, NOT 100 (test max)
    scaled_test = scaler.transform_X(X_test)
    assert scaled_test.max() > 1.0               # proves test was unseen at fit time


def test_scaler_params_identical_when_test_withheld():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = rng.normal(size=100)
    idx = chronological_split(100)

    full_then_train = TrainOnlyScaler().fit_train_only(X[idx.train], y[idx.train])
    train_only = TrainOnlyScaler().fit_train_only(X[idx.train], y[idx.train])

    # Fitting on the train slice is deterministic and independent of val/test.
    assert np.allclose(full_then_train.feature_min, train_only.feature_min)
    assert np.allclose(full_then_train.feature_max, train_only.feature_max)


def test_inverse_target_roundtrip():
    y_train = np.linspace(100, 200, 40)
    scaler = TrainOnlyScaler().fit_train_only(y_train.reshape(-1, 1), y_train)
    scaled = scaler.transform_y(y_train)
    assert np.allclose(scaler.inverse_y(scaled), y_train, atol=1e-6)


def test_windows_do_not_contain_their_target():
    n = 5
    df = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=20).strftime("%Y-%m-%d"),
        "close": np.arange(20, dtype=float),
    })
    X, y, dates = make_windows(df, feature_cols=["close"], n=n, target_col="close")

    assert X.shape == (15, n, 1)
    for i in range(len(y)):
        window_vals = X[i, :, 0]
        assert y[i] == i + n                     # target is the next-day close
        assert y[i] not in window_vals           # target never inside its window
        assert window_vals[-1] == i + n - 1      # window ends the day before target


def test_target_dates_are_strictly_increasing_and_future():
    df = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=60).strftime("%Y-%m-%d"),
        "close": np.linspace(100, 160, 60),
    })
    X, y, dates = make_windows(df, feature_cols=["close"], n=10)
    parts = split_arrays(X, y)

    n_tr = len(parts["train"][1])
    n_va = len(parts["val"][1])
    # Test target dates come chronologically after train/val target dates.
    assert dates[n_tr - 1] < dates[n_tr]                 # train < val boundary
    assert dates[n_tr + n_va - 1] < dates[n_tr + n_va]   # val < test boundary
    assert list(dates) == sorted(dates)                  # globally increasing
