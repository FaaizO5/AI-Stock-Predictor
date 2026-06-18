"""Chronological splitting and walk-forward validation (§7.7).

CRITICAL anti-leakage rules enforced here:
  * The split is purely chronological (NO shuffling) so the test set is always in
    the future relative to train/val.
  * Splitting happens on the time axis BEFORE any scaler is fit, so the scaler can
    later be fit on the training slice only.

These functions operate on integer indices / array lengths so they work uniformly
for raw DataFrames and for windowed (X, y) sequence arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import CONFIG


@dataclass(frozen=True)
class SplitIndices:
    train: slice
    val: slice
    test: slice

    def sizes(self) -> tuple[int, int, int]:
        return (self.train.stop - self.train.start,
                self.val.stop - self.val.start,
                self.test.stop - self.test.start)


def chronological_split(n: int,
                        train: float | None = None,
                        val: float | None = None,
                        test: float | None = None) -> SplitIndices:
    """Return contiguous train/val/test slices over ``n`` ordered samples.

    Ratios default to config (70/15/15). No shuffling: ``train`` is the earliest
    block, ``test`` the latest.
    """
    cfg = CONFIG["split"]
    train = cfg["train"] if train is None else train
    val = cfg["val"] if val is None else val
    test = cfg["test"] if test is None else test

    total = train + val + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1.0, got {total}")
    if n < 3:
        raise ValueError(f"need at least 3 samples to split, got {n}")

    n_train = int(n * train)
    n_val = int(n * val)
    # Give any rounding remainder to the test set so all samples are used.
    n_train = max(n_train, 1)
    n_val = max(n_val, 1)
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    return SplitIndices(
        train=slice(0, n_train),
        val=slice(n_train, n_train + n_val),
        test=slice(n_train + n_val, n),
    )


def split_arrays(X: np.ndarray, y: np.ndarray,
                 ratios: tuple[float, float, float] | None = None
                 ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Split aligned (X, y) chronologically into train/val/test dicts."""
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    if ratios is None:
        idx = chronological_split(len(X))
    else:
        idx = chronological_split(len(X), *ratios)
    return {
        "train": (X[idx.train], y[idx.train]),
        "val": (X[idx.val], y[idx.val]),
        "test": (X[idx.test], y[idx.test]),
    }


def walk_forward_folds(n: int, n_folds: int = 5, min_train: int | None = None
                       ) -> list[tuple[slice, slice]]:
    """Expanding-window walk-forward folds (mimics real deployment, §7.7).

    Yields ``(train_slice, test_slice)`` pairs where train always precedes test
    and the training window expands each fold. Used for robustness checks beyond
    the single 70/15/15 split.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    min_train = min_train or max(int(n * 0.4), 1)
    test_size = max((n - min_train) // n_folds, 1)

    folds: list[tuple[slice, slice]] = []
    start_test = min_train
    for _ in range(n_folds):
        end_test = min(start_test + test_size, n)
        if start_test >= n:
            break
        folds.append((slice(0, start_test), slice(start_test, end_test)))
        start_test = end_test
    return folds
