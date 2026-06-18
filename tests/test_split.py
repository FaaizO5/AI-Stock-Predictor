"""Tests for chronological splitting + walk-forward folds (§7.7)."""
from __future__ import annotations

import numpy as np
import pytest

from src.models.split import (
    chronological_split,
    split_arrays,
    walk_forward_folds,
)


def test_default_split_ratios_70_15_15():
    idx = chronological_split(1000)
    n_tr, n_va, n_te = idx.sizes()
    assert n_tr == 700 and n_va == 150 and n_te == 150
    assert n_tr + n_va + n_te == 1000


def test_split_is_contiguous_and_ordered():
    idx = chronological_split(100)
    # No gaps, no overlap, strictly increasing blocks.
    assert idx.train.start == 0
    assert idx.train.stop == idx.val.start
    assert idx.val.stop == idx.test.start
    assert idx.test.stop == 100


def test_split_rejects_bad_ratios():
    with pytest.raises(ValueError):
        chronological_split(100, 0.5, 0.3, 0.3)


def test_split_arrays_preserves_chronology():
    X = np.arange(200).reshape(200, 1)
    y = np.arange(200)
    parts = split_arrays(X, y)
    # Every train sample precedes every test sample in value (== time here).
    assert parts["train"][1].max() < parts["val"][1].min()
    assert parts["val"][1].max() < parts["test"][1].min()


def test_walk_forward_train_precedes_test():
    folds = walk_forward_folds(100, n_folds=5)
    assert len(folds) >= 1
    for train_sl, test_sl in folds:
        assert train_sl.stop == test_sl.start      # test immediately after train
        assert train_sl.start == 0                 # expanding window
        assert test_sl.start < test_sl.stop
