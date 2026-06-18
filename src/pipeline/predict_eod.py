"""Produce + log the next-day forecast and signal (FR-12).

Runs the full train/evaluate/persist pipeline for the chosen variant: it fits the
models, logs metrics + the backtest, and writes the next-day forecast (and the
test-period predicted-vs-actual rows) to the ``predictions`` table that the
dashboard reads. On this dataset the (re)fit is fast; for heavier production use,
swap to loading a saved model artifact.

Usage::

    python -m src.pipeline.predict_eod [--variant price_only|price_sentiment]
"""
from __future__ import annotations

import argparse

from src.pipeline.train import run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="price_only",
                    choices=["price_only", "price_sentiment"])
    args = ap.parse_args()
    run(variant=args.variant, persist=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
