"""Produce + log next-day forecasts and signals for the universe (FR-12).

Runs the full train/evaluate/persist pipeline per symbol: fits the models, logs
metrics + the backtest, and writes the next-day forecast (+ test-period
predicted-vs-actual rows) to the ``predictions`` table the dashboard reads. On
this dataset the (re)fit is fast; for heavier production use, swap to loading
saved model artifacts.

Usage::

    python -m src.pipeline.predict_eod                       # whole universe
    python -m src.pipeline.predict_eod --symbol OGDC         # one symbol
    python -m src.pipeline.predict_eod --variant price_sentiment
"""
from __future__ import annotations

import argparse

from src.pipeline.train import run, run_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="price_only",
                    choices=["price_only", "price_sentiment"])
    ap.add_argument("--symbol", default=None, help="forecast one symbol; omit for all")
    args = ap.parse_args()
    if args.symbol:
        run(variant=args.variant, symbol=args.symbol, persist=True)
    else:
        run_all(variant=args.variant, persist=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
