"""Train + evaluate the ARIMA forecaster and persist its outputs (§7, FR-7/12/15).

Single-model build. Per symbol we fit ARIMA on the chronological train split,
evaluate on the held-out test set, log the metrics, and persist the test
predicted-vs-actual rows, the next-day forecast, and the backtest that the
dashboard reads (FR-10/11/12/14).

ARIMA is the model the app serves: across the universe it was the most accurate on
average (directional accuracy), so the earlier naive/LSTM/TimeGAN head-to-head was
removed and the pipeline now trains and deploys ARIMA only.

Usage::

    python -m src.pipeline.train [--variant price_only|price_sentiment] [--symbol S]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.config import index_symbol as _index_symbol
from src.config import seed_everything, symbol_list
from src.db.repository import (
    insert_backtest,
    insert_model_metrics,
    insert_predictions,
)
from src.db.schema import init_db
from src.evaluation.backtest import backtest
from src.evaluation.metrics import compute_all, correct_direction_mask
from src.evaluation.significance import binomial_test
from src.features.indicators import feature_columns
from src.features.windowing import make_windows
from src.models.arima import ARIMAPredictor
from src.models.split import chronological_split
from src.pipeline.build_features import build_feature_frame
from src.signal.rules import derive_signal, predicted_pct

MODEL_NAME = "arima"


@dataclass
class Dataset:
    X_raw: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    idx: object
    close_index: int
    feats: np.ndarray        # full raw feature matrix (all rows) for forecasting
    all_dates: np.ndarray    # date per feature row
    window: int


def prepare_data(variant: str, symbol: str | None = None) -> Dataset:
    include_sentiment = variant == "price_sentiment"
    df = build_feature_frame(symbol=symbol, include_sentiment=include_sentiment)
    feat_cols = feature_columns(df, include_sentiment=include_sentiment)
    close_index = feat_cols.index("close")
    window = CONFIG["features"]["window"]

    X_raw, y, dates = make_windows(df, feat_cols)
    idx = chronological_split(len(X_raw))

    feats = df[feat_cols].to_numpy(dtype=np.float32)
    all_dates = df["date"].astype(str).to_numpy()

    return Dataset(X_raw, y, dates, idx, close_index, feats, all_dates, window)


def _evaluate(model, X_eval, y_true, last_close):
    preds = model.predict(X_eval)
    metrics = compute_all(y_true, preds, last_close)
    sig = binomial_test(correct_direction_mask(y_true, preds, last_close))
    return preds, metrics, sig


def persist_outputs(data: Dataset, variant: str, symbol: str, model,
                    preds_test: np.ndarray) -> dict:
    """Persist ARIMA's test predictions, the backtest, and the next-day forecast for
    ``symbol`` so the dashboard reads real outputs (FR-10/11/12/14). ARIMA consumes
    raw (unscaled) index-point windows."""
    te = data.idx.test
    y_test = data.y[te]
    last_close_test = data.X_raw[:, -1, data.close_index][te]
    test_dates = data.dates[te]

    pct = predicted_pct(preds_test, last_close_test)
    correct = correct_direction_mask(y_test, preds_test, last_close_test)

    records = []
    for i in range(len(y_test)):
        records.append({
            "symbol": symbol, "target_date": str(test_dates[i])[:10],
            "model_name": model.name, "model_version": variant,
            "predicted_close": float(preds_test[i]), "predicted_pct": float(pct[i]),
            "signal": derive_signal(float(pct[i])),
            "actual_close": float(y_test[i]),
            "abs_error": float(abs(y_test[i] - preds_test[i])),
            "correct_direction": int(correct[i]),
        })

    # Next-day forecast (true out-of-sample) with a GENUINE ARIMA 80% prediction
    # interval — the honest confidence range the dashboard shows.
    closes = data.feats[:, data.close_index].astype(float)
    fc_close, fc_low, fc_high = model.forecast_interval(closes, alpha=0.2)
    last_actual = float(data.feats[-1, data.close_index])
    fc_pct = fc_close / last_actual - 1.0
    next_date = (pd.to_datetime(data.all_dates[-1]) + pd.tseries.offsets.BDay(1)).strftime("%Y-%m-%d")
    records.append({
        "symbol": symbol, "target_date": next_date, "model_name": model.name,
        "model_version": variant, "predicted_close": fc_close, "predicted_pct": fc_pct,
        "predicted_low": fc_low, "predicted_high": fc_high,
        "signal": derive_signal(fc_pct), "actual_close": None,
        "abs_error": None, "correct_direction": None,
    })
    insert_predictions(records)

    # Backtest the model's signals over the test close path.
    signals = np.array([derive_signal(float(p)) for p in pct])
    bt_result, _curve = backtest(y_test, signals)
    insert_backtest({
        "symbol": symbol, "model_version": model.name,
        "period_start": str(test_dates[0])[:10], "period_end": str(test_dates[-1])[:10],
        "strategy_return": bt_result.strategy_return, "buyhold_return": bt_result.buyhold_return,
        "sharpe": bt_result.sharpe, "max_drawdown": bt_result.max_drawdown,
        "cost_per_side": bt_result.cost_per_side,
    })
    return {"next_date": next_date, "forecast_close": fc_close, "forecast_pct": fc_pct,
            "signal": derive_signal(fc_pct), "backtest": bt_result.as_dict()}


def run(variant: str = "price_only", symbol: str | None = None,
        persist: bool = True, verbose: bool = True) -> dict:
    """Train + evaluate ARIMA for one symbol, log metrics, and (optionally) persist."""
    seed_everything()
    init_db()
    symbol = symbol or _index_symbol()
    data = prepare_data(variant, symbol=symbol)
    idx = data.idx

    te = idx.test
    y_test = data.y[te]
    last_close_test = data.X_raw[:, -1, data.close_index][te]

    max_train_points = int(CONFIG.get("models", {}).get("arima", {}).get("max_train_points", 1500))
    arima = ARIMAPredictor(data.close_index, max_train_points=max_train_points)
    arima.fit(data.X_raw[idx.train], data.y[idx.train])
    preds, m, sig = _evaluate(arima, data.X_raw[te], y_test, last_close_test)

    insert_model_metrics([{
        "symbol": symbol, "model_name": MODEL_NAME, "model_version": variant,
        "split": "test", "regime": "all",
        "rmse": m.rmse, "mae": m.mae, "mape": m.mape,
        "dir_acc": m.dir_acc, "p_value": sig.p_value,
    }])

    forecast = persist_outputs(data, variant, symbol, arima, preds) if persist else None

    if verbose:
        print(f"\n[{symbol}] ARIMA{arima.order}  "
              f"RMSE {m.rmse:,.1f} | MAE {m.mae:,.1f} | MAPE {m.mape:.2f}% | "
              f"DirAcc {m.dir_acc:.3f} | p={sig.p_value:.4f}")
        if forecast:
            bt = forecast["backtest"]
            print(f"Next-day ({forecast['next_date']}): {forecast['forecast_close']:,.2f} "
                  f"({forecast['forecast_pct']*100:+.2f}%) -> {forecast['signal']} | "
                  f"backtest {bt['strategy_return']*100:+.1f}% vs B&H "
                  f"{bt['buyhold_return']*100:+.1f}% (Sharpe {bt['sharpe']:.2f})")

    return {"symbol": symbol, "variant": variant, "model": MODEL_NAME,
            "metrics": m.as_dict(), "p_value": sig.p_value, "order": arima.order,
            "forecast": forecast}


def run_all(variant: str = "price_only", persist: bool = True) -> list[dict]:
    """Train + evaluate ARIMA for every universe symbol, then print a summary table."""
    seed_everything()
    init_db()
    summaries: list[dict] = []
    for symbol in symbol_list(include_index=True):
        try:
            summaries.append(run(variant=variant, symbol=symbol, persist=persist, verbose=True))
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not abort the run
            print(f"[{symbol}] ERROR: {exc}")
            summaries.append({"symbol": symbol, "error": str(exc)})

    print("\n" + "=" * 66)
    print(f"PER-SYMBOL SUMMARY — model: ARIMA, variant: {variant}")
    print("-" * 66)
    print(f"{'symbol':<8}{'order':>12}{'DirAcc':>10}{'MAPE%':>10}{'p-val':>12}")
    print("-" * 66)
    for s in summaries:
        if s.get("error"):
            print(f"{s['symbol']:<8}{'ERROR':>12}")
            continue
        mm = s["metrics"]
        print(f"{s['symbol']:<8}{str(s['order']):>12}{mm['dir_acc']:>10.3f}"
              f"{mm['mape']:>10.2f}{s['p_value']:>12.4f}")
    print("=" * 66)
    return summaries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="price_only",
                    choices=["price_only", "price_sentiment"])
    ap.add_argument("--symbol", default=None,
                    help="train one symbol; omit to train the whole universe")
    args = ap.parse_args()
    if args.symbol:
        run(variant=args.variant, symbol=args.symbol)
    else:
        run_all(variant=args.variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
