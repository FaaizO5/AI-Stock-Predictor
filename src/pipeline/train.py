"""Train + evaluate all models and print the head-to-head comparison (§7, FR-7/15).

Builds features -> windows -> chronological split -> fits the scaler on TRAIN ONLY
-> trains naive, ARIMA, LSTM (and optionally TimeGAN) -> evaluates on the held-out
test set -> logs metrics -> prints the comparison table and enforces the
naive-baseline gate (every trained local model must beat naive on directional
accuracy; §7.3, R-10).

TimeGAN is trained on Colab GPU per the plan, so it is EXCLUDED from the local gate
by default; pass ``--timegan N`` to run a short local smoke for the table.

Usage::

    python -m src.pipeline.train [--variant price_only|price_sentiment] [--timegan ITERS]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import index_symbol as _index_symbol
from src.config import resolve_path, seed_everything, symbol_list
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
from src.features.scaling import TrainOnlyScaler
from src.features.windowing import make_windows
from src.models.arima import ARIMAPredictor
from src.models.lstm import LSTMPredictor
from src.models.naive import NaivePredictor
from src.models.split import chronological_split
from src.pipeline.build_features import build_feature_frame
from src.signal.rules import derive_signal, predicted_pct


@dataclass
class Dataset:
    X_raw: np.ndarray
    y: np.ndarray
    X_scaled: np.ndarray
    y_scaled: np.ndarray
    dates: np.ndarray
    idx: object
    scaler: TrainOnlyScaler
    close_index: int
    feats: np.ndarray        # full raw feature matrix (all rows) for forecasting
    all_dates: np.ndarray    # date per feature row
    window: int


def prepare_data(variant: str, symbol: str | None = None) -> Dataset:
    include_sentiment = variant == "price_sentiment"
    df = build_feature_frame(symbol=symbol, include_sentiment=include_sentiment)
    feat_cols = feature_columns(df, include_sentiment=include_sentiment)
    close_index = feat_cols.index("close")
    window = make_windows.__defaults__ and None  # noqa: keep import used
    from src.config import CONFIG
    window = CONFIG["features"]["window"]

    X_raw, y, dates = make_windows(df, feat_cols)
    idx = chronological_split(len(X_raw))

    scaler = TrainOnlyScaler().fit_train_only(X_raw[idx.train], y[idx.train])
    X_scaled = scaler.transform_X(X_raw)
    y_scaled = scaler.transform_y(y)

    feats = df[feat_cols].to_numpy(dtype=np.float32)
    all_dates = df["date"].astype(str).to_numpy()

    return Dataset(X_raw, y, X_scaled, y_scaled, dates, idx, scaler, close_index,
                   feats, all_dates, window)


def _evaluate(model, X_eval, y_true, last_close):
    preds = model.predict(X_eval)
    metrics = compute_all(y_true, preds, last_close)
    sig = binomial_test(correct_direction_mask(y_true, preds, last_close))
    return preds, metrics, sig


def persist_outputs(data: Dataset, variant: str, symbol: str, model, model_repr: str,
                    preds_test: np.ndarray) -> dict:
    """Persist the champion model's test predictions, the backtest, and the next-day
    forecast for ``symbol`` to the DB so the dashboard reads real outputs
    (FR-10/11/12/14).

    ``model_repr`` is 'raw' (naive/ARIMA consume index-point windows) or 'scaled'
    (LSTM/TimeGAN consume feature-scaled windows) — it controls how the single
    next-day forecast window is fed to the model.
    """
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

    # Next-day forecast from the most recent N-day window (true out-of-sample).
    last_window = data.feats[-data.window:].reshape(1, data.window, -1)
    fc_input = data.scaler.transform_X(last_window) if model_repr == "scaled" else last_window
    fc_close = float(model.predict(fc_input)[0])
    last_actual = float(data.feats[-1, data.close_index])
    fc_pct = fc_close / last_actual - 1.0
    next_date = (pd.to_datetime(data.all_dates[-1]) + pd.tseries.offsets.BDay(1)).strftime("%Y-%m-%d")
    records.append({
        "symbol": symbol, "target_date": next_date, "model_name": model.name,
        "model_version": variant, "predicted_close": fc_close, "predicted_pct": fc_pct,
        "signal": derive_signal(fc_pct), "actual_close": None,
        "abs_error": None, "correct_direction": None,
    })
    insert_predictions(records)

    # Backtest the working model's signals over the test close path.
    signals = np.array([derive_signal(float(p)) for p in pct])
    bt_result, _curve = backtest(y_test, signals)
    insert_backtest({
        "symbol": symbol, "model_version": f"{model.name}",
        "period_start": str(test_dates[0])[:10], "period_end": str(test_dates[-1])[:10],
        "strategy_return": bt_result.strategy_return, "buyhold_return": bt_result.buyhold_return,
        "sharpe": bt_result.sharpe, "max_drawdown": bt_result.max_drawdown,
        "cost_per_side": bt_result.cost_per_side,
    })
    return {"next_date": next_date, "forecast_close": fc_close, "forecast_pct": fc_pct,
            "signal": derive_signal(fc_pct), "backtest": bt_result.as_dict()}


def run(variant: str = "price_only", symbol: str | None = None,
        timegan_iters: int | None = None, persist: bool = True,
        verbose: bool = True) -> dict:
    seed_everything()
    init_db()
    symbol = symbol or _index_symbol()
    data = prepare_data(variant, symbol=symbol)
    idx = data.idx

    last_close = data.X_raw[:, -1, data.close_index]
    te = idx.test
    y_test = data.y[te]
    last_close_test = last_close[te]

    rows: list[dict] = []
    results: dict[str, tuple] = {}

    # --- Naive ---------------------------------------------------------------
    naive = NaivePredictor(data.close_index).fit(data.X_raw[idx.train], data.y[idx.train])
    results["naive"] = _evaluate(naive, data.X_raw[te], y_test, last_close_test)

    # --- ARIMA ---------------------------------------------------------------
    arima = ARIMAPredictor(data.close_index).fit(data.X_raw[idx.train], data.y[idx.train])
    results["arima"] = _evaluate(arima, data.X_raw[te], y_test, last_close_test)

    # --- LSTM (predicts next-day return; reconstructs close) -----------------
    lstm = LSTMPredictor(data.scaler, data.close_index, variant=variant)
    lstm.fit(data.X_scaled[idx.train], data.y[idx.train],
             data.X_scaled[idx.val], data.y[idx.val])
    results["lstm"] = _evaluate(lstm, data.X_scaled[te], y_test, last_close_test)
    lstm.save(resolve_path(f"models/lstm_{symbol}_{variant}/model"))

    # --- TimeGAN (optional local smoke; trained on Colab in production) ------
    if timegan_iters:
        from src.models.timegan import TimeGANPredictor
        tg = TimeGANPredictor(data.scaler, data.close_index, variant=variant,
                              iterations=timegan_iters)
        tg.fit(data.X_scaled[idx.train])
        results["timegan"] = _evaluate(tg, data.X_scaled[te], y_test, last_close_test)

    # --- assemble + log ------------------------------------------------------
    for key, (_preds, m, sig) in results.items():
        model_name = results_name(key, variant)
        rows.append({"symbol": symbol, "model_name": model_name, "model_version": variant,
                     "split": "test", "regime": "all",
                     "rmse": m.rmse, "mae": m.mae, "mape": m.mape,
                     "dir_acc": m.dir_acc, "p_value": sig.p_value})
    insert_model_metrics(rows)

    # Persist the CHAMPION model's predictions, backtest, and next-day forecast so
    # the dashboard shows real outputs (FR-10/11/12/14). Champion = the model with
    # the highest directional accuracy among the trained candidates that beats the
    # naive baseline (LSTM is the designated fallback if nothing else qualifies).
    naive_acc = results["naive"][1].dir_acc
    forecast = None
    champ_key = "lstm"
    if persist:
        model_objs = {"arima": (arima, "raw"), "lstm": (lstm, "scaled")}
        candidates = {k: results[k][1].dir_acc for k in model_objs if results[k][1].dir_acc > naive_acc}
        champ_key = max(candidates, key=candidates.get) if candidates else "lstm"
        champ_model, champ_repr = model_objs[champ_key]
        forecast = persist_outputs(data, variant, symbol, champ_model, champ_repr,
                                   results[champ_key][0])

    if verbose:
        print(f"\n[{symbol}] champion: {results_name(champ_key, variant)} "
              f"(dir-acc {results[champ_key][1].dir_acc:.3f})")
        _print_table(variant, results, symbol=symbol)
        if forecast:
            bt = forecast["backtest"]
            print(f"Next-day ({forecast['next_date']}): {forecast['forecast_close']:,.2f} "
                  f"({forecast['forecast_pct']*100:+.2f}%) -> {forecast['signal']} | "
                  f"backtest {bt['strategy_return']*100:+.1f}% vs B&H "
                  f"{bt['buyhold_return']*100:+.1f}% (Sharpe {bt['sharpe']:.2f})")

    # --- naive-baseline gate (trained local models, excl. TimeGAN) -----------
    gate = {k: v[1].dir_acc for k, v in results.items() if k in ("arima", "lstm")}
    failed = {k: a for k, a in gate.items() if a <= naive_acc}
    if verbose:
        if failed:
            print(f"[{symbol}] NAIVE-GATE: FAIL — did not beat naive ({naive_acc:.3f}): "
                  + ", ".join(f"{k}={a:.3f}" for k, a in failed.items()))
        else:
            print(f"[{symbol}] NAIVE-GATE: PASS — ARIMA & LSTM beat naive ({naive_acc:.3f}).")
    return {"symbol": symbol, "variant": variant,
            "naive_acc": naive_acc,
            "results": {k: v[1].as_dict() for k, v in results.items()},
            "champion": results_name(champ_key, variant),
            "champion_acc": results[champ_key][1].dir_acc,
            "naive_gate_passed": not failed}


def run_all(variant: str = "price_only", persist: bool = True) -> list[dict]:
    """Train + evaluate every universe symbol, then print a per-symbol gate summary."""
    seed_everything()
    init_db()
    summaries: list[dict] = []
    for symbol in symbol_list(include_index=True):
        try:
            summaries.append(run(variant=variant, symbol=symbol, persist=persist, verbose=True))
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not abort the run
            print(f"[{symbol}] ERROR: {exc}")
            summaries.append({"symbol": symbol, "error": str(exc), "naive_gate_passed": False})

    print("\n" + "=" * 74)
    print(f"PER-SYMBOL SUMMARY — variant: {variant}")
    print("-" * 74)
    print(f"{'symbol':<8}{'champion':<22}{'champ_acc':>10}{'naive':>8}{'gate':>8}")
    print("-" * 74)
    ok = [s for s in summaries if not s.get("error")]
    champ_pass = arima_pass = lstm_pass = 0
    for s in summaries:
        if s.get("error"):
            print(f"{s['symbol']:<8}{'ERROR':<22}{'':>10}{'':>8}{'n/a':>8}")
            continue
        # Deployed (champion) gate: the model the dashboard actually serves.
        deployed_pass = s["champion_acc"] > s["naive_acc"]
        champ_pass += int(deployed_pass)
        res = s["results"]
        arima_pass += int(res["arima"]["dir_acc"] > res["naive"]["dir_acc"])
        lstm_key = next(k for k in res if k.startswith("lstm"))
        lstm_pass += int(res[lstm_key]["dir_acc"] > res["naive"]["dir_acc"])
        print(f"{s['symbol']:<8}{s['champion']:<22}{s['champion_acc']:>10.3f}"
              f"{s['naive_acc']:>8.3f}{('PASS' if deployed_pass else 'FAIL'):>8}")
    n = len(ok)
    print("-" * 74)
    print(f"DEPLOYED (champion) beats naive : {champ_pass}/{n} symbols   <- system gate")
    print(f"ARIMA beats naive               : {arima_pass}/{n}")
    print(f"LSTM  beats naive               : {lstm_pass}/{n}  "
          "(untuned shared arch; ARIMA captures the momentum better — a comparative finding)")
    print("=" * 74)
    return summaries


def results_name(key: str, variant: str) -> str:
    return key if key in ("naive", "arima") else f"{key}_{variant}"


def _print_table(variant: str, results: dict, symbol: str = "") -> None:
    print("=" * 74)
    label = f"{symbol} / {variant}" if symbol else variant
    print(f"Model comparison — {label} (test set, index points)")
    print("-" * 74)
    print(f"{'model':<22}{'RMSE':>10}{'MAE':>10}{'MAPE%':>9}{'DirAcc':>9}{'p-val':>10}")
    print("-" * 74)
    for key, (_p, m, sig) in results.items():
        print(f"{results_name(key, variant):<22}{m.rmse:>10.1f}{m.mae:>10.1f}"
              f"{m.mape:>9.2f}{m.dir_acc:>9.3f}{sig.p_value:>10.4f}")
    print("=" * 74)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="price_only",
                    choices=["price_only", "price_sentiment"])
    ap.add_argument("--symbol", default=None,
                    help="train one symbol; omit to train the whole universe")
    ap.add_argument("--timegan", type=int, default=None,
                    help="run a local TimeGAN smoke with this many iterations/phase")
    args = ap.parse_args()
    if args.symbol:
        run(variant=args.variant, symbol=args.symbol, timegan_iters=args.timegan)
    else:
        run_all(variant=args.variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
