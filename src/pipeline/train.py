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

from src.config import resolve_path, seed_everything
from src.db.repository import insert_model_metrics
from src.db.schema import init_db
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


def prepare_data(variant: str) -> Dataset:
    include_sentiment = variant == "price_sentiment"
    df = build_feature_frame(include_sentiment=include_sentiment)
    feat_cols = feature_columns(df, include_sentiment=include_sentiment)
    close_index = feat_cols.index("close")

    X_raw, y, dates = make_windows(df, feat_cols)
    idx = chronological_split(len(X_raw))

    scaler = TrainOnlyScaler().fit_train_only(X_raw[idx.train], y[idx.train])
    X_scaled = scaler.transform_X(X_raw)
    y_scaled = scaler.transform_y(y)

    return Dataset(X_raw, y, X_scaled, y_scaled, dates, idx, scaler, close_index)


def _evaluate(model, X_eval, y_true, last_close):
    preds = model.predict(X_eval)
    metrics = compute_all(y_true, preds, last_close)
    sig = binomial_test(correct_direction_mask(y_true, preds, last_close))
    return preds, metrics, sig


def run(variant: str = "price_only", timegan_iters: int | None = None) -> dict:
    seed_everything()
    init_db()
    data = prepare_data(variant)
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
    lstm.save(resolve_path(f"models/lstm_{variant}/model"))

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
        rows.append({"model_name": model_name, "model_version": variant,
                     "split": "test", "regime": "all",
                     "rmse": m.rmse, "mae": m.mae, "mape": m.mape,
                     "dir_acc": m.dir_acc, "p_value": sig.p_value})
    insert_model_metrics(rows)

    _print_table(variant, results)

    # --- naive-baseline gate (trained local models, excl. TimeGAN) -----------
    naive_acc = results["naive"][1].dir_acc
    gate = {k: v[1].dir_acc for k, v in results.items() if k in ("arima", "lstm")}
    failed = {k: a for k, a in gate.items() if a <= naive_acc}
    print()
    if failed:
        print(f"NAIVE-GATE: FAIL — these did not beat naive ({naive_acc:.3f}): "
              + ", ".join(f"{k}={a:.3f}" for k, a in failed.items()))
    else:
        print(f"NAIVE-GATE: PASS — ARIMA and LSTM beat naive ({naive_acc:.3f}) "
              "on directional accuracy.")
    return {"variant": variant, "results": {k: v[1].as_dict() for k, v in results.items()},
            "naive_gate_passed": not failed}


def results_name(key: str, variant: str) -> str:
    return key if key in ("naive", "arima") else f"{key}_{variant}"


def _print_table(variant: str, results: dict) -> None:
    print("=" * 74)
    print(f"Model comparison — variant: {variant} (test set, index points)")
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
    ap.add_argument("--timegan", type=int, default=None,
                    help="run a local TimeGAN smoke with this many iterations/phase")
    args = ap.parse_args()
    run(variant=args.variant, timegan_iters=args.timegan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
