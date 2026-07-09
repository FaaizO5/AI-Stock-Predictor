"""Honest accuracy ceiling study — can features + ML beat the coin flip? (research)

Pools every symbol's causal technical features, builds an up/down target at several
horizons, splits CHRONOLOGICALLY (all early dates train, later dates test — no
shuffling, no leakage), trains a gradient-boosted classifier, and reports honest
out-of-sample directional accuracy against naive baselines. The >68% leakage alarm
stays on: a test score above it is treated as a bug to investigate, not a win.

Run:  python scripts/accuracy_study.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from src.config import CONFIG, symbol_list  # noqa: E402
from src.pipeline.build_features import build_feature_frame  # noqa: E402

ALARM = float(CONFIG["evaluation"]["dir_acc_leakage_alarm"])
HORIZONS = [1, 5, 20]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    """Stationary, causal features (no raw price levels)."""
    c = df["close"]
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = c.pct_change(1)
    out["ret_5"] = c.pct_change(5)
    out["ret_20"] = c.pct_change(20)
    for col in ("rsi", "macd_hist", "bb_width", "volatility"):
        if col in df:
            out[col] = df[col]
    if "sma_10" in df:
        out["c_sma10"] = c / df["sma_10"] - 1.0
    if "sma_20" in df:
        out["c_sma20"] = c / df["sma_20"] - 1.0
    if {"ema_12", "ema_26"}.issubset(df.columns):
        out["ema_ratio"] = df["ema_12"] / df["ema_26"] - 1.0
    if "volume" in df:
        out["vol_chg"] = df["volume"].pct_change(5).replace([np.inf, -np.inf], np.nan)
    out["date"] = df["date"].to_numpy()
    return out


def _build(h: int) -> pd.DataFrame:
    frames = []
    for s in symbol_list(include_index=True):
        try:
            df = build_feature_frame(symbol=s).reset_index(drop=True)
        except Exception:
            continue
        c = df["close"].to_numpy(float)
        fut = np.full(len(c), np.nan)
        fut[:-h] = c[h:] / c[:-h] - 1.0
        f = _features(df)
        f["target"] = (fut > 0).astype(float)
        f.loc[fut == 0, "target"] = np.nan     # drop flat
        f.loc[np.isnan(fut), "target"] = np.nan
        frames.append(f)
    data = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
    return data


def main() -> int:
    print("Honest accuracy-ceiling study — chronological split, leakage alarm ON")
    print(f"(leakage alarm = {ALARM:.0%}; a test score above it = suspect, not a win)\n")
    print(f"{'horizon':>8}{'train':>9}{'test':>9}{'always-up':>11}{'momentum':>10}{'ML model':>10}{'flag':>7}")
    print("-" * 64)
    for h in HORIZONS:
        data = _build(h)
        data = data.sort_values("date").reset_index(drop=True)
        cut = int(len(data) * 0.70)
        tr, te = data.iloc[:cut], data.iloc[cut:]
        feat_cols = [c for c in data.columns if c not in ("target", "date")]
        Xtr, ytr = tr[feat_cols].to_numpy(), tr["target"].to_numpy()
        Xte, yte = te[feat_cols].to_numpy(), te["target"].to_numpy()

        base_up = max(yte.mean(), 1 - yte.mean())            # always-predict-majority
        mom = (np.sign(te["ret_" + (str(h) if h in (1, 5, 20) else "5")].to_numpy()) > 0).astype(float)
        mom_acc = (mom == yte).mean()

        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300,
            l2_regularization=1.0, random_state=42)
        clf.fit(Xtr, ytr)
        ml_acc = (clf.predict(Xte) == yte).mean()
        flag = "LEAK?" if ml_acc > ALARM else "ok"
        print(f"{h:>7}d{len(tr):>9,}{len(te):>9,}{base_up:>10.1%}{mom_acc:>10.1%}{ml_acc:>10.1%}{flag:>7}")

    print("\nInterpretation: an honest model should land in ~50-62%. A test score above "
          f"{ALARM:.0%} almost certainly means leakage, not skill.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
