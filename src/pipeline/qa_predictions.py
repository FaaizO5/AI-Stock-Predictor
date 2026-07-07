"""Prediction-QA agent: verify that logged forecasts are actually accurate (FR-12).

This is an independent quality gate over the ``predictions`` table. It does NOT
trust the stored ``abs_error`` / ``correct_direction`` columns - it recomputes them
from the realized ``prices`` for the *same symbol*, then judges each symbol against
the project's honest target bands (README "Models & honest targets"):

* directional accuracy in the **55-62%** band (``> 0.68`` smells of leakage),
* MAPE in the **4-6%** band,

and runs integrity checks that catch a broken accuracy loop - stored errors that
disagree with reality, NULL forecasts, stale forecasts whose actuals were never
backfilled, and duplicate target dates.

It also audits the deterministic transforms generation stacks on the model's raw
``predicted_close`` (``pct_integrity`` and ``signal_integrity``): the percent-change
and the Buy/Hold/Sell mapping. These need no realized actual, so they verify the
*pending* live forecast - the number the dashboard shows right now - before it
matures.

Every check returns ``PASS`` / ``WARN`` / ``FAIL`` (or ``SKIP`` when there isn't
enough matured data yet). The process exits non-zero if any check FAILs, so it can
gate CI or a nightly run after :mod:`src.pipeline.backfill_actuals`.

Usage::

    python -m src.pipeline.qa_predictions                 # whole universe
    python -m src.pipeline.qa_predictions --symbol OGDC   # one symbol
    python -m src.pipeline.qa_predictions --json          # machine-readable report
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.db.repository import get_ready_engine, read_predictions, read_symbols
from src.evaluation.metrics import directional_accuracy, mape
from src.signal.rules import derive_signal, thresholds

# Severity ordering so a report can roll up to its worst check.
_RANK = {"SKIP": 0, "PASS": 1, "WARN": 2, "FAIL": 3}


@dataclass
class Check:
    """One QA assertion and its outcome."""
    name: str
    status: str          # SKIP | PASS | WARN | FAIL
    detail: str
    metrics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"name": self.name, "status": self.status,
                "detail": self.detail, "metrics": self.metrics}


@dataclass
class SymbolReport:
    symbol: str
    checks: list[Check]

    @property
    def status(self) -> str:
        ranked = [c.status for c in self.checks if c.status != "SKIP"]
        if not ranked:
            return "SKIP"
        return max(ranked, key=lambda s: _RANK[s])

    def as_dict(self) -> dict:
        return {"symbol": self.symbol, "status": self.status,
                "checks": [c.as_dict() for c in self.checks]}


@dataclass
class QAReport:
    generated_at: str
    symbols: list[SymbolReport]

    @property
    def status(self) -> str:
        ranked = [s.status for s in self.symbols if s.status != "SKIP"]
        if not ranked:
            return "SKIP"
        return max(ranked, key=lambda s: _RANK[s])

    def as_dict(self) -> dict:
        return {"generated_at": self.generated_at, "status": self.status,
                "symbols": [s.as_dict() for s in self.symbols]}

    def to_text(self) -> str:
        icon = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL", "SKIP": "SKIP"}
        lines = [f"Prediction QA - overall: {self.status}  ({self.generated_at})", ""]
        for sr in self.symbols:
            lines.append(f"[{icon[sr.status]}] {sr.symbol}")
            for c in sr.checks:
                lines.append(f"    {icon[c.status]:4}  {c.name}: {c.detail}")
        return "\n".join(lines)


def _qa_cfg() -> dict:
    qa = (CONFIG.get("evaluation", {}) or {}).get("qa", {}) or {}
    return {
        "dir_acc_target": float(qa.get("dir_acc_target", 0.55)),
        "dir_acc_floor": float(qa.get("dir_acc_floor", 0.50)),
        "leakage_alarm": float(CONFIG.get("evaluation", {}).get("dir_acc_leakage_alarm", 0.68)),
        "mape_target": float(qa.get("mape_target", 6.0)),
        "mape_ceiling": float(qa.get("mape_ceiling", 15.0)),
        "min_matured": int(qa.get("min_matured", 10)),
        "abs_error_tol": float(qa.get("abs_error_tol", 0.01)),
        "pct_tol": float(qa.get("pct_tol", 1e-4)),
        "dir_flat_tol": float(qa.get("dir_flat_tol", 1e-6)),
    }


def _prev_close_map(conn, symbol: str) -> pd.DataFrame:
    """Sorted (date, close) price history for one symbol - for the reference close
    each next-day forecast moves from. Same-symbol only (no cross-symbol bleed)."""
    return pd.read_sql(
        "SELECT date, close FROM prices WHERE symbol = :s ORDER BY date",
        conn, params={"s": symbol},
    )


def _prev_close(prices: pd.DataFrame, target_date: str) -> float | None:
    """Last close strictly before ``target_date`` (the reference for direction)."""
    before = prices[prices["date"] < target_date]
    return float(before["close"].iloc[-1]) if not before.empty else None


def _generation_checks(gen: pd.DataFrame, th: dict) -> list[Check]:
    """Audit the deterministic transforms generation stacks on the model's raw
    ``predicted_close`` (see :func:`src.pipeline.train.persist_outputs`):

    * ``predicted_pct`` must equal ``predicted_close / prev_close - 1``,
    * ``signal`` must equal ``derive_signal(predicted_pct)`` under the config thresholds.

    Neither needs a realized actual, so these also verify the latest *pending*
    forecast - the number the dashboard is showing right now - before it matures.
    ``gen`` is the subset of rows that have both a ``predicted_close`` and a
    resolvable ``prev_close`` (the reference close the move is measured from).
    """
    if gen.empty:
        return [Check("pct_integrity", "SKIP", "no rows with a forecast + reference close"),
                Check("signal_integrity", "SKIP", "no rows with a forecast + reference close")]

    checks: list[Check] = []
    # The single source of truth: the percent move implied by predicted_close.
    r = (gen["predicted_close"].to_numpy(dtype=float)
         / gen["prev_close"].to_numpy(dtype=float)) - 1.0

    # --- predicted_pct integrity ---------------------------------------------
    # Generation emits a fraction; a row stored in percent units is a convention
    # smell (WARN), while a value that matches neither convention is a real bug.
    has_pct = gen["predicted_pct"].notna().to_numpy()
    if has_pct.any():
        stored = gen["predicted_pct"].to_numpy(dtype=float)
        tol = th["pct_tol"]
        frac_ok = np.abs(stored - r) <= tol
        pct_ok = np.abs(stored - 100.0 * r) <= tol * 100.0
        bad = has_pct & ~(frac_ok | pct_ok)
        n_bad = int(bad.sum())
        n_pct_units = int((has_pct & pct_ok & ~frac_ok).sum())
        if n_bad:
            status, msg = "FAIL", (f"{n_bad} row(s) where predicted_pct != "
                                   "predicted_close/prev_close - 1")
        elif n_pct_units:
            status, msg = "WARN", (f"{n_pct_units} row(s) store predicted_pct in percent "
                                   "units; generation emits a fraction")
        else:
            status, msg = "PASS", "predicted_pct matches predicted_close vs reference close"
        checks.append(Check("pct_integrity", status, msg,
                            {"n_bad": n_bad, "n_pct_units": n_pct_units,
                             "n": int(has_pct.sum())}))
    else:
        checks.append(Check("pct_integrity", "SKIP", "no non-NULL predicted_pct to verify"))

    # --- signal integrity -----------------------------------------------------
    # The Buy/Hold/Sell label must follow from predicted_close vs the reference
    # close under the config thresholds - independent of how predicted_pct is stored.
    has_sig = gen["signal"].notna().to_numpy()
    if has_sig.any():
        expected = np.array([derive_signal(float(x)) for x in r])
        bad = has_sig & (gen["signal"].to_numpy() != expected)
        n_bad = int(bad.sum())
        bt, st = thresholds()
        checks.append(Check(
            "signal_integrity",
            "FAIL" if n_bad else "PASS",
            f"{n_bad} row(s) where stored signal != derive_signal(pct) "
            f"(buy>{bt:+.3f}, sell<{st:+.3f})",
            {"n_bad": n_bad, "n": int(has_sig.sum())},
        ))
    else:
        checks.append(Check("signal_integrity", "SKIP", "no non-NULL signal to verify"))

    return checks


def qa_symbol(symbol: str, preds: pd.DataFrame, conn, th: dict) -> SymbolReport:
    checks: list[Check] = []
    n_total = len(preds)

    if n_total == 0:
        checks.append(Check("coverage", "SKIP", "no predictions logged"))
        return SymbolReport(symbol, checks)

    # --- forecast integrity (independent of matured actuals) ------------------
    n_null = int(preds["predicted_close"].isna().sum()
                 + preds["predicted_pct"].isna().sum())
    checks.append(Check(
        "null_forecasts",
        "FAIL" if n_null else "PASS",
        f"{n_null} NULL predicted_close/predicted_pct value(s)",
        {"n_null": n_null},
    ))

    n_dupe = int(preds.duplicated(subset=["target_date", "model_version"]).sum())
    checks.append(Check(
        "duplicate_targets",
        "FAIL" if n_dupe else "PASS",
        f"{n_dupe} duplicate (target_date, model_version) row(s)",
        {"n_dupe": n_dupe},
    ))

    prices = _prev_close_map(conn, symbol)
    latest_price_date = prices["date"].iloc[-1] if not prices.empty else None

    # Reference close (the close each next-day forecast moves FROM) for EVERY row,
    # matured or not. The generation-side checks below need only this plus
    # predicted_close, so they can audit the still-pending live forecast too.
    preds = preds.copy()
    preds["prev_close"] = preds["target_date"].map(lambda d: _prev_close(prices, d))

    pending = preds[preds["actual_close"].isna()]
    stale = pending[pending["target_date"] < latest_price_date] if latest_price_date else pending.iloc[:0]
    checks.append(Check(
        "stale_forecasts",
        "WARN" if len(stale) else "PASS",
        f"{len(stale)} matured forecast(s) still missing an actual - run backfill_actuals",
        {"n_stale": int(len(stale))},
    ))

    # --- generation-side transform audit (no realized actual required) --------
    gen = preds[preds["predicted_close"].notna() & preds["prev_close"].notna()].copy()
    checks.extend(_generation_checks(gen, th))

    matured = preds[preds["actual_close"].notna()].copy()
    if len(matured) == 0:
        checks.append(Check("coverage", "SKIP",
                            f"{n_total} logged, 0 matured - nothing to verify yet"))
        return SymbolReport(symbol, checks)

    checks.append(Check(
        "coverage", "PASS",
        f"{len(matured)}/{n_total} predictions matured (have a realized close)",
        {"matured": int(len(matured)), "total": n_total},
    ))

    # We can only recompute accuracy for rows that are both anchored (have a prior
    # close) and carry a real forecast.
    anchored = matured[
        matured["prev_close"].notna()
        & matured["predicted_close"].notna()
        & matured["predicted_pct"].notna()
    ].copy()

    if anchored.empty:
        checks.append(Check("accuracy", "SKIP",
                            "no anchored matured rows with a usable forecast to verify"))
        return SymbolReport(symbol, checks)

    # --- stored-vs-recomputed integrity (catches a broken accuracy loop) ------
    recomputed_abs = (anchored["actual_close"] - anchored["predicted_close"]).abs()
    stored_abs = anchored["abs_error"]
    abs_mismatch = int((stored_abs.notna()
                        & ((stored_abs - recomputed_abs).abs() > th["abs_error_tol"])).sum())
    checks.append(Check(
        "abs_error_integrity",
        "FAIL" if abs_mismatch else "PASS",
        f"{abs_mismatch} row(s) where stored abs_error != |actual - predicted|",
        {"n_mismatch": abs_mismatch},
    ))

    prev = anchored["prev_close"].to_numpy()
    move = anchored["actual_close"].to_numpy() - prev
    actual_dir = np.sign(move)
    # Flat day: a move below a tiny relative tolerance is float-precision noise, not a
    # real direction. Generation compares bit-identical float32s and calls a flat day
    # "up"; match that here so a zero-move close (actual == prev within float rounding)
    # never registers as a false integrity mismatch.
    actual_dir[np.abs(move) <= np.abs(prev) * th["dir_flat_tol"]] = 1
    pred_dir = np.sign(anchored["predicted_pct"].to_numpy())
    actual_dir[actual_dir == 0] = 1
    pred_dir[pred_dir == 0] = 1
    recomputed_correct = (actual_dir == pred_dir).astype(int)
    stored_correct = anchored["correct_direction"]
    dir_mismatch = int((stored_correct.notna()
                        & (stored_correct.to_numpy() != recomputed_correct)).sum())
    checks.append(Check(
        "direction_integrity",
        "FAIL" if dir_mismatch else "PASS",
        f"{dir_mismatch} row(s) where stored correct_direction disagrees with realized "
        f"(same-symbol) direction",
        {"n_mismatch": dir_mismatch},
    ))

    # --- accuracy vs the honest target bands ----------------------------------
    if len(anchored) < th["min_matured"]:
        checks.append(Check(
            "accuracy", "SKIP",
            f"only {len(anchored)} anchored matured rows (< min_matured "
            f"{th['min_matured']}) - not judging accuracy yet",
            {"n": int(len(anchored))},
        ))
        return SymbolReport(symbol, checks)

    y_true = anchored["actual_close"].to_numpy(dtype=float)
    y_pred = anchored["predicted_close"].to_numpy(dtype=float)
    last_close = anchored["prev_close"].to_numpy(dtype=float)

    da = directional_accuracy(y_true, y_pred, last_close)
    mp = mape(y_true, y_pred)

    if da < th["dir_acc_floor"]:
        da_status, da_msg = "FAIL", "no better than chance"
    elif da > th["leakage_alarm"]:
        da_status, da_msg = "WARN", f"> leakage alarm {th['leakage_alarm']:.2f} - possible leakage"
    elif da < th["dir_acc_target"]:
        da_status, da_msg = "WARN", f"below honest target {th['dir_acc_target']:.0%}"
    else:
        da_status, da_msg = "PASS", "within honest band"
    checks.append(Check(
        "directional_accuracy", da_status,
        f"{da:.1%} over {len(anchored)} days - {da_msg}",
        {"dir_acc": round(da, 4), "n": int(len(anchored))},
    ))

    if mp > th["mape_ceiling"]:
        mp_status, mp_msg = "FAIL", f"above ceiling {th['mape_ceiling']:.0f}%"
    elif mp > th["mape_target"]:
        mp_status, mp_msg = "WARN", f"above honest target {th['mape_target']:.0f}%"
    else:
        mp_status, mp_msg = "PASS", "within honest band"
    checks.append(Check(
        "mape", mp_status,
        f"{mp:.2f}% - {mp_msg}",
        {"mape": round(mp, 4)},
    ))

    return SymbolReport(symbol, checks)


def run_qa(symbol: str | None = None, engine=None) -> QAReport:
    """Verify logged predictions for one symbol or the whole universe."""
    engine = get_ready_engine(engine)
    if symbol:
        symbols = [symbol]
    else:
        symbols = read_symbols(active_only=True, include_index=True,
                               engine=engine)["symbol"].tolist()

    th = _qa_cfg()
    reports: list[SymbolReport] = []
    with engine.connect() as conn:
        for sym in symbols:
            preds = read_predictions(symbol=sym, engine=engine)
            reports.append(qa_symbol(sym, preds, conn, th))

    return QAReport(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        symbols=reports,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify logged-prediction accuracy.")
    ap.add_argument("--symbol", default=None, help="QA one symbol; omit for the universe")
    ap.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = ap.parse_args()

    report = run_qa(symbol=args.symbol)
    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        print(report.to_text())
    # Exit non-zero on FAIL so this can gate CI / a nightly run.
    return 1 if report.status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
