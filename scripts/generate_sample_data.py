"""Generate PLACEHOLDER Investing.com-format CSVs — one per symbol.

Synthetic data so the multi-stock pipeline runs end-to-end before real PSX
DataPortal scraping is wired. Writes ``data/raw/<SYMBOL>.csv`` for the index plus
every pilot stock in ``config.yaml``'s universe. Replace each file with the real
per-company export for genuine results.

Each series uses a mild AR(1) momentum process (so models can beat the naive
baseline; a pure random walk is unbeatable by design) with per-symbol level,
drift, volatility and momentum so the stocks look distinct. This structure is a
property of the synthetic fixture only.

Format matches the Investing.com export exactly:
    "Date","Price","Open","High","Low","Vol.","Change %"  (newest row first)
"""
from __future__ import annotations

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

# Allow running directly (`python scripts/generate_sample_data.py`) by putting the
# project root on sys.path before importing the src package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import universe_symbols  # noqa: E402

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
START = date(2015, 1, 1)
END = date(2026, 6, 12)


def _is_weekday(d: date) -> bool:
    return d.weekday() < 5  # PSX trades weekdays only


def _params_for(symbol: str, is_index: bool) -> dict:
    """Deterministic per-symbol parameters derived from the ticker."""
    seed = abs(hash(symbol)) % (2**32)
    rng = np.random.default_rng(seed)
    if is_index:
        level = 40000.0
    else:
        level = float(rng.uniform(40, 600))     # per-share price in PKR
    return {
        "seed": seed,
        "level": level,
        "drift": float(rng.uniform(0.0002, 0.0008)),
        "vol": float(rng.uniform(0.007, 0.014)),
        "phi": float(rng.uniform(0.20, 0.40)),   # AR(1) momentum
        "vol_scale": level * float(rng.uniform(2e3, 2e4)),
    }


def generate_one(symbol: str, is_index: bool) -> list[dict]:
    p = _params_for(symbol, is_index)
    rng = np.random.default_rng(p["seed"])
    rows: list[dict] = []
    prev_close = p["level"]
    prev_ret = 0.0
    d = START
    while d <= END:
        if _is_weekday(d):
            eps = rng.normal(0.0, p["vol"])
            ret = p["drift"] + p["phi"] * (prev_ret - p["drift"]) + eps
            prev_ret = ret
            close = max(prev_close * (1.0 + ret), 1.0)
            open_ = prev_close * (1.0 + rng.normal(0, p["vol"] * 0.3))
            high = max(open_, close) * (1.0 + abs(rng.normal(0, p["vol"] * 0.4)))
            low = min(open_, close) * (1.0 - abs(rng.normal(0, p["vol"] * 0.4)))
            volume = abs(rng.normal(p["vol_scale"], p["vol_scale"] * 0.3))
            change = (close / prev_close - 1.0) * 100.0
            rows.append({
                "Date": d.strftime("%m/%d/%Y"),
                "Price": f"{close:,.2f}", "Open": f"{open_:,.2f}",
                "High": f"{high:,.2f}", "Low": f"{low:,.2f}",
                "Vol.": f"{volume / 1e6:.2f}M", "Change %": f"{change:.2f}%",
            })
            prev_close = close
        d += timedelta(days=1)
    rows.reverse()  # newest first
    return rows


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Date", "Price", "Open", "High", "Low", "Vol.", "Change %"]
    total = 0
    for s in universe_symbols(include_index=True):
        rows = generate_one(s["symbol"], bool(s["is_index"]))
        out = RAW_DIR / f"{s['symbol']}.csv"
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        total += len(rows)
        print(f"  {s['symbol']:<7} {len(rows)} rows -> {out.name}")
    print(f"Wrote {total} synthetic rows across the universe to {RAW_DIR}")


if __name__ == "__main__":
    main()
