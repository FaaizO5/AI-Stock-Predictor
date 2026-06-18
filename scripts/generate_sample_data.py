"""Generate a PLACEHOLDER Investing.com-format KSE-100 history CSV.

This is synthetic data so the pipeline can be built and tested end-to-end before
the real one-time export is available. Replace ``data/raw/investing_kse100.csv``
with the genuine Investing.com export (Karachi 100 -> Historical Data -> max
range -> Download Data) for real results.

The daily returns are NOT an i.i.d. random walk (which would be unbeatable by any
model, leaving directional accuracy pinned at 50%). Instead they follow a mild
AR(1) momentum process so the series contains *some* learnable structure — enough
for ARIMA/LSTM to beat the naive baseline in the honest 55-62% range, validating
that the modelling pipeline actually works. This structure is a property of the
SYNTHETIC fixture only; on real KSE-100 data the models discover the market's own
(weaker, noisier) structure.

Output format matches the Investing.com export exactly:
    "Date","Price","Open","High","Low","Vol.","Change %"
- newest row first (descending date)
- prices with thousands separators ("172,400.50")
- volume with magnitude suffix ("125.50M")
- dates as MM/DD/YYYY
"""
from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "investing_kse100.csv"
START = date(2015, 1, 1)
END = date(2026, 6, 12)
SEED = 42


def _is_weekday(d: date) -> bool:
    return d.weekday() < 5  # Mon-Fri (PSX trades weekdays only)


def generate() -> list[dict]:
    rng = np.random.default_rng(SEED)
    rows: list[dict] = []
    level = 32000.0          # approx KSE-100 in early 2015
    drift = 0.0005           # mild upward daily drift
    vol = 0.008              # innovation volatility
    phi = 0.32               # AR(1) momentum on returns -> learnable structure

    d = START
    prev_close = level
    prev_ret = 0.0
    while d <= END:
        if _is_weekday(d):
            # AR(1) return process: today's return partly persists tomorrow.
            eps = rng.normal(0.0, vol)
            ret = drift + phi * (prev_ret - drift) + eps
            prev_ret = ret
            close = max(prev_close * (1.0 + ret), 1000.0)
            open_ = prev_close * (1.0 + rng.normal(0, vol * 0.3))
            high = max(open_, close) * (1.0 + abs(rng.normal(0, vol * 0.4)))
            low = min(open_, close) * (1.0 - abs(rng.normal(0, vol * 0.4)))
            volume = abs(rng.normal(150e6, 40e6))
            change = (close / prev_close - 1.0) * 100.0
            rows.append({
                "Date": d.strftime("%m/%d/%Y"),
                "Price": f"{close:,.2f}",
                "Open": f"{open_:,.2f}",
                "High": f"{high:,.2f}",
                "Low": f"{low:,.2f}",
                "Vol.": f"{volume / 1e6:.2f}M",
                "Change %": f"{change:.2f}%",
            })
            prev_close = close
        d += timedelta(days=1)

    rows.reverse()  # newest first, like Investing.com
    return rows


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = generate()
    fieldnames = ["Date", "Price", "Open", "High", "Low", "Vol.", "Change %"]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic rows to {OUT}")


if __name__ == "__main__":
    main()
