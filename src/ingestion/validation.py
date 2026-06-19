"""Ingest validation guard (FR-13, R-9).

Every price row from any layer (bulk CSV, daily scraper, live scraper) passes
through here BEFORE it can enter the database. This is the guardrail that
prevents a repeat of the ``yfinance`` 0.0000 failure mode polluting training data.

Checks applied to each row:
  1. Numeric-type enforcement (parse strings like "172,400.50", "125.5M").
  2. Reject zero / null / negative prices.
  3. OHLC internal consistency (high >= low; high >= open/close; low <= open/close).
  4. Plausibility band: close within [min_level, max_level] from config.
  5. Plausibility move: |close/prev_close - 1| <= max_daily_move (when a reference
     close is available).
  6. Duplicate-date detection is handled at the DB layer (UNIQUE date) and by the
     caller passing already-seen dates; this module flags duplicates within a batch.

Anomalies are returned as structured rejects (never raised) so the caller can log
them to ``validation_rejects`` and continue (NFR-2 graceful degradation).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Mapping

from src.config import CONFIG

_NUM_CLEAN = re.compile(r"[,\s]")
_SUFFIX = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


@dataclass
class CleanRow:
    """A validated, type-coerced price row ready for insertion."""
    date: str          # ISO YYYY-MM-DD
    open: float | None
    high: float | None
    low: float | None
    close: float
    volume: int | None
    source: str


@dataclass
class ValidationResult:
    clean: list[CleanRow] = field(default_factory=list)
    rejects: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n_ok(self) -> int:
        return len(self.clean)

    @property
    def n_rejected(self) -> int:
        return len(self.rejects)


def parse_number(value: Any) -> float | None:
    """Parse a numeric value that may be a string with thousands separators or a
    magnitude suffix (Investing.com volume like '125.5M'). Returns None if unparseable.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return None if (isinstance(value, float) and math.isnan(value)) else float(value)
    s = str(value).strip()
    if not s or s in {"-", "N/A", "n/a", "null", "None"}:
        return None
    mult = 1.0
    if s and s[-1].upper() in _SUFFIX:
        mult = _SUFFIX[s[-1].upper()]
        s = s[:-1]
    s = _NUM_CLEAN.sub("", s).replace("%", "")
    try:
        return float(s) * mult
    except ValueError:
        return None


def parse_date(value: Any) -> str | None:
    """Normalize a date to ISO ``YYYY-MM-DD``. Accepts common Investing.com /
    PSX formats. Returns None if unparseable.
    """
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    s = str(value).strip().strip('"')
    if not s:
        return None
    # pandas Timestamp repr fallback
    fmts = ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%b %d, %Y", "%d-%b-%Y", "%Y/%m/%d")
    for fmt in fmts:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    try:  # last resort: let pandas try
        import pandas as pd

        ts = pd.to_datetime(s, errors="coerce")
        return None if ts is pd.NaT or ts is None else ts.strftime("%Y-%m-%d")
    except Exception:
        return None


def validate_price_row(
    raw: Mapping[str, Any],
    *,
    prev_close: float | None = None,
) -> tuple[CleanRow | None, str | None]:
    """Validate a single raw price row.

    ``raw`` keys (case-insensitive handled by the caller): date, open, high, low,
    close, volume, source. ``prev_close`` is the most recent valid close used for
    the plausibility-move check.

    Returns ``(CleanRow, None)`` on success or ``(None, reason)`` on rejection.
    """
    v = CONFIG["validation"]

    iso = parse_date(raw.get("date"))
    if iso is None:
        return None, f"unparseable date: {raw.get('date')!r}"

    close = parse_number(raw.get("close"))
    if close is None:
        return None, "close is null/unparseable"
    if close <= 0:
        return None, f"close non-positive ({close})"

    o = parse_number(raw.get("open"))
    h = parse_number(raw.get("high"))
    low = parse_number(raw.get("low"))
    vol = parse_number(raw.get("volume"))

    for name, val in (("open", o), ("high", h), ("low", low)):
        if val is not None and val <= 0:
            return None, f"{name} non-positive ({val})"

    # Plausibility band (targets corrupt close values directly).
    if not (v["min_level"] <= close <= v["max_level"]):
        return None, f"close {close} outside band [{v['min_level']},{v['max_level']}]"

    # Plausibility move vs previous valid close.
    if prev_close and prev_close > 0:
        move = abs(close / prev_close - 1.0)
        if move > v["max_daily_move"]:
            return None, f"daily move {move:.1%} exceeds {v['max_daily_move']:.0%}"

    # OHLC internal consistency (only when all present).
    if None not in (o, h, low):
        if h < low:
            return None, f"high<{low} low ({h} < {low})"
        if h < max(o, close) - 1e-9 or low > min(o, close) + 1e-9:
            return None, f"OHLC inconsistent (o={o},h={h},l={low},c={close})"

    clean = CleanRow(
        date=iso,
        open=o,
        high=h,
        low=low,
        close=close,
        volume=int(vol) if vol is not None else None,
        source=str(raw.get("source", "")),
    )
    return clean, None


def validate_batch(
    rows: list[Mapping[str, Any]],
    *,
    prev_close: float | None = None,
) -> ValidationResult:
    """Validate a batch of rows in chronological order.

    Updates the rolling ``prev_close`` reference as valid rows are accepted, and
    detects duplicate dates within the batch.
    """
    result = ValidationResult()
    seen_dates: set[str] = set()
    ref = prev_close

    # Process in date order so the rolling reference is meaningful.
    def _key(r: Mapping[str, Any]) -> str:
        return parse_date(r.get("date")) or ""

    for raw in sorted(rows, key=_key):
        clean, reason = validate_price_row(raw, prev_close=ref)
        if clean is None:
            # If the row is structurally valid (positive, in-band, OHLC-consistent)
            # and only tripped the daily-move check, it is most likely a stock split
            # or a legitimate gap — advance the reference to it so we don't
            # cascade-reject every subsequent (post-split) row. The split row itself
            # is still skipped (we don't model a fake ±90% return).
            structural, _ = validate_price_row(raw, prev_close=None)
            if structural is not None:
                ref = structural.close
            result.rejects.append({"raw_payload": dict(raw), "reason": reason})
            continue
        if clean.date in seen_dates:
            result.rejects.append({"raw_payload": dict(raw), "reason": f"duplicate date in batch: {clean.date}"})
            continue
        seen_dates.add(clean.date)
        ref = clean.close
        result.clean.append(clean)

    return result
