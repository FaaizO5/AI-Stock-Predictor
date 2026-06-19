"""Tests for the real PSX EOD parser + the stock-split cascade guard."""
from __future__ import annotations

import json

from src.ingestion.eod_loader import parse_eod_json
from src.ingestion.validation import validate_batch


def test_parse_eod_json_shape():
    payload = json.dumps({"status": 1, "data": [
        [1781780400, 337.2, 7936728, 335.0],   # newest
        [1781694000, 334.04, 9568482, 328.9],
    ]})
    rows = parse_eod_json(payload)
    assert len(rows) == 2
    r = rows[0]
    assert r["close"] == 337.2
    assert r["volume"] == 7936728
    assert r["open"] == 335.0          # 4th field ~ open
    assert r["high"] is None and r["low"] is None
    assert r["date"] == "2026-06-18"   # ts -> ISO date


def test_parse_eod_json_bad_input():
    assert parse_eod_json("not json") == []
    assert parse_eod_json(json.dumps({"data": []})) == []
    # rows with null close are skipped
    assert parse_eod_json(json.dumps({"data": [[1781780400, None, 5]]})) == []


def test_split_does_not_cascade_reject():
    # Simulate an unadjusted split: ~5000 -> ~500 (-90%) then normal trading at ~500.
    rows = [{"date": f"2026-01-{d:02d}", "close": c, "source": "t"}
            for d, c in [(5, 5000.0), (6, 5010.0), (7, 500.0),   # day 7 = split (-90%)
                         (8, 505.0), (9, 503.0), (12, 508.0)]]
    result = validate_batch(rows)
    # Only the split day is rejected; the post-split days are kept (no cascade).
    assert result.n_rejected == 1
    assert result.n_ok == 5
    kept = {r.date for r in result.clean}
    assert "2026-01-08" in kept and "2026-01-09" in kept    # post-split survive
