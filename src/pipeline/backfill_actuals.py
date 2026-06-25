"""CLI entrypoint: backfill matured prediction actuals (FR-12).

For every logged prediction whose ``target_date`` now has a real close in
``prices`` but whose ``actual_close`` is still NULL, fill in ``actual_close``,
``abs_error``, and ``correct_direction``. This closes the prediction-accuracy
loop that feeds the dashboard Accuracy page.

Defensive by design: if the ``predictions`` table is empty (it is written by a
later pipeline step), it simply reports "nothing to backfill" and exits cleanly.

``correct_direction`` compares the predicted direction (vs the close on the day
BEFORE target_date) against the realized direction.

Usage::

    python -m src.pipeline.backfill_actuals
"""
from __future__ import annotations

from sqlalchemy import text

from src.db.repository import get_ready_engine


def backfill_actuals(engine=None) -> int:
    """Fill actuals for matured predictions. Returns rows updated."""
    engine = get_ready_engine(engine)
    updated = 0
    with engine.begin() as conn:
        pending = conn.execute(
            text(
                """SELECT p.id, p.symbol, p.target_date, p.predicted_close, p.predicted_pct,
                          pr.close AS actual_close
                   FROM predictions p
                   JOIN prices pr ON pr.date = p.target_date AND pr.symbol = p.symbol
                   WHERE p.actual_close IS NULL"""
            )
        ).mappings().all()

        for row in pending:
            actual = row["actual_close"]
            predicted = row["predicted_close"]
            abs_error = abs(actual - predicted) if predicted is not None else None

            # Realized direction vs the close the day before target_date.
            prev_close = conn.execute(
                text("SELECT close FROM prices WHERE symbol = :sym AND date < :d "
                     "ORDER BY date DESC LIMIT 1"),
                {"sym": row["symbol"], "d": row["target_date"]},
            ).scalar_one_or_none()

            correct = None
            if prev_close is not None and row["predicted_pct"] is not None:
                actual_dir = 1 if actual >= prev_close else -1
                pred_dir = 1 if row["predicted_pct"] >= 0 else -1
                correct = int(actual_dir == pred_dir)

            conn.execute(
                text(
                    """UPDATE predictions
                       SET actual_close=:a, abs_error=:e, correct_direction=:c
                       WHERE id=:id"""
                ),
                {"a": actual, "e": abs_error, "c": correct, "id": row["id"]},
            )
            updated += 1
    return updated


def main() -> int:
    n = backfill_actuals()
    if n == 0:
        print("nothing to backfill")
    else:
        print(f"backfilled actuals for {n} matured prediction(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
