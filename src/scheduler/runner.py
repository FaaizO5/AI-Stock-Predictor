"""Background scheduler — the SEPARATE process that writes to the DB (R-8, §4).

This is the mandated decoupling: the 60-second live loop and the daily ingest run
HERE, in their own process, writing to SQLite. The Streamlit app only ever READS
from the DB. Running the loop inside Streamlit would conflict with its top-to-bottom
rerun model, so it must never be imported by the app.

Jobs (local mode):
  * live  — every 60s during PSX market hours: scrape live value -> live_quotes
  * daily — once after market close: scrape latest OHLCV + backfill prediction actuals

On Streamlit Cloud this process cannot run persistently; there, GitHub Actions cron
invokes the same ``src.pipeline.*`` entrypoints instead (see .github/workflows).

Run locally::

    python -m src.scheduler.runner
"""
from __future__ import annotations

import logging
from datetime import datetime, time

from src.config import seed_everything
from src.db.schema import init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s [scheduler] %(message)s")
log = logging.getLogger("scheduler")

# PSX trades ~09:30–15:30 PKT, Mon–Fri. We gate the live loop to roughly these
# hours in local server time; refine to PKT if the server is in another zone.
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(15, 30)


def is_market_hours(now: datetime | None = None) -> bool:
    now = now or datetime.now()
    if now.weekday() >= 5:           # Sat/Sun
        return False
    return MARKET_OPEN <= now.time() <= MARKET_CLOSE


def live_job() -> None:
    """60s job: poll live values for the whole universe, only during market hours."""
    if not is_market_hours():
        return
    from src.ingestion.live_scraper import poll_all
    try:
        summaries = poll_all()
        stored = sum(s["stored"] for s in summaries)
        if stored:
            log.info("live quotes stored for %d symbols", stored)
    except Exception as exc:  # noqa: BLE001 - never let a job crash the scheduler
        log.warning("live_job error: %s", exc)


def daily_job() -> None:
    """End-of-day job: append the latest trading day for all symbols + backfill actuals."""
    from src.pipeline.backfill_actuals import backfill_actuals
    from src.ingestion.daily_scraper import ingest_all_daily
    try:
        summaries = ingest_all_daily()
        log.info("daily ingest: %d symbols, %d rows inserted",
                 len(summaries), sum(s["inserted"] for s in summaries))
        n = backfill_actuals()
        log.info("backfilled %d matured prediction(s)", n)
    except Exception as exc:  # noqa: BLE001
        log.warning("daily_job error: %s", exc)


def build_scheduler():
    """Construct (but do not start) the APScheduler with both jobs."""
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.interval import IntervalTrigger

    sched = BackgroundScheduler()
    sched.add_job(live_job, IntervalTrigger(seconds=60), id="live", max_instances=1,
                  coalesce=True)
    sched.add_job(daily_job, CronTrigger(day_of_week="mon-fri", hour=16, minute=0),
                  id="daily")
    return sched


def main() -> int:
    seed_everything()
    init_db()
    sched = build_scheduler()
    log.info("starting scheduler: live every 60s (market hours), daily at 16:00 Mon-Fri")
    sched.start()
    try:
        import time as _time
        while True:
            _time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        log.info("shutting down scheduler")
        sched.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
