"""CLI: email watchlist signal alerts.

For every user who set an email, checks their watchlist for stocks with an active,
TRUSTED Buy/Sell signal they have not been emailed about yet, and sends a digest.
De-duped via the ``sent_alerts`` table so a given signal is emailed at most once.

Requires SMTP configured (``notifications.smtp.host`` + env creds); otherwise it
reports that email is off and sends nothing. Designed to be run on a schedule
(cron / GitHub Actions) after the daily ``train`` step.

Usage::

    python -m src.pipeline.send_alerts
"""
from __future__ import annotations

from src.db.repository import (
    read_market_overview,
    read_watchlist,
    record_alert,
    users_with_email,
    was_alerted,
)
from src.evaluation.trust import trust_level
from src.notify.email import email_enabled, send_email


def _pending_alerts(username: str, overview) -> list[dict]:
    """Watched stocks with a trusted, un-notified Buy/Sell signal for this user."""
    watch = set(read_watchlist(username))
    if not watch:
        return []
    hits = []
    for _, r in overview[overview["symbol"].isin(watch)].iterrows():
        td = r.get("target_date")
        if (r["signal"] in ("Buy", "Sell") and td
                and trust_level(r["dir_acc"], r["p_value"]).show_signal
                and not was_alerted(username, r["symbol"], td)):
            hits.append(r)
    return hits


def run_alerts() -> int:
    """Send pending alert emails. Returns the number of users emailed."""
    if not email_enabled():
        print("email not configured — set notifications.smtp.host and the "
              "SARMAYA_SMTP_USER / SARMAYA_SMTP_PASS env vars. Nothing sent.")
        return 0
    overview = read_market_overview()
    emailed = 0
    for u in users_with_email():
        hits = _pending_alerts(u["username"], overview)
        if not hits:
            continue
        lines = [f"- {r['symbol']} ({r['name']}): {r['signal']}  "
                 f"next-day {(r['predicted_pct'] or 0) * 100:+.2f}%" for r in hits]
        body = ("Your Sarmaya watchlist has new trusted signals:\n\n"
                + "\n".join(lines)
                + "\n\nEducational only — not financial advice.")
        if send_email(u["email"], "Sarmaya — watchlist signals", body):
            for r in hits:
                record_alert(u["username"], r["symbol"], r["target_date"], r["signal"])
            emailed += 1
    print(f"alert emails sent to {emailed} user(s).")
    return emailed


def main() -> int:
    run_alerts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
