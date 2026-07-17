"""Config-driven email sender for watchlist alerts.

SMTP host/port/from live in ``config.yaml`` (``notifications.smtp``); the username
and password come from the environment (``SARMAYA_SMTP_USER`` / ``SARMAYA_SMTP_PASS``)
so credentials are never committed. If email is not configured, ``send_email``
returns ``False`` and the caller degrades gracefully (in-app alerts only) — nothing
crashes, nothing is sent.
"""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

from src.config import CONFIG

ENV_USER = "SARMAYA_SMTP_USER"
ENV_PASS = "SARMAYA_SMTP_PASS"


def _smtp_cfg() -> dict:
    s = (CONFIG.get("notifications", {}) or {}).get("smtp", {}) or {}
    return {"host": s.get("host", ""), "port": int(s.get("port", 587)),
            "from_addr": s.get("from_addr", "")}


def email_enabled() -> bool:
    """True only when an SMTP host AND both credential env vars are present."""
    return bool(_smtp_cfg()["host"] and os.environ.get(ENV_USER) and os.environ.get(ENV_PASS))


def send_email(to_addr: str, subject: str, body: str) -> bool:
    """Send one plain-text email. Returns True on success, False if unconfigured
    or on any failure (never raises)."""
    if not email_enabled() or not to_addr:
        return False
    cfg = _smtp_cfg()
    user, password = os.environ[ENV_USER], os.environ[ENV_PASS]
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["from_addr"] or user
    msg["To"] = to_addr
    msg.set_content(body)
    try:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=20) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)
        return True
    except Exception:  # noqa: BLE001 - a mail failure must never break the caller
        return False
