"""Auth hardening + alert plumbing: lockout, email field, alert de-dupe, email off."""
from __future__ import annotations

from sqlalchemy import create_engine

from app.auth import (
    _clear_fails,
    _lock_seconds,
    _record_fail,
    authenticate,
    register_user,
    set_user_email,
)
from src.db.repository import record_alert, users_with_email, was_alerted
from src.db.schema import init_db
from src.notify.email import email_enabled, send_email


def _engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def test_lockout_after_max_fails(tmp_path):
    engine = _engine(tmp_path)
    cfg = {"max_login_attempts": 3, "lockout_minutes": 10}
    for _ in range(2):
        _record_fail("bob", cfg, engine=engine)
    assert _lock_seconds("bob", engine=engine) == 0     # not yet locked
    _record_fail("bob", cfg, engine=engine)              # 3rd failure → lock
    assert _lock_seconds("bob", engine=engine) > 0
    _clear_fails("bob", engine=engine)                   # success clears it
    assert _lock_seconds("bob", engine=engine) == 0


def test_authenticate_carries_email(tmp_path):
    engine = _engine(tmp_path)
    register_user("alice", "secret123", engine=engine)
    u = authenticate("alice", "secret123", engine=engine)
    assert u and u["email"] is None
    set_user_email("alice", "a@example.com", engine=engine)
    assert authenticate("alice", "secret123", engine=engine)["email"] == "a@example.com"
    assert any(x["username"] == "alice" for x in users_with_email(engine=engine))


def test_wrong_password_still_fails(tmp_path):
    engine = _engine(tmp_path)
    register_user("carol", "rightpass", engine=engine)
    assert authenticate("carol", "wrongpass", engine=engine) is None


def test_alert_dedupe(tmp_path):
    engine = _engine(tmp_path)
    assert not was_alerted("alice", "OGDC", "2026-07-06", engine=engine)
    record_alert("alice", "OGDC", "2026-07-06", "Buy", engine=engine)
    assert was_alerted("alice", "OGDC", "2026-07-06", engine=engine)


def test_email_disabled_without_config():
    # config ships with a blank SMTP host, so email is off and send is a no-op.
    assert email_enabled() is False
    assert send_email("x@y.com", "subject", "body") is False
