"""Tests for dashboard auth — bcrypt hashing + register/login (FR-9, NFR-5)."""
from __future__ import annotations

from sqlalchemy import create_engine

from app.auth import (
    authenticate,
    hash_password,
    register_user,
    user_exists,
    verify_password,
)
from src.db.schema import init_db


def _temp_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    init_db(engine)
    return engine


def test_password_is_hashed_not_plaintext():
    h = hash_password("secret123")
    assert h != "secret123"
    assert h.startswith("$2")               # bcrypt prefix
    assert verify_password("secret123", h)
    assert not verify_password("wrong", h)


def test_register_and_authenticate(tmp_path):
    engine = _temp_engine(tmp_path)
    ok, _ = register_user("alice", "password1", role="analyst", engine=engine)
    assert ok
    assert user_exists("alice", engine)

    user = authenticate("alice", "password1", engine=engine)
    assert user == {"username": "alice", "role": "analyst", "email": None}
    assert authenticate("alice", "badpass", engine=engine) is None


def test_register_rejects_duplicate_and_short_password(tmp_path):
    engine = _temp_engine(tmp_path)
    register_user("bob", "password1", engine=engine)
    ok_dup, msg_dup = register_user("bob", "password1", engine=engine)
    assert not ok_dup and "taken" in msg_dup

    ok_short, msg_short = register_user("carol", "123", engine=engine)
    assert not ok_short and "at least" in msg_short


def test_no_plaintext_password_in_db(tmp_path):
    from sqlalchemy import text
    engine = _temp_engine(tmp_path)
    register_user("dave", "supersecret", engine=engine)
    with engine.connect() as conn:
        stored = conn.execute(text("SELECT password_hash FROM users WHERE username='dave'")).scalar_one()
    assert "supersecret" not in stored
