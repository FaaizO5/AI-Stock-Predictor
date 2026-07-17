"""Dashboard authentication — bcrypt + SQLite users table (FR-9, NFR-5).

Passwords are hashed with bcrypt; plaintext is never stored. Hardened with a
failed-login lockout, an idle session timeout, and an optional registration gate —
all configurable in ``config.yaml`` under ``auth``. The Streamlit gate keeps a user
logged in across reruns via ``st.session_state``.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import bcrypt
from sqlalchemy import Engine, text

from src.config import CONFIG
from src.db.repository import get_ready_engine

MIN_PASSWORD_LEN = 6


def _auth_cfg() -> dict:
    a = CONFIG.get("auth", {}) or {}
    return {
        "allow_registration": bool(a.get("allow_registration", True)),
        "session_timeout_minutes": int(a.get("session_timeout_minutes", 60)),
        "max_login_attempts": int(a.get("max_login_attempts", 5)),
        "lockout_minutes": int(a.get("lockout_minutes", 10)),
    }


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def user_exists(username: str, engine: Engine | None = None) -> bool:
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        row = conn.execute(text("SELECT 1 FROM users WHERE username=:u"),
                           {"u": username}).first()
    return row is not None


def register_user(username: str, password: str, role: str = "retail",
                  engine: Engine | None = None) -> tuple[bool, str]:
    """Create a user. Returns ``(ok, message)``."""
    username = (username or "").strip()
    if not username:
        return False, "Username is required."
    if len(password or "") < MIN_PASSWORD_LEN:
        return False, f"Password must be at least {MIN_PASSWORD_LEN} characters."
    if role not in ("retail", "analyst"):
        role = "retail"
    engine = get_ready_engine(engine)
    if user_exists(username, engine):
        return False, "That username is already taken."
    with engine.begin() as conn:
        conn.execute(
            text("""INSERT INTO users (username, password_hash, role, created_at)
                    VALUES (:u, :h, :r, :t)"""),
            {"u": username, "h": hash_password(password), "r": role,
             "t": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        )
    return True, "Account created. You can now log in."


def authenticate(username: str, password: str,
                 engine: Engine | None = None) -> dict | None:
    """Return ``{username, role, email}`` on success, else None."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT username, password_hash, role, email FROM users WHERE username=:u"),
            {"u": (username or "").strip()},
        ).mappings().first()
    if row and verify_password(password, row["password_hash"]):
        return {"username": row["username"], "role": row["role"], "email": row["email"]}
    return None


def set_user_email(username: str, email: str, engine: Engine | None = None) -> None:
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE users SET email=:e WHERE username=:u"),
                     {"e": (email or "").strip() or None, "u": username})


# --- brute-force lockout ------------------------------------------------------

def _lock_seconds(username: str, engine: Engine | None = None) -> int:
    """Seconds remaining on a lockout for ``username`` (0 if not locked)."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        row = conn.execute(text("SELECT locked_until FROM login_attempts WHERE username=:u"),
                           {"u": username}).first()
    if not row or not row[0]:
        return 0
    remaining = (datetime.fromisoformat(row[0]) - datetime.now(timezone.utc)).total_seconds()
    return int(remaining) if remaining > 0 else 0


def _record_fail(username: str, cfg: dict, engine: Engine | None = None) -> None:
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        row = conn.execute(text("SELECT fails FROM login_attempts WHERE username=:u"),
                           {"u": username}).first()
        fails = (row[0] if row else 0) + 1
        locked_until = None
        if fails >= cfg["max_login_attempts"]:
            locked_until = (datetime.now(timezone.utc)
                            + timedelta(minutes=cfg["lockout_minutes"])).isoformat()
            fails = 0
        conn.execute(
            text("""INSERT INTO login_attempts (username, fails, locked_until)
                    VALUES (:u, :f, :l)
                    ON CONFLICT(username) DO UPDATE SET fails=:f, locked_until=:l"""),
            {"u": username, "f": fails, "l": locked_until},
        )


def _clear_fails(username: str, engine: Engine | None = None) -> None:
    engine = get_ready_engine(engine)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM login_attempts WHERE username=:u"), {"u": username})


# --- Streamlit gate ----------------------------------------------------------

def require_login(st) -> dict:
    """Render a login/register form and gate the page. Returns the logged-in user.

    Enforces an idle session timeout and a failed-login lockout. Halts the script
    with ``st.stop()`` when not authenticated.
    """
    cfg = _auth_cfg()
    expired = False
    if st.session_state.get("user"):
        age = time.time() - st.session_state.get("login_at", 0)
        if age > cfg["session_timeout_minutes"] * 60:
            st.session_state.pop("user", None)
            st.session_state.pop("login_at", None)
            expired = True
        else:
            return st.session_state["user"]

    from _theme import apply_theme, brand_header  # local import avoids import cycles
    apply_theme(st)
    brand_header(st)
    st.caption("Sign in to view KSE-100 forecasts. Academic tool — not financial advice.")
    if expired:
        st.info("Your session timed out. Please sign in again.")

    tab_labels = ["Log in"] + (["Register"] if cfg["allow_registration"] else [])
    tabs = st.tabs(tab_labels)

    with tabs[0]:
        u = st.text_input("Username", key="login_user").strip()
        p = st.text_input("Password", type="password", key="login_pass")
        if st.button("Log in", key="login_btn"):
            locked = _lock_seconds(u) if u else 0
            if locked > 0:
                st.error(f"Too many attempts. Try again in {locked // 60}m {locked % 60}s.")
            elif (user := authenticate(u, p)):
                _clear_fails(u)
                st.session_state["user"] = user
                st.session_state["login_at"] = time.time()
                st.rerun()
            else:
                if u:
                    _record_fail(u, cfg)
                st.error("Invalid username or password.")

    if cfg["allow_registration"]:
        with tabs[1]:
            u2 = st.text_input("Choose a username", key="reg_user")
            p2 = st.text_input("Choose a password", type="password", key="reg_pass")
            if st.button("Create account", key="reg_btn"):
                ok, msg = register_user(u2, p2)
                (st.success if ok else st.error)(msg)

    st.stop()


def logout_button(st) -> None:
    if st.sidebar.button("Log out"):
        st.session_state.pop("user", None)
        st.session_state.pop("login_at", None)
        st.rerun()
