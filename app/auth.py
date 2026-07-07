"""Dashboard authentication — bcrypt + SQLite users table (FR-9, NFR-5).

Passwords are hashed with bcrypt; plaintext is never stored. Registration and
login go through the ``users`` table created by the schema. The Streamlit gate uses
``st.session_state`` to keep a user logged in across reruns.

This module performs the only WRITES the app makes — to the ``users`` table — which
is acceptable: it is user-account data, not market data, and does not touch the
ingestion/forecast tables the scheduler owns.
"""
from __future__ import annotations

from datetime import datetime, timezone

import bcrypt
from sqlalchemy import Engine, text

from src.db.repository import get_ready_engine

MIN_PASSWORD_LEN = 6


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
    """Return ``{username, role}`` on success, else None."""
    engine = get_ready_engine(engine)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT username, password_hash, role FROM users WHERE username=:u"),
            {"u": (username or "").strip()},
        ).mappings().first()
    if row and verify_password(password, row["password_hash"]):
        return {"username": row["username"], "role": row["role"]}
    return None


# --- Streamlit gate ----------------------------------------------------------

def require_login(st) -> dict:
    """Render a login/register form and gate the page. Returns the logged-in user.

    Call at the top of every page: ``user = require_login(st)``. If not logged in,
    renders the form and halts the script with ``st.stop()``.
    """
    if "user" in st.session_state and st.session_state["user"]:
        return st.session_state["user"]

    from _theme import apply_theme, brand_header  # local import avoids import cycles
    apply_theme(st)
    brand_header(st)
    st.caption("Sign in to view KSE-100 forecasts. Academic tool — not financial advice.")
    tab_login, tab_register = st.tabs(["Log in", "Register"])

    with tab_login:
        u = st.text_input("Username", key="login_user")
        p = st.text_input("Password", type="password", key="login_pass")
        if st.button("Log in", key="login_btn"):
            user = authenticate(u, p)
            if user:
                st.session_state["user"] = user
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with tab_register:
        u2 = st.text_input("Choose a username", key="reg_user")
        p2 = st.text_input("Choose a password", type="password", key="reg_pass")
        if st.button("Create account", key="reg_btn"):
            ok, msg = register_user(u2, p2)
            (st.success if ok else st.error)(msg)

    st.stop()


def logout_button(st) -> None:
    if st.sidebar.button("Log out"):
        st.session_state.pop("user", None)
        st.rerun()
