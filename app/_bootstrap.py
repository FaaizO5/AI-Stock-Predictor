"""Put the project root on sys.path so dashboard pages can ``import src.*``.

Streamlit adds the main script's directory (``app/``) to sys.path but not the
project root. Importing this module (which lives in ``app/``) from any page fixes
that. Usage at the top of each page: ``import _bootstrap  # noqa: F401``.
"""
from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

DISCLAIMER = (
    "Academic forecasting tool — **not financial advice**. Predictions are "
    "probabilistic and may be wrong. Near real-time (1-minute refresh), not "
    "tick-by-tick."
)


def pick_symbol(st, key: str, include_index: bool = True) -> str | None:
    """Render a symbol selectbox and return the chosen ticker (or None if empty)."""
    from src.db.repository import read_symbols

    syms = read_symbols(active_only=True, include_index=include_index)
    if syms.empty:
        st.warning("No symbols configured.")
        return None
    labels = {f"{r['symbol']} — {r['name']}": r["symbol"] for _, r in syms.iterrows()}
    choice = st.selectbox("Symbol", list(labels.keys()), key=key)
    return labels[choice]
