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
