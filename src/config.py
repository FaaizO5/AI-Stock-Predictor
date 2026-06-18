"""Central configuration loader and reproducibility setup.

Loads ``config.yaml`` plus environment variables (``.env``) and exposes a single
``CONFIG`` object. Also seeds Python / NumPy (/ TensorFlow when available) so runs
are reproducible (NFR-7).

Usage::

    from src.config import CONFIG, seed_everything, project_root
    seed_everything()
    window = CONFIG["features"]["window"]
"""
from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv missing is non-fatal
    pass


def project_root() -> Path:
    """Return the repository root (the directory containing ``config.yaml``)."""
    return Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Load and cache ``config.yaml`` from the project root."""
    cfg_path = project_root() / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


CONFIG: dict[str, Any] = load_config()


def resolve_path(relative: str) -> Path:
    """Resolve a config-relative path against the project root."""
    p = Path(relative)
    return p if p.is_absolute() else project_root() / p


# --- Universe (multi-stock) ---------------------------------------------------

def index_symbol() -> str:
    return CONFIG.get("universe", {}).get("index_symbol", "KSE100")


def universe_symbols(include_index: bool = True) -> list[dict[str, Any]]:
    """Return the tradable universe as ``[{symbol, name, is_index}]``.

    The index is listed first (when included) so it anchors the market overview.
    """
    uni = CONFIG.get("universe", {})
    rows: list[dict[str, Any]] = []
    if include_index:
        rows.append({"symbol": index_symbol(), "name": CONFIG["project"]["index_name"],
                     "is_index": 1})
    for item in uni.get("pilot", []):
        rows.append({"symbol": item["symbol"], "name": item.get("name", item["symbol"]),
                     "is_index": 0})
    return rows


def symbol_list(include_index: bool = True) -> list[str]:
    return [r["symbol"] for r in universe_symbols(include_index=include_index)]


# --- Environment / deployment -------------------------------------------------

def app_env() -> str:
    """Deployment environment: ``local`` (default) or ``cloud`` (Turso)."""
    return os.environ.get("APP_ENV", "local").lower()


def turso_settings() -> dict[str, str | None]:
    """Turso/libSQL connection settings from the environment (cloud mode)."""
    return {
        "url": os.environ.get("TURSO_DB_URL"),
        "auth_token": os.environ.get("TURSO_AUTH_TOKEN"),
    }


# --- Reproducibility ----------------------------------------------------------

def seed_everything(seed: int | None = None) -> int:
    """Seed all RNGs for reproducible runs (NFR-7).

    Seeds Python ``random`` and NumPy always; seeds TensorFlow and enables op
    determinism only if TensorFlow is importable (it is absent in the light
    dashboard environment).
    """
    seeds = CONFIG.get("seeds", {})
    seed = seed if seed is not None else seeds.get("python", 42)

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

    try:
        import numpy as np

        np.random.seed(seeds.get("numpy", seed))
    except Exception:  # pragma: no cover
        pass

    try:
        import tensorflow as tf

        tf.random.set_seed(seeds.get("tensorflow", seed))
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:  # pragma: no cover - older TF
            pass
    except Exception:  # pragma: no cover - TF absent in app env
        pass

    return seed
