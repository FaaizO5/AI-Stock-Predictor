"""Turn a symbol's evaluation metrics into user-facing trust + confidence signals.

Pure, config-driven presentation logic shared by the dashboard pages so the market
list and the stock-detail view classify a forecast identically. Two ideas:

* **Trust tier** — where a symbol's directional accuracy sits relative to the
  project's honest bands (README "Models & honest targets"). Below the honest
  target the Buy/Hold/Sell signal is *hidden*, because acting on a coin-flip
  forecast is worse than showing nothing. Above the leakage alarm it is shown but
  flagged as suspicious.
* **Confidence band** — an empirical next-day range, ``predicted_close ± z·RMSE``,
  using the symbol's own test-set error. Honest about uncertainty instead of
  printing a single false-precise number.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.config import CONFIG

# z=1.2816 is the one-sided 90% normal quantile, so ±z gives a ~80% central band.
_DEFAULT_Z = 1.2816


def _bands() -> tuple[float, float, float, float]:
    ev = CONFIG.get("evaluation", {}) or {}
    qa = ev.get("qa", {}) or {}
    return (
        float(qa.get("dir_acc_floor", 0.50)),
        float(qa.get("dir_acc_target", 0.55)),
        float(ev.get("dir_acc_leakage_alarm", 0.68)),
        float(ev.get("significance_alpha", 0.05)),
    )


@dataclass(frozen=True)
class Trust:
    tier: str            # unknown | coin_flip | weak | reliable | suspicious
    emoji: str
    label: str           # short badge text
    show_signal: bool    # hide Buy/Hold/Sell when the model isn't trustworthy
    reason: str          # one-line explanation for a tooltip/caption


def trust_level(dir_acc: float | None, p_value: float | None = None) -> Trust:
    """Classify a symbol by its directional accuracy (+ optional significance)."""
    if dir_acc is None:
        return Trust("unknown", "⚪", "Not evaluated", False,
                     "no matured predictions to judge accuracy yet")

    floor, target, alarm, alpha = _bands()
    sig = "" if p_value is None else (
        f"; significant (p={p_value:.3f})" if p_value < alpha
        else f"; not significant (p={p_value:.2f})")

    if dir_acc < floor:
        return Trust("coin_flip", "🔴", f"{dir_acc:.0%} · no better than chance", False,
                     f"below the {floor:.0%} chance floor — signal hidden{sig}")
    if dir_acc < target:
        return Trust("weak", "🟠", f"{dir_acc:.0%} · weak", False,
                     f"below the {target:.0%} honest target — signal hidden{sig}")
    if dir_acc > alarm:
        return Trust("suspicious", "🟣", f"{dir_acc:.0%} · implausibly high", True,
                     f"above the {alarm:.0%} leakage alarm — treat with caution{sig}")
    return Trust("reliable", "🟢", f"{dir_acc:.0%} · reliable", True,
                 f"within the honest {target:.0%}–{alarm:.0%} band{sig}")


def forecast_band(predicted_close: float | None, rmse: float | None,
                  z: float = _DEFAULT_Z) -> tuple[float | None, float | None]:
    """Empirical next-day range ``predicted_close ± z·RMSE`` (≈80% band at z=1.28).

    Returns ``(None, None)`` when there is no forecast or no error estimate yet.
    """
    if predicted_close is None or rmse is None:
        return (None, None)
    delta = z * float(rmse)
    return (float(predicted_close) - delta, float(predicted_close) + delta)


def resolve_band(predicted_low, predicted_high, predicted_close, rmse,
                 z: float = _DEFAULT_Z) -> tuple[float | None, float | None]:
    """Prefer the model's GENUINE stored interval (``predicted_low/high``); fall back
    to the empirical ``predicted_close ± z·RMSE`` band only when it is absent."""
    if predicted_low is not None and predicted_high is not None:
        return (float(predicted_low), float(predicted_high))
    return forecast_band(predicted_close, rmse, z)
