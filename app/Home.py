"""Dashboard home — modern market overview (FR-10, FR-16..FR-20).

Brand hero + KSE-100 index card, a watchlist with a signal alert, a top-movers
strip, then a searchable, sector-filterable grid of glass stock cards. Each card
shows a genuine next-day forecast RANGE (ARIMA prediction interval), a signal that
is HIDDEN when the model is no better than chance, and a trust badge. Read-only.
"""
from __future__ import annotations

import html

import _bootstrap  # noqa: F401  (sys.path + DISCLAIMER)
import pandas as pd
import streamlit as st

from _bootstrap import DISCLAIMER
from _theme import apply_theme, brand_header, theme_toggle
from app.auth import logout_button, require_login, set_user_email
from src.db.repository import read_market_overview, read_watchlist, set_watchlist
from src.evaluation.trust import resolve_band, trust_level


@st.cache_data(ttl=300, show_spinner=False)
def _overview():
    """Cache the (identical-for-everyone) market table for 5 min — avoids ~400 DB
    queries on every rerun/user."""
    return read_market_overview()

st.set_page_config(page_title="Sarmaya — PSX Forecasts", page_icon="📈", layout="wide")

user = require_login(st)
apply_theme(st)
theme_toggle(st)
logout_button(st)
st.sidebar.success(f"Signed in as {user['username']}")

brand_header(st)
st.caption(DISCLAIMER)

overview = _overview()
if overview.empty:
    st.warning("No data yet. Run `python -m src.pipeline.load_history` then "
               "`python -m src.pipeline.predict_eod`.")
    st.stop()

index_row = overview[overview["is_index"] == 1]
stocks = overview[overview["is_index"] == 0].copy()

_PILL = {"Buy": "sx-buy", "Sell": "sx-sell", "Hold": "sx-hold"}


def _signal_html(signal, show):
    # Shape/glyph in addition to colour so signals are distinguishable without
    # relying on green/red alone (colour-blind safe).
    if not show:
        return '<span class="sx-pill sx-hidden">🔒 hidden</span>'
    icon = {"Buy": "▲", "Sell": "▼", "Hold": "—"}.get(signal, "")
    return f'<span class="sx-pill {_PILL.get(signal, "sx-hidden")}">{icon} {signal or "—"}</span>'


def _delta_html(pct):
    if pct is None:
        return '<span class="sx-dot">—</span>'
    cls = "sx-up" if pct >= 0 else "sx-dn"
    return f'<span class="{cls}" style="font-weight:600">{pct*100:+.2f}%</span>'


def _card(r) -> str:
    t = trust_level(r["dir_acc"], r["p_value"])
    lo, hi = resolve_band(r.get("predicted_low"), r.get("predicted_high"),
                          r["predicted_close"], r["rmse"])
    band = (f"{lo:,.2f} – {hi:,.2f}" if lo is not None
            else (f"{r['predicted_close']:,.2f}" if r["predicted_close"] is not None else "—"))
    return (
        f'<div class="sx-card"><div class="sx-row">'
        f'<div><div class="sx-sym">{r["symbol"]}</div>'
        f'<div class="sx-nm">{html.escape(str(r["name"]))}</div></div>'
        f'<span class="sx-sector">{html.escape(str(r["sector"] or "—"))}</span></div>'
        f'<div style="margin:12px 0 10px"><div class="sx-range">{band}</div>'
        f'<div class="sx-dot">next-day range &nbsp; {_delta_html(r["predicted_pct"])}</div></div>'
        f'<div class="sx-row">{_signal_html(r["signal"], t.show_signal)}</div></div>'
    )


def _grid(df) -> str:
    return f'<div class="sx-grid">{"".join(_card(r) for _, r in df.iterrows())}</div>'


def _shows(r) -> bool:
    return trust_level(r["dir_acc"], r["p_value"]).show_signal


# --- data freshness ----------------------------------------------------------
latest = overview["last_date"].dropna().max() if "last_date" in overview else None
if latest:
    gap = (pd.Timestamp.utcnow().normalize().tz_localize(None) - pd.to_datetime(latest)).days
    if gap > 4:
        st.warning(f"⚠️ Prices are **{gap} days old** (as of {latest}). "
                   "Run `python -m src.pipeline.ingest_daily` to refresh.")
    else:
        st.caption(f"🟢 Live data · current as of **{latest}**")

# --- index hero --------------------------------------------------------------
if not index_row.empty:
    r = index_row.iloc[0]
    lo, hi = resolve_band(r.get("predicted_low"), r.get("predicted_high"),
                          r["predicted_close"], r["rmse"])
    t = trust_level(r["dir_acc"], r["p_value"])
    band = f"{lo:,.0f} – {hi:,.0f}" if lo is not None else (
        f"{r['predicted_close']:,.0f}" if r["predicted_close"] is not None else "—")
    st.markdown(
        f'<div class="sx-hero"><div class="sx-row">'
        f'<div><div class="sx-dot">{html.escape(str(r["name"]))} · {r["symbol"]}</div>'
        f'<div class="lvl">{r["last_close"]:,.0f}</div>'
        f'<div class="sx-dot">Next-day range <b style="color:var(--text)">{band}</b> '
        f'&nbsp; {_delta_html(r["predicted_pct"])}</div></div>'
        f'<div style="text-align:right">{_signal_html(r["signal"], t.show_signal)}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

# --- watchlist (per user) + signal alert -------------------------------------
all_syms = stocks["symbol"].tolist()
current_watch = read_watchlist(user["username"])
with st.expander("⭐ Your watchlist", expanded=bool(current_watch)):
    picked = st.multiselect("Star symbols to track", options=all_syms,
                            default=[s for s in current_watch if s in all_syms])
    if set(picked) != set(current_watch):
        set_watchlist(user["username"], picked)
        current_watch = picked

with st.expander("🔔 Email alerts"):
    st.caption("Get emailed when a watchlisted stock has a trusted Buy/Sell signal. "
               "Emails are dispatched by the scheduled alert job "
               "(`python -m src.pipeline.send_alerts`).")
    email = st.text_input("Your email", value=user.get("email") or "", key="alert_email")
    if st.button("Save email"):
        set_user_email(user["username"], email)
        user["email"] = email.strip() or None
        st.success("Saved." if email.strip() else "Email cleared.")

if current_watch:
    watched = stocks[stocks["symbol"].isin(current_watch)]
    active = [r["symbol"] for _, r in watched.iterrows()
              if _shows(r) and r["signal"] in ("Buy", "Sell")]
    if active:
        st.success(f"🔔 **{len(active)}** of your watchlist have an active signal today: "
                   + ", ".join(active))
    st.markdown(_grid(watched), unsafe_allow_html=True)

# --- top movers (trusted only) -----------------------------------------------
trusted = stocks[stocks.apply(_shows, axis=1)].dropna(subset=["predicted_pct"])
if not trusted.empty:
    st.markdown("### Top movers · trusted signals only")
    gainers = trusted.sort_values("predicted_pct", ascending=False).head(3)
    losers = trusted.sort_values("predicted_pct", ascending=True).head(3)
    movers = pd.concat([gainers, losers]).drop_duplicates(subset=["symbol"])
    st.markdown(_grid(movers), unsafe_allow_html=True)

# --- all stocks: search / sector / sort --------------------------------------
st.markdown("### All stocks")
sectors = sorted(s for s in stocks["sector"].dropna().unique())
c = st.columns([2, 2, 2])
query = c[0].text_input("🔎 Search", placeholder="symbol or name").strip().lower()
picked_sec = c[1].multiselect("Sector", sectors, default=[])
sort_by = c[2].selectbox("Sort by", ["Forecast Δ (high→low)", "Forecast Δ (low→high)",
                                     "Accuracy (high→low)", "Name (A→Z)"])

view = stocks
if query:
    view = view[view["symbol"].str.lower().str.contains(query)
                | view["name"].str.lower().str.contains(query)]
if picked_sec:
    view = view[view["sector"].isin(picked_sec)]
view = view.copy()
if sort_by.startswith("Forecast Δ (high"):
    view = view.sort_values("predicted_pct", ascending=False, na_position="last")
elif sort_by.startswith("Forecast Δ (low"):
    view = view.sort_values("predicted_pct", ascending=True, na_position="last")
elif sort_by.startswith("Accuracy"):
    view = view.sort_values("dir_acc", ascending=False, na_position="last")
else:
    view = view.sort_values("name")

shown = int(view.apply(_shows, axis=1).sum())
st.caption(f"Showing **{len(view)}** of {len(stocks)} stocks · "
           f"**{shown}** with a trusted signal, {len(view)-shown} hidden as coin-flips.")
if view.empty:
    st.info("No stocks match your search/filter.")
else:
    PAGE = 24
    n_pages = (len(view) + PAGE - 1) // PAGE
    page = 1
    if n_pages > 1:
        page = int(st.number_input("Page", min_value=1, max_value=n_pages, value=1, step=1))
    start = (page - 1) * PAGE
    st.markdown(_grid(view.iloc[start:start + PAGE]), unsafe_allow_html=True)
    st.caption(f"Page {page} of {n_pages} · signals are **hidden** where the model is no "
               "better than the honest accuracy target. Open **Stock Detail** for a "
               "company's chart, range, accuracy, and backtest.")
