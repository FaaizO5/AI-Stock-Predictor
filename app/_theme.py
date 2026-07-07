"""Shared visual theme for the dashboard — bold, modern, glassmorphism.

One place owns the brand (name, mark, palette), the injected CSS (gradient canvas,
glass cards, pill/badge styles, typography), and the light/dark toggle. Every page
calls ``apply_theme(st)`` first, then ``brand_header(st, ...)``. Keeping it here
means a colour or brand change is a one-file edit.
"""
from __future__ import annotations

# --- brand (change these to rebrand the whole app) ---------------------------
BRAND = "Sarmaya"
TAGLINE = "KSE-100 forecasts, honestly."
# Accent gradient stops (violet → indigo → cyan) used across buttons, pills, hero.
ACCENT_A = "#7C3AED"   # violet
ACCENT_B = "#4F46E5"   # indigo
ACCENT_C = "#06B6D4"   # cyan

# Inline SVG spark-mark logo (upward candles) — inherits the accent gradient.
LOGO_SVG = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><linearGradient id="lg" x1="0" y1="32" x2="32" y2="0">'
    f'<stop offset="0" stop-color="{ACCENT_A}"/><stop offset="0.5" stop-color="{ACCENT_B}"/>'
    f'<stop offset="1" stop-color="{ACCENT_C}"/></linearGradient></defs>'
    '<rect x="3" y="18" width="5" height="11" rx="2" fill="url(#lg)" opacity="0.55"/>'
    '<rect x="13" y="10" width="5" height="19" rx="2" fill="url(#lg)" opacity="0.8"/>'
    '<rect x="23" y="3" width="5" height="26" rx="2" fill="url(#lg)"/></svg>'
)


def _palette(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "bg0": "#0B0B15", "bg1": "#12121F", "text": "#F4F4FB",
            "muted": "#9A9AB5", "glass": "rgba(255,255,255,0.045)",
            "glass_brd": "rgba(255,255,255,0.09)", "glow": "rgba(124,58,237,0.16)",
        }
    return {
        "bg0": "#F4F5FB", "bg1": "#FFFFFF", "text": "#141425",
        "muted": "#5B5B75", "glass": "rgba(255,255,255,0.72)",
        "glass_brd": "rgba(20,20,45,0.08)", "glow": "rgba(124,58,237,0.10)",
    }


def is_dark(st) -> bool:
    return st.session_state.get("theme", "dark") == "dark"


def apply_theme(st) -> None:
    """Inject fonts + the full CSS skin. Call once at the top of every page."""
    p = _palette(is_dark(st))
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

    :root {{
      --accent-a: {ACCENT_A}; --accent-b: {ACCENT_B}; --accent-c: {ACCENT_C};
      --text: {p['text']}; --muted: {p['muted']};
      --glass: {p['glass']}; --glass-brd: {p['glass_brd']};
      --grad: linear-gradient(120deg, {ACCENT_A}, {ACCENT_B} 55%, {ACCENT_C});
    }}
    .stApp {{
      background:
        radial-gradient(1100px 620px at 12% -8%, {p['glow']}, transparent 60%),
        radial-gradient(900px 560px at 108% 8%, rgba(6,182,212,0.10), transparent 55%),
        {p['bg0']};
      color: var(--text);
      font-family: 'Inter', system-ui, sans-serif;
    }}
    #MainMenu, header[data-testid="stHeader"], footer {{ visibility: hidden; height: 0; }}
    .block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
    h1, h2, h3, h4 {{ font-family: 'Sora', sans-serif !important; letter-spacing: -0.02em; }}

    /* glass metric cards */
    [data-testid="stMetric"] {{
      background: var(--glass); border: 1px solid var(--glass-brd);
      border-radius: 16px; padding: 16px 18px;
    }}
    [data-testid="stMetricValue"] {{ font-family: 'Sora', sans-serif; font-weight: 600; }}
    [data-testid="stMetricLabel"] p {{ color: var(--muted); font-size: 0.8rem; }}

    /* inputs */
    [data-baseweb="input"], [data-baseweb="select"] > div {{
      border-radius: 12px !important; background: var(--glass) !important;
      border: 1px solid var(--glass-brd) !important;
    }}
    .stButton > button {{
      border-radius: 12px; border: 1px solid var(--glass-brd);
      background: var(--grad); color: white; font-weight: 600;
      font-family: 'Sora', sans-serif; padding: 0.45rem 1.1rem;
    }}
    .stButton > button:hover {{ filter: brightness(1.08); border-color: transparent; }}

    /* brand + reusable pieces */
    .sx-brandbar {{ display:flex; align-items:center; gap:12px; margin-bottom:6px; }}
    .sx-logo {{ width:44px; height:44px; border-radius:13px; display:grid; place-items:center;
      background: var(--glass); border:1px solid var(--glass-brd); }}
    .sx-name {{ font-family:'Sora',sans-serif; font-weight:700; font-size:1.5rem;
      background: var(--grad); -webkit-background-clip:text; background-clip:text;
      -webkit-text-fill-color:transparent; line-height:1; }}
    .sx-tag {{ color:var(--muted); font-size:0.82rem; margin-top:2px; }}

    .sx-hero {{ border-radius:22px; padding:22px 26px; margin:14px 0 8px;
      background: linear-gradient(120deg, rgba(124,58,237,0.22), rgba(6,182,212,0.14));
      border:1px solid var(--glass-brd); }}
    .sx-hero .lvl {{ font-family:'Sora',sans-serif; font-size:2.4rem; font-weight:700; }}

    .sx-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(255px,1fr));
      gap:14px; margin-top:6px; }}
    .sx-card {{ background:var(--glass); border:1px solid var(--glass-brd);
      border-radius:16px; padding:15px 16px;
      transition:transform .12s ease, border-color .12s ease; }}
    .sx-card:hover {{ transform:translateY(-3px); border-color:rgba(124,58,237,0.5); }}
    .sx-sym {{ font-family:'Sora',sans-serif; font-weight:600; font-size:1.05rem; }}
    .sx-nm {{ color:var(--muted); font-size:0.72rem; white-space:nowrap; overflow:hidden;
      text-overflow:ellipsis; max-width:150px; }}
    .sx-sector {{ font-size:0.64rem; color:var(--muted); border:1px solid var(--glass-brd);
      padding:2px 8px; border-radius:999px; }}
    .sx-range {{ font-family:'Sora',sans-serif; font-size:1.02rem; font-weight:600; }}
    .sx-row {{ display:flex; align-items:center; justify-content:space-between; }}

    .sx-pill {{ font-size:0.72rem; font-weight:600; padding:3px 11px; border-radius:999px;
      font-family:'Sora',sans-serif; }}
    .sx-buy  {{ background:rgba(16,185,129,0.16); color:#34D399; border:1px solid rgba(16,185,129,0.35); }}
    .sx-sell {{ background:rgba(244,63,94,0.16); color:#FB7185; border:1px solid rgba(244,63,94,0.35); }}
    .sx-hold {{ background:rgba(245,158,11,0.14); color:#FBBF24; border:1px solid rgba(245,158,11,0.32); }}
    .sx-hidden {{ background:rgba(148,163,184,0.12); color:var(--muted); border:1px solid var(--glass-brd); }}
    .sx-up {{ color:#34D399; }} .sx-dn {{ color:#FB7185; }}
    .sx-dot {{ font-size:0.72rem; color:var(--muted); }}

    @media (max-width: 640px) {{
      .block-container {{ padding-left:0.8rem; padding-right:0.8rem; }}
      .sx-grid {{ grid-template-columns:1fr; }}
      .sx-hero .lvl {{ font-size:1.9rem; }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def brand_header(st, subtitle: str | None = None) -> None:
    """Render the brand bar (logo + gradient wordmark + tagline)."""
    st.markdown(
        f'<div class="sx-brandbar"><div class="sx-logo">{LOGO_SVG}</div>'
        f'<div><div class="sx-name">{BRAND}</div>'
        f'<div class="sx-tag">{subtitle or TAGLINE}</div></div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(st, height: int = 340) -> dict:
    """Plotly layout kwargs that match the glass theme (transparent, themed grid)."""
    dark = is_dark(st)
    grid = "rgba(255,255,255,0.07)" if dark else "rgba(20,20,45,0.08)"
    text = "#F4F4FB" if dark else "#141425"
    axis = dict(gridcolor=grid, zeroline=False, showline=False,
                tickfont=dict(color=text, size=11))
    return dict(
        height=height,
        margin=dict(l=8, r=8, t=10, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=text),
        xaxis=axis, yaxis=axis,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=text, size=12)),
        hoverlabel=dict(font=dict(family="Inter, sans-serif")),
    )


def theme_toggle(st) -> None:
    """Sidebar light/dark switch. Flips ``session_state['theme']`` and reruns."""
    cur = st.session_state.get("theme", "dark")
    label = "☀️ Light mode" if cur == "dark" else "🌙 Dark mode"
    if st.sidebar.button(label, key="theme_toggle", use_container_width=True):
        st.session_state["theme"] = "light" if cur == "dark" else "dark"
        st.rerun()
