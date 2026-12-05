"""Centralized design tokens, restrained styling, and shared UI primitives."""

from __future__ import annotations

from typing import Any

import streamlit as st

DESIGN_TOKENS: dict[str, str] = {
    "primary": "#1D4ED8",
    "primary_dark": "#1E3A8A",
    "primary_soft": "#EFF6FF",
    "accent_teal": "#0F766E",
    "accent_amber": "#B45309",
    "bg": "#FFFFFF",
    "surface": "#F8FAFC",
    "text": "#0F172A",
    "muted_text": "#475569",
    "border": "#CBD5E1",
    "border_subtle": "#E2E8F0",
    "success": "#15803D",
    "warning": "#B45309",
    "error": "#B91C1C",
    "neutral": "#64748B",
    "radius_sm": "6px",
    "radius_md": "10px",
}

CHART_LAYOUT_DEFAULTS: dict[str, Any] = {
    "template": "plotly_white",
    "paper_bgcolor": DESIGN_TOKENS["bg"],
    "plot_bgcolor": DESIGN_TOKENS["surface"],
    "font": {
        "family": "Inter, Segoe UI, Arial, sans-serif",
        "color": DESIGN_TOKENS["text"],
        "size": 12,
    },
    "xaxis": {
        "gridcolor": DESIGN_TOKENS["border_subtle"],
        "zerolinecolor": DESIGN_TOKENS["border"],
    },
    "yaxis": {
        "gridcolor": DESIGN_TOKENS["border_subtle"],
        "zerolinecolor": DESIGN_TOKENS["border"],
    },
}

_THEME_CSS = f"""
<style>
.block-container {{
    max-width: 1280px;
    padding-top: 1.5rem;
    padding-bottom: 2.25rem;
}}
h1 {{
    font-size: 1.85rem !important;
    line-height: 1.22 !important;
    letter-spacing: -0.02em;
    color: {DESIGN_TOKENS["text"]};
    margin-bottom: 0.25rem !important;
}}
h2, h3 {{
    color: {DESIGN_TOKENS["text"]};
    letter-spacing: -0.01em;
}}
.md-subtitle {{
    color: {DESIGN_TOKENS["muted_text"]};
    font-size: 0.95rem;
    line-height: 1.45;
    margin-bottom: 1rem;
}}
.md-card {{
    background-color: {DESIGN_TOKENS["surface"]};
    border: 1px solid {DESIGN_TOKENS["border_subtle"]};
    border-radius: {DESIGN_TOKENS["radius_md"]};
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.75rem;
}}
.md-card-title {{
    font-weight: 600;
    font-size: 0.96rem;
    color: {DESIGN_TOKENS["text"]};
    margin-bottom: 0.35rem;
}}
.md-card-body {{
    color: {DESIGN_TOKENS["text"]};
    font-size: 0.92rem;
    line-height: 1.5;
}}
[data-testid="stMetric"] {{
    background-color: {DESIGN_TOKENS["surface"]};
    border: 1px solid {DESIGN_TOKENS["border_subtle"]};
    border-radius: {DESIGN_TOKENS["radius_md"]};
    padding: 0.75rem 0.95rem;
}}
[data-testid="stMetricLabel"] p {{
    color: {DESIGN_TOKENS["muted_text"]} !important;
    font-size: 0.84rem !important;
    white-space: normal !important;
    line-height: 1.25 !important;
}}
[data-testid="stMetricValue"] {{
    font-size: 1.55rem !important;
    color: {DESIGN_TOKENS["text"]} !important;
}}
button:focus-visible,
[role="combobox"]:focus-visible,
input:focus-visible,
summary:focus-visible {{
    outline: 2px solid {DESIGN_TOKENS["primary"]} !important;
    outline-offset: 2px !important;
}}
@media (max-width: 768px) {{
    .block-container {{
        padding-top: 1rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }}
    h1 {{
        font-size: 1.45rem !important;
    }}
    [data-testid="stMetricValue"] {{
        font-size: 1.3rem !important;
    }}
}}
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        transition: none !important;
        animation: none !important;
    }}
}}
</style>
"""


def apply_dashboard_theme() -> None:
    """Inject the restrained analytical design-system CSS once per page render."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page title and high-contrast muted subtitle."""
    st.title(title)
    st.markdown(f'<p class="md-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def render_reliability_banner(level: str, message: str) -> None:
    """Render forecast-time reliability with color-independent explicit level text."""
    text = f"[{level}] {message}"
    if level == "High Uncertainty":
        st.warning(text)
    elif level == "Elevated Uncertainty":
        st.info(text)
    else:
        st.success(text)
