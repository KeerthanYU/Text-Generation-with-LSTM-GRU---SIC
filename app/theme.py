"""Liquid Glass design system, dual theme tokens, Lucide SVG icons, and shared UI helpers."""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import streamlit as st


FONT_LINKS_HTML = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&'
    'family=JetBrains+Mono:wght@400;500&family=Manrope:wght@500;600;700&display=swap" rel="stylesheet">'
)


# Minimal geometric Lucide SVG path definitions (24x24 viewBox, stroke=currentColor).
_LUCIDE_PATHS: dict[str, str] = {
    "sparkles": (
        '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936'
        'A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937'
        'l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>'
        '<path d="M20 3v4"/><path d="M22 5h-4"/><path d="M4 17v2"/><path d="M5 18H3"/>'
    ),
    "cpu": (
        '<rect width="16" height="16" x="4" y="4" rx="2"/>'
        '<rect width="6" height="6" x="9" y="9" rx="1"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/>'
        '<path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/>'
        '<path d="M9 2v2"/><path d="M9 20v2"/>'
    ),
    "layers": (
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91'
        'a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
        '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
    ),
    "zap": '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
    "git_compare": (
        '<circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/>'
        '<path d="M13 6h3a2 2 0 0 1 2 2v7"/><path d="M11 18H8a2 2 0 0 1-2-2V9"/>'
    ),
    "bar_chart_3": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "message_square": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "book_open": (
        '<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5'
        'a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>'
    ),
    "sliders": (
        '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/>'
        '<line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/>'
        '<line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/>'
        '<line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/>'
        '<line x1="16" x2="16" y1="18" y2="22"/>'
    ),
    "shield_check": (
        '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6'
        'a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "history": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/>'
        '<path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/>'
        '<path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>'
    ),
    "moon": '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "terminal": '<polyline points="4 17 10 11 4 5"/><line x1="12" x2="20" y1="19" y2="19"/>',
}


THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "scheme": "dark",
        "bg_base": "#070B14",
        "bg_elevated": "#0D1322",
        "orb_blue": "rgba(59, 130, 246, 0.16)",
        "orb_violet": "rgba(139, 92, 246, 0.14)",
        "orb_cyan": "rgba(6, 182, 212, 0.11)",
        "sidebar_bg": "rgba(11, 17, 32, 0.78)",
        "glass_bg": "rgba(15, 23, 42, 0.60)",
        "glass_bg_strong": "rgba(17, 25, 44, 0.78)",
        "glass_surface": "rgba(30, 41, 59, 0.44)",
        "glass_hover": "rgba(37, 51, 74, 0.68)",
        "popover_bg": "rgba(15, 23, 42, 0.94)",
        "input_bg": "rgba(10, 16, 30, 0.65)",
        "border": "rgba(148, 163, 184, 0.17)",
        "border_strong": "rgba(96, 165, 250, 0.42)",
        "specular": "inset 0 1px 0 rgba(255, 255, 255, 0.08)",
        "shadow": "0 14px 36px rgba(2, 6, 23, 0.46)",
        "shadow_hover": "0 18px 44px rgba(15, 23, 42, 0.58), 0 0 24px rgba(59, 130, 246, 0.14)",
        "text": "#F8FAFC",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "accent_blue": "#3B82F6",
        "accent_blue_text": "#60A5FA",
        "accent_violet": "#8B5CF6",
        "accent_violet_text": "#A78BFA",
        "accent_cyan": "#06B6D4",
        "accent_cyan_text": "#22D3EE",
        "lstm_color": "#60A5FA",
        "lstm_bg": "rgba(59, 130, 246, 0.16)",
        "lstm_border": "rgba(96, 165, 250, 0.34)",
        "lstm_text": "#93C5FD",
        "gru_color": "#22D3EE",
        "gru_bg": "rgba(6, 182, 212, 0.15)",
        "gru_border": "rgba(34, 211, 238, 0.34)",
        "gru_text": "#67E8F9",
        "user_bubble_bg": "rgba(30, 41, 59, 0.70)",
        "user_bubble_border": "rgba(96, 165, 250, 0.22)",
        "active_nav_bg": "linear-gradient(135deg, rgba(59, 130, 246, 0.24), rgba(139, 92, 246, 0.22))",
        "active_nav_text": "#F8FAFC",
        "warn_bg": "rgba(245, 158, 11, 0.12)",
        "warn_border": "rgba(251, 191, 36, 0.34)",
        "warn_text": "#FDE68A",
        "info_bg": "rgba(59, 130, 246, 0.11)",
        "info_border": "rgba(96, 165, 250, 0.30)",
        "err_bg": "rgba(239, 68, 68, 0.12)",
        "err_border": "rgba(248, 113, 113, 0.34)",
        "chart_grid": "#1E293B",
        "chart_axis": "#334155",
        "chart_label": "#CBD5E1",
        "chart_title": "#F8FAFC",
        "hero_grad": "linear-gradient(125deg, #F8FAFC 10%, #93C5FD 55%, #C4B5FD 95%)",
        "cta_grad": "linear-gradient(135deg, #3B82F6 0%, #6366F1 55%, #8B5CF6 100%)",
        "cta_grad_hover": "linear-gradient(135deg, #2563EB 0%, #4F46E5 55%, #7C3AED 100%)",
        "status_green": "#34D399",
    },
    "light": {
        "scheme": "light",
        "bg_base": "#F3F7FD",
        "bg_elevated": "#FFFFFF",
        "orb_blue": "rgba(59, 130, 246, 0.11)",
        "orb_violet": "rgba(139, 92, 246, 0.09)",
        "orb_cyan": "rgba(6, 182, 212, 0.08)",
        "sidebar_bg": "rgba(241, 245, 251, 0.78)",
        "glass_bg": "rgba(255, 255, 255, 0.74)",
        "glass_bg_strong": "rgba(255, 255, 255, 0.88)",
        "glass_surface": "rgba(241, 245, 249, 0.78)",
        "glass_hover": "rgba(226, 232, 240, 0.76)",
        "popover_bg": "rgba(255, 255, 255, 0.96)",
        "input_bg": "rgba(255, 255, 255, 0.82)",
        "border": "rgba(15, 23, 42, 0.10)",
        "border_strong": "rgba(37, 99, 235, 0.36)",
        "specular": "inset 0 1px 0 rgba(255, 255, 255, 0.92)",
        "shadow": "0 10px 30px rgba(15, 23, 42, 0.06)",
        "shadow_hover": "0 16px 38px rgba(15, 23, 42, 0.09), 0 0 22px rgba(59, 130, 246, 0.10)",
        "text": "#0F172A",
        "text_secondary": "#334155",
        "text_muted": "#64748B",
        "accent_blue": "#2563EB",
        "accent_blue_text": "#1D4ED8",
        "accent_violet": "#7C3AED",
        "accent_violet_text": "#6D28D9",
        "accent_cyan": "#0891B2",
        "accent_cyan_text": "#0E7490",
        "lstm_color": "#2563EB",
        "lstm_bg": "rgba(37, 99, 235, 0.10)",
        "lstm_border": "rgba(37, 99, 235, 0.28)",
        "lstm_text": "#1D4ED8",
        "gru_color": "#0891B2",
        "gru_bg": "rgba(8, 145, 178, 0.10)",
        "gru_border": "rgba(8, 145, 178, 0.28)",
        "gru_text": "#0E7490",
        "user_bubble_bg": "rgba(239, 246, 255, 0.85)",
        "user_bubble_border": "rgba(59, 130, 246, 0.20)",
        "active_nav_bg": "linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(124, 58, 237, 0.12))",
        "active_nav_text": "#1E3A8A",
        "warn_bg": "rgba(254, 243, 199, 0.85)",
        "warn_border": "rgba(245, 158, 11, 0.35)",
        "warn_text": "#92400E",
        "info_bg": "rgba(239, 246, 255, 0.85)",
        "info_border": "rgba(59, 130, 246, 0.24)",
        "err_bg": "rgba(254, 226, 226, 0.85)",
        "err_border": "rgba(239, 68, 68, 0.30)",
        "chart_grid": "#E2E8F0",
        "chart_axis": "#CBD5E1",
        "chart_label": "#334155",
        "chart_title": "#0F172A",
        "hero_grad": "linear-gradient(125deg, #0F172A 10%, #1D4ED8 60%, #6D28D9 95%)",
        "cta_grad": "linear-gradient(135deg, #2563EB 0%, #4F46E5 55%, #7C3AED 100%)",
        "cta_grad_hover": "linear-gradient(135deg, #1D4ED8 0%, #4338CA 55%, #6D28D9 100%)",
        "status_green": "#059669",
    },
}


def get_active_theme() -> str:
    """Return active UI theme mode ('dark' or 'light'), defaulting to 'dark'."""
    val = str(st.session_state.get("ui_theme", "dark")).strip().lower()
    return "light" if val == "light" else "dark"


def get_theme_tokens(theme: str | None = None) -> dict[str, str]:
    """Return the CSS token dictionary for the active theme."""
    mode = theme if theme in THEME_TOKENS else get_active_theme()
    return THEME_TOKENS[mode]


def lucide_svg(name: str, size: int = 16, stroke_width: float = 1.8, extra_class: str = "") -> str:
    """Return a clean inline Lucide SVG icon string."""
    paths = _LUCIDE_PATHS.get(name, _LUCIDE_PATHS["sparkles"])
    cls_attr = f' class="{html.escape(extra_class)}"' if extra_class else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"'
        f'{cls_attr} aria-hidden="true">{paths}</svg>'
    )


def brand_logo_svg() -> str:
    """Return custom minimal Neural Text Studio glass mark (no external branding)."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32" '
        'fill="none" aria-hidden="true">'
        '<defs>'
        '<linearGradient id="ntStudioGrad" x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#3B82F6"/>'
        '<stop offset="52%" stop-color="#8B5CF6"/>'
        '<stop offset="100%" stop-color="#06B6D4"/>'
        '</linearGradient>'
        '</defs>'
        '<rect x="1" y="1" width="30" height="30" rx="9" fill="url(#ntStudioGrad)" fill-opacity="0.18" '
        'stroke="url(#ntStudioGrad)" stroke-width="1.4"/>'
        '<circle cx="10.5" cy="11.5" r="2.1" fill="#60A5FA"/>'
        '<circle cx="21.5" cy="10.5" r="2.1" fill="#22D3EE"/>'
        '<circle cx="16" cy="21" r="2.3" fill="#A78BFA"/>'
        '<path d="M12.2 12.6L14.9 19.1M19.8 11.9L17.1 19.1M12.6 11.2L19.4 10.7" '
        'stroke="url(#ntStudioGrad)" stroke-width="1.5" stroke-linecap="round"/>'
        '</svg>'
    )


def build_liquid_glass_css(theme: str | None = None, reduced_motion: bool = False) -> str:
    """Build a single valid <style>...</style> block with max 2-space indent & zero escapes."""
    t = get_theme_tokens(theme)
    anim_rule = "none" if reduced_motion else "lgAmbientDrift 22s ease-in-out infinite alternate"
    page_anim = "none" if reduced_motion else "lgFadeSlideUp 0.36s cubic-bezier(0.22, 1, 0.36, 1) both"
    prose_anim = "none" if reduced_motion else "lgProseReveal 0.42s cubic-bezier(0.22, 1, 0.36, 1) both"

    # Keep line indentation strictly <= 2 spaces so Markdown never turns CSS into <pre><code>.
    return f"""<style>
:root {{
  color-scheme: {t["scheme"]};
  --lg-bg-base: {t["bg_base"]};
  --lg-bg-elevated: {t["bg_elevated"]};
  --lg-sidebar-bg: {t["sidebar_bg"]};
  --lg-glass-bg: {t["glass_bg"]};
  --lg-glass-bg-strong: {t["glass_bg_strong"]};
  --lg-glass-surface: {t["glass_surface"]};
  --lg-glass-hover: {t["glass_hover"]};
  --lg-popover-bg: {t["popover_bg"]};
  --lg-input-bg: {t["input_bg"]};
  --lg-border: {t["border"]};
  --lg-border-strong: {t["border_strong"]};
  --lg-specular: {t["specular"]};
  --lg-shadow: {t["shadow"]};
  --lg-shadow-hover: {t["shadow_hover"]};
  --lg-text: {t["text"]};
  --lg-text-secondary: {t["text_secondary"]};
  --lg-text-muted: {t["text_muted"]};
  --lg-blue: {t["accent_blue"]};
  --lg-blue-text: {t["accent_blue_text"]};
  --lg-violet: {t["accent_violet"]};
  --lg-violet-text: {t["accent_violet_text"]};
  --lg-cyan: {t["accent_cyan"]};
  --lg-cyan-text: {t["accent_cyan_text"]};
  --lg-lstm-color: {t["lstm_color"]};
  --lg-lstm-bg: {t["lstm_bg"]};
  --lg-lstm-border: {t["lstm_border"]};
  --lg-lstm-text: {t["lstm_text"]};
  --lg-gru-color: {t["gru_color"]};
  --lg-gru-bg: {t["gru_bg"]};
  --lg-gru-border: {t["gru_border"]};
  --lg-gru-text: {t["gru_text"]};
}}
@keyframes lgAmbientDrift {{
  0% {{ transform: translate3d(-1.5%, -1%, 0) scale(1); }}
  100% {{ transform: translate3d(1.5%, 1.2%, 0) scale(1.04); }}
}}
@keyframes lgFadeSlideUp {{
  from {{ opacity: 0; transform: translateY(8px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes lgProseReveal {{
  from {{ opacity: 0; transform: translateY(6px); filter: blur(3px); }}
  to {{ opacity: 1; transform: translateY(0); filter: blur(0); }}
}}
@keyframes lgPulseDot {{
  0%, 100% {{ opacity: 1; transform: scale(1); }}
  50% {{ opacity: 0.55; transform: scale(1.22); }}
}}
html, body, .stApp {{
  background-color: {t["bg_base"]} !important;
  color: {t["text"]} !important;
  font-family: "Inter", "Manrope", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
  transition: background-color 0.25s ease, color 0.2s ease;
}}
.stApp::before {{
  content: "";
  position: fixed;
  inset: -10%;
  pointer-events: none;
  z-index: 0;
  background-image:
   radial-gradient(58% 50% at 14% 10%, {t["orb_blue"]}, transparent 68%),
   radial-gradient(52% 46% at 86% 12%, {t["orb_violet"]}, transparent 68%),
   radial-gradient(56% 44% at 50% 92%, {t["orb_cyan"]}, transparent 70%);
  animation: {anim_rule};
}}
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"] {{
  background: transparent !important;
  color: {t["text"]} !important;
}}
[data-testid="stHeader"] svg,
[data-testid="stToolbar"] svg,
[data-testid="collapsedControl"] svg {{
  color: {t["text_secondary"]} !important;
  fill: currentColor;
}}
[data-testid="stMain"] .block-container {{
  position: relative;
  z-index: 1;
  max-width: 1000px;
  padding-top: 1.35rem;
  padding-bottom: 2.75rem;
  animation: {page_anim};
}}
.narrow-column {{
  max-width: 820px;
  margin: 0 auto;
}}
/* Enforce active theme colors across core Streamlit markdown & widget labels */
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stCheckbox label span,
.stRadio label span {{
  color: {t["text"]};
}}
[data-testid="stCaptionContainer"] p,
.stCaption {{
  color: {t["text_muted"]} !important;
}}
[data-testid="stMarkdownContainer"] code {{
  background-color: {t["glass_surface"]} !important;
  color: {t["accent_cyan_text"]} !important;
  border: 1px solid {t["border"]} !important;
  border-radius: 6px !important;
  padding: 0.1rem 0.38rem !important;
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace !important;
  font-size: 0.86em !important;
}}
/* Frosted Liquid Glass Sidebar */
section[data-testid="stSidebar"] {{
  background: {t["sidebar_bg"]} !important;
  backdrop-filter: blur(22px) saturate(150%) !important;
  -webkit-backdrop-filter: blur(22px) saturate(150%) !important;
  border-right: 1px solid {t["border"]} !important;
  box-shadow: {t["specular"]} !important;
  min-width: 252px;
  max-width: 276px;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
  padding-top: 1rem;
  padding-left: 0.85rem;
  padding-right: 0.85rem;
}}
section[data-testid="stSidebar"] hr {{
  border-color: {t["border"]};
  margin: 0.78rem 0;
}}
.sb-brand-card {{
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.55rem 0.65rem;
  border-radius: 14px;
  background: {t["glass_bg"]};
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]};
  margin-bottom: 0.85rem;
}}
.sb-brand-primary {{
  font-family: "Manrope", "Inter", sans-serif;
  font-size: 1.02rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: {t["text"]};
  line-height: 1.15;
}}
.sb-brand-sub {{
  font-size: 0.75rem;
  font-weight: 500;
  color: {t["text_muted"]};
  margin-top: 0.1rem;
}}
.sb-section-title {{
  font-size: 0.68rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: {t["text_muted"]};
  margin: 0.45rem 0 0.4rem 0.25rem;
}}
.st-key-new_gen_btn button {{
  background: {t["cta_grad"]} !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(255, 255, 255, 0.16) !important;
  border-radius: 999px !important;
  font-weight: 600 !important;
  padding: 0.52rem 0.95rem !important;
  justify-content: center !important;
  box-shadow: 0 6px 20px rgba(59, 130, 246, 0.24) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease !important;
}}
.st-key-new_gen_btn button:hover {{
  background: {t["cta_grad_hover"]} !important;
  transform: translateY(-1px);
  box-shadow: 0 10px 26px rgba(59, 130, 246, 0.34) !important;
}}
section[data-testid="stSidebar"] [class*="st-key-nav_btn_"] button {{
  background: transparent !important;
  color: {t["text_secondary"]} !important;
  border: 1px solid transparent !important;
  border-radius: 12px !important;
  justify-content: flex-start !important;
  font-weight: 500 !important;
  padding: 0.46rem 0.8rem !important;
  margin-bottom: 0.14rem !important;
  transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease, color 0.16s ease !important;
}}
section[data-testid="stSidebar"] [class*="st-key-nav_btn_"] button:hover {{
  background: {t["glass_surface"]} !important;
  border-color: {t["border"]} !important;
  color: {t["text"]} !important;
  transform: translateX(2px);
}}
section[data-testid="stSidebar"] [class*="st-key-nav_btn_"] button[kind="primary"] {{
  background: {t["active_nav_bg"]} !important;
  border-color: {t["border_strong"]} !important;
  color: {t["active_nav_text"]} !important;
  font-weight: 600 !important;
  box-shadow: {t["specular"]}, 0 4px 14px rgba(59, 130, 246, 0.12) !important;
}}
section[data-testid="stSidebar"] [class*="st-key-hist_btn_"] button {{
  background: transparent !important;
  color: {t["text_secondary"]} !important;
  border: none !important;
  border-radius: 9px !important;
  justify-content: flex-start !important;
  font-size: 0.81rem !important;
  padding: 0.32rem 0.5rem !important;
  text-align: left !important;
  transition: background 0.15s ease, color 0.15s ease !important;
}}
section[data-testid="stSidebar"] [class*="st-key-hist_btn_"] button:hover {{
  background: {t["glass_surface"]} !important;
  color: {t["text"]} !important;
}}
.st-key-clear_history_btn button {{
  background: {t["glass_surface"]} !important;
  color: {t["text_muted"]} !important;
  border: 1px solid {t["border"]} !important;
  border-radius: 10px !important;
  font-size: 0.80rem !important;
  padding: 0.36rem 0.65rem !important;
}}
.st-key-clear_history_btn button:hover {{
  background: {t["glass_hover"]} !important;
  color: {t["text"]} !important;
}}
.sb-empty-history {{
  font-size: 0.76rem;
  color: {t["text_muted"]};
  background: {t["glass_surface"]};
  border: 1px dashed {t["border"]};
  border-radius: 10px;
  padding: 0.5rem 0.65rem;
  margin-bottom: 0.35rem;
}}
.sb-status-row {{
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.78rem;
  color: {t["text_secondary"]};
  margin-top: 0.55rem;
}}
.sb-status-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background-color: {t["status_green"]};
  box-shadow: 0 0 8px {t["status_green"]};
  display: inline-block;
  flex-shrink: 0;
  animation: lgPulseDot 2.6s ease-in-out infinite;
}}
.sb-footer-note {{
  font-size: 0.74rem;
  color: {t["text_muted"]};
  margin-top: 0.35rem;
  line-height: 1.45;
}}
.sb-hist-dot-lstm {{
  color: {t["lstm_color"]};
  font-weight: 700;
  font-size: 0.78rem;
}}
.sb-hist-dot-gru {{
  color: {t["gru_color"]};
  font-weight: 700;
  font-size: 0.78rem;
}}
/* Welcome & Hero Styling */
.welcome-wrap {{
  max-width: 820px;
  margin: 0 auto;
  text-align: center;
  padding: 1.65rem 1rem 1.15rem 1rem;
}}
.hero-kicker {{
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.28rem 0.78rem;
  border-radius: 999px;
  background: {t["glass_bg"]};
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]};
  color: {t["accent_cyan_text"]};
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.03em;
  margin-bottom: 0.8rem;
}}
.welcome-title {{
  font-family: "Manrope", "Inter", sans-serif;
  font-size: 2.25rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  background: {t["hero_grad"]};
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  margin: 0 0 0.55rem 0;
  line-height: 1.18;
}}
.welcome-subtitle {{
  font-size: 0.98rem;
  color: {t["text_secondary"]};
  margin: 0 auto;
  max-width: 600px;
  line-height: 1.62;
}}
/* Liquid Glass Model Specification Cards Grid */
.model-cards-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.72rem;
  max-width: 820px;
  margin: 0.45rem auto 1.05rem auto;
}}
.model-spec-card {{
  background: {t["glass_bg"]};
  backdrop-filter: blur(18px) saturate(145%);
  -webkit-backdrop-filter: blur(18px) saturate(145%);
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]}, {t["shadow"]};
  border-radius: 16px;
  padding: 0.82rem 0.85rem;
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}
.model-spec-card:hover {{
  transform: translateY(-2px);
  box-shadow: {t["specular"]}, {t["shadow_hover"]};
}}
.model-spec-card.is-active-lstm {{
  border-color: {t["lstm_border"]};
  box-shadow: {t["specular"]}, 0 0 22px {t["lstm_bg"]};
}}
.model-spec-card.is-active-gru {{
  border-color: {t["gru_border"]};
  box-shadow: {t["specular"]}, 0 0 22px {t["gru_bg"]};
}}
.model-card-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem;
  margin-bottom: 0.38rem;
}}
.model-card-name {{
  font-family: "Manrope", "Inter", sans-serif;
  font-size: 0.94rem;
  font-weight: 700;
  color: {t["text"]};
}}
.model-card-ver {{
  font-size: 0.68rem;
  font-weight: 600;
  padding: 0.12rem 0.45rem;
  border-radius: 999px;
  background: {t["glass_surface"]};
  border: 1px solid {t["border"]};
  color: {t["text_muted"]};
}}
.model-card-arch {{
  font-size: 0.77rem;
  color: {t["text_secondary"]};
  margin-bottom: 0.45rem;
  line-height: 1.35;
}}
.model-card-meta {{
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.71rem;
  color: {t["text_muted"]};
  line-height: 1.45;
}}
/* Starter Prompt Glass Chips */
.st-key-starter_chips,
.st-key-chat_starter_chips {{
  max-width: 820px;
  margin: 0 auto 1.2rem auto;
}}
.st-key-starter_chips button,
.st-key-chat_starter_chips button {{
  background: {t["glass_bg"]} !important;
  backdrop-filter: blur(16px) saturate(140%) !important;
  color: {t["text"]} !important;
  border: 1px solid {t["border"]} !important;
  border-radius: 16px !important;
  padding: 0.78rem 0.95rem !important;
  font-size: 0.85rem !important;
  font-weight: 500 !important;
  min-height: 3.85rem !important;
  text-align: left !important;
  box-shadow: {t["specular"]}, {t["shadow"]} !important;
  transition: transform 0.18s ease, background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease !important;
}}
.st-key-starter_chips button:hover,
.st-key-chat_starter_chips button:hover {{
  background: {t["glass_bg_strong"]} !important;
  border-color: {t["border_strong"]} !important;
  transform: translateY(-2px);
  box-shadow: {t["specular"]}, {t["shadow_hover"]} !important;
}}
/* Conversation Column & Glass Output Cards */
.st-key-conversation_thread,
.st-key-chat_thread_container {{
  max-width: 820px;
  margin: 0 auto;
}}
.user-prompt-row {{
  display: flex;
  justify-content: flex-end;
  margin: 0.75rem 0 0.95rem 0;
  animation: {prose_anim};
}}
.user-prompt-bubble {{
  background: {t["user_bubble_bg"]};
  backdrop-filter: blur(16px) saturate(140%);
  -webkit-backdrop-filter: blur(16px) saturate(140%);
  color: {t["text"]};
  border: 1px solid {t["user_bubble_border"]};
  box-shadow: {t["specular"]}, {t["shadow"]};
  border-radius: 18px 18px 6px 18px;
  padding: 0.85rem 1.15rem;
  max-width: 84%;
  font-size: 0.96rem;
  line-height: 1.56;
  white-space: pre-wrap;
  word-break: break-word;
}}
.user-prompt-meta {{
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 0.73rem;
  color: {t["text_muted"]};
  margin-top: 0.4rem;
  font-variant-numeric: tabular-nums;
}}
.output-glass-panel {{
  background: {t["glass_bg"]};
  backdrop-filter: blur(18px) saturate(145%);
  -webkit-backdrop-filter: blur(18px) saturate(145%);
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]}, {t["shadow"]};
  border-radius: 18px;
  padding: 1rem 1.15rem;
  margin-bottom: 0.55rem;
  animation: {prose_anim};
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
.output-glass-panel:hover {{
  border-color: {t["border_strong"]};
}}
.model-badge {{
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
  font-size: 0.75rem;
  font-weight: 600;
  border-radius: 999px;
  padding: 0.22rem 0.68rem;
  margin-bottom: 0.55rem;
  letter-spacing: 0.01em;
}}
.model-badge-lstm {{
  background: {t["lstm_bg"]};
  color: {t["lstm_text"]};
  border: 1px solid {t["lstm_border"]};
}}
.model-badge-gru {{
  background: {t["gru_bg"]};
  color: {t["gru_text"]};
  border: 1px solid {t["gru_border"]};
}}
.generated-prose {{
  color: {t["text"]};
  font-size: 0.99rem;
  line-height: 1.7;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0.15rem 0 0.2rem 0;
  animation: {prose_anim};
}}
.generated-prose-seed {{
  color: {t["accent_blue_text"]};
  font-weight: 600;
}}
.inline-meta {{
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 0.76rem;
  color: {t["text_muted"]};
  font-variant-numeric: tabular-nums;
  margin: 0.25rem 0 0.45rem 0;
}}
/* Single-line Horizontal Copy & Download Pills */
[class*="st-key-output_actions_"],
[class*="st-key-chat_actions_"],
.st-key-stage4_dl_actions {{
  margin-top: 0.2rem;
  margin-bottom: 0.45rem;
}}
[class*="st-key-output_actions_"] [data-testid="stElementContainer"],
[class*="st-key-output_actions_"] [data-testid="stPopover"],
[class*="st-key-output_actions_"] [data-testid="stPopover"] > div,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"],
[class*="st-key-chat_actions_"] [data-testid="stElementContainer"],
[class*="st-key-chat_actions_"] [data-testid="stPopover"],
[class*="st-key-chat_actions_"] [data-testid="stPopover"] > div {{
  width: auto !important;
  flex: 0 0 auto !important;
  max-width: 100% !important;
}}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button,
[class*="st-key-chat_actions_"] [data-testid="stPopover"] button {{
  width: auto !important;
  min-width: max-content !important;
  height: 2.3rem !important;
  min-height: 2.3rem !important;
  padding: 0.4rem 0.95rem !important;
  border-radius: 999px !important;
  border: 1px solid {t["border"]} !important;
  background: {t["glass_bg"]} !important;
  backdrop-filter: blur(12px) !important;
  color: {t["text"]} !important;
  font-size: 0.85rem !important;
  font-weight: 500 !important;
  line-height: 1.2 !important;
  white-space: nowrap !important;
  word-break: normal !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0.35rem !important;
  margin: 0 !important;
  box-shadow: {t["specular"]} !important;
  transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease !important;
}}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button:hover,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button:hover,
[class*="st-key-chat_actions_"] [data-testid="stPopover"] button:hover {{
  background: {t["glass_hover"]} !important;
  border-color: {t["border_strong"]} !important;
  color: {t["text"]} !important;
  transform: translateY(-1px);
}}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button *,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button *,
[class*="st-key-chat_actions_"] [data-testid="stPopover"] button * {{
  white-space: nowrap !important;
  word-break: normal !important;
}}
.compare-col-divider {{
  border-left: 1px solid {t["border"]};
  padding-left: 1.15rem;
}}
/* Liquid Glass Prompt Composer & Chat Composer */
.st-key-prompt_composer,
.st-key-chat_composer {{
  max-width: 820px;
  margin: 0.9rem auto 1.25rem auto;
  background: {t["glass_bg_strong"]} !important;
  backdrop-filter: blur(24px) saturate(160%) !important;
  -webkit-backdrop-filter: blur(24px) saturate(160%) !important;
  border: 1px solid {t["border"]} !important;
  border-radius: 24px !important;
  padding: 0.95rem 1.15rem 0.85rem 1.15rem !important;
  box-shadow: {t["specular"]}, {t["shadow"]} !important;
  transition: border-color 0.22s ease, box-shadow 0.22s ease !important;
}}
.st-key-prompt_composer:focus-within,
.st-key-chat_composer:focus-within {{
  border-color: {t["border_strong"]} !important;
  box-shadow: {t["specular"]}, {t["shadow_hover"]}, 0 0 0 3px rgba(59, 130, 246, 0.14) !important;
}}
.st-key-prompt_composer textarea,
.st-key-chat_composer textarea,
textarea,
input[type="text"],
input[type="number"] {{
  background: {t["input_bg"]} !important;
  color: {t["text"]} !important;
  border-color: {t["border"]} !important;
  border-radius: 12px !important;
}}
[data-testid="stTextAreaRootElement"],
[data-testid="stTextInputRootElement"],
[data-baseweb="textarea"],
[data-baseweb="input"],
[data-baseweb="base-input"] {{
  background: {t["input_bg"]} !important;
  background-color: {t["input_bg"]} !important;
  color: {t["text"]} !important;
  border-color: {t["border"]} !important;
  border-radius: 12px !important;
}}
.st-key-prompt_composer [data-testid="stTextAreaRootElement"],
.st-key-prompt_composer [data-baseweb="textarea"],
.st-key-prompt_composer [data-baseweb="base-input"],
.st-key-prompt_composer textarea,
.st-key-chat_composer [data-testid="stTextAreaRootElement"],
.st-key-chat_composer [data-baseweb="textarea"],
.st-key-chat_composer [data-baseweb="base-input"],
.st-key-chat_composer textarea {{
  background: transparent !important;
  background-color: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: {t["text"]} !important;
  font-size: 0.98rem !important;
  line-height: 1.56 !important;
}}
.st-key-prompt_composer textarea,
.st-key-chat_composer textarea {{
  padding-left: 0.2rem !important;
}}
.st-key-prompt_composer textarea::placeholder,
.st-key-chat_composer textarea::placeholder,
textarea::placeholder,
input::placeholder {{
  color: {t["text_muted"]} !important;
}}
.st-key-prompt_composer textarea:focus,
.st-key-chat_composer textarea:focus {{
  outline: none !important;
  box-shadow: none !important;
}}
/* Primary & Secondary Glass Buttons (Main Workspace & Composer) */
[data-testid="stMain"] button[kind="primary"],
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {{
  background: {t["cta_grad"]} !important;
  color: #FFFFFF !important;
  border-radius: 999px !important;
  border: 1px solid rgba(255, 255, 255, 0.18) !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
  box-shadow: 0 6px 18px rgba(59, 130, 246, 0.26) !important;
  transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease !important;
}}
[data-testid="stMain"] button[kind="primary"]:hover:not(:disabled),
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {{
  background: {t["cta_grad_hover"]} !important;
  transform: translateY(-1px);
  box-shadow: 0 10px 24px rgba(59, 130, 246, 0.36) !important;
}}
[data-testid="stMain"] button[kind="primary"]:disabled,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:disabled {{
  background: {t["glass_surface"]} !important;
  color: {t["text_muted"]} !important;
  border-color: {t["border"]} !important;
  box-shadow: none !important;
}}
[data-testid="stMain"] button[kind="secondary"],
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
[data-testid="stMain"] [data-testid="stPopover"] button,
[data-testid="stMain"] [data-testid="stDownloadButton"] button {{
  background: {t["glass_bg"]} !important;
  color: {t["text"]} !important;
  border: 1px solid {t["border"]} !important;
  border-radius: 999px !important;
  white-space: nowrap !important;
  box-shadow: {t["specular"]} !important;
  transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease !important;
}}
[data-testid="stMain"] button[kind="secondary"]:hover:not(:disabled),
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
[data-testid="stMain"] [data-testid="stPopover"] button:hover:not(:disabled),
[data-testid="stMain"] [data-testid="stDownloadButton"] button:hover:not(:disabled) {{
  background: {t["glass_hover"]} !important;
  border-color: {t["border_strong"]} !important;
  color: {t["text"]} !important;
  transform: translateY(-1px);
}}
[data-testid="stMain"] button[kind="secondary"]:disabled,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:disabled {{
  background: {t["glass_surface"]} !important;
  color: {t["text_muted"]} !important;
  border-color: {t["border"]} !important;
  opacity: 0.65;
}}
[data-testid="stNumberInput"] button {{
  background: {t["glass_surface"]} !important;
  color: {t["text"]} !important;
  border-color: {t["border"]} !important;
}}
[data-testid="stNumberInput"] button:hover {{
  background: {t["glass_hover"]} !important;
}}
/* Segmented Liquid Glass Radios */
.st-key-model_mode [role="radiogroup"],
.st-key-eval_scope_selector [role="radiogroup"],
.st-key-chat_model_select [role="radiogroup"],
.st-key-ui_theme_toggle [role="radiogroup"] {{
  background: {t["glass_surface"]};
  border: 1px solid {t["border"]};
  border-radius: 999px;
  padding: 3px 6px;
  gap: 4px;
}}
.st-key-model_mode [role="radiogroup"] label,
.st-key-eval_scope_selector [role="radiogroup"] label,
.st-key-chat_model_select [role="radiogroup"] label,
.st-key-ui_theme_toggle [role="radiogroup"] label {{
  border-radius: 999px;
  padding: 0.22rem 0.65rem;
  margin: 0 !important;
  accent-color: {t["accent_blue"]};
  transition: background 0.16s ease, color 0.16s ease;
}}
.st-key-model_mode [role="radiogroup"] label:has(input:checked),
.st-key-eval_scope_selector [role="radiogroup"] label:has(input:checked),
.st-key-chat_model_select [role="radiogroup"] label:has(input:checked),
.st-key-ui_theme_toggle [role="radiogroup"] label:has(input:checked) {{
  background: {t["active_nav_bg"]};
  border: 1px solid {t["border_strong"]};
  box-shadow: {t["specular"]};
  font-weight: 600;
  color: {t["text"]} !important;
}}
/* Streamlit Bordered Containers, Expanders, Inputs, Alerts & Tables */
[data-testid="stVerticalBlockBorderWrapper"] > div:has(> [data-testid="stVerticalBlock"]) {{
  border-color: {t["border"]} !important;
}}
[data-testid="stExpander"] {{
  background: {t["glass_bg"]} !important;
  backdrop-filter: blur(16px) saturate(140%) !important;
  border: 1px solid {t["border"]} !important;
  border-radius: 16px !important;
  box-shadow: {t["specular"]} !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {{
  color: {t["text"]} !important;
  font-weight: 500 !important;
}}
[data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"] {{
  background: {t["input_bg"]} !important;
  border-color: {t["border"]} !important;
  color: {t["text"]} !important;
  border-radius: 12px !important;
}}
[data-baseweb="select"] span,
[data-baseweb="select"] svg {{
  color: {t["text"]} !important;
}}
[data-baseweb="tag"] {{
  background-color: {t["lstm_bg"]} !important;
  border: 1px solid {t["lstm_border"]} !important;
  border-radius: 999px !important;
}}
[data-baseweb="tag"] span,
[data-baseweb="tag"] svg {{
  color: {t["lstm_text"]} !important;
}}
[data-baseweb="popover"] > div {{
  background: {t["popover_bg"]} !important;
  backdrop-filter: blur(22px) saturate(150%) !important;
  border: 1px solid {t["border"]} !important;
  color: {t["text"]} !important;
  border-radius: 16px !important;
}}
[data-testid="stDataFrame"] {{
  border-radius: 14px !important;
  border: 1px solid {t["border"]} !important;
  overflow: hidden !important;
  background: {t["glass_bg"]} !important;
}}
[data-baseweb="tab-list"] {{
  gap: 0.4rem;
  border-bottom: 1px solid {t["border"]} !important;
}}
[data-baseweb="tab"] {{
  color: {t["text_muted"]} !important;
  font-weight: 500 !important;
  border-radius: 10px 10px 0 0 !important;
  padding: 0.5rem 0.9rem !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
  color: {t["accent_blue_text"]} !important;
  font-weight: 600 !important;
}}
[data-testid="stAlert"] {{
  border-radius: 14px !important;
  backdrop-filter: blur(14px) !important;
}}
[data-testid="stVegaLiteChart"],
[data-testid="stVegaLiteChart"] > div,
[data-testid="stVegaLiteChart"] svg {{
  overflow: visible !important;
}}
[data-testid="stVegaLiteChart"] {{
  padding-top: 0.45rem !important;
}}
/* Page Headings, KPI Glass Cards & Architectural Elements */
.glass-hero-banner {{
  background: {t["glass_bg"]};
  backdrop-filter: blur(20px) saturate(150%);
  -webkit-backdrop-filter: blur(20px) saturate(150%);
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]}, {t["shadow"]};
  border-radius: 20px;
  padding: 1.15rem 1.3rem;
  margin-bottom: 1.1rem;
}}
.page-heading {{
  font-family: "Manrope", "Inter", sans-serif;
  font-size: 1.72rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  background: {t["hero_grad"]};
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  margin: 0 0 0.3rem 0;
  line-height: 1.2;
}}
.page-subtitle {{
  font-size: 0.94rem;
  color: {t["text_secondary"]};
  margin: 0;
  line-height: 1.55;
}}
.section-heading {{
  font-family: "Manrope", "Inter", sans-serif;
  font-size: 1.14rem;
  font-weight: 600;
  color: {t["text"]};
  margin: 1.45rem 0 0.65rem 0;
  display: flex;
  align-items: center;
  gap: 0.45rem;
}}
.section-icon {{
  color: {t["accent_blue_text"]};
  display: inline-flex;
  align-items: center;
}}
.mono-tabular {{
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}}
.kpi-card {{
  background: {t["glass_bg"]};
  backdrop-filter: blur(18px) saturate(145%);
  -webkit-backdrop-filter: blur(18px) saturate(145%);
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]}, {t["shadow"]};
  border-radius: 16px;
  padding: 0.9rem 1rem;
  height: 100%;
  transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}}
.kpi-card:hover {{
  transform: translateY(-2px);
  border-color: {t["border_strong"]};
  box-shadow: {t["specular"]}, {t["shadow_hover"]};
}}
.kpi-label {{
  font-size: 0.76rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: {t["text_muted"]};
  margin-bottom: 0.4rem;
}}
.kpi-values {{
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.76rem;
  line-height: 1.64;
  color: {t["text"]};
  white-space: nowrap;
}}
.validation-warn-box {{
  background: {t["warn_bg"]};
  border: 1px solid {t["warn_border"]};
  color: {t["warn_text"]};
  border-radius: 12px;
  padding: 0.65rem 0.9rem;
  font-size: 0.86rem;
  line-height: 1.45;
  margin: 0.35rem 0;
}}
.pipeline-step {{
  background: {t["glass_bg"]};
  backdrop-filter: blur(14px);
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]};
  border-radius: 14px;
  padding: 0.72rem 0.75rem;
  text-align: center;
  font-size: 0.82rem;
  font-weight: 600;
  color: {t["text"]};
  transition: transform 0.16s ease, border-color 0.16s ease;
}}
.pipeline-step:hover {{
  transform: translateY(-2px);
  border-color: {t["border_strong"]};
}}
.tech-pill {{
  display: inline-flex;
  align-items: center;
  background: {t["glass_bg"]};
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]};
  color: {t["text_secondary"]};
  border-radius: 999px;
  padding: 0.24rem 0.72rem;
  font-size: 0.76rem;
  font-weight: 500;
  margin: 0 0.38rem 0.42rem 0;
}}
.st-key-welcome_overview_panel {{
  max-width: 820px;
  margin: 0 auto 1rem auto;
}}
.scope-callout {{
  background: {t["glass_bg"]};
  backdrop-filter: blur(18px) saturate(145%);
  border: 1px solid {t["border"]};
  box-shadow: {t["specular"]}, {t["shadow"]};
  border-radius: 16px;
  padding: 0.95rem 1.1rem;
  font-size: 0.89rem;
  line-height: 1.58;
  color: {t["text"]};
  margin: 0.45rem 0 0.9rem 0;
}}
/* Responsive Breakpoints (Laptop, Tablet, Mobile) */
@media (max-width: 900px) {{
 [data-testid="stMain"] .block-container {{
  padding-left: 1rem;
  padding-right: 1rem;
  padding-top: 1rem;
 }}
 .model-cards-grid {{
  grid-template-columns: repeat(2, minmax(0, 1fr));
 }}
 .welcome-title {{
  font-size: 1.85rem;
 }}
 .compare-col-divider {{
  border-left: none;
  border-top: 1px solid {t["border"]};
  padding-left: 0;
  padding-top: 1rem;
  margin-top: 0.5rem;
 }}
 .kpi-card {{
  margin-bottom: 0.6rem;
 }}
 .pipeline-step {{
  margin-bottom: 0.45rem;
 }}
 .st-key-model_mode [role="radiogroup"],
 .st-key-eval_scope_selector [role="radiogroup"],
 .st-key-chat_model_select [role="radiogroup"] {{
  flex-wrap: wrap;
  border-radius: 16px;
 }}
}}
@media (max-width: 560px) {{
 .model-cards-grid {{
  grid-template-columns: 1fr;
 }}
 .user-prompt-bubble {{
  max-width: 94%;
 }}
}}
@media (prefers-reduced-motion: reduce) {{
 .stApp::before,
 [data-testid="stMain"] .block-container,
 .generated-prose,
 .output-glass-panel,
 .sb-status-dot {{
  animation: none !important;
  transition: none !important;
 }}
}}
</style>""".strip()


def inject_liquid_glass_theme(theme: str | None = None, reduced_motion: bool = False) -> None:
    """Inject font links and the single scoped <style> block for the active theme."""
    st.markdown(FONT_LINKS_HTML, unsafe_allow_html=True)
    st.markdown(build_liquid_glass_css(theme=theme, reduced_motion=reduced_motion), unsafe_allow_html=True)


def style_altair_chart(chart: alt.Chart, theme: str | None = None) -> alt.Chart:
    """Apply Liquid Glass dark/light palette styling to Altair charts."""
    t = get_theme_tokens(theme)
    return (
        chart.properties(padding={"left": 6, "top": 20, "right": 6, "bottom": 6})
        .configure_view(strokeWidth=0, fill="transparent")
        .configure(background="transparent")
        .configure_axis(
            gridColor=t["chart_grid"],
            domainColor=t["chart_axis"],
            tickColor=t["chart_axis"],
            labelColor=t["chart_label"],
            titleColor=t["text"],
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            orient="bottom",
            labelColor=t["chart_label"],
            titleColor=t["text"],
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
        )
        .configure_title(
            font="Manrope, Inter, sans-serif",
            fontSize=13,
            fontWeight=600,
            color=t["chart_title"],
            anchor="start",
        )
    )


def _safe_heading_text(text: str) -> str:
    """Escape angle brackets in heading strings while preserving literal ampersands."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def render_glass_page_header(title: str, subtitle: str, icon_name: str = "sparkles", badge_text: str = "") -> None:
    """Render a consistent Liquid Glass page header with minimal Lucide icon."""
    icon_html = lucide_svg(icon_name, size=14, stroke_width=2.0)
    kicker = (
        f'<div class="hero-kicker">{icon_html}<span>{_safe_heading_text(badge_text)}</span></div>'
        if badge_text
        else ""
    )
    st.markdown(
        f'<div class="glass-hero-banner">'
        f"{kicker}"
        f'<h1 class="page-heading">{_safe_heading_text(title)}</h1>'
        f'<p class="page-subtitle">{subtitle}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, icon_name: str = "layers", level: int = 2) -> None:
    """Render a clean section heading paired with a minimal Lucide SVG icon."""
    tag = "h3" if level == 3 else "h2"
    svg = lucide_svg(icon_name, size=17, stroke_width=1.9)
    st.markdown(
        f'<{tag} class="section-heading"><span class="section-icon">{svg}</span>'
        f"<span>{_safe_heading_text(title)}</span></{tag}>",
        unsafe_allow_html=True,
    )


def render_model_cards_grid(
    model_specs: dict[str, Any],
    active_versions: list[str] | None = None,
) -> None:
    """Render a 4-card Liquid Glass showcase of Original 1.0 & Enhanced 2.0 models."""
    active_set = set(active_versions or [])
    cards_html: list[str] = ['<div class="model-cards-grid">']
    for ver_label, spec in model_specs.items():
        is_active = ver_label in active_set
        is_lstm = spec.architecture == "LSTM"
        active_cls = ("is-active-lstm" if is_lstm else "is-active-gru") if is_active else ""
        badge_cls = "model-badge-lstm" if is_lstm else "model-badge-gru"
        status_label = "Active" if is_active else f"v{spec.generation}"
        domain = "Shakespeare" if spec.generation == "1.0" else "Multi-Domain"
        cards_html.append(
            f'<div class="model-spec-card {active_cls}">'
            f'<div class="model-card-top">'
            f'<span class="model-card-name">{html.escape(spec.version_label)}</span>'
            f'<span class="model-card-ver {badge_cls if is_active else ""}">{html.escape(status_label)}</span>'
            f"</div>"
            f'<div class="model-card-arch">{html.escape(spec.architecture)}(128) · {html.escape(domain)}</div>'
            f'<div class="model-card-meta">'
            f"{spec.vocab_size} chars · {spec.sequence_length} ctx<br>"
            f"{spec.parameter_count:,} params"
            f"</div>"
            f"</div>"
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)
