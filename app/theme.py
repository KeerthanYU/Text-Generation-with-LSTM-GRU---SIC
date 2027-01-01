"""Editorial stationery design system inspired by warm letterpress print aesthetics."""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import streamlit as st


FONT_LINKS_HTML = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300..700;'
    '1,9..144,300..700&family=Instrument+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&'
    'family=Pinyon+Script&display=swap" rel="stylesheet">'
)


THEME_TOKENS: dict[str, dict[str, str]] = {
    "light": {
        "scheme": "light",
        "cream": "#F6EEDF",
        "paper": "#FCF8EF",
        "sand": "#E9D8BE",
        "sand_deep": "#D8C3A0",
        "sand_edge": "#CDB894",
        "ink": "#2B1B14",
        "ink_soft": "#644F42",
        "ink_muted": "#7C6456",
        "ox": "#741B1D",
        "ox_deep": "#581315",
        "ox_soft_bg": "rgba(116, 27, 29, 0.08)",
        "ox_border": "rgba(116, 27, 29, 0.30)",
        "forest": "#22392B",
        "forest_deep": "#172A1E",
        "forest_soft_bg": "rgba(34, 57, 43, 0.09)",
        "forest_border": "rgba(34, 57, 43, 0.30)",
        "gold": "#B88A3A",
        "gold_lt": "#E5C678",
        "gold_line": "rgba(184, 138, 58, 0.45)",
        "blush": "#DFA283",
        "foil": (
            "linear-gradient(100deg, #6E430B 0%, #9E6E1E 24%, #C9963B 48%, "
            "#8A5A17 72%, #A97724 100%)"
        ),
        "input_bg": "#FFFDF8",
        "card_shadow": (
            "inset 0 1px 0 #FFFFFF, 0 2px 0 #D8C3A0, 0 4px 0 #CDB894, "
            "0 18px 22px -18px rgba(43, 27, 20, 0.42)"
        ),
        "card_shadow_hover": (
            "inset 0 1px 0 #FFFFFF, 0 2px 0 #D8C3A0, 0 5px 0 #CDB894, "
            "0 24px 28px -18px rgba(43, 27, 20, 0.50)"
        ),
        "marquee_bg": "#741B1D",
        "marquee_border": "#581315",
        "marquee_text": "#F6EEDF",
        "footer_bg": "#2B1B14",
        "footer_text": "#F6EEDF",
        "footer_muted": "#D8C3A0",
        "user_bubble_bg": "#E9D8BE",
        "user_bubble_border": "#CDB894",
        "warn_bg": "rgba(184, 138, 58, 0.14)",
        "warn_border": "rgba(184, 138, 58, 0.48)",
        "warn_text": "#583A0D",
        "chart_grid": "#E4D4BA",
        "chart_axis": "#C8B18B",
        "chart_label": "#4F3B30",
        "chart_title": "#2B1B14",
        "status_dot": "#22392B",
    },
    "dark": {
        "scheme": "dark",
        "cream": "#1A110C",
        "paper": "#251913",
        "sand": "#2F2018",
        "sand_deep": "#4A3427",
        "sand_edge": "#3B281E",
        "ink": "#F6EEDF",
        "ink_soft": "#D9C7B2",
        "ink_muted": "#B5A08B",
        "ox": "#C74B48",
        "ox_deep": "#993230",
        "ox_soft_bg": "rgba(199, 75, 72, 0.16)",
        "ox_border": "rgba(199, 75, 72, 0.42)",
        "forest": "#6EA985",
        "forest_deep": "#4C8362",
        "forest_soft_bg": "rgba(110, 169, 133, 0.14)",
        "forest_border": "rgba(110, 169, 133, 0.40)",
        "gold": "#E5C678",
        "gold_lt": "#F3DDA0",
        "gold_line": "rgba(229, 198, 120, 0.34)",
        "blush": "#DFA283",
        "foil": (
            "linear-gradient(100deg, #B88A3A 0%, #EACB7C 26%, #FFF1C2 48%, "
            "#C99B44 72%, #E5C678 100%)"
        ),
        "input_bg": "#1F140F",
        "card_shadow": (
            "inset 0 1px 0 rgba(246, 238, 223, 0.08), 0 2px 0 #3B281E, "
            "0 4px 0 #120B08, 0 16px 26px -16px rgba(0, 0, 0, 0.65)"
        ),
        "card_shadow_hover": (
            "inset 0 1px 0 rgba(246, 238, 223, 0.12), 0 2px 0 #4A3427, "
            "0 5px 0 #120B08, 0 22px 32px -16px rgba(0, 0, 0, 0.78)"
        ),
        "marquee_bg": "#581315",
        "marquee_border": "#741B1D",
        "marquee_text": "#F6EEDF",
        "footer_bg": "#120B08",
        "footer_text": "#F6EEDF",
        "footer_muted": "#D8C3A0",
        "user_bubble_bg": "#2F2018",
        "user_bubble_border": "#4A3427",
        "warn_bg": "rgba(229, 198, 120, 0.12)",
        "warn_border": "rgba(229, 198, 120, 0.38)",
        "warn_text": "#F3DDA0",
        "chart_grid": "#38261D",
        "chart_axis": "#5C4334",
        "chart_label": "#D9C7B2",
        "chart_title": "#F6EEDF",
        "status_dot": "#6EA985",
    },
}


# Minimal botanical/archival SVG details inspired directly by the reference card.
SPRIG_SVG = (
    '<svg class="ed-sprig" viewBox="0 0 64 160" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M32 152 C31 112 31 64 32 12" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M32 132 C19 124 12 114 14 103 C23 107 29 117 32 132Z" fill="currentColor" fill-opacity="0.88"/>'
    '<path d="M32 112 C45 104 52 94 50 83 C41 87 35 97 32 112Z" fill="currentColor" fill-opacity="0.88"/>'
    '<path d="M32 92 C19 84 12 74 14 63 C23 67 29 77 32 92Z" fill="currentColor" fill-opacity="0.88"/>'
    '<path d="M32 72 C45 64 52 54 50 43 C41 47 35 57 32 72Z" fill="currentColor" fill-opacity="0.88"/>'
    '<path d="M32 52 C21 44 15 35 17 25 C25 29 30 38 32 52Z" fill="currentColor" fill-opacity="0.88"/>'
    '<path d="M32 14 C36 22 36 30 32 36 C28 30 28 22 32 14Z" fill="currentColor"/>'
    '</svg>'
)


def _rotating_seal_svg() -> str:
    """Circular typographic stamp echoing the rotating badge in the reference hero."""
    return (
        '<svg class="ed-seal-svg" viewBox="0 0 140 140" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<defs>'
        '<path id="edSealRing" d="M 70,70 m -50,0 a 50,50 0 1,1 100,0 a 50,50 0 1,1 -100,0"/>'
        '</defs>'
        '<g class="ed-seal-spin">'
        '<text fill="currentColor" font-family="Instrument Sans, sans-serif" font-size="9.5" '
        'font-weight="600" letter-spacing="3.1">'
        '<textPath href="#edSealRing">'
        'LSTM 1.0 * GRU 1.0 * LSTM 2.0 * GRU 2.0 * '
        '</textPath>'
        '</text>'
        '</g>'
        '<circle cx="70" cy="70" r="24" fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.4"/>'
        '<text x="70" y="75" text-anchor="middle" font-family="Fraunces, Georgia, serif" '
        'font-size="14" font-style="italic" fill="currentColor">NN</text>'
        '</svg>'
    )


rotating_seal_svg = _rotating_seal_svg


def get_active_theme() -> str:
    """Return active theme ('light' parchment default, or 'dark' espresso)."""
    val = str(st.session_state.get("ui_theme", "light")).strip().lower()
    return "dark" if val == "dark" else "light"


def get_theme_tokens(theme: str | None = None) -> dict[str, str]:
    """Return color & surface tokens matching the active theme."""
    mode = theme if theme in THEME_TOKENS else get_active_theme()
    return THEME_TOKENS[mode]


def _safe_heading_text(text: str) -> str:
    """Escape angle brackets while preserving literal ampersands in headings."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def build_editorial_css(theme: str | None = None, reduced_motion: bool = False) -> str:
    """Generate the single valid <style> block with max 2-space indentation & zero escapes."""
    t = get_theme_tokens(theme)
    marquee_anim = "none" if reduced_motion else "edMarqueeSlide 42s linear infinite"
    seal_anim = "none" if reduced_motion else "edSpin 28s linear infinite"
    slip_anim = "none" if reduced_motion else "edLineIn 0.45s cubic-bezier(0.2, 0.8, 0.2, 1) both"
    cue_anim = "none" if reduced_motion else "edCueRule 2.4s cubic-bezier(0.2, 0.8, 0.2, 1) infinite"
    foil_anim = "none" if reduced_motion else "edSheen 7s ease-in-out infinite alternate"

    return f"""<style>
:root {{
  color-scheme: {t["scheme"]};
  --ed-cream: {t["cream"]};
  --ed-paper: {t["paper"]};
  --ed-sand: {t["sand"]};
  --ed-sand-deep: {t["sand_deep"]};
  --ed-sand-edge: {t["sand_edge"]};
  --ed-ink: {t["ink"]};
  --ed-ink-soft: {t["ink_soft"]};
  --ed-ink-muted: {t["ink_muted"]};
  --ed-ox: {t["ox"]};
  --ed-ox-deep: {t["ox_deep"]};
  --ed-forest: {t["forest"]};
  --ed-gold: {t["gold"]};
  --ed-gold-lt: {t["gold_lt"]};
  --ed-gold-line: {t["gold_line"]};
  --ed-serif: "Fraunces", "Iowan Old Style", Georgia, serif;
  --ed-sans: "Instrument Sans", "Segoe UI", system-ui, sans-serif;
  --ed-script: "Pinyon Script", "Brush Script MT", cursive;
  --ed-mono: "JetBrains Mono", ui-monospace, Consolas, monospace;
}}
@keyframes edSpin {{
  100% {{ transform: rotate(360deg); }}
}}
@keyframes edMarqueeSlide {{
  100% {{ transform: translateX(-50%); }}
}}
@keyframes edLineIn {{
  from {{ opacity: 0; transform: translateY(12px); }}
  to {{ opacity: 1; transform: none; }}
}}
@keyframes edCueRule {{
  0% {{ transform: scaleX(0); opacity: 0.9; }}
  65%, 100% {{ transform: scaleX(1); opacity: 0.15; }}
}}
@keyframes edSheen {{
  0% {{ background-position: 0% 50%; }}
  100% {{ background-position: 100% 50%; }}
}}
html, body, .stApp {{
  background-color: {t["cream"]} !important;
  color: {t["ink"]} !important;
  font-family: "Instrument Sans", "Segoe UI", system-ui, sans-serif !important;
  scroll-behavior: smooth;
}}
/* Subtle tactile paper grain overlay across the stationery canvas */
.stApp::after {{
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 90;
  opacity: 0.16;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 .18 0 0 0 0 .11 0 0 0 0 .08 0 0 0 .5 0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}}
/* Hide conventional dashboard sidebar so top editorial masthead leads the layout */
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {{
  display: none !important;
}}
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"] {{
  background: transparent !important;
  color: {t["ink"]} !important;
}}
[data-testid="stHeader"] svg,
[data-testid="stToolbar"] svg {{
  color: {t["ink_soft"]} !important;
  fill: currentColor;
}}
[data-testid="stMain"] .block-container {{
  position: relative;
  z-index: 1;
  max-width: 1120px;
  margin: 0.55rem auto 1.5rem auto;
  padding: 1.5rem 2.25rem 2.4rem 2.25rem;
  border: 1px solid {t["gold_line"]};
  background: {t["cream"]};
  box-shadow: 0 18px 42px -28px rgba(43, 27, 20, 0.35);
}}
.narrow-column {{
  max-width: 860px;
  margin: 0 auto;
}}
/* Enforce ink colors consistently across Markdown and widget labels */
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stCheckbox label span,
.stRadio label span {{
  color: {t["ink"]};
}}
[data-testid="stCaptionContainer"] p,
.stCaption {{
  color: {t["ink_soft"]} !important;
}}
[data-testid="stMarkdownContainer"] code {{
  background-color: {t["sand"]} !important;
  color: {t["ox"]} !important;
  border: 1px solid {t["sand_deep"]} !important;
  border-radius: 4px !important;
  padding: 0.08rem 0.36rem !important;
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace !important;
  font-size: 0.85em !important;
}}
/* 3-Column Editorial Top Masthead Bar */
.ed-masthead-bar {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 0.15rem 0 0.75rem 0;
  border-bottom: 1px solid {t["gold_line"]};
  margin-bottom: 0.75rem;
}}
.ed-masthead-edge {{
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: {t["ink_soft"]};
}}
.ed-masthead-mid {{
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-weight: 400;
  font-size: 1.05rem;
  color: {t["ox"]};
  text-align: center;
}}
/* Top Numbered Editorial Navigation Bar (01 .. 05) */
.st-key-ed_top_nav {{
  border-bottom: 1px solid {t["sand_deep"]};
  padding-bottom: 0.55rem;
  margin-bottom: 0.75rem;
}}
.st-key-ed_top_nav [class*="st-key-nav_btn_"] button {{
  background: transparent !important;
  color: {t["ink_soft"]} !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 0.42rem 0.3rem !important;
  font-family: "Instrument Sans", sans-serif !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  box-shadow: none !important;
  white-space: nowrap !important;
  transition: color 0.2s ease, border-color 0.2s ease, transform 0.18s ease !important;
}}
.st-key-ed_top_nav [class*="st-key-nav_btn_"] button:hover {{
  color: {t["ox"]} !important;
  border-bottom-color: {t["gold"]} !important;
  transform: translateY(-1px);
}}
.st-key-ed_top_nav [class*="st-key-nav_btn_"] button[kind="primary"],
.st-key-ed_top_nav [class*="st-key-nav_btn_"] button[data-testid="stBaseButton-primary"] {{
  background: transparent !important;
  color: {t["ox"]} !important;
  border: none !important;
  border-bottom: 2px solid {t["ox"]} !important;
  font-weight: 600 !important;
  box-shadow: none !important;
}}
/* Compact Editorial Utility Strip (New Studio + Archive & Settings) */
.st-key-new_gen_btn button {{
  background: {t["paper"]} !important;
  color: {t["ink"]} !important;
  border: 1px solid {t["sand_deep"]} !important;
  border-radius: 999px !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  padding: 0.35rem 0.85rem !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 2px 0 {t["sand_deep"]} !important;
  white-space: nowrap !important;
  transition: border-color 0.2s ease, transform 0.18s ease !important;
}}
.st-key-new_gen_btn button:hover {{
  border-color: {t["ox"]} !important;
  color: {t["ox"]} !important;
  transform: translateY(-1px);
}}
.ed-status-badge {{
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.73rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: {t["ink_soft"]};
  padding-top: 0.42rem;
}}
.ed-status-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: {t["status_dot"]};
  display: inline-block;
}}
/* Opening Card Cover Seal Banner (Threshold Motif) */
.ed-cover-card {{
  background: {t["ox"]};
  color: {t["cream"]};
  border: 1px solid {t["gold"]};
  padding: 1.4rem 1.5rem;
  margin: 0.4rem 0 1rem 0;
  text-align: center;
  position: relative;
}}
.ed-cover-eyebrow {{
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-weight: 300;
  font-size: 1.15rem;
  color: {t["gold_lt"]};
  margin-bottom: 0.55rem;
}}
.ed-cover-seal {{
  width: 52px;
  height: 52px;
  border-radius: 50%;
  margin: 0.4rem auto;
  background: radial-gradient(circle at 35% 30%, #9E2628, #581315 72%);
  border: 1.5px solid {t["gold_lt"]};
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-size: 1.1rem;
  color: {t["gold_lt"]};
  box-shadow: 0 8px 18px rgba(0, 0, 0, 0.35);
}}
/* Centered Expressive Hero Composition */
.welcome-wrap {{
  max-width: 900px;
  margin: 0 auto;
  text-align: center;
  padding: 1.8rem 1rem 1.1rem 1rem;
  position: relative;
}}
.hero-kicker {{
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.24em;
  text-transform: uppercase;
  color: {t["gold"]};
  margin-bottom: 0.65rem;
}}
.welcome-italic-pre {{
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-weight: 300;
  font-size: clamp(1.35rem, 2.8vw, 2.1rem);
  color: {t["ox"]};
  margin-bottom: 0.2rem;
  line-height: 1.15;
}}
.hero-centerpiece {{
  display: flex;
  align-items: center;
  justify-content: center;
  gap: clamp(14px, 3vw, 40px);
  margin: 0.25rem 0 0.65rem 0;
}}
.ed-sprig {{
  width: clamp(24px, 3.8vw, 46px);
  height: auto;
  color: {t["forest"]};
  flex-shrink: 0;
}}
[data-testid="stMarkdownContainer"] h1.welcome-title,
h1.welcome-title,
.welcome-title {{
  font-family: "Fraunces", Georgia, serif !important;
  font-style: italic;
  font-weight: 400;
  font-size: clamp(1.95rem, 4.1vw, 3.05rem);
  line-height: 1.08;
  letter-spacing: -0.02em;
  color: {t["ox"]};
  margin: 0 0 0.25rem 0;
  font-variation-settings: "opsz" 144;
}}
.welcome-gold-mark {{
  font-family: "Fraunces", Georgia, serif;
  font-weight: 600;
  font-size: clamp(2.35rem, 5.2vw, 4.15rem);
  line-height: 1.02;
  letter-spacing: -0.03em;
  font-variation-settings: "opsz" 144;
  margin: 0;
}}
.ed-gold-foil {{
  background: {t["foil"]};
  background-size: 200% auto;
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: {foil_anim};
}}
.welcome-subtitle {{
  font-family: "Fraunces", Georgia, serif;
  font-weight: 300;
  font-size: clamp(1rem, 1.8vw, 1.18rem);
  color: {t["ink_soft"]};
  margin: 0.4rem auto 0 auto;
  max-width: 44ch;
  line-height: 1.56;
}}
.hero-foot-ornament {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  max-width: 860px;
  margin: 0.65rem auto 0.25rem auto;
  padding: 0 0.5rem;
}}
.ed-scroll-cue {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: {t["ink_soft"]};
}}
.ed-scroll-line {{
  width: 40px;
  height: 1px;
  background: {t["ink_soft"]};
  transform-origin: left center;
  animation: {cue_anim};
}}
.ed-seal-wrap {{
  width: 78px;
  height: 78px;
  color: {t["ox"]};
}}
.ed-seal-svg {{
  width: 100%;
  height: 100%;
  overflow: visible;
}}
.ed-seal-spin {{
  transform-origin: 70px 70px;
  animation: {seal_anim};
}}
/* Full-Width Oxblood Infinite Marquee Strip */
.ed-marquee {{
  background: {t["marquee_bg"]};
  color: {t["marquee_text"]};
  overflow: hidden;
  padding: 0.68rem 0;
  margin: 0.85rem -2.25rem 1.35rem -2.25rem;
  border-top: 1px solid {t["marquee_border"]};
  border-bottom: 1px solid {t["marquee_border"]};
}}
.ed-marquee-track {{
  display: flex;
  width: max-content;
  animation: {marquee_anim};
}}
.ed-marquee:hover .ed-marquee-track {{
  animation-play-state: paused;
}}
.ed-marquee span {{
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-weight: 300;
  font-size: clamp(1rem, 2vw, 1.35rem);
  white-space: nowrap;
  padding-right: 0.6em;
  letter-spacing: 0.01em;
}}
.ed-marquee b {{
  font-style: normal;
  font-weight: 400;
  color: {t["gold_lt"]};
  margin: 0 0.55em;
  font-size: 0.68em;
  vertical-align: middle;
}}
/* Numbered Archival Model Cardstock Deck (I..IV) */
.model-cards-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1rem;
  max-width: 980px;
  margin: 0.6rem auto 1.35rem auto;
}}
.model-spec-card {{
  background: {t["paper"]};
  border: 1px solid {t["sand_deep"]};
  border-radius: 6px 6px 12px 12px;
  box-shadow: {t["card_shadow"]};
  overflow: hidden;
  transition: transform 0.25s cubic-bezier(0.2, 0.8, 0.2, 1), box-shadow 0.25s ease, border-color 0.2s ease;
}}
.model-spec-card:hover {{
  transform: translateY(-5px);
  box-shadow: {t["card_shadow_hover"]};
}}
.model-spec-card.is-active-lstm {{
  border: 1.5px solid {t["ox"]};
}}
.model-spec-card.is-active-gru {{
  border: 1.5px solid {t["forest"]};
}}
.model-leaf-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.48rem 0.78rem;
  font-size: 0.64rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: #FCF8EF;
}}
.model-leaf-head-lstm {{
  background: {t["ox"]};
}}
.model-leaf-head-gru {{
  background: {t["forest"]};
}}
.model-leaf-body {{
  padding: 0.82rem 0.85rem 0.9rem 0.85rem;
}}
.model-leaf-num-row {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 0.25rem;
}}
.model-leaf-num {{
  font-family: "Fraunces", Georgia, serif;
  font-size: 1.65rem;
  font-weight: 400;
  line-height: 1;
  color: {t["ink"]};
  font-variant-numeric: lining-nums tabular-nums;
}}
.model-leaf-status {{
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: {t["gold"]};
}}
.model-card-name {{
  font-family: "Fraunces", Georgia, serif;
  font-size: 1.04rem;
  font-weight: 600;
  color: {t["ink"]};
  margin-bottom: 0.18rem;
}}
.model-card-arch {{
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-size: 0.82rem;
  color: {t["ink_soft"]};
  padding-bottom: 0.5rem;
  border-bottom: 1px dashed {t["sand_deep"]};
  margin-bottom: 0.5rem;
}}
.model-card-meta {{
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.72rem;
  color: {t["ink_muted"]};
  line-height: 1.48;
}}
/* Starter Prompt Manuscript Slips */
.st-key-starter_chips,
.st-key-chat_starter_chips {{
  max-width: 880px;
  margin: 0 auto 1.2rem auto;
}}
.st-key-starter_chips button,
.st-key-chat_starter_chips button {{
  background: {t["paper"]} !important;
  color: {t["ink"]} !important;
  border: 1px solid {t["sand_deep"]} !important;
  border-radius: 10px !important;
  padding: 0.78rem 0.95rem !important;
  font-family: "Fraunces", Georgia, serif !important;
  font-style: italic !important;
  font-size: 0.92rem !important;
  min-height: 3.7rem !important;
  text-align: left !important;
  box-shadow: {t["card_shadow"]} !important;
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}}
.st-key-starter_chips button:hover,
.st-key-chat_starter_chips button:hover {{
  border-color: {t["ox"]} !important;
  color: {t["ox"]} !important;
  transform: translateY(-2px);
  box-shadow: {t["card_shadow_hover"]} !important;
}}
/* Conversation Column & Printed Dispatch Slip Outputs */
.st-key-conversation_thread,
.st-key-chat_thread_container {{
  max-width: 880px;
  margin: 0 auto;
}}
.user-prompt-row {{
  display: flex;
  justify-content: flex-end;
  margin: 0.75rem 0 0.95rem 0;
  animation: {slip_anim};
}}
.user-prompt-bubble {{
  background: {t["user_bubble_bg"]};
  color: {t["ink"]};
  border: 1px solid {t["user_bubble_border"]};
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 8px 18px -14px rgba(43, 27, 20, 0.35);
  border-radius: 12px 12px 2px 12px;
  padding: 0.85rem 1.15rem;
  max-width: 84%;
  font-family: "Instrument Sans", sans-serif;
  font-size: 0.96rem;
  line-height: 1.56;
  white-space: pre-wrap;
  word-break: break-word;
}}
.user-prompt-meta {{
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace;
  font-size: 0.71rem;
  color: {t["ink_soft"]};
  margin-top: 0.42rem;
  letter-spacing: 0.03em;
  font-variant-numeric: tabular-nums;
}}
.output-slip-card {{
  background: {t["paper"]};
  border: 1px solid {t["sand_deep"]};
  border-radius: 8px;
  box-shadow: {t["card_shadow"]};
  padding: 1rem 1.25rem;
  margin-bottom: 0.55rem;
  animation: {slip_anim};
  position: relative;
}}
.output-slip-card-lstm {{
  border-left: 4px solid {t["ox"]};
}}
.output-slip-card-gru {{
  border-left: 4px solid {t["forest"]};
}}
.slip-header-row {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-bottom: 0.5rem;
  margin-bottom: 0.65rem;
  border-bottom: 1px dashed {t["sand_deep"]};
}}
.slip-edition {{
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: {t["gold"]};
}}
.model-badge {{
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  border-radius: 999px;
  padding: 0.2rem 0.68rem;
}}
.model-badge-lstm {{
  background: {t["ox_soft_bg"]};
  color: {t["ox"]};
  border: 1px solid {t["ox_border"]};
}}
.model-badge-gru {{
  background: {t["forest_soft_bg"]};
  color: {t["forest"]};
  border: 1px solid {t["forest_border"]};
}}
.generated-prose {{
  color: {t["ink"]};
  font-family: "Fraunces", Georgia, serif;
  font-size: 1.04rem;
  line-height: 1.74;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0.15rem 0 0.45rem 0;
  animation: {slip_anim};
}}
.generated-prose-seed {{
  color: {t["ox"]};
  font-weight: 600;
}}
.inline-meta {{
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace;
  font-size: 0.74rem;
  color: {t["ink_muted"]};
  font-variant-numeric: tabular-nums;
  padding-top: 0.45rem;
  border-top: 1px dashed {t["sand_deep"]};
  margin-top: 0.35rem;
}}
/* Single-line Horizontal Copy & Download Editorial Stamps */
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
  height: 2.25rem !important;
  min-height: 2.25rem !important;
  padding: 0.38rem 0.92rem !important;
  border-radius: 999px !important;
  border: 1px solid {t["sand_deep"]} !important;
  background: {t["paper"]} !important;
  color: {t["ink"]} !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.04em !important;
  line-height: 1.2 !important;
  white-space: nowrap !important;
  word-break: normal !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0.35rem !important;
  margin: 0 !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 2px 0 {t["sand_deep"]} !important;
  transition: border-color 0.16s ease, color 0.16s ease, transform 0.16s ease !important;
}}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button:hover,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button:hover,
[class*="st-key-chat_actions_"] [data-testid="stPopover"] button:hover {{
  border-color: {t["ox"]} !important;
  color: {t["ox"]} !important;
  transform: translateY(-1px);
}}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button *,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button *,
[class*="st-key-chat_actions_"] [data-testid="stPopover"] button * {{
  white-space: nowrap !important;
  word-break: normal !important;
}}
.compare-col-divider {{
  border-left: 1px dashed {t["sand_deep"]};
  padding-left: 1.15rem;
}}
/* Writing Desk Composer (Prompt & Chat) */
.st-key-prompt_composer,
.st-key-chat_composer {{
  max-width: 880px;
  margin: 0.9rem auto 1.25rem auto;
  background: {t["paper"]} !important;
  border: 1px solid {t["sand_deep"]} !important;
  border-radius: 14px !important;
  padding: 1rem 1.25rem 0.9rem 1.25rem !important;
  box-shadow: {t["card_shadow"]} !important;
  transition: border-color 0.22s ease, box-shadow 0.22s ease !important;
}}
.st-key-prompt_composer:focus-within,
.st-key-chat_composer:focus-within {{
  border-color: {t["ox"]} !important;
  box-shadow: {t["card_shadow_hover"]}, 0 0 0 2px {t["gold_line"]} !important;
}}
.st-key-prompt_composer textarea,
.st-key-chat_composer textarea,
textarea,
input[type="text"],
input[type="number"] {{
  background: {t["input_bg"]} !important;
  color: {t["ink"]} !important;
  border-color: {t["sand_deep"]} !important;
  border-radius: 10px !important;
}}
[data-testid="stTextAreaRootElement"],
[data-testid="stTextInputRootElement"],
[data-baseweb="textarea"],
[data-baseweb="input"],
[data-baseweb="base-input"] {{
  background: {t["input_bg"]} !important;
  background-color: {t["input_bg"]} !important;
  color: {t["ink"]} !important;
  border-color: {t["sand_deep"]} !important;
  border-radius: 10px !important;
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
  color: {t["ink"]} !important;
  font-family: "Fraunces", Georgia, serif !important;
  font-size: 1.02rem !important;
  line-height: 1.6 !important;
}}
.st-key-prompt_composer textarea::placeholder,
.st-key-chat_composer textarea::placeholder,
textarea::placeholder,
input::placeholder {{
  color: {t["ink_muted"]} !important;
  font-style: italic;
}}
.st-key-prompt_composer textarea:focus,
.st-key-chat_composer textarea:focus {{
  outline: none !important;
  box-shadow: none !important;
}}
/* Primary Oxblood Seal Action & Archival Paper Secondary Buttons */
[data-testid="stMain"] button[kind="primary"],
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {{
  background: {t["ox"]} !important;
  color: #FCF8EF !important;
  border-radius: 999px !important;
  border: 1px solid {t["ox_deep"]} !important;
  font-weight: 600 !important;
  letter-spacing: 0.04em !important;
  white-space: nowrap !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22), 0 3px 0 {t["ox_deep"]} !important;
  transition: transform 0.16s ease, background 0.16s ease !important;
}}
[data-testid="stMain"] button[kind="primary"] *,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] * {{
  color: #FCF8EF !important;
}}
[data-testid="stMain"] button[kind="primary"]:hover:not(:disabled),
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {{
  background: {t["ox_deep"]} !important;
  transform: translateY(-1px);
}}
[data-testid="stMain"] button[kind="primary"]:disabled,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:disabled {{
  background: {t["sand"]} !important;
  color: {t["ink_muted"]} !important;
  border-color: {t["sand_deep"]} !important;
  box-shadow: none !important;
}}
[data-testid="stMain"] button[kind="primary"]:disabled *,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:disabled * {{
  color: {t["ink_muted"]} !important;
}}
[data-testid="stMain"] button[kind="secondary"],
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
[data-testid="stMain"] [data-testid="stPopover"] button,
[data-testid="stMain"] [data-testid="stDownloadButton"] button {{
  background: {t["paper"]} !important;
  color: {t["ink"]} !important;
  border: 1px solid {t["sand_deep"]} !important;
  border-radius: 999px !important;
  font-weight: 500 !important;
  white-space: nowrap !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 2px 0 {t["sand_deep"]} !important;
  transition: border-color 0.16s ease, color 0.16s ease, transform 0.16s ease !important;
}}
[data-testid="stMain"] button[kind="secondary"]:hover:not(:disabled),
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
[data-testid="stMain"] [data-testid="stPopover"] button:hover:not(:disabled),
[data-testid="stMain"] [data-testid="stDownloadButton"] button:hover:not(:disabled) {{
  border-color: {t["ox"]} !important;
  color: {t["ox"]} !important;
  transform: translateY(-1px);
}}
[data-testid="stMain"] button[kind="secondary"]:disabled,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:disabled {{
  background: {t["sand"]} !important;
  color: {t["ink_muted"]} !important;
  border-color: {t["sand_deep"]} !important;
  box-shadow: none !important;
  opacity: 0.65;
}}
/* Keep Top Nav Flat (Override generic stBaseButton on nav_btn) */
.st-key-ed_top_nav [class*="st-key-nav_btn_"] button {{
  background: transparent !important;
  box-shadow: none !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
}}
[data-testid="stMain"] .st-key-ed_top_nav [class*="st-key-nav_btn_"] button * {{
  color: {t["ink_soft"]} !important;
}}
[data-testid="stMain"] .st-key-ed_top_nav [class*="st-key-nav_btn_"] button:hover * {{
  color: {t["ox"]} !important;
}}
.st-key-ed_top_nav [class*="st-key-nav_btn_"] button[kind="primary"],
.st-key-ed_top_nav [class*="st-key-nav_btn_"] button[data-testid="stBaseButton-primary"] {{
  color: {t["ox"]} !important;
  border-bottom: 2px solid {t["ox"]} !important;
}}
[data-testid="stMain"] .st-key-ed_top_nav [class*="st-key-nav_btn_"] button[kind="primary"] *,
[data-testid="stMain"] .st-key-ed_top_nav [class*="st-key-nav_btn_"] button[data-testid="stBaseButton-primary"] * {{
  color: {t["ox"]} !important;
}}
[data-testid="stNumberInput"] button {{
  background: {t["sand"]} !important;
  color: {t["ink"]} !important;
  border-color: {t["sand_deep"]} !important;
}}
/* Segmented Editorial Radio Controls */
.st-key-model_mode [role="radiogroup"],
.st-key-eval_scope_selector [role="radiogroup"],
.st-key-chat_model_select [role="radiogroup"],
.st-key-ui_theme_toggle [role="radiogroup"] {{
  background: {t["sand"]};
  border: 1px solid {t["sand_deep"]};
  border-radius: 999px;
  padding: 3px 6px;
  gap: 4px;
}}
.st-key-model_mode [role="radiogroup"] label,
.st-key-eval_scope_selector [role="radiogroup"] label,
.st-key-chat_model_select [role="radiogroup"] label,
.st-key-ui_theme_toggle [role="radiogroup"] label {{
  border-radius: 999px;
  padding: 0.22rem 0.68rem;
  margin: 0 !important;
  accent-color: {t["ox"]};
  transition: background 0.16s ease, color 0.16s ease;
}}
.st-key-model_mode [role="radiogroup"] label:has(input:checked),
.st-key-eval_scope_selector [role="radiogroup"] label:has(input:checked),
.st-key-chat_model_select [role="radiogroup"] label:has(input:checked),
.st-key-ui_theme_toggle [role="radiogroup"] label:has(input:checked) {{
  background: {t["paper"]};
  border: 1px solid {t["ox_border"]};
  box-shadow: 0 1px 3px rgba(43, 27, 20, 0.12);
  font-weight: 600;
  color: {t["ox"]} !important;
}}
/* Containers, Expanders, Select, Tags, Popovers & Tables */
[data-testid="stVerticalBlockBorderWrapper"] > div:has(> [data-testid="stVerticalBlock"]) {{
  border-color: {t["sand_deep"]} !important;
  background: {t["paper"]} !important;
}}
[data-testid="stExpander"],
[data-testid="stExpander"] details {{
  background: {t["paper"]} !important;
  background-color: {t["paper"]} !important;
  border: 1px solid {t["sand_deep"]} !important;
  border-radius: 10px !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
}}
[data-testid="stExpander"] details > summary,
[data-testid="stExpander"] details > summary:hover,
[data-testid="stExpander"] details > summary:focus,
[data-testid="stExpanderDetails"] {{
  background: {t["paper"]} !important;
  background-color: {t["paper"]} !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {{
  color: {t["ink"]} !important;
  fill: currentColor !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
}}
[data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"] {{
  background: {t["input_bg"]} !important;
  border-color: {t["sand_deep"]} !important;
  color: {t["ink"]} !important;
  border-radius: 10px !important;
}}
[data-baseweb="select"] span,
[data-baseweb="select"] svg {{
  color: {t["ink"]} !important;
}}
[data-baseweb="tag"] {{
  background-color: {t["ox_soft_bg"]} !important;
  border: 1px solid {t["ox_border"]} !important;
  border-radius: 999px !important;
}}
[data-baseweb="tag"] span,
[data-baseweb="tag"] svg {{
  color: {t["ox"]} !important;
}}
[data-baseweb="popover"] > div {{
  background: {t["paper"]} !important;
  border: 1px solid {t["sand_deep"]} !important;
  color: {t["ink"]} !important;
  border-radius: 12px !important;
}}
[data-testid="stDataFrame"] {{
  border-radius: 10px !important;
  border: 1px solid {t["sand_deep"]} !important;
  overflow: hidden !important;
  background: {t["paper"]} !important;
}}
[data-baseweb="tab-list"] {{
  gap: 0.5rem;
  border-bottom: 1px solid {t["sand_deep"]} !important;
}}
[data-baseweb="tab"] {{
  color: {t["ink_soft"]} !important;
  font-weight: 600 !important;
  font-size: 0.84rem !important;
  letter-spacing: 0.04em !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
  color: {t["ox"]} !important;
}}
[data-testid="stAlert"],
[data-testid="stAlert"] > div {{
  background: {t["paper"]} !important;
  background-color: {t["paper"]} !important;
  border: 1px solid {t["gold_line"]} !important;
  border-left: 3px solid {t["gold"]} !important;
  border-radius: 10px !important;
  color: {t["ink"]} !important;
}}
[data-testid="stAlert"] * {{
  color: {t["ink"]} !important;
}}
[data-testid="stVegaLiteChart"],
[data-testid="stVegaLiteChart"] > div,
[data-testid="stVegaLiteChart"] svg {{
  overflow: visible !important;
}}
[data-testid="stVegaLiteChart"] {{
  padding-top: 0.45rem !important;
}}
/* Editorial Headings, Numbered Section Indicators & Archival KPIs */
.ed-section-header-band {{
  text-align: center;
  max-width: 820px;
  margin: 0.4rem auto 1.35rem auto;
  padding: 1.1rem 1rem 0.65rem 1rem;
  border-bottom: 1px solid {t["gold_line"]};
}}
.ed-section-eyebrow {{
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: {t["gold"]};
  margin-bottom: 0.45rem;
}}
[data-testid="stMarkdownContainer"] h1.page-heading,
h1.page-heading,
.page-heading {{
  font-family: "Fraunces", Georgia, serif !important;
  font-weight: 500;
  font-size: clamp(1.85rem, 3.4vw, 2.55rem);
  letter-spacing: -0.02em;
  color: {t["ink"]};
  margin: 0 0 0.35rem 0;
  line-height: 1.1;
  font-variation-settings: "opsz" 144;
}}
.page-heading em {{
  font-style: italic;
  font-weight: 300;
  color: {t["ox"]};
}}
.page-subtitle {{
  font-family: "Fraunces", Georgia, serif;
  font-weight: 300;
  font-size: 1rem;
  color: {t["ink_soft"]};
  max-width: 56ch;
  margin: 0 auto;
  line-height: 1.55;
}}
.section-heading {{
  font-family: "Fraunces", Georgia, serif;
  font-weight: 500;
  font-size: 1.28rem;
  color: {t["ink"]};
  margin: 1.45rem 0 0.7rem 0;
  padding-bottom: 0.35rem;
  border-bottom: 1px solid {t["sand_deep"]};
  display: flex;
  align-items: baseline;
  gap: 0.6rem;
}}
.section-index {{
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-size: 0.95rem;
  color: {t["ox"]};
  flex-shrink: 0;
  white-space: nowrap;
}}
.mono-tabular {{
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}}
.kpi-card {{
  background: {t["paper"]};
  border: 1px solid {t["sand_deep"]};
  border-radius: 10px;
  box-shadow: {t["card_shadow"]};
  padding: 0.88rem 0.95rem;
  height: 100%;
  transition: transform 0.2s ease, border-color 0.2s ease;
}}
.kpi-card:hover {{
  transform: translateY(-2px);
  border-color: {t["gold"]};
}}
.kpi-label {{
  font-size: 0.68rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.14em;
  color: {t["gold"]};
  padding-bottom: 0.35rem;
  border-bottom: 1px dashed {t["sand_deep"]};
  margin-bottom: 0.45rem;
}}
.kpi-values {{
  font-family: "JetBrains Mono", ui-monospace, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.76rem;
  line-height: 1.65;
  color: {t["ink"]};
  white-space: nowrap;
}}
.scope-callout {{
  background: {t["paper"]};
  border: 1px solid {t["sand_deep"]};
  border-radius: 10px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 8px 18px -16px rgba(43, 27, 20, 0.35);
  padding: 0.95rem 1.1rem;
  font-size: 0.9rem;
  line-height: 1.6;
  color: {t["ink"]};
  margin: 0.45rem 0 0.9rem 0;
}}
.pipeline-step {{
  background: {t["paper"]};
  border: 1px solid {t["sand_deep"]};
  border-radius: 8px;
  box-shadow: {t["card_shadow"]};
  padding: 0.72rem 0.65rem;
  text-align: center;
  font-size: 0.8rem;
  font-weight: 600;
  color: {t["ink"]};
}}
.tech-pill {{
  display: inline-block;
  background: {t["paper"]};
  border: 1px solid {t["sand_deep"]};
  color: {t["ink_soft"]};
  border-radius: 999px;
  padding: 0.2rem 0.72rem;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  margin: 0 0.36rem 0.42rem 0;
}}
.st-key-welcome_overview_panel {{
  max-width: 880px;
  margin: 0 auto 1rem auto;
}}
/* Closing Espresso Footer Colophon Band */
.ed-footer-band {{
  background: {t["footer_bg"]};
  color: {t["footer_text"]};
  margin: 2.2rem -2.25rem -2.4rem -2.25rem;
  padding: 2rem 2.25rem 1.85rem 2.25rem;
  border-top: 1px solid {t["gold_line"]};
  text-align: center;
}}
.ed-footer-title {{
  font-family: "Fraunces", Georgia, serif;
  font-style: italic;
  font-weight: 300;
  font-size: clamp(1.45rem, 3vw, 2.2rem);
  color: {t["footer_text"]};
  margin-bottom: 0.3rem;
}}
.ed-footer-sig {{
  font-family: "Pinyon Script", cursive;
  font-size: 2rem;
  color: {t["gold_lt"]};
  margin: 0.25rem 0 0.65rem 0;
}}
.ed-footer-rule {{
  width: 140px;
  height: 1px;
  background: {t["gold_line"]};
  margin: 0.65rem auto;
}}
.ed-footer-meta {{
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: {t["footer_muted"]};
}}
/* Responsive Breakpoints (Laptop, Tablet, Mobile) */
@media (max-width: 900px) {{
 [data-testid="stMain"] .block-container {{
  margin: 0.35rem auto 1rem auto;
  padding: 1.05rem 1rem 1.6rem 1rem;
 }}
 .ed-marquee {{
  margin-left: -1rem;
  margin-right: -1rem;
 }}
 .ed-footer-band {{
  margin: 1.8rem -1rem -1.6rem -1rem;
  padding: 1.6rem 1rem 1.4rem 1rem;
 }}
 .model-cards-grid {{
  grid-template-columns: repeat(2, minmax(0, 1fr));
 }}
 .compare-col-divider {{
  border-left: none;
  border-top: 1px dashed {t["sand_deep"]};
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
  border-radius: 14px;
 }}
}}
@media (max-width: 560px) {{
 .model-cards-grid {{
  grid-template-columns: 1fr;
 }}
 .ed-masthead-bar {{
  flex-direction: column;
  gap: 4px;
 }}
 .hero-centerpiece {{
  gap: 10px;
 }}
 .user-prompt-bubble {{
  max-width: 94%;
 }}
}}
@media (prefers-reduced-motion: reduce) {{
 .ed-marquee-track,
 .ed-seal-spin,
 .ed-scroll-line,
 .ed-gold-foil,
 .output-slip-card {{
  animation: none !important;
  transition: none !important;
 }}
}}
</style>""".strip()


def inject_editorial_theme(theme: str | None = None, reduced_motion: bool = False) -> None:
    """Inject Google Fonts and the single scoped editorial <style> block."""
    st.markdown(FONT_LINKS_HTML, unsafe_allow_html=True)
    st.markdown(build_editorial_css(theme=theme, reduced_motion=reduced_motion), unsafe_allow_html=True)


# Compatibility aliases for any external imports.
build_liquid_glass_css = build_editorial_css
inject_liquid_glass_theme = inject_editorial_theme


def style_altair_chart(chart: alt.Chart, theme: str | None = None) -> alt.Chart:
    """Apply reference stationery warm ink & forest/oxblood styling to Altair charts."""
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
            titleColor=t["ink"],
            labelFont="Instrument Sans, sans-serif",
            titleFont="Instrument Sans, sans-serif",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            orient="bottom",
            labelColor=t["chart_label"],
            titleColor=t["ink"],
            labelFont="Instrument Sans, sans-serif",
            titleFont="Instrument Sans, sans-serif",
            labelFontSize=11,
        )
        .configure_title(
            font="Fraunces, Georgia, serif",
            fontSize=14,
            fontWeight=500,
            color=t["chart_title"],
            anchor="start",
        )
    )


def render_editorial_marquee() -> None:
    """Render full-width oxblood horizontal scrolling ticker adapted to the 4 trained models."""
    items = [
        ("LSTM 1.0", "148,289 Params · 65 Chars"),
        ("GRU 1.0", "115,777 Params · 65 Chars"),
        ("LSTM 2.0", "156,256 Params · 160 Ctx"),
        ("GRU 2.0", "123,744 Params · 160 Ctx"),
        ("Autoregressive", "Zero Transformers · Pure Character RNNs"),
    ]
    row_html = "".join(f"<span>{title} <b>✦</b> {sub} <b>✦</b></span>" for title, sub in items)
    st.markdown(
        '<div class="ed-marquee" aria-hidden="true">'
        f'<div class="ed-marquee-track">{row_html}{row_html}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_editorial_page_header(
    title: str,
    subtitle: str,
    eyebrow: str = "",
    emphasis_word: str | None = None,
) -> None:
    """Render a centered Fraunces editorial page heading with italic crimson emphasis."""
    safe_title = _safe_heading_text(title)
    if emphasis_word and emphasis_word in safe_title:
        safe_title = safe_title.replace(emphasis_word, f"<em>{emphasis_word}</em>", 1)
    eyebrow_html = (
        f'<div class="ed-section-eyebrow">{_safe_heading_text(eyebrow)}</div>'
        if eyebrow
        else ""
    )
    st.markdown(
        '<div class="ed-section-header-band">'
        f"{eyebrow_html}"
        f'<h1 class="page-heading">{safe_title}</h1>'
        f'<p class="page-subtitle">{subtitle}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, index_label: str = "I.", level: int = 2) -> None:
    """Render a numbered editorial section heading separated by an archival ledger rule."""
    tag = "h3" if level == 3 else "h2"
    st.markdown(
        f'<{tag} class="section-heading">'
        f'<span class="section-index">{_safe_heading_text(index_label)}</span>'
        f"<span>{_safe_heading_text(title)}</span>"
        f"</{tag}>",
        unsafe_allow_html=True,
    )


def render_model_cards_grid(
    model_specs: dict[str, Any],
    active_versions: list[str] | None = None,
) -> None:
    """Render numbered cardstock leaves (01..04) contrasting LSTM (oxblood) and GRU (forest)."""
    active_set = set(active_versions or [])
    cards_html: list[str] = ['<div class="model-cards-grid">']
    for idx, (_ver_key, spec) in enumerate(model_specs.items(), start=1):
        is_active = spec.version_label in active_set
        is_lstm = spec.architecture == "LSTM"
        active_cls = ("is-active-lstm" if is_lstm else "is-active-gru") if is_active else ""
        head_cls = "model-leaf-head-lstm" if is_lstm else "model-leaf-head-gru"
        domain = "Shakespeare" if spec.generation == "1.0" else "Multi-Domain"
        edition_tag = f"EDITION {spec.generation}"
        status_label = "ACTIVE" if is_active else f"V{spec.generation}"
        cards_html.append(
            f'<div class="model-spec-card {active_cls}">'
            f'<div class="model-leaf-head {head_cls}">'
            f"<span>{html.escape(spec.architecture)} ARCH</span>"
            f"<span>{html.escape(edition_tag)}</span>"
            "</div>"
            '<div class="model-leaf-body">'
            '<div class="model-leaf-num-row">'
            f'<span class="model-leaf-num">{idx:02d}</span>'
            f'<span class="model-leaf-status">{html.escape(status_label)}</span>'
            "</div>"
            f'<div class="model-card-name">{html.escape(spec.version_label)}</div>'
            f'<div class="model-card-arch">{html.escape(spec.architecture)}(128) · {html.escape(domain)}</div>'
            '<div class="model-card-meta">'
            f"{spec.vocab_size} chars · {spec.sequence_length} ctx<br>"
            f"{spec.parameter_count:,} params"
            "</div></div></div>"
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)


def render_editorial_footer() -> None:
    """Render closing deep-espresso letterpress colophon footer."""
    st.markdown(
        '<div class="ed-footer-band">'
        '<div class="ed-footer-title">SIC Neural Text Studio · <span class="ed-gold-foil">LSTM × GRU</span></div>'
        '<div class="ed-footer-sig">Crafted by Team D</div>'
        '<div class="ed-footer-rule"></div>'
        '<div class="ed-footer-meta">Samsung Innovation Campus · Character-Level Research Editions 1.0 &amp; 2.0</div>'
        "</div>",
        unsafe_allow_html=True,
    )
