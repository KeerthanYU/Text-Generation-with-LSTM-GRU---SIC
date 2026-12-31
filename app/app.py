"""SIC — Neural Text Studio: Google Gemini-inspired Streamlit UI for LSTM vs GRU."""

from __future__ import annotations

import html
from pathlib import Path
import random
import sys
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for path_entry in (str(APP_DIR), str(PROJECT_ROOT)):
    if path_entry in sys.path:
        sys.path.remove(path_entry)
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from app.ui_helpers import (  # noqa: E402
        DEFAULT_GEN_LENGTH,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REPETITION_PENALTY,
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        ENHANCED_SEQUENCE_LENGTH,
        MAX_GEN_LENGTH,
        MAX_RANDOM_SEED,
        MAX_REPETITION_PENALTY,
        MAX_TEMPERATURE,
        MAX_TOP_K,
        MIN_GEN_LENGTH,
        MIN_REPETITION_PENALTY,
        MIN_TEMPERATURE,
        MIN_TOP_K,
        SEQUENCE_LENGTH,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        VARIANT_ENHANCED,
        VARIANT_ORIGINAL,
        VOCAB_SIZE,
        GenerationResult,
        cached_load_enhanced_vocabularies,
        cached_load_evaluation_bundle,
        cached_load_model,
        cached_load_vocabularies,
        format_comparison_download_txt,
        format_generation_download_txt,
        generate_text_with_fallback,
        get_enhanced_preset_prompts,
        get_preset_prompts,
        validate_enhanced_prompt,
        validate_prompt,
    )
    from app.creative_mode import (  # noqa: E402
        ENHANCED_PARAM_COUNTS,
        render_generated_output_card,
        render_new_generation_workspace,
        run_generation_for_variant,
    )
    from app.chat_mode import render_conversational_ai_page  # noqa: E402
except ModuleNotFoundError:
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from ui_helpers import (  # type: ignore[no-redef] # noqa: E402
        DEFAULT_GEN_LENGTH,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REPETITION_PENALTY,
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        ENHANCED_SEQUENCE_LENGTH,
        MAX_GEN_LENGTH,
        MAX_RANDOM_SEED,
        MAX_REPETITION_PENALTY,
        MAX_TEMPERATURE,
        MAX_TOP_K,
        MIN_GEN_LENGTH,
        MIN_REPETITION_PENALTY,
        MIN_TEMPERATURE,
        MIN_TOP_K,
        SEQUENCE_LENGTH,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        VARIANT_ENHANCED,
        VARIANT_ORIGINAL,
        VOCAB_SIZE,
        GenerationResult,
        cached_load_enhanced_vocabularies,
        cached_load_evaluation_bundle,
        cached_load_model,
        cached_load_vocabularies,
        format_comparison_download_txt,
        format_generation_download_txt,
        generate_text_with_fallback,
        get_enhanced_preset_prompts,
        get_preset_prompts,
        validate_enhanced_prompt,
        validate_prompt,
    )
    from creative_mode import (  # type: ignore[no-redef] # noqa: E402
        ENHANCED_PARAM_COUNTS,
        render_generated_output_card,
        render_new_generation_workspace,
        run_generation_for_variant,
    )
    from chat_mode import render_conversational_ai_page  # type: ignore[no-redef] # noqa: E402


# ==========================================
# DESIGN TOKENS & NAVIGATION CONFIGURATION
# ==========================================

LSTM_COLOR = "#0B57D0"
LSTM_SOFT_BG = "#E8F0FE"
LSTM_DARK_TEXT = "#0842A0"

GRU_COLOR = "#0F766E"
GRU_SOFT_BG = "#E6F4F1"
GRU_DARK_TEXT = "#0D5D56"

NAV_ITEMS: list[tuple[str, str]] = [
    ("New Generation", ":material/edit_square:"),
    ("Model Comparison", ":material/compare_arrows:"),
    ("Evaluation & Analytics", ":material/analytics:"),
    ("About Project", ":material/info:"),
    ("Conversational AI", ":material/chat:"),
]

MODEL_PARAM_COUNTS: dict[str, int] = {
    "LSTM": 148289,
    "GRU": 115777,
}

# Exact mapping of all 11 existing result PNGs to Evaluation & Analytics tabs.
GRAPH_TAB_MAPPING: dict[str, list[str]] = {
    "Training & Convergence": [
        "training_loss_comparison.png",
        "validation_loss_comparison.png",
        "train_val_loss_curves.png",
        "train_val_accuracy_curves.png",
    ],
    "Model Comparison": [
        "test_loss_comparison.png",
        "test_accuracy_comparison.png",
        "perplexity_comparison.png",
        "parameter_comparison.png",
        "model_file_size_comparison.png",
    ],
    "Diversity & Sampling": [
        "generation_diversity_comparison.png",
    ],
    "Diagnostics & All Graphs": [
        "inference_time_comparison.png",
    ],
}


st.set_page_config(
    page_title="SIC — Neural Text Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# SCOPED GEMINI-INSPIRED CSS
# ==========================================

def _inject_gemini_css() -> None:
    """Apply calm, Gemini-inspired light-mode styling with safe system fallbacks."""
    st.markdown(
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">',
        unsafe_allow_html=True,
    )
    raw_css = """
<style>
html, body, .stApp {
  background-color: #FFFFFF;
  color: #1F1F1F;
  font-family: "Inter", "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
[data-testid="stAppViewContainer"] > .main .block-container {
  max-width: 960px;
  padding-top: 1.5rem;
  padding-bottom: 2.5rem;
}
.narrow-column {
  max-width: 760px;
  margin: 0 auto;
}
@media (max-width: 900px) {
  [data-testid="stAppViewContainer"] > .main .block-container {
   padding-left: 1rem;
   padding-right: 1rem;
   padding-top: 1rem;
  }
}
/* Minimal ice-mist sidebar */
section[data-testid="stSidebar"] {
  background-color: #F0F4F9 !important;
  border-right: none !important;
  min-width: 245px;
  max-width: 268px;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1.15rem;
  padding-left: 0.85rem;
  padding-right: 0.85rem;
}
section[data-testid="stSidebar"] hr {
  border-color: #DDE3EA;
  margin: 0.85rem 0;
}
.sb-brand-primary {
  font-size: 1.08rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: #1F1F1F;
  line-height: 1.2;
}
.sb-brand-sub {
  font-size: 0.80rem;
  font-weight: 500;
  color: #444746;
  margin-top: 0.15rem;
  margin-bottom: 0.9rem;
}
.sb-section-title {
  font-size: 0.69rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #5F6368;
  margin: 0.35rem 0 0.45rem 0;
}
/* Sidebar buttons & active state */
.st-key-new_gen_btn button {
  background-color: #E4EAF2 !important;
  color: #1F1F1F !important;
  border: 1px solid #DDE3EA !important;
  border-radius: 999px !important;
  font-weight: 500 !important;
  padding: 0.5rem 0.9rem !important;
  justify-content: flex-start !important;
  transition: background-color 0.15s ease !important;
}
.st-key-new_gen_btn button:hover {
  background-color: #D8E1EE !important;
}
section[data-testid="stSidebar"] [class*="st-key-nav_btn_"] button {
  background-color: transparent !important;
  color: #444746 !important;
  border: none !important;
  border-radius: 999px !important;
  justify-content: flex-start !important;
  font-weight: 400 !important;
  padding: 0.42rem 0.8rem !important;
  margin-bottom: 0.1rem !important;
  transition: background-color 0.15s ease !important;
}
section[data-testid="stSidebar"] [class*="st-key-nav_btn_"] button:hover {
  background-color: #E4EAF2 !important;
  color: #1F1F1F !important;
}
section[data-testid="stSidebar"] [class*="st-key-nav_btn_"] button[kind="primary"] {
  background-color: #D3E3FD !important;
  color: #0842A0 !important;
  font-weight: 600 !important;
}
section[data-testid="stSidebar"] [class*="st-key-hist_btn_"] button {
  background-color: transparent !important;
  color: #444746 !important;
  border: none !important;
  border-radius: 8px !important;
  justify-content: flex-start !important;
  font-size: 0.82rem !important;
  padding: 0.32rem 0.5rem !important;
  text-align: left !important;
}
section[data-testid="stSidebar"] [class*="st-key-hist_btn_"] button:hover {
  background-color: #E4EAF2 !important;
  color: #1F1F1F !important;
}
.st-key-clear_history_btn button {
  background-color: transparent !important;
  color: #5F6368 !important;
  border: 1px solid #DDE3EA !important;
  border-radius: 8px !important;
  font-size: 0.80rem !important;
  padding: 0.35rem 0.65rem !important;
}
.st-key-clear_history_btn button:hover {
  background-color: #E4EAF2 !important;
  color: #1F1F1F !important;
}
.sb-status-row {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.79rem;
  color: #444746;
  margin-top: 0.55rem;
}
.sb-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background-color: #1E8E3E;
  display: inline-block;
  flex-shrink: 0;
}
.sb-footer-note {
  font-size: 0.75rem;
  color: #5F6368;
  margin-top: 0.35rem;
  line-height: 1.45;
}
.sb-hist-dot-lstm {
  color: #0B57D0;
  font-weight: 700;
  font-size: 0.78rem;
}
.sb-hist-dot-gru {
  color: #0F766E;
  font-weight: 700;
  font-size: 0.78rem;
}
/* Welcome empty state */
.welcome-wrap {
  max-width: 760px;
  margin: 0 auto;
  text-align: center;
  padding: 4.5rem 1rem 2rem 1rem;
}
.welcome-title {
  font-size: 2rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: #1F1F1F;
  margin: 0 0 0.5rem 0;
  line-height: 1.2;
}
.welcome-subtitle {
  font-size: 0.98rem;
  color: #444746;
  margin: 0 auto;
  max-width: 560px;
  line-height: 1.6;
}
/* Starter prompt chips */
.st-key-starter_chips {
  max-width: 760px;
  margin: 0 auto 1.5rem auto;
}
.st-key-starter_chips button {
  background-color: #F0F4F9 !important;
  color: #1F1F1F !important;
  border: 1px solid #DDE3EA !important;
  border-radius: 16px !important;
  padding: 0.75rem 1rem !important;
  font-size: 0.86rem !important;
  min-height: 3.9rem !important;
  text-align: left !important;
  transition: background-color 0.15s ease, border-color 0.15s ease !important;
}
.st-key-starter_chips button:hover {
  background-color: #E4EAF2 !important;
  border-color: #CBD5E1 !important;
}
/* Conversation column & message layout */
.st-key-conversation_thread {
  max-width: 760px;
  margin: 0 auto;
}
.user-prompt-row {
  display: flex;
  justify-content: flex-end;
  margin: 0.75rem 0 0.9rem 0;
}
.user-prompt-bubble {
  background-color: #F0F4F9;
  color: #1F1F1F;
  border-radius: 18px;
  padding: 0.8rem 1.1rem;
  max-width: 82%;
  font-size: 0.96rem;
  line-height: 1.55;
  white-space: pre-wrap;
  word-break: break-word;
}
.user-prompt-meta {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 0.74rem;
  color: #5F6368;
  margin-top: 0.35rem;
  font-variant-numeric: tabular-nums;
}
/* Borderless AI generated response on white workspace */
.model-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.75rem;
  font-weight: 600;
  border-radius: 8px;
  padding: 0.2rem 0.6rem;
  margin-bottom: 0.55rem;
  letter-spacing: 0.01em;
}
.model-badge-lstm {
  background-color: #E8F0FE;
  color: #0842A0;
}
.model-badge-gru {
  background-color: #E6F4F1;
  color: #0D5D56;
}
.generated-prose {
  color: #1F1F1F;
  font-size: 1rem;
  line-height: 1.68;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0.15rem 0 0.65rem 0;
}
.generated-prose-seed {
  color: #444746;
  font-weight: 500;
}
.inline-meta {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 0.78rem;
  color: #5F6368;
  font-variant-numeric: tabular-nums;
  margin-bottom: 0.55rem;
}
[class*="st-key-output_actions_"] {
  margin-top: 0.15rem;
  margin-bottom: 0.35rem;
}
[class*="st-key-output_actions_"] [data-testid="stElementContainer"],
[class*="st-key-output_actions_"] [data-testid="stPopover"],
[class*="st-key-output_actions_"] [data-testid="stPopover"] > div,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] {
  width: auto !important;
  flex: 0 0 auto !important;
  max-width: 100% !important;
}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button {
  width: auto !important;
  min-width: max-content !important;
  height: 2.35rem !important;
  min-height: 2.35rem !important;
  padding: 0.42rem 0.95rem !important;
  border-radius: 999px !important;
  border: 1px solid #DDE3EA !important;
  background-color: #FFFFFF !important;
  color: #1F1F1F !important;
  font-size: 0.86rem !important;
  font-weight: 500 !important;
  line-height: 1.2 !important;
  white-space: nowrap !important;
  word-break: normal !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0.35rem !important;
  margin: 0 !important;
  transition: background-color 0.15s ease, border-color 0.15s ease !important;
}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button:hover,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button:hover {
  background-color: #F0F4F9 !important;
  border-color: #CBD5E1 !important;
  color: #1F1F1F !important;
}
[class*="st-key-output_actions_"] [data-testid="stPopover"] button *,
[class*="st-key-output_actions_"] [data-testid="stDownloadButton"] button * {
  white-space: nowrap !important;
  word-break: normal !important;
}
.compare-col-divider {
  border-left: 1px solid #DDE3EA;
  padding-left: 1.15rem;
}
@media (max-width: 900px) {
  .compare-col-divider {
   border-left: none;
   border-top: 1px solid #DDE3EA;
   padding-left: 0;
   padding-top: 1rem;
   margin-top: 0.5rem;
  }
  .st-key-model_mode [role="radiogroup"] {
   flex-wrap: wrap;
   border-radius: 16px;
  }
}
/* Floating Gemini-style rounded prompt composer */
.st-key-prompt_composer {
  max-width: 760px;
  margin: 1.5rem auto 0 auto;
  background-color: #FFFFFF !important;
  border: 1px solid #DDE3EA !important;
  border-radius: 24px !important;
  padding: 0.9rem 1.1rem 0.8rem 1.1rem !important;
  box-shadow: 0 2px 16px rgba(15, 23, 42, 0.05) !important;
}
.st-key-prompt_composer textarea {
  background-color: #FFFFFF !important;
  border: none !important;
  box-shadow: none !important;
  color: #1F1F1F !important;
  font-size: 0.98rem !important;
  line-height: 1.55 !important;
  padding-left: 0.2rem !important;
}
.st-key-prompt_composer textarea:focus {
  outline: none !important;
  box-shadow: none !important;
}
.st-key-prompt_composer button[kind="primary"] {
  background-color: #0B57D0 !important;
  color: #FFFFFF !important;
  border-radius: 999px !important;
  border: none !important;
  font-weight: 500 !important;
}
.st-key-prompt_composer button[kind="primary"]:hover:not(:disabled) {
  background-color: #0842A0 !important;
}
.st-key-prompt_composer button[kind="primary"]:disabled {
  background-color: #E4EAF2 !important;
  color: #5F6368 !important;
}
.st-key-model_mode [role="radiogroup"] {
  background-color: #F0F4F9;
  border: 1px solid #DDE3EA;
  border-radius: 999px;
  padding: 3px 6px;
  gap: 2px;
}
.st-key-model_mode [role="radiogroup"] label {
  border-radius: 999px;
  padding: 0.2rem 0.55rem;
  margin: 0 !important;
  accent-color: #0B57D0;
  transition: background-color 0.15s ease;
}
.st-key-model_mode [role="radiogroup"] label:has(input:checked) {
  background-color: #FFFFFF;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
  font-weight: 600;
  color: #0B57D0;
}
/* Page headings & tabular numerical typography */
.page-heading {
  font-size: 1.625rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: #1F1F1F;
  margin: 0 0 0.25rem 0;
}
.page-subtitle {
  font-size: 0.94rem;
  color: #444746;
  margin: 0 0 1.25rem 0;
  line-height: 1.5;
}
.section-heading {
  font-size: 1.125rem;
  font-weight: 600;
  color: #1F1F1F;
  margin: 1.5rem 0 0.65rem 0;
}
.mono-tabular {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
.kpi-card {
  background-color: #F8FAFC;
  border: 1px solid #DDE3EA;
  border-radius: 12px;
  padding: 0.85rem 0.95rem;
  height: 100%;
}
.kpi-label {
  font-size: 0.76rem;
  font-weight: 500;
  color: #5F6368;
  margin-bottom: 0.35rem;
}
.kpi-values {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-size: 0.88rem;
  line-height: 1.55;
  color: #1F1F1F;
}
.validation-warn-box {
  background-color: #FEF7E0;
  border: 1px solid #FDE293;
  color: #B06000;
  border-radius: 12px;
  padding: 0.6rem 0.85rem;
  font-size: 0.86rem;
  line-height: 1.45;
  margin: 0.35rem 0;
}
.pipeline-step {
  background-color: #F0F4F9;
  border: 1px solid #DDE3EA;
  border-radius: 12px;
  padding: 0.65rem 0.75rem;
  text-align: center;
  font-size: 0.84rem;
  font-weight: 500;
  color: #1F1F1F;
}
.tech-pill {
  display: inline-block;
  background-color: #F0F4F9;
  border: 1px solid #DDE3EA;
  color: #444746;
  border-radius: 999px;
  padding: 0.2rem 0.65rem;
  font-size: 0.76rem;
  font-weight: 500;
  margin: 0 0.35rem 0.35rem 0;
}
</style>
""".strip()
    st.markdown(raw_css, unsafe_allow_html=True)


# ==========================================
# SESSION STATE HELPERS
# ==========================================

def _init_session_state(presets: dict[str, str]) -> None:
    """Initialize application state cleanly while preserving existing keys."""
    default_prompt = next(iter(presets.values()), "To be, or not to be")

    defaults: dict[str, Any] = {
        "nav_page": "New Generation",
        "prompt_text": default_prompt,
        "compare_prompt_text": default_prompt,
        "chat_history": [],
        "last_generation": None,
        "last_comparison": None,
        "active_turn_index": None,
        "model_mode": "LSTM",
        "model_mode_last": "LSTM",
        "gen_variant_select": VARIANT_ORIGINAL,
        "compare_variant_radio": VARIANT_ORIGINAL,
        "gen_length_slider": DEFAULT_GEN_LENGTH,
        "temperature_slider": DEFAULT_TEMPERATURE,
        "top_k_slider": DEFAULT_TOP_K,
        "rep_penalty_slider": DEFAULT_REPETITION_PENALTY,
        "stop_sentence_checkbox": False,
        "use_seed_checkbox": True,
        "seed_input": DEFAULT_RANDOM_SEED,
        "loaded_models": set(),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _start_new_generation() -> None:
    """Start a fresh generation workspace while keeping models and settings intact."""
    st.session_state["active_turn_index"] = None
    st.session_state["last_generation"] = None
    st.session_state["chat_history"] = []
    st.session_state["nav_page"] = "New Generation"


def _clear_history() -> None:
    """Clear conversation history without disturbing loaded models or settings."""
    st.session_state["chat_history"] = []
    st.session_state["last_generation"] = None
    st.session_state["active_turn_index"] = None


def _restore_history_turn(turn_index: int) -> None:
    """Restore a previous generation run and its associated settings."""
    history: list[dict[str, Any]] = st.session_state.get("chat_history", [])
    if not (0 <= turn_index < len(history)):
        return
    turn = history[turn_index]
    st.session_state["nav_page"] = "New Generation"
    st.session_state["active_turn_index"] = turn_index
    st.session_state["last_generation"] = turn
    st.session_state["prompt_text"] = turn["prompt"]
    st.session_state["model_mode"] = turn["mode"]
    st.session_state["model_mode_last"] = turn["mode"]
    st.session_state["gen_variant_select"] = turn.get("variant", VARIANT_ORIGINAL)
    if turn.get("variant") == VARIANT_ENHANCED:
        st.session_state["top_k_slider"] = int(turn.get("top_k", DEFAULT_TOP_K))
        st.session_state["rep_penalty_slider"] = float(turn.get("repetition_penalty", DEFAULT_REPETITION_PENALTY))
    st.session_state["gen_length_slider"] = int(turn["num_chars"])
    st.session_state["temperature_slider"] = float(turn["temperature"])
    if turn["random_seed"] is not None:
        st.session_state["use_seed_checkbox"] = True
        st.session_state["seed_input"] = int(turn["random_seed"])
    else:
        st.session_state["use_seed_checkbox"] = False


def _apply_starter_prompt(prompt_key: str, prompt_value: str) -> None:
    """Populate a prompt text area from a starter suggestion chip."""
    st.session_state[prompt_key] = prompt_value


def _randomize_seed(seed_key: str, toggle_key: str) -> None:
    """Generate a new valid random seed and enable deterministic seed mode."""
    st.session_state[toggle_key] = True
    st.session_state[seed_key] = random.randint(1, 99999)


def _navigate_to(page_name: str) -> None:
    """Switch active workspace page without reloading cached models."""
    st.session_state["nav_page"] = page_name


# ==========================================
# GLOBAL SIDEBAR SHELL
# ==========================================

def _short_prompt_label(prompt_text: str, max_len: int = 26) -> str:
    """Create a compact single-line label for sidebar history items."""
    single_line = " ".join(prompt_text.split())
    if len(single_line) <= max_len:
        return single_line
    return single_line[: max_len - 1].rstrip() + "…"


def _history_model_prefix(mode: str) -> str:
    """Return a concise monochrome/accented text marker for sidebar history."""
    if mode == "LSTM":
        return "LSTM"
    if mode == "GRU":
        return "GRU"
    return "BOTH"


def _render_sidebar() -> str:
    """Render the Gemini-inspired #F0F4F9 navigation sidebar."""
    active_page = str(st.session_state.get("nav_page", "New Generation"))

    with st.sidebar:
        st.markdown('<div class="sb-brand-primary">SIC</div>', unsafe_allow_html=True)
        st.markdown('<div class="sb-brand-sub">Neural Text Studio</div>', unsafe_allow_html=True)

        st.button(
            "New generation",
            icon=":material/add:",
            key="new_gen_btn",
            on_click=_start_new_generation,
            width="stretch",
        )

        st.markdown('<div class="sb-section-title">Workspace</div>', unsafe_allow_html=True)
        for idx, (page_label, page_icon) in enumerate(NAV_ITEMS):
            is_active = active_page == page_label
            st.button(
                page_label,
                icon=page_icon,
                type="primary" if is_active else "secondary",
                key=f"nav_btn_{idx}",
                on_click=_navigate_to,
                args=(page_label,),
                width="stretch",
            )

        history: list[dict[str, Any]] = st.session_state.get("chat_history", [])
        if history:
            st.divider()
            st.markdown('<div class="sb-section-title">Recent</div>', unsafe_allow_html=True)
            # Show up to 5 most recent turns cleanly.
            recent_indices = list(reversed(range(len(history))))[:5]
            for turn_idx in recent_indices:
                turn = history[turn_idx]
                mode = turn["mode"]
                tag = _history_model_prefix(mode)
                label = f"{tag} · {_short_prompt_label(turn['prompt'])}"
                indicator_html = (
                    '<span class="sb-hist-dot-lstm">●</span>'
                    if mode == "LSTM"
                    else (
                        '<span class="sb-hist-dot-gru">●</span>'
                        if mode == "GRU"
                        else '<span class="sb-hist-dot-lstm">●</span><span class="sb-hist-dot-gru">●</span>'
                    )
                )
                c_dot, c_btn = st.columns([0.16, 0.84], vertical_alignment="center")
                with c_dot:
                    st.markdown(indicator_html, unsafe_allow_html=True)
                with c_btn:
                    st.button(
                        label,
                        key=f"hist_btn_{turn_idx}",
                        on_click=_restore_history_turn,
                        args=(turn_idx,),
                        width="stretch",
                    )

        st.divider()
        if history:
            st.button(
                "Clear history",
                icon=":material/delete_sweep:",
                key="clear_history_btn",
                on_click=_clear_history,
                width="stretch",
            )

        loaded_set: set[str] = st.session_state.get("loaded_models", set())
        if {"LSTM", "GRU"}.issubset(loaded_set):
            status_text = "Models Ready (LSTM & GRU)"
        elif loaded_set:
            loaded_str = ", ".join(sorted(loaded_set))
            status_text = f"Models Ready ({loaded_str})"
        else:
            status_text = "Models Ready"

        st.markdown(
            f'<div class="sb-status-row">'
            f'<span class="sb-status-dot"></span>'
            f'<span>{status_text}</span>'
            f"</div>"
            f'<div class="sb-footer-note">'
            f"Samsung Innovation Campus<br>Team D Project"
            f"</div>",
            unsafe_allow_html=True,
        )

    return str(st.session_state.get("nav_page", "New Generation"))


# ==========================================
# SHARED GENERATION & RESPONSE RENDERING
# ==========================================

def _run_generation_request(
    mode: str,
    prompt_text: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    num_chars: int,
    temperature: float,
    random_seed: int | None,
    use_seed: bool,
) -> dict[str, Any]:
    """Load cached model(s) and execute generation using ui_helpers."""
    selected_models = ["LSTM", "GRU"] if mode == "Compare Both" else [mode]
    outputs: dict[str, GenerationResult] = {}

    for model_name in selected_models:
        with st.spinner(f"Generating {num_chars} characters with {model_name}..."):
            model = cached_load_model(model_name)
            st.session_state["loaded_models"].add(model_name)
            outputs[model_name] = generate_text_with_fallback(
                model=model,
                model_name=model_name,
                seed_text=prompt_text,
                char_to_id=char_to_id,
                id_to_char=id_to_char,
                num_chars=num_chars,
                temperature=temperature,
                random_seed=random_seed,
                use_seed=use_seed,
            )

    return {
        "mode": mode,
        "prompt": prompt_text.replace("\r\n", "\n"),
        "num_chars": int(num_chars),
        "temperature": float(temperature),
        "random_seed": int(random_seed) if (use_seed and random_seed is not None) else None,
        "outputs": outputs,
    }


def _render_model_badge(model_name: str, show_params: bool = False) -> None:
    """Render consistent LSTM (#0B57D0) or GRU (#0F766E) identity pill."""
    cls = "model-badge-lstm" if model_name == "LSTM" else "model-badge-gru"
    params = f" · {MODEL_PARAM_COUNTS[model_name]:,} params" if show_params else ""
    st.markdown(
        f'<span class="model-badge {cls}">{model_name}{params}</span>',
        unsafe_allow_html=True,
    )


def _render_generated_output_block(
    result: GenerationResult,
    key_prefix: str,
    show_params: bool = False,
) -> None:
    """Render borderless generated prose on white canvas with Copy and Download actions."""
    _render_model_badge(result.model_name, show_params=show_params)

    safe_seed = html.escape(result.prompt)
    safe_cont = html.escape(result.continuation)
    st.markdown(
        f'<div class="generated-prose">'
        f'<span class="generated-prose-seed">{safe_seed}</span>{safe_cont}'
        f"</div>",
        unsafe_allow_html=True,
    )

    seed_part = f"Seed {result.random_seed}" if result.random_seed is not None else "Random seed"
    st.markdown(
        f'<div class="inline-meta">'
        f"{result.num_chars_generated} characters · {result.elapsed_seconds:.2f}s · "
        f"Temp {result.temperature:.2f} · {seed_part}"
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.container(
        horizontal=True,
        horizontal_alignment="left",
        vertical_alignment="center",
        gap="small",
        key=f"output_actions_{key_prefix}_{result.model_name.lower()}",
    ):
        with st.popover("Copy", icon=":material/content_copy:", width="content"):
            st.caption("Click the copy icon in the top-right corner of the text block below.")
            st.code(result.full_text, language=None, wrap_lines=True)
        st.download_button(
            label="Download",
            icon=":material/download:",
            data=format_generation_download_txt(result),
            file_name=f"{result.model_name.lower()}_generated_text.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_{result.model_name.lower()}",
            on_click="ignore",
            width="content",
        )


def _render_conversation_turn(turn_idx: int, turn: dict[str, Any], is_restored: bool = False) -> None:
    """Render a user prompt bubble and its corresponding LSTM/GRU response(s)."""
    safe_prompt = html.escape(turn["prompt"])
    seed_lbl = f"Seed {turn['random_seed']}" if turn["random_seed"] is not None else "Random"
    restored_tag = " · Restored" if is_restored else ""
    st.markdown(
        f'<div class="user-prompt-row">'
        f'<div class="user-prompt-bubble">{safe_prompt}'
        f'<div class="user-prompt-meta">{turn["mode"]} · {turn["num_chars"]} chars · '
        f'Temp {turn["temperature"]:.2f} · {seed_lbl}{restored_tag}</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    outputs: dict[str, GenerationResult] = turn["outputs"]
    if turn["mode"] == "Compare Both" and "LSTM" in outputs and "GRU" in outputs:
        col_l, col_g = st.columns(2, gap="large")
        with col_l:
            _render_generated_output_block(outputs["LSTM"], key_prefix=f"turn_{turn_idx}_l")
        with col_g:
            st.markdown('<div class="compare-col-divider">', unsafe_allow_html=True)
            _render_generated_output_block(outputs["GRU"], key_prefix=f"turn_{turn_idx}_g")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="inline-meta" style="margin-top:0.35rem;">'
            "Identical prompts and sampling seeds control RNG repeatability per model; "
            "LSTM and GRU produce distinct text due to different learned logit distributions."
            "</div>",
            unsafe_allow_html=True,
        )
        st.download_button(
            label="Download Combined Comparison (.txt)",
            icon=":material/download:",
            data=format_comparison_download_txt(outputs["LSTM"], outputs["GRU"]),
            file_name=f"lstm_vs_gru_turn_{turn_idx + 1}.txt",
            mime="text/plain",
            key=f"turn_{turn_idx}_dl_combined",
            on_click="ignore",
        )
    else:
        for model_key, res in outputs.items():
            _render_generated_output_block(res, key_prefix=f"turn_{turn_idx}_{model_key.lower()}")

    st.divider()


# ==========================================
# PAGE 1: NEW GENERATION (GEMINI WORKSPACE)
# ==========================================

def _render_welcome_empty_state(presets: dict[str, str]) -> None:
    """Render centered Gemini-style welcome header and starter suggestion chips."""
    st.markdown(
        '<div class="welcome-wrap">'
        '<h1 class="welcome-title">Generate character-level text</h1>'
        '<p class="welcome-subtitle">'
        "Explore next-character predictions with LSTM and GRU networks trained on the "
        "Shakespeare corpus."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="starter_chips"):
        cols = st.columns(len(presets))
        for idx, (col, (label, prompt_val)) in enumerate(zip(cols, presets.items())):
            with col:
                st.button(
                    label,
                    key=f"welcome_preset_{idx}",
                    on_click=_apply_starter_prompt,
                    args=("prompt_text", prompt_val),
                    width="stretch",
                )


def _render_prompt_composer(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
) -> None:
    """Render the Gemini-inspired rounded bottom composer with popover settings."""
    with st.container(border=True, key="prompt_composer"):
        prompt_text = st.text_area(
            "Starting Seed Prompt",
            key="prompt_text",
            height=84,
            label_visibility="collapsed",
            placeholder="Enter a Shakespeare prompt to continue (e.g., To be, or not to be)...",
        )

        prompt_status = validate_prompt(prompt_text, char_to_id)
        if not prompt_status.is_valid:
            st.error(prompt_status.error_message)
        elif prompt_status.is_short_prompt:
            st.caption(
                f"{prompt_status.char_count} chars · left-padded with "
                f"{prompt_status.padding_chars_needed} space(s) to {SEQUENCE_LENGTH} chars"
            )
        elif prompt_status.truncated_chars > 0:
            st.caption(
                f"{prompt_status.char_count} chars · trailing {SEQUENCE_LENGTH} chars used"
            )

        c_mode, c_params, c_send = st.columns([2.4, 2.2, 1.1], vertical_alignment="center")
        with c_mode:
            mode = str(
                st.radio(
                    "Model",
                    options=["LSTM", "GRU", "Compare Both"],
                    horizontal=True,
                    key="model_mode",
                    label_visibility="collapsed",
                )
            )
            st.session_state["model_mode_last"] = mode

        with c_params:
            cur_temp = float(st.session_state.get("temperature_slider", DEFAULT_TEMPERATURE))
            cur_len = int(st.session_state.get("gen_length_slider", DEFAULT_GEN_LENGTH))
            cur_use_seed = bool(st.session_state.get("use_seed_checkbox", True))
            cur_seed = int(st.session_state.get("seed_input", DEFAULT_RANDOM_SEED))
            seed_summary = f"Seed {cur_seed}" if cur_use_seed else "Random"
            popover_label = f"Temp {cur_temp:.1f} · Length {cur_len} · {seed_summary}"

            with st.popover(popover_label, icon=":material/tune:", width="stretch"):
                temperature = st.slider(
                    "Temperature",
                    min_value=MIN_TEMPERATURE,
                    max_value=MAX_TEMPERATURE,
                    step=STEP_TEMPERATURE,
                    key="temperature_slider",
                    help="Lower values are more predictable; higher values increase variety.",
                )
                num_chars = st.slider(
                    "Generation Length (characters)",
                    min_value=MIN_GEN_LENGTH,
                    max_value=MAX_GEN_LENGTH,
                    step=STEP_GEN_LENGTH,
                    key="gen_length_slider",
                )
                use_seed = st.checkbox(
                    "Fix random seed",
                    key="use_seed_checkbox",
                )
                s_in_col, s_rand_col = st.columns([2, 1], vertical_alignment="bottom")
                with s_in_col:
                    seed_value = st.number_input(
                        "Random Seed",
                        min_value=0,
                        max_value=MAX_RANDOM_SEED,
                        step=1,
                        disabled=not use_seed,
                        key="seed_input",
                    )
                with s_rand_col:
                    st.button(
                        "Randomize",
                        icon=":material/shuffle:",
                        key="randomize_seed_btn",
                        on_click=_randomize_seed,
                        args=("seed_input", "use_seed_checkbox"),
                        width="stretch",
                    )

        with c_send:
            generate_clicked = st.button(
                "Generate",
                icon=":material/arrow_upward:",
                type="primary",
                disabled=not prompt_status.is_valid,
                key="generate_button",
                width="stretch",
            )

    if generate_clicked:
        if not prompt_status.is_valid:
            st.error(prompt_status.error_message)
        else:
            try:
                effective_seed = int(seed_value) if use_seed else None
                turn_result = _run_generation_request(
                    mode=mode,
                    prompt_text=prompt_text,
                    char_to_id=char_to_id,
                    id_to_char=id_to_char,
                    num_chars=int(num_chars),
                    temperature=float(temperature),
                    random_seed=effective_seed,
                    use_seed=use_seed,
                )
                st.session_state["last_generation"] = turn_result
                st.session_state["chat_history"].append(turn_result)
                st.session_state["active_turn_index"] = len(st.session_state["chat_history"]) - 1
                if turn_result["mode"] == "Compare Both":
                    st.session_state["last_comparison"] = turn_result
            except ValueError as val_err:
                st.error(f"Input validation error: {val_err}")
            except FileNotFoundError as file_err:
                st.error(f"Required model or vocabulary file is missing: {file_err}")
            except Exception:
                st.error(
                    "An unexpected error occurred while loading the model or generating text. "
                    "Please verify the environment and try again."
                )


def _render_new_generation_page(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    presets: dict[str, str],
) -> None:
    """Render Page 1 via creative_mode supporting Original (65) and Enhanced (96) models."""
    render_new_generation_workspace(
        orig_char_to_id=char_to_id,
        orig_id_to_char=id_to_char,
        orig_presets=presets,
        on_pick_preset=_apply_starter_prompt,
        on_randomize_seed=_randomize_seed,
    )


# ==========================================
# PAGE 2: MODEL COMPARISON
# ==========================================

def _on_compare_preset_change(presets: dict[str, str]) -> None:
    """Update comparison prompt text only when preset selector changes."""
    choice = st.session_state.get("compare_preset_select")
    if choice in presets:
        st.session_state["compare_prompt_text"] = presets[choice]


def _render_model_comparison_page(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    presets: dict[str, str],
) -> None:
    """Render Page 2: experimental side-by-side LSTM vs GRU comparison workspace."""
    st.markdown('<h1 class="page-heading">Model Comparison</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">'
        "Run LSTM and GRU on identical inputs across Original (65) or Enhanced (96) models."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        comp_variant = str(
            st.radio(
                "Model Version",
                options=[VARIANT_ORIGINAL, VARIANT_ENHANCED],
                horizontal=True,
                key="compare_variant_radio",
            )
        )
        is_enh_comp = comp_variant == VARIANT_ENHANCED
        if is_enh_comp:
            try:
                active_c2i, _ = cached_load_enhanced_vocabularies()
                active_presets = get_enhanced_preset_prompts(active_c2i)
            except FileNotFoundError as err:
                st.error(f"Enhanced vocabulary file is missing: {err}")
                return
        else:
            active_c2i = char_to_id
            active_presets = presets

        c_left, c_right = st.columns([2.2, 1.3], gap="large")
        with c_left:
            st.selectbox(
                "Starter Prompt",
                options=["Custom prompt", *active_presets.keys()],
                key="compare_preset_select",
                on_change=_on_compare_preset_change,
                args=(active_presets,),
            )
            comp_prompt = st.text_area(
                "Starting Prompt",
                key="compare_prompt_text",
                height=105,
                placeholder="Enter a starting prompt...",
            )
            comp_status = (
                validate_enhanced_prompt(comp_prompt, active_c2i, sequence_length=ENHANCED_SEQUENCE_LENGTH)
                if is_enh_comp
                else validate_prompt(comp_prompt, active_c2i)
            )
            if not comp_status.is_valid:
                st.error(comp_status.error_message)

        with c_right:
            comp_temp = st.slider(
                "Temperature",
                min_value=MIN_TEMPERATURE,
                max_value=MAX_TEMPERATURE,
                value=DEFAULT_TEMPERATURE,
                step=STEP_TEMPERATURE,
                key="compare_temp_slider",
            )
            comp_len = st.slider(
                "Generation Length",
                min_value=MIN_GEN_LENGTH,
                max_value=MAX_GEN_LENGTH,
                value=DEFAULT_GEN_LENGTH,
                step=STEP_GEN_LENGTH,
                key="compare_len_slider",
            )
            if is_enh_comp:
                comp_topk = st.slider(
                    "Top-K Filter (0 disables)",
                    min_value=MIN_TOP_K,
                    max_value=MAX_TOP_K,
                    value=DEFAULT_TOP_K,
                    step=1,
                    key="compare_topk_slider",
                )
                comp_rep = st.slider(
                    "Repetition Penalty",
                    min_value=MIN_REPETITION_PENALTY,
                    max_value=MAX_REPETITION_PENALTY,
                    value=DEFAULT_REPETITION_PENALTY,
                    step=0.05,
                    key="compare_rep_slider",
                )
            else:
                comp_topk = 0
                comp_rep = 1.0
            comp_use_seed = st.checkbox("Fix random seed", value=True, key="compare_use_seed")
            s_c1, s_c2 = st.columns([2, 1], vertical_alignment="bottom")
            with s_c1:
                comp_seed = st.number_input(
                    "Seed",
                    min_value=0,
                    max_value=MAX_RANDOM_SEED,
                    value=DEFAULT_RANDOM_SEED,
                    step=1,
                    disabled=not comp_use_seed,
                    key="compare_seed_input",
                )
            with s_c2:
                st.button(
                    "Shuffle",
                    icon=":material/shuffle:",
                    key="compare_randomize_btn",
                    on_click=_randomize_seed,
                    args=("compare_seed_input", "compare_use_seed"),
                    width="stretch",
                )

        run_compare = st.button(
            "Compare Models",
            icon=":material/compare_arrows:",
            type="primary",
            disabled=not comp_status.is_valid,
            key="compare_run_button",
            width="stretch",
        )

    if run_compare and comp_status.is_valid:
        try:
            st.session_state["last_comparison"] = run_generation_for_variant(
                variant=comp_variant,
                mode="Compare Both",
                prompt_text=comp_prompt,
                orig_char_to_id=char_to_id,
                orig_id_to_char=id_to_char,
                num_chars=int(comp_len),
                temperature=float(comp_temp),
                top_k=int(comp_topk),
                repetition_penalty=float(comp_rep),
                random_seed=int(comp_seed) if comp_use_seed else None,
                use_seed=comp_use_seed,
            )
        except ValueError as val_err:
            st.error(f"Input validation error: {val_err}")
        except FileNotFoundError as file_err:
            st.error(f"Required model or vocabulary file is missing: {file_err}")
        except Exception:
            st.error("Unable to run side-by-side comparison. Please verify model files.")

    comp_data = st.session_state.get("last_comparison")
    if comp_data and "LSTM" in comp_data["outputs"] and "GRU" in comp_data["outputs"]:
        lstm_res: GenerationResult = comp_data["outputs"]["LSTM"]
        gru_res: GenerationResult = comp_data["outputs"]["GRU"]

        st.markdown('<h2 class="section-heading">Generated Outputs</h2>', unsafe_allow_html=True)
        col_l, col_g = st.columns(2, gap="large")
        with col_l:
            render_generated_output_card(lstm_res, key_prefix="comp_page_lstm", show_params=True)
        with col_g:
            st.markdown('<div class="compare-col-divider">', unsafe_allow_html=True)
            render_generated_output_card(gru_res, key_prefix="comp_page_gru", show_params=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<h2 class="section-heading">Comparison Statistics</h2>', unsafe_allow_html=True)
        stats_df = pd.DataFrame(
            [
                {"Metric": "Model version", "LSTM": lstm_res.model_variant, "GRU": gru_res.model_variant},
                {"Metric": "Character count", "LSTM": str(lstm_res.num_chars_generated), "GRU": str(gru_res.num_chars_generated)},
                {"Metric": "Word count", "LSTM": str(lstm_res.metrics["word_count"]), "GRU": str(gru_res.metrics["word_count"])},
                {"Metric": "Generation time (s)", "LSTM": f"{lstm_res.elapsed_seconds:.3f}", "GRU": f"{gru_res.elapsed_seconds:.3f}"},
                {"Metric": "Characters per second", "LSTM": f"{lstm_res.chars_per_second:.1f}", "GRU": f"{gru_res.chars_per_second:.1f}"},
                {"Metric": "Unique character count", "LSTM": str(lstm_res.metrics["unique_chars"]), "GRU": str(gru_res.metrics["unique_chars"])},
                {"Metric": "Word diversity (TTR)", "LSTM": f"{lstm_res.metrics['type_token_ratio']:.4f}", "GRU": f"{gru_res.metrics['type_token_ratio']:.4f}"},
                {"Metric": "3-gram repetition rate", "LSTM": f"{lstm_res.metrics['repetition_rate_3gram']:.4f}", "GRU": f"{gru_res.metrics['repetition_rate_3gram']:.4f}"},
            ]
        )
        st.dataframe(stats_df, hide_index=True, width="stretch")

        st.download_button(
            label="Download Combined Comparison (.txt)",
            icon=":material/download:",
            data=format_comparison_download_txt(lstm_res, gru_res),
            file_name="lstm_vs_gru_comparison.txt",
            mime="text/plain",
            key="comp_page_dl_combined",
            on_click="ignore",
        )
    else:
        st.caption("Click Compare Models above or run Compare Both from New Generation to inspect outputs.")

    with st.expander("Model architecture specifications", expanded=False):
        if is_enh_comp:
            arch_df = pd.DataFrame(
                [
                    {"Specification": "Input sequence shape", "LSTM (Enhanced)": "(None, 160), int32", "GRU (Enhanced)": "(None, 160), int32"},
                    {"Specification": "Embedding dimension", "LSTM (Enhanced)": "96 -> 128 (12,288 params)", "GRU (Enhanced)": "96 -> 128 (12,288 params)"},
                    {"Specification": "Recurrent layer", "LSTM (Enhanced)": "LSTM(128, return_sequences=True)", "GRU (Enhanced)": "GRU(128, return_sequences=True)"},
                    {"Specification": "Recurrent parameters", "LSTM (Enhanced)": "131,584 (transferred)", "GRU (Enhanced)": "99,072 (transferred)"},
                    {"Specification": "Output dimensions", "LSTM (Enhanced)": "Dense(96, linear) -> (None, 160, 96)", "GRU (Enhanced)": "Dense(96, linear) -> (None, 160, 96)"},
                    {"Specification": "Total trainable parameters", "LSTM (Enhanced)": f"{ENHANCED_PARAM_COUNTS['LSTM']:,}", "GRU (Enhanced)": f"{ENHANCED_PARAM_COUNTS['GRU']:,}"},
                ]
            )
        else:
            arch_df = pd.DataFrame(
                [
                    {"Specification": "Input sequence shape", "LSTM (LSTM_Model)": "(None, 100), int32", "GRU (GRU_Model)": "(None, 100), int32"},
                    {"Specification": "Embedding dimension", "LSTM (LSTM_Model)": "65 -> 128 (8,320 params)", "GRU (GRU_Model)": "65 -> 128 (8,320 params)"},
                    {"Specification": "Recurrent layer", "LSTM (LSTM_Model)": "LSTM(128, return_sequences=True)", "GRU (GRU_Model)": "GRU(128, return_sequences=True)"},
                    {"Specification": "Recurrent parameters", "LSTM (LSTM_Model)": "131,584", "GRU (GRU_Model)": "99,072"},
                    {"Specification": "Output dimensions", "LSTM (LSTM_Model)": "Dense(65, linear) -> (None, 100, 65)", "GRU (LSTM_Model)": "Dense(65, linear) -> (None, 100, 65)"},
                    {"Specification": "Total trainable parameters", "LSTM (LSTM_Model)": "148,289", "GRU (GRU_Model)": "115,777"},
                ]
            )
        st.dataframe(arch_df, hide_index=True, width="stretch")


# ==========================================
# PAGE 3: EVALUATION & ANALYTICS
# ==========================================

def _style_altair_chart(chart: alt.Chart) -> alt.Chart:
    """Apply consistent Gemini light-mode presentation styling to Altair charts."""
    return (
        chart.configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure_axis(
            gridColor="#E8EDF2",
            domainColor="#DDE3EA",
            tickColor="#DDE3EA",
            labelColor="#444746",
            titleColor="#1F1F1F",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            orient="bottom",
            labelColor="#444746",
            titleColor="#1F1F1F",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
        )
        .configure_title(
            font="Inter, sans-serif",
            fontSize=14,
            fontWeight=600,
            color="#1F1F1F",
            anchor="start",
        )
    )


def _render_kpi_card(col: Any, label: str, lstm_val: str, gru_val: str) -> None:
    """Render a compact dual-model KPI box using consistent LSTM blue & GRU teal."""
    with col:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-values">'
            f'<span style="color:{LSTM_COLOR}; font-weight:600;">LSTM</span> {html.escape(lstm_val)}<br>'
            f'<span style="color:{GRU_COLOR}; font-weight:600;">GRU</span> &nbsp;{html.escape(gru_val)}'
            f"</div></div>",
            unsafe_allow_html=True,
        )


def _render_png_grid(graphs: list[dict[str, Any]]) -> None:
    """Display static PNG charts with max two charts per row on desktop."""
    for i in range(0, len(graphs), 2):
        cols = st.columns(2, gap="large")
        for col, graph in zip(cols, graphs[i:i + 2]):
            with col:
                st.markdown(f"**{graph['title']}**")
                st.caption(graph["caption"])
                st.image(str(graph["path"]), width="stretch")


def _render_tab_training_convergence(
    histories: dict[str, dict[str, Any]],
    graph_map: dict[str, dict[str, Any]],
) -> None:
    """Tab 1: Training & validation loss/accuracy curves + 4 training PNGs."""
    loss_rows: list[dict[str, Any]] = []
    acc_rows: list[dict[str, Any]] = []
    for model_name in ["LSTM", "GRU"]:
        raw = histories[model_name]["raw"]
        for ep, tr_l, va_l, tr_a, va_a in zip(
            range(1, len(raw["loss"]) + 1),
            raw["loss"],
            raw["val_loss"],
            raw["accuracy"],
            raw["val_accuracy"],
        ):
            loss_rows.append({"Epoch": ep, "Series": f"{model_name} Train", "Loss": tr_l})
            loss_rows.append({"Epoch": ep, "Series": f"{model_name} Validation", "Loss": va_l})
            acc_rows.append({"Epoch": ep, "Series": f"{model_name} Train", "Accuracy": tr_a})
            acc_rows.append({"Epoch": ep, "Series": f"{model_name} Validation", "Accuracy": va_a})

    conv_scale = alt.Scale(
        domain=["LSTM Train", "LSTM Validation", "GRU Train", "GRU Validation"],
        range=[LSTM_COLOR, "#669DF6", GRU_COLOR, "#5BB5AD"],
    )

    c_loss, c_acc = st.columns(2, gap="large")
    with c_loss:
        loss_chart = _style_altair_chart(
            alt.Chart(pd.DataFrame(loss_rows))
            .mark_line(point=True)
            .encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Loss:Q", title="Cross-Entropy Loss (nats)", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=conv_scale, title=""),
                strokeDash=alt.condition(
                    alt.FieldOneOfPredicate(field="Series", oneOf=["LSTM Validation", "GRU Validation"]),
                    alt.value([4, 4]),
                    alt.value([0]),
                ),
                tooltip=["Epoch", "Series", alt.Tooltip("Loss:Q", format=".4f")],
            )
            .properties(height=300, title="Training vs Validation Loss")
        )
        st.altair_chart(loss_chart, width="stretch")
        st.caption("Best validation loss occurred at Epoch 2 (LSTM: 1.5376) and Epoch 1 (GRU: 1.5455).")

    with c_acc:
        acc_chart = _style_altair_chart(
            alt.Chart(pd.DataFrame(acc_rows))
            .mark_line(point=True)
            .encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Accuracy:Q", title="Character Accuracy", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=conv_scale, title=""),
                strokeDash=alt.condition(
                    alt.FieldOneOfPredicate(field="Series", oneOf=["LSTM Validation", "GRU Validation"]),
                    alt.value([4, 4]),
                    alt.value([0]),
                ),
                tooltip=["Epoch", "Series", alt.Tooltip("Accuracy:Q", format=".4f")],
            )
            .properties(height=300, title="Training vs Validation Accuracy")
        )
        st.altair_chart(acc_chart, width="stretch")
        st.caption("Both networks plateaued around 0.550–0.553 validation accuracy under early stopping.")

    tab_graphs = [graph_map[fn] for fn in GRAPH_TAB_MAPPING["Training & Convergence"] if fn in graph_map]
    _render_png_grid(tab_graphs)


def _render_tab_model_comparison(
    comp_df: pd.DataFrame,
    comp_metrics: dict[str, Any],
    graph_map: dict[str, dict[str, Any]],
) -> None:
    """Tab 2: Official comparison table + 5 test/parameter/size PNGs."""
    st.dataframe(comp_df, hide_index=True, width="stretch")
    st.caption(
        "Training time is reported as Unavailable because wall-clock training duration was not "
        "recorded in src/train_models.py or models/*_history.json."
    )

    tab_graphs = [graph_map[fn] for fn in GRAPH_TAB_MAPPING["Model Comparison"] if fn in graph_map]
    _render_png_grid(tab_graphs)


def _render_tab_diversity_sampling(
    generation_analysis: dict[str, Any],
    graph_map: dict[str, dict[str, Any]],
) -> None:
    """Tab 3: Interactive temperature diversity charts, sample explorer, and diversity PNG."""
    summary = generation_analysis.get("summary_by_temperature", {})
    rows: list[dict[str, Any]] = []
    for temp_key, models_data in summary.items():
        for model_name in ["LSTM", "GRU"]:
            m = models_data[model_name]
            rows.append(
                {
                    "Temperature": temp_key,
                    "Model": model_name,
                    "Unique Chars": round(m["unique_chars"], 2),
                    "Word Diversity (TTR)": round(m["type_token_ratio"], 4),
                    "3-Gram Rep Rate": round(m["repetition_rate_3gram"], 4),
                    "Known Word Ratio": round(m["known_word_ratio"], 4),
                    "Mean Eval Gen Time (s)": round(m["generation_seconds"], 2),
                }
            )
    summary_df = pd.DataFrame(rows)
    model_scale = alt.Scale(domain=["LSTM", "GRU"], range=[LSTM_COLOR, GRU_COLOR])

    c_ttr, c_rep = st.columns(2, gap="large")
    with c_ttr:
        ttr_chart = _style_altair_chart(
            alt.Chart(summary_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Temperature:N", title="Sampling Temperature"),
                y=alt.Y("Word Diversity (TTR):Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N", scale=model_scale, title=""),
                xOffset="Model:N",
                tooltip=["Temperature", "Model", "Word Diversity (TTR)", "Known Word Ratio"],
            )
            .properties(height=280, title="Word Diversity (TTR) vs Temperature")
        )
        st.altair_chart(ttr_chart, width="stretch")
        st.caption("Higher temperature increases unique-word ratio while reducing corpus word overlap.")

    with c_rep:
        rep_chart = _style_altair_chart(
            alt.Chart(summary_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Temperature:N", title="Sampling Temperature"),
                y=alt.Y("3-Gram Rep Rate:Q"),
                color=alt.Color("Model:N", scale=model_scale, title=""),
                xOffset="Model:N",
                tooltip=["Temperature", "Model", "3-Gram Rep Rate", "Unique Chars"],
            )
            .properties(height=280, title="3-Gram Repetition Rate vs Temperature")
        )
        st.altair_chart(rep_chart, width="stretch")
        st.caption("Repeated 3-character sequences drop sharply from T=0.5 to T=1.0 and T=1.5.")

    st.dataframe(summary_df, hide_index=True, width="stretch")

    tab_graphs = [graph_map[fn] for fn in GRAPH_TAB_MAPPING["Diversity & Sampling"] if fn in graph_map]
    _render_png_grid(tab_graphs)

    experiments = generation_analysis.get("experiments", {})
    if experiments:
        with st.expander("Inspect committed temperature evaluation samples", expanded=False):
            sc1, sc2 = st.columns(2)
            with sc1:
                chosen_temp = st.selectbox("Temperature", options=list(experiments.keys()), key="eval_sample_temp")
            with sc2:
                chosen_prompt = st.selectbox(
                    "Prompt",
                    options=list(experiments[chosen_temp].keys()),
                    format_func=lambda k: experiments[chosen_temp][k]["seed_text"].replace("\n", " / "),
                    key="eval_sample_prompt",
                )
            entry = experiments[chosen_temp][chosen_prompt]
            e1, e2 = st.columns(2, gap="large")
            with e1:
                _render_model_badge("LSTM")
                st.code(entry["LSTM"]["generated_text"], language=None, wrap_lines=True)
            with e2:
                _render_model_badge("GRU")
                st.code(entry["GRU"]["generated_text"], language=None, wrap_lines=True)


def _render_tab_diagnostics_and_all(
    comp_metrics: dict[str, Any],
    graphs: list[dict[str, Any]],
    graph_map: dict[str, dict[str, Any]],
) -> None:
    """Tab 4: Inference/weight diagnostics + continuous view of all 11 graphs."""
    diag_graphs = [graph_map[fn] for fn in GRAPH_TAB_MAPPING["Diagnostics & All Graphs"] if fn in graph_map]
    _render_png_grid(diag_graphs)

    lstm_m = comp_metrics["LSTM"]
    gru_m = comp_metrics["GRU"]
    lstm_bench = lstm_m.get("forward_pass_benchmark", {})
    gru_bench = gru_m.get("forward_pass_benchmark", {})
    weight_chk = comp_metrics.get("weight_equivalence_checks", {})

    diag_df = pd.DataFrame(
        [
            {"Diagnostic": "Test set evaluation time (110,717 seqs)", "LSTM": f"{lstm_m['test_eval_seconds']:.2f} s", "GRU": f"{gru_m['test_eval_seconds']:.2f} s"},
            {"Diagnostic": "Mean eval time per sequence", "LSTM": f"{lstm_m['test_eval_ms_per_sequence']:.4f} ms", "GRU": f"{gru_m['test_eval_ms_per_sequence']:.4f} ms"},
            {"Diagnostic": "Forward pass benchmark (batch=128)", "LSTM": f"{lstm_bench.get('mean_batch_ms', 0):.2f} ms", "GRU": f"{gru_bench.get('mean_batch_ms', 0):.2f} ms"},
            {"Diagnostic": "best vs final layer max abs diff", "LSTM": f"{weight_chk.get('LSTM_best_vs_final', {}).get('max_abs_diff', 'N/A')}", "GRU": f"{weight_chk.get('GRU_best_vs_final', {}).get('max_abs_diff', 'N/A')}"},
        ]
    )
    st.dataframe(diag_df, hide_index=True, width="stretch")

    st.markdown('<h3 class="section-heading">All 11 Evaluation Graphs</h3>', unsafe_allow_html=True)
    _render_png_grid(graphs)


def _render_evaluation_page() -> None:
    """Render Page 3: clean ML analytics workspace preserving all 11 visualizations."""
    st.markdown('<h1 class="page-heading">Evaluation & Analytics</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">'
        "Explore model performance, convergence, predictive quality, and generation diversity."
        "</p>",
        unsafe_allow_html=True,
    )

    try:
        bundle = cached_load_evaluation_bundle()
    except FileNotFoundError as err:
        st.error(f"Evaluation artifact missing: {err}")
        return
    except Exception:
        st.error("Unable to load evaluation metrics and graphs.")
        return

    comp_df = bundle["comparison_df"]
    comp_metrics = bundle["comparison_metrics"]
    histories = bundle["histories"]
    gen_analysis = bundle["generation_analysis"]
    graphs = bundle["graphs"]
    graph_map = {g["filename"]: g for g in graphs}

    lstm_m = comp_metrics["LSTM"]
    gru_m = comp_metrics["GRU"]
    meta = comp_metrics.get("evaluation_metadata", {})

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    _render_kpi_card(k1, "Test Loss (lower better)", f"{lstm_m['test_loss']:.4f}", f"{gru_m['test_loss']:.4f}")
    _render_kpi_card(k2, "Test Accuracy", f"{lstm_m['test_accuracy']:.4f}", f"{gru_m['test_accuracy']:.4f}")
    _render_kpi_card(k3, "Perplexity (exp loss)", f"{lstm_m['perplexity']:.4f}", f"{gru_m['perplexity']:.4f}")
    _render_kpi_card(
        k4,
        "Parameters & Size",
        f"{lstm_m['total_parameters']:,} ({lstm_m['model_file_size_mb']:.3f} MB)",
        f"{gru_m['total_parameters']:,} ({gru_m['model_file_size_mb']:.3f} MB)",
    )

    st.info(
        f"**Evaluation takeaway ({meta.get('test_sequences', 110717):,} unseen test sequences, "
        f"fingerprint `{meta.get('test_dataset_fingerprint', 'N/A')}`):** "
        "GRU achieved lower test loss (`1.7826` vs `1.8347`) and lower perplexity (`5.9451` vs `6.2635`) "
        "with `21.92%` fewer parameters (`115,777` vs `148,289`), while both models scored virtually "
        "identical character-level accuracy (`0.5032`). Training duration is `Unavailable` in source logs."
    )

    tab_conv, tab_comp, tab_div, tab_all = st.tabs(
        [
            "Training & Convergence",
            "Model Comparison",
            "Diversity & Sampling",
            "Diagnostics & All Graphs",
        ]
    )
    with tab_conv:
        _render_tab_training_convergence(histories, graph_map)
    with tab_comp:
        _render_tab_model_comparison(comp_df, comp_metrics, graph_map)
    with tab_div:
        _render_tab_diversity_sampling(gen_analysis, graph_map)
    with tab_all:
        _render_tab_diagnostics_and_all(comp_metrics, graphs, graph_map)


# ==========================================
# PAGE 4: ABOUT PROJECT
# ==========================================

def _render_about_page() -> None:
    """Render Page 4: concise documentation view constrained to ~760px width."""
    with st.container():
        st.markdown('<div class="narrow-column">', unsafe_allow_html=True)
        st.markdown('<h1 class="page-heading">About SIC Neural Text Studio</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="page-subtitle">'
            "Samsung Innovation Campus (SIC) Team D project comparing LSTM and GRU neural "
            "networks for character-level Shakespeare text generation."
            "</p>",
            unsafe_allow_html=True,
        )

        labels = [
            "Samsung Innovation Campus",
            "Character-Level NLP",
            "LSTM & GRU",
            "Python",
            "TensorFlow",
            "Streamlit",
        ]
        st.markdown(
            "".join(f'<span class="tech-pill">{lbl}</span>' for lbl in labels),
            unsafe_allow_html=True,
        )

        st.markdown('<h2 class="section-heading">Project Pipeline</h2>', unsafe_allow_html=True)
        p_cols = st.columns(5, gap="small")
        for col, step_name in zip(
            p_cols,
            ["Dataset", "Preprocessing", "Sequence Windowing", "Model Training", "Text Generation"],
        ):
            with col:
                st.markdown(f'<div class="pipeline-step">{step_name}</div>', unsafe_allow_html=True)

        st.markdown('<h2 class="section-heading">Dataset and Preprocessing</h2>', unsafe_allow_html=True)
        ds_df = pd.DataFrame(
            [
                {"Property": "Dataset", "Specification": "sarnab/Shakespeare_Corpus (shakespeare.csv)"},
                {"Property": "Records & cleaned length", "Specification": "7,222 records · 1,108,170 cleaned characters"},
                {"Property": "Vocabulary size", "Specification": "65 unique characters (sorted Unicode order)"},
                {"Property": "Sequence length & stride", "Specification": "100 characters · stride 1 · dtype int32"},
                {"Property": "Dataset split (contiguous)", "Specification": "80% train (886,436) · 10% val (110,717) · 10% test (110,717)"},
                {"Property": "Character encoding", "Specification": "Integer index lookup (char_to_id.json / id_to_char.json)"},
            ]
        )
        st.dataframe(ds_df, hide_index=True, width="stretch")

        st.markdown('<h2 class="section-heading">Model Architecture</h2>', unsafe_allow_html=True)
        c_lstm, c_gru = st.columns(2, gap="large")
        with c_lstm:
            _render_model_badge("LSTM", show_params=True)
            st.markdown(
                "- **Input:** `(None, 100)` `int32`\n"
                "- **Embedding:** `65 -> 128` (`8,320` params)\n"
                "- **Recurrent layer:** `LSTM(128, return_sequences=True)` (`131,584` params)\n"
                "- **Output layer:** `Dense(65, linear)` logits (`8,385` params)\n"
                "- **Checkpoint:** `LSTM_best.keras` (`1.726 MB`, best Epoch 2 of 5)"
            )
        with c_gru:
            _render_model_badge("GRU", show_params=True)
            st.markdown(
                "- **Input:** `(None, 100)` `int32`\n"
                "- **Embedding:** `65 -> 128` (`8,320` params)\n"
                "- **Recurrent layer:** `GRU(128, return_sequences=True)` (`99,072` params)\n"
                "- **Output layer:** `Dense(65, linear)` logits (`8,385` params)\n"
                "- **Checkpoint:** `GRU_best.keras` (`1.354 MB`, best Epoch 1 of 4)"
            )

        st.markdown('<h2 class="section-heading">Methodology and Limitations</h2>', unsafe_allow_html=True)
        m1, m2 = st.columns(2, gap="large")
        with m1:
            st.markdown(
                "**Strengths**\n"
                "- Character-level text generation\n"
                "- LSTM and GRU comparison\n"
                "- Temperature-based sampling\n"
                "- Reproducible generation\n"
                "- Optimized `@tf.function` stateless inference"
            )
        with m2:
            st.markdown(
                "**Known Tradeoffs**\n"
                "- Strict 65-character vocabulary (digits other than `'3'` and unsupported symbols are rejected)\n"
                "- Prompts under 100 chars are left-padded with spaces\n"
                "- Early overfitting observed after Epoch 1–2 on validation loss\n"
                "- Wall-clock training time was not logged during training"
            )

        st.divider()
        st.caption(
            "Built with Python, TensorFlow/Keras, NumPy, Pandas, Altair, and Streamlit · "
            "Samsung Innovation Campus (Team D)"
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# MAIN ENTRYPOINT
# ==========================================

def main() -> None:
    """Run SIC — Neural Text Studio."""
    _inject_gemini_css()

    try:
        char_to_id, id_to_char = cached_load_vocabularies()
        presets = get_preset_prompts(char_to_id)
    except FileNotFoundError as err:
        st.error(f"Required vocabulary file not found: {err}")
        return
    except Exception:
        st.error("Failed to load character vocabulary mappings.")
        return

    _init_session_state(presets)
    active_page = _render_sidebar()

    if active_page == "New Generation":
        _render_new_generation_page(char_to_id, id_to_char, presets)
    elif active_page == "Model Comparison":
        _render_model_comparison_page(char_to_id, id_to_char, presets)
    elif active_page == "Evaluation & Analytics":
        _render_evaluation_page()
    elif active_page == "Conversational AI":
        render_conversational_ai_page()
    else:
        _render_about_page()


if __name__ == "__main__":
    main()
