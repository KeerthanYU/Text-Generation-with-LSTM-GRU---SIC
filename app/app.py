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
        ALL_MODEL_VERSIONS,
        DEFAULT_GEN_LENGTH,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REPETITION_PENALTY,
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        MAX_GEN_LENGTH,
        MAX_RANDOM_SEED,
        MAX_REPETITION_PENALTY,
        MAX_TEMPERATURE,
        MAX_TOP_K,
        MIN_GEN_LENGTH,
        MIN_REPETITION_PENALTY,
        MIN_TEMPERATURE,
        MIN_TOP_K,
        MODEL_VERSION_SPECS,
        PROJECT_GITHUB_URL,
        SEQUENCE_LENGTH,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        VOCAB_SIZE,
        GenerationResult,
        cached_load_enhanced_vocabularies,
        cached_load_evaluation_bundle,
        cached_load_project_dataset_catalog,
        cached_load_stage4_evaluation_bundle,
        cached_load_stage4_report_texts,
        cached_load_vocabularies,
        format_multi_comparison_download_txt,
        get_enhanced_preset_prompts,
        get_model_version_spec,
        get_preset_prompts,
        validate_prompt_per_model_version,
    )
    from app.creative_mode import (  # noqa: E402
        render_generation_grid,
        render_new_generation_workspace,
        run_generation_for_versions,
    )
    from app.chat_mode import render_conversational_ai_page  # noqa: E402
except ModuleNotFoundError:
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from ui_helpers import (  # type: ignore[no-redef] # noqa: E402
        ALL_MODEL_VERSIONS,
        DEFAULT_GEN_LENGTH,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REPETITION_PENALTY,
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        MAX_GEN_LENGTH,
        MAX_RANDOM_SEED,
        MAX_REPETITION_PENALTY,
        MAX_TEMPERATURE,
        MAX_TOP_K,
        MIN_GEN_LENGTH,
        MIN_REPETITION_PENALTY,
        MIN_TEMPERATURE,
        MIN_TOP_K,
        MODEL_VERSION_SPECS,
        PROJECT_GITHUB_URL,
        SEQUENCE_LENGTH,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        VOCAB_SIZE,
        GenerationResult,
        cached_load_enhanced_vocabularies,
        cached_load_evaluation_bundle,
        cached_load_project_dataset_catalog,
        cached_load_stage4_evaluation_bundle,
        cached_load_stage4_report_texts,
        cached_load_vocabularies,
        format_multi_comparison_download_txt,
        get_enhanced_preset_prompts,
        get_model_version_spec,
        get_preset_prompts,
        validate_prompt_per_model_version,
    )
    from creative_mode import (  # type: ignore[no-redef] # noqa: E402
        render_generation_grid,
        render_new_generation_workspace,
        run_generation_for_versions,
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
.st-key-welcome_overview_panel {
  max-width: 760px;
  margin: 0 auto 1rem auto;
}
.st-key-eval_scope_selector [role="radiogroup"] {
  background-color: #F0F4F9;
  border: 1px solid #DDE3EA;
  border-radius: 999px;
  padding: 3px 6px;
  gap: 4px;
}
.st-key-eval_scope_selector [role="radiogroup"] label {
  border-radius: 999px;
  padding: 0.24rem 0.75rem;
  margin: 0 !important;
}
.st-key-eval_scope_selector [role="radiogroup"] label:has(input:checked) {
  background-color: #FFFFFF;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
  font-weight: 600;
  color: #0B57D0;
}
.scope-callout {
  background-color: #F8FAFC;
  border: 1px solid #DDE3EA;
  border-radius: 12px;
  padding: 0.9rem 1.05rem;
  font-size: 0.90rem;
  line-height: 1.55;
  color: #1F1F1F;
  margin: 0.45rem 0 0.85rem 0;
}
@media (max-width: 900px) {
  .kpi-card {
   margin-bottom: 0.6rem;
  }
  .pipeline-step {
   margin-bottom: 0.45rem;
  }
  .st-key-eval_scope_selector [role="radiogroup"],
  .st-key-chat_model_select [role="radiogroup"] {
   flex-wrap: wrap;
   border-radius: 16px;
  }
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
        "model_mode": "LSTM 1.0",
        "model_mode_last": "LSTM 1.0",
        "new_gen_compare_versions": ["LSTM 1.0", "GRU 1.0"],
        "compare_models_multiselect": ["LSTM 1.0", "GRU 1.0"],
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
    if turn.get("mode") == "Compare Models" and turn.get("versions"):
        st.session_state["new_gen_compare_versions"] = list(turn["versions"])
    if any("2.0" in v for v in turn.get("versions", [turn["mode"]])):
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


def _history_model_prefix(turn: dict[str, Any]) -> str:
    """Return a concise version tag for sidebar history items."""
    versions = turn.get("versions")
    if isinstance(versions, list) and len(versions) > 1:
        return f"CMP {len(versions)}"
    if isinstance(versions, list) and len(versions) == 1:
        return str(versions[0])
    return str(turn.get("mode", "LSTM 1.0"))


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
                versions = list(turn.get("versions") or [turn.get("mode", "LSTM 1.0")])
                tag = _history_model_prefix(turn)
                label = f"{tag} · {_short_prompt_label(turn['prompt'])}"
                has_lstm = any("LSTM" in v for v in versions)
                has_gru = any("GRU" in v for v in versions)
                indicator_html = (
                    '<span class="sb-hist-dot-lstm">●</span><span class="sb-hist-dot-gru">●</span>'
                    if (has_lstm and has_gru)
                    else (
                        '<span class="sb-hist-dot-lstm">●</span>'
                        if has_lstm
                        else '<span class="sb-hist-dot-gru">●</span>'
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
        if loaded_set:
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
# SHARED BADGE HELPER & PAGE RENDERERS
# ==========================================

def _render_model_badge(model_name: str, show_params: bool = False) -> None:
    """Render consistent LSTM (#0B57D0) or GRU (#0F766E) identity pill."""
    cls = "model-badge-lstm" if model_name == "LSTM" else "model-badge-gru"
    params = f" · {MODEL_PARAM_COUNTS[model_name]:,} params" if show_params else ""
    st.markdown(
        f'<span class="model-badge {cls}">{model_name}{params}</span>',
        unsafe_allow_html=True,
    )


def _render_new_generation_page(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    presets: dict[str, str],
) -> None:
    """Render Page 1 via creative_mode supporting Version 1.0, Version 2.0, and Compare."""
    _ = (char_to_id, id_to_char)
    render_new_generation_workspace(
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


def _set_compare_preset_versions(versions: list[str]) -> None:
    """Set Model Comparison version selection cleanly from quick-select pills."""
    st.session_state["compare_models_multiselect"] = versions
    st.session_state["compare_preset_select"] = "Custom prompt"


def _render_model_comparison_page(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    presets: dict[str, str],
) -> None:
    """Render Page 2: compare any combination of LSTM 1.0, GRU 1.0, LSTM 2.0, and GRU 2.0."""
    _ = (char_to_id, id_to_char)
    st.markdown('<h1 class="page-heading">Model Comparison</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">'
        "Compare Original Version 1.0 (Shakespeare) and Enhanced Version 2.0 (Modern & Chat) "
        "models on identical inputs while keeping each model's vocabulary and context isolated."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        q1, q2, q3, _ = st.columns([1.2, 1.2, 1.3, 1.5], gap="small")
        with q1:
            st.button(
                "1.0 Pair",
                key="comp_quick_v1",
                on_click=_set_compare_preset_versions,
                args=(["LSTM 1.0", "GRU 1.0"],),
                width="stretch",
            )
        with q2:
            st.button(
                "2.0 Pair",
                key="comp_quick_v2",
                on_click=_set_compare_preset_versions,
                args=(["LSTM 2.0", "GRU 2.0"],),
                width="stretch",
            )
        with q3:
            st.button(
                "All 4 Versions",
                key="comp_quick_all4",
                on_click=_set_compare_preset_versions,
                args=(list(ALL_MODEL_VERSIONS),),
                width="stretch",
            )

        selected_versions = list(
            st.multiselect(
                "Model Versions to Compare",
                options=list(ALL_MODEL_VERSIONS),
                key="compare_models_multiselect",
                help="Select 2 to 4 versions (LSTM 1.0, GRU 1.0, LSTM 2.0, GRU 2.0).",
            )
        )

        has_v2 = any(
            get_model_version_spec(v).generation == "2.0"
            for v in selected_versions
            if v in MODEL_VERSION_SPECS
        )
        is_v2_only = bool(selected_versions) and all(
            get_model_version_spec(v).generation == "2.0"
            for v in selected_versions
            if v in MODEL_VERSION_SPECS
        )

        if is_v2_only:
            try:
                enh_c2i, _ = cached_load_enhanced_vocabularies()
                active_presets = get_enhanced_preset_prompts(enh_c2i)
            except FileNotFoundError as err:
                st.error(f"Enhanced vocabulary file is missing: {err}")
                return
        else:
            active_presets = presets

        c_left, c_right = st.columns([2.2, 1.3], gap="large")
        comp_status_valid = False
        comp_err_msg: str | None = None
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
            if len(selected_versions) < 2:
                st.warning("Select at least two model versions to compare side-by-side.")
            else:
                try:
                    comp_mixed = validate_prompt_per_model_version(comp_prompt, selected_versions)
                    comp_status_valid = comp_mixed.has_any_valid
                    comp_err_msg = comp_mixed.summary_error_message
                    if not comp_mixed.has_any_valid:
                        st.error(comp_mixed.summary_error_message)
                    elif comp_mixed.skipped_models:
                        eligible_str = ", ".join(comp_mixed.eligible_versions)
                        skip_lines = "\n".join(f"- {s.reason}" for s in comp_mixed.skipped_models)
                        st.warning(
                            f"**Eligible models ({len(comp_mixed.eligible_versions)}):** {eligible_str}\n\n"
                            f"**Skipped models (incompatible vocabulary):**\n{skip_lines}"
                        )
                    else:
                        first_comp_status = comp_mixed.per_model_results[comp_mixed.eligible_versions[0]]
                        if first_comp_status.is_short_prompt:
                            st.caption(
                                f"{first_comp_status.char_count} chars · padded independently per model "
                                f"(up to {comp_mixed.active_sequence_length} chars)"
                            )
                except FileNotFoundError as file_err:
                    comp_err_msg = f"Required vocabulary file is missing: {file_err}"
                    st.error(comp_err_msg)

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
            if has_v2:
                comp_topk = st.slider(
                    "Top-K Filter (2.0 models; 0 disables)",
                    min_value=MIN_TOP_K,
                    max_value=MAX_TOP_K,
                    value=DEFAULT_TOP_K,
                    step=1,
                    key="compare_topk_slider",
                )
                comp_rep = st.slider(
                    "Repetition Penalty (2.0 models)",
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
            disabled=not comp_status_valid,
            key="compare_run_button",
            width="stretch",
        )

    if run_compare and comp_status_valid:
        try:
            st.session_state["last_comparison"] = run_generation_for_versions(
                mode_label="Compare Models",
                version_labels=selected_versions,
                prompt_text=comp_prompt,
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
            st.error("Unable to run model comparison. Please verify model files.")

    comp_data = st.session_state.get("last_comparison")
    if comp_data and comp_data.get("outputs"):
        ordered_keys = [v for v in comp_data.get("versions", list(comp_data["outputs"].keys())) if v in comp_data["outputs"]]
        ordered_results: list[GenerationResult] = [comp_data["outputs"][v] for v in ordered_keys]
        skipped_comp = list(comp_data.get("skipped") or [])

        if len(ordered_results) >= 1:
            st.markdown('<h2 class="section-heading">Generated Outputs</h2>', unsafe_allow_html=True)
            if skipped_comp:
                skip_lines = "\n".join(f"- {s['reason']}" for s in skipped_comp)
                st.info(f"**Generated successfully:** {', '.join(ordered_keys)}")
                st.warning(f"**Skipped models (prompt incompatible):**\n{skip_lines}")
            else:
                st.caption(f"Generated successfully: {', '.join(ordered_keys)}")
            render_generation_grid(ordered_results, key_prefix="comp_page", show_params=True)

            st.markdown('<h2 class="section-heading">Comparison Statistics</h2>', unsafe_allow_html=True)
            metric_rows: list[dict[str, str]] = []
            row_specs = [
                ("Generation", lambda r, s: f"Version {s.generation}" if s else r.model_variant),
                ("Checkpoint", lambda r, _s: r.checkpoint_name),
                ("Vocabulary size", lambda _r, s: f"{s.vocab_size} chars" if s else "N/A"),
                ("Context length", lambda _r, s: f"{s.sequence_length} chars" if s else "N/A"),
                ("Parameters", lambda _r, s: f"{s.parameter_count:,}" if s else "N/A"),
                ("Character count", lambda r, _s: str(r.num_chars_generated)),
                ("Word count", lambda r, _s: str(r.metrics["word_count"])),
                ("Generation time (s)", lambda r, _s: f"{r.elapsed_seconds:.3f}"),
                ("Characters per second", lambda r, _s: f"{r.chars_per_second:.1f}"),
                ("Unique character count", lambda r, _s: str(r.metrics["unique_chars"])),
                ("Word diversity (TTR)", lambda r, _s: f"{r.metrics['type_token_ratio']:.4f}"),
                ("3-gram repetition rate", lambda r, _s: f"{r.metrics['repetition_rate_3gram']:.4f}"),
            ]
            for metric_label, getter in row_specs:
                row_dict: dict[str, str] = {"Metric": metric_label}
                for res in ordered_results:
                    col_name = res.model_version or res.model_name
                    spec = MODEL_VERSION_SPECS.get(col_name)
                    row_dict[col_name] = getter(res, spec)
                metric_rows.append(row_dict)

            st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")

            st.download_button(
                label="Download Combined Comparison (.txt)",
                icon=":material/download:",
                data=format_multi_comparison_download_txt(ordered_results, skipped_models=skipped_comp),
                file_name="model_versions_comparison.txt",
                mime="text/plain",
                key="comp_page_dl_combined",
                on_click="ignore",
            )
    else:
        st.caption("Click Compare Models above or run Compare Models from New Generation to inspect outputs.")

    with st.expander("Model architecture specifications (Versions 1.0 & 2.0)", expanded=False):
        arch_rows: list[dict[str, str]] = [
            {
                "Specification": "Checkpoint",
                "LSTM 1.0": "LSTM_best.keras",
                "GRU 1.0": "GRU_best.keras",
                "LSTM 2.0": "lstm_enhanced.keras",
                "GRU 2.0": "gru_enhanced.keras",
            },
            {
                "Specification": "Input sequence shape",
                "LSTM 1.0": "(None, 100), int32",
                "GRU 1.0": "(None, 100), int32",
                "LSTM 2.0": "(None, 160), int32",
                "GRU 2.0": "(None, 160), int32",
            },
            {
                "Specification": "Vocabulary size",
                "LSTM 1.0": "65 chars (Shakespeare)",
                "GRU 1.0": "65 chars (Shakespeare)",
                "LSTM 2.0": "96 chars (Expanded ASCII)",
                "GRU 2.0": "96 chars (Expanded ASCII)",
            },
            {
                "Specification": "Embedding dimension",
                "LSTM 1.0": "65 -> 128 (8,320)",
                "GRU 1.0": "65 -> 128 (8,320)",
                "LSTM 2.0": "96 -> 128 (12,288)",
                "GRU 2.0": "96 -> 128 (12,288)",
            },
            {
                "Specification": "Recurrent layer",
                "LSTM 1.0": "LSTM(128) (131,584)",
                "GRU 1.0": "GRU(128) (99,072)",
                "LSTM 2.0": "LSTM(128) (131,584)",
                "GRU 2.0": "GRU(128) (99,072)",
            },
            {
                "Specification": "Output dimensions",
                "LSTM 1.0": "Dense(65) -> (None, 100, 65)",
                "GRU 1.0": "Dense(65) -> (None, 100, 65)",
                "LSTM 2.0": "Dense(96) -> (None, 160, 96)",
                "GRU 2.0": "Dense(96) -> (None, 160, 96)",
            },
            {
                "Specification": "Total parameters",
                "LSTM 1.0": "148,289",
                "GRU 1.0": "115,777",
                "LSTM 2.0": "156,256",
                "GRU 2.0": "123,744",
            },
        ]
        st.dataframe(pd.DataFrame(arch_rows), hide_index=True, width="stretch")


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


def _render_stage4_kpi_card(
    col: Any,
    title: str,
    lines: list[tuple[str, str, str]],
) -> None:
    """Render a compact 4-version Stage 4 KPI card with consistent LSTM/GRU colors."""
    rows_html = "".join(
        f'<div><span style="color:{color}; font-weight:600;">{html.escape(label)}</span> '
        f'<span>{html.escape(val)}</span></div>'
        for label, color, val in lines
    )
    with col:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(title)}</div>'
            f'<div class="kpi-values">{rows_html}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_stage4_evaluation_section(stage4_bundle: dict[str, Any]) -> None:
    """Render the comprehensive Stage 4 four-model benchmark dashboard."""
    summary = stage4_bundle["summary"]
    models_data = summary["models"]
    common_meta = summary.get("common_eval_metadata", {})
    gen_quality = summary.get("generation_quality", {})
    versions = ["LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"]
    version_colors = {
        "LSTM 1.0": LSTM_COLOR,
        "GRU 1.0": GRU_COLOR,
        "LSTM 2.0": "#4285F4",
        "GRU 2.0": "#26A69A",
    }
    version_scale = alt.Scale(
        domain=versions,
        range=[version_colors[v] for v in versions],
    )

    st.info(
        "**Fair Evaluation Notice:** Version 1.0 (`65`-char Shakespeare, `seq_len=100`) and Version 2.0 "
        "(`96`-char multi-domain, `seq_len=160`) optimize over different vocabularies and dataset mixes. "
        "Native held-out benchmarks compare **LSTM vs GRU within each generation**; the **controlled leak-free "
        f"common benchmark (`{common_meta.get('common_leak_free_count', 0):,}` sequences)** evaluates strictly "
        "shared `0..64` inputs unseen by all four models with zero character substitution."
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    _render_stage4_kpi_card(
        k1,
        "Native Held-Out Loss / PPL",
        [
            (v, version_colors[v], f"{models_data[v]['native_test']['test_loss']:.4f} ({models_data[v]['native_test']['perplexity']:.2f})")
            for v in versions
        ],
    )
    _render_stage4_kpi_card(
        k2,
        f"Common 0..64 Acc ({common_meta.get('common_leak_free_count', 0):,})",
        [
            (v, version_colors[v], f"{models_data[v]['common_eval']['final_step_accuracy']*100:.2f}% (L {models_data[v]['common_eval']['final_step_loss']:.3f})")
            for v in versions
        ],
    )
    _render_stage4_kpi_card(
        k3,
        "Parameters & Size (.keras)",
        [
            (v, version_colors[v], f"{models_data[v]['metadata']['total_parameters']:,} ({models_data[v]['metadata']['model_file_size_mb']:.3f} MB)")
            for v in versions
        ],
    )
    _render_stage4_kpi_card(
        k4,
        "Warmed CPU Speed / Step",
        [
            (v, version_colors[v], f"{models_data[v]['latency']['generation_chars_per_sec']:.1f} c/s ({models_data[v]['latency']['single_step_mean_ms']:.2f} ms)")
            for v in versions
        ],
    )

    w1, w2 = st.columns(2, gap="large")
    l1_nat, g1_nat = models_data["LSTM 1.0"]["native_test"], models_data["GRU 1.0"]["native_test"]
    l2_nat, g2_nat = models_data["LSTM 2.0"]["native_test"], models_data["GRU 2.0"]["native_test"]
    with w1:
        st.markdown(
            '<div class="scope-callout">'
            "<strong>Version 1.0 — Shakespeare Baseline (110,717 seqs · 65 chars)</strong><br>"
            f"<code>GRU 1.0</code> achieved lower held-out test loss (<code>{g1_nat['test_loss']:.4f}</code> vs "
            f"<code>{l1_nat['test_loss']:.4f}</code>) and lower perplexity (<code>{g1_nat['perplexity']:.4f}</code> vs "
            f"<code>{l1_nat['perplexity']:.4f}</code>) with <code>21.92%</code> fewer parameters, while "
            f"<code>LSTM 1.0</code> led CPU generation speed (<code>{models_data['LSTM 1.0']['latency']['generation_chars_per_sec']:.1f}</code> vs "
            f"<code>{models_data['GRU 1.0']['latency']['generation_chars_per_sec']:.1f} chars/s</code>). Train time: <code>Unavailable</code>."
            "</div>",
            unsafe_allow_html=True,
        )
    with w2:
        st.markdown(
            '<div class="scope-callout">'
            "<strong>Version 2.0 — Enhanced Multi-Domain (200,285 seqs · 96 chars)</strong><br>"
            f"With 160-character cross-domain context, <code>LSTM 2.0</code> outperformed <code>GRU 2.0</code> on "
            f"held-out test loss (<code>{l2_nat['test_loss']:.4f}</code> vs <code>{g2_nat['test_loss']:.4f}</code>), "
            f"accuracy (<code>{l2_nat['test_accuracy']*100:.2f}%</code> vs <code>{g2_nat['test_accuracy']*100:.2f}%</code>), "
            f"and generation speed (<code>{models_data['LSTM 2.0']['latency']['generation_chars_per_sec']:.1f}</code> vs "
            f"<code>{models_data['GRU 2.0']['latency']['generation_chars_per_sec']:.1f} chars/s</code>)."
            "</div>",
            unsafe_allow_html=True,
        )

    rows: list[dict[str, Any]] = []
    for ver in versions:
        m = models_data[ver]
        meta = m["metadata"]
        nat = m["native_test"]
        com = m["common_eval"]
        lat = m["latency"]
        tr = meta["training_summary"]
        rows.append(
            {
                "Model": ver,
                "Vocab": f"{meta['vocab_size']} chars",
                "Ctx": meta["sequence_length"],
                "Parameters": f"{meta['total_parameters']:,}",
                "Parameters Raw": int(meta["total_parameters"]),
                "Size (MB)": round(meta["model_file_size_mb"], 3),
                "Best Val Loss": round(tr["best_val_loss"], 4),
                "Train Time": meta["training_time_display"],
                "Native Test Loss": round(nat["test_loss"], 4),
                "Native Acc": round(nat["test_accuracy"], 4),
                "Native PPL": round(nat["perplexity"], 4),
                "Common 100-Pos Loss": round(com["aligned_100_loss"], 4),
                "Common Final Acc": round(com["final_step_accuracy"], 4),
                "Common Final PPL": round(com["final_step_perplexity"], 4),
                "Step Latency (ms)": round(lat["single_step_mean_ms"], 2),
                "Gen Speed (chars/s)": round(lat["generation_chars_per_sec"], 1),
            }
        )
    df = pd.DataFrame(rows)

    st.markdown('<h2 class="section-heading">Four-Model Performance Comparison</h2>', unsafe_allow_html=True)
    display_cols = [
        "Model",
        "Vocab",
        "Ctx",
        "Parameters",
        "Size (MB)",
        "Train Time",
        "Native Test Loss",
        "Native Acc",
        "Native PPL",
        "Common 100-Pos Loss",
        "Common Final Acc",
        "Step Latency (ms)",
        "Gen Speed (chars/s)",
    ]
    st.dataframe(df[display_cols], hide_index=True, width="stretch")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        loss_chart = _style_altair_chart(
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", sort=versions, title="Model Version"),
                y=alt.Y("Native Test Loss:Q", title="Native Held-Out Loss (nats)"),
                color=alt.Color("Model:N", scale=version_scale, legend=None),
                tooltip=["Model", "Native Test Loss", "Native PPL", "Native Acc"],
            )
            .properties(height=275, title="Native Held-Out Loss (Separate Datasets)")
        )
        st.altair_chart(loss_chart, width="stretch")
        st.caption("Within 1.0: GRU (1.7826) < LSTM (1.8347). Within 2.0: LSTM (1.5583) < GRU (1.5798).")

    with c2:
        com_chart = _style_altair_chart(
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", sort=versions, title="Model Version"),
                y=alt.Y("Common 100-Pos Loss:Q", title="Common Leak-Free Loss (nats)"),
                color=alt.Color("Model:N", scale=version_scale, legend=None),
                tooltip=["Model", "Common 100-Pos Loss", "Common Final Acc", "Common Final PPL"],
            )
            .properties(height=275, title=f"Common Leak-Free 0..64 Loss ({common_meta.get('common_leak_free_count', 0):,} Seqs)")
        )
        st.altair_chart(com_chart, width="stretch")
        st.caption("Identical shared-vocab targets (1.0 uses 100-char suffix; 2.0 uses full 160-char context).")

    c3, c4 = st.columns(2, gap="large")
    with c3:
        size_chart = _style_altair_chart(
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", sort=versions, title="Model Version"),
                y=alt.Y("Size (MB):Q", title="Checkpoint File Size (MB)"),
                color=alt.Color("Model:N", scale=version_scale, legend=None),
                tooltip=["Model", "Parameters", "Size (MB)"],
            )
            .properties(height=255, title="Checkpoint Footprint & Trainable Parameters")
        )
        st.altair_chart(size_chart, width="stretch")
        st.caption("GRU reduces weight count & file size within both 1.0 (21.9%) and 2.0 (20.8%) generations.")

    with c4:
        speed_chart = _style_altair_chart(
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", sort=versions, title="Model Version"),
                y=alt.Y("Gen Speed (chars/s):Q", title="Characters / Second (CPU, Higher Faster)"),
                color=alt.Color("Model:N", scale=version_scale, legend=None),
                tooltip=["Model", "Gen Speed (chars/s)", "Step Latency (ms)"],
            )
            .properties(height=255, title="Warmed @tf.function Autoregressive Speed (CPU)")
        )
        st.altair_chart(speed_chart, width="stretch")
        st.caption("Version 1.0 runs 100 timesteps/char; Version 2.0 runs 160 timesteps/char (+60% depth).")

    sweep = gen_quality.get("temperature_sweep_shared_prompts", {})
    raw_v2 = gen_quality.get("v2_unpenalized_ablation_t0_8", {})
    if sweep:
        st.markdown('<h2 class="section-heading">Generation Diversity Across All Four Versions</h2>', unsafe_allow_html=True)
        div_rows: list[dict[str, Any]] = []
        for temp_key, per_ver in sweep.items():
            for ver in versions:
                if ver in per_ver:
                    r = per_ver[ver]
                    div_rows.append(
                        {
                            "Temperature": f"T={temp_key}",
                            "Model": ver,
                            "Word Diversity (TTR)": round(r["type_token_ratio"], 4),
                            "3-Gram Rep Rate": round(r["repetition_rate_3gram"], 4),
                            "Unique Chars": round(r["unique_chars"], 1),
                        }
                    )
        div_df = pd.DataFrame(div_rows)
        d1, d2 = st.columns(2, gap="large")
        with d1:
            ttr_chart = _style_altair_chart(
                alt.Chart(div_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Temperature:N", title="Sampling Temperature"),
                    y=alt.Y("Word Diversity (TTR):Q", scale=alt.Scale(domain=[0, 1.05])),
                    color=alt.Color("Model:N", scale=version_scale, title=""),
                    xOffset=alt.XOffset("Model:N", sort=versions),
                    tooltip=["Temperature", "Model", "Word Diversity (TTR)", "Unique Chars"],
                )
                .properties(height=270, title="Shared-Prompt Word Diversity (Higher = Diverse)")
            )
            st.altair_chart(ttr_chart, width="stretch")
        with d2:
            rep_chart = _style_altair_chart(
                alt.Chart(div_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Temperature:N", title="Sampling Temperature"),
                    y=alt.Y("3-Gram Rep Rate:Q", title="Repeated 3-Gram Fraction (Lower = Less Loop)"),
                    color=alt.Color("Model:N", scale=version_scale, title=""),
                    xOffset=alt.XOffset("Model:N", sort=versions),
                    tooltip=["Temperature", "Model", "3-Gram Rep Rate"],
                )
                .properties(height=270, title="Character 3-Gram Repetition Rate vs Temperature")
            )
            st.altair_chart(rep_chart, width="stretch")

        if raw_v2:
            st.caption(
                f"Note: Version 2.0 defaults apply Top-K=12 and Repetition Penalty=1.15. "
                f"With unpenalized decoding (Top-K=0, Penalty=1.00) at T=0.8: "
                f"LSTM 2.0 TTR={raw_v2['LSTM 2.0']['type_token_ratio']:.4f} "
                f"(rep {raw_v2['LSTM 2.0']['repetition_rate_3gram']:.4f}), "
                f"GRU 2.0 TTR={raw_v2['GRU 2.0']['type_token_ratio']:.4f} "
                f"(rep {raw_v2['GRU 2.0']['repetition_rate_3gram']:.4f})."
            )

    prompt_cases = gen_quality.get("prompt_cases", [])
    if prompt_cases:
        with st.expander("Inspect Stage 4 Prompt Output Samples (Shakespeare, Modern & Skipped Cases)", expanded=False):
            case_idx = st.selectbox(
                "Evaluation Prompt Case",
                options=list(range(len(prompt_cases))),
                format_func=lambda i: f"{prompt_cases[i]['prompt_id']} — {prompt_cases[i]['category']}",
                key="stage4_sample_case_select",
            )
            chosen_case = prompt_cases[case_idx]
            st.code(chosen_case["prompt"], language=None, wrap_lines=True)
            if chosen_case.get("skipped_models"):
                sk_text = "; ".join(sk["reason"] for sk in chosen_case["skipped_models"])
                st.warning(f"Strict non-substitution skip: {sk_text}")
            avail_vers = [v for v in versions if v in chosen_case.get("outputs", {})]
            for r_start in range(0, len(avail_vers), 2):
                pair = avail_vers[r_start : r_start + 2]
                cols = st.columns(len(pair), gap="medium")
                for col, v_lbl in zip(cols, pair):
                    item = chosen_case["outputs"][v_lbl]
                    met = item["metrics"]
                    with col:
                        st.markdown(f"**{v_lbl}** · `{item['chars_per_second']:.1f} c/s` · TTR `{met['type_token_ratio']:.3f}` · Rep `{met['repetition_rate_3gram']:.3f}`")
                        st.code(item["full_text"], language=None, wrap_lines=True)

    st.markdown('<h2 class="section-heading">Evaluation Methodology & Limitations</h2>', unsafe_allow_html=True)
    m_left, m_right = st.columns(2, gap="large")
    with m_left:
        st.markdown(
            "**Controlled Evaluation Design**\n"
            "- **Strict Vocab & Context Isolation:** Never mixes `65`-char and `96`-char tokenizers or coerces unknown chars.\n"
            f"- **Zero Leakage Filtering:** Excluded `{common_meta.get('v1_overlap_excluded_count', 0):,}` rows matching Version 1.0 train/val, leaving `{common_meta.get('common_leak_free_count', 0):,}` unseen shared-vocab sequences.\n"
            "- **Consistent Seed & Warmup:** Latency & `chars/s` reflect warmed CPU execution across multiple runs."
        )
    with m_right:
        st.markdown(
            "**Known Limitations**\n"
            "- **Compact RNN Capacity:** `115k–156k`-parameter single-layer RNNs are not ChatGPT-equivalent reasoning systems.\n"
            "- **Automated Metrics ≠ Semantics:** Perplexity and TTR reward character confidence/novelty even on invented words.\n"
            "- **Dataset Asymmetry:** Version 1.0 is out-of-domain on modern English inside the common `0..64` split; 1.0 train duration is `Unavailable`."
        )

    stage4_graphs = stage4_bundle.get("graphs", [])
    if stage4_graphs:
        st.markdown('<h2 class="section-heading">Stage 4 Evaluation Visuals</h2>', unsafe_allow_html=True)
        _render_png_grid(stage4_graphs)

    report_texts = cached_load_stage4_report_texts()
    with st.container(horizontal=True, horizontal_alignment="left", gap="small", key="stage4_dl_actions"):
        st.download_button(
            label="Download Stage 4 Results CSV",
            icon=":material/download:",
            data=stage4_bundle["results_df"].to_csv(index=False),
            file_name="stage4_model_evaluation_results.csv",
            mime="text/csv",
            key="stage4_dl_csv",
            on_click="ignore",
        )
        if "report_md" in report_texts:
            st.download_button(
                label="Download Stage 4 Report (.md)",
                icon=":material/description:",
                data=report_texts["report_md"],
                file_name="stage4_model_evaluation_report.md",
                mime="text/markdown",
                key="stage4_dl_report",
                on_click="ignore",
            )


def _render_evaluation_page() -> None:
    """Render Page 3: defaults to Stage 4 4-Model Benchmark with Baseline 1.0 switch."""
    st.markdown('<h1 class="page-heading">Evaluation & Analytics</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">'
        "Compare all four trained model versions (LSTM/GRU 1.0 & 2.0) or inspect the Version 1.0 baseline study."
        "</p>",
        unsafe_allow_html=True,
    )

    stage4_bundle: dict[str, Any] | None = None
    try:
        stage4_bundle = cached_load_stage4_evaluation_bundle()
    except FileNotFoundError:
        stage4_bundle = None
    except Exception:
        stage4_bundle = None

    eval_scope = st.radio(
        "Evaluation Scope",
        options=["All 4 Versions — Stage 4 Evaluation", "Baseline 1.0 Study (11 Graphs)"],
        horizontal=True,
        key="eval_scope_selector",
        help="Switch between the Stage 4 four-model benchmark and the Version 1.0 Shakespeare study.",
    )

    if eval_scope == "All 4 Versions — Stage 4 Evaluation":
        if stage4_bundle is None:
            st.error("Stage 4 evaluation deliverables were not found in results_stage4/. Run `python -m src.stage4_evaluation` first.")
            return
        _render_stage4_evaluation_section(stage4_bundle)
        return

    if stage4_bundle is not None:
        with st.expander("Stage 4 Four-Model Quick Snapshot (LSTM 1.0, GRU 1.0, LSTM 2.0, GRU 2.0)", expanded=False):
            s4_df = stage4_bundle["results_df"][
                [
                    "model_version",
                    "vocab_size",
                    "sequence_length",
                    "total_parameters",
                    "model_file_size_mb",
                    "native_test_loss",
                    "native_test_accuracy",
                    "native_perplexity",
                    "common_aligned100_loss",
                    "generation_chars_per_sec",
                ]
            ].rename(
                columns={
                    "model_version": "Model",
                    "vocab_size": "Vocab",
                    "sequence_length": "Ctx",
                    "total_parameters": "Params",
                    "model_file_size_mb": "Size (MB)",
                    "native_test_loss": "Native Loss",
                    "native_test_accuracy": "Native Acc",
                    "native_perplexity": "Native PPL",
                    "common_aligned100_loss": "Common Loss",
                    "generation_chars_per_sec": "Speed (chars/s)",
                }
            )
            st.dataframe(s4_df, hide_index=True, width="stretch")
            st.caption("Select 'All 4 Versions — Stage 4 Evaluation' above for charts, common leak-free metrics, methodology, and speed benchmarks.")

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

def _default_team_df() -> pd.DataFrame:
    """Return committed baseline team roles with explicit editable placeholders for Stage 1-5 notes."""
    return pd.DataFrame(
        [
            {
                "Member": "Keerthan",
                "Primary Branch": "feature/streamlit-ui",
                "Baseline Role (Committed README)": "Team Lead / Streamlit UI & @tf.function Integration",
                "Stages 1-5 Notes (Editable)": "[Editable placeholder: Add Stages 1-5 updates]",
            },
            {
                "Member": "Deepraj",
                "Primary Branch": "feature/model-engine",
                "Baseline Role (Committed README)": "Model Engine (LSTM & GRU training / generation)",
                "Stages 1-5 Notes (Editable)": "[Editable placeholder: Add Stages 1-5 updates]",
            },
            {
                "Member": "Aditi",
                "Primary Branch": "feature/data-pipeline",
                "Baseline Role (Committed README)": "Data Pipeline (preprocessing & sequence building)",
                "Stages 1-5 Notes (Editable)": "[Editable placeholder: Add Stages 1-5 updates]",
            },
            {
                "Member": "Deepthi",
                "Primary Branch": "feature/evaluation",
                "Baseline Role (Committed README)": "Model Evaluation (metrics, diversity & graphs)",
                "Stages 1-5 Notes (Editable)": "[Editable placeholder: Add Stages 1-5 updates]",
            },
            {
                "Member": "Bharath",
                "Primary Branch": "feature/docs-qa",
                "Baseline Role (Committed README)": "Documentation & QA",
                "Stages 1-5 Notes (Editable)": "[Editable placeholder: Add Stages 1-5 updates]",
            },
        ]
    )


def _reset_team_placeholders() -> None:
    """Restore editable About page team & institution placeholders to defaults."""
    st.session_state["about_team_rows"] = _default_team_df()
    st.session_state.pop("about_team_editor", None)
    st.session_state["about_institution_note"] = (
        "[Editable placeholder: Add Institution / College name, SIC Cohort / Batch ID, and Mentor name]"
    )


def _render_about_page() -> None:
    """Render Page 4: complete Samsung Innovation Campus capstone dossier & references."""
    if "about_team_rows" not in st.session_state:
        st.session_state["about_team_rows"] = _default_team_df()
    if "about_institution_note" not in st.session_state:
        st.session_state["about_institution_note"] = (
            "[Editable placeholder: Add Institution / College name, SIC Cohort / Batch ID, and Mentor name]"
        )

    dataset_catalog = cached_load_project_dataset_catalog()
    v1_ds = dataset_catalog["v1"]
    v2_manifest = dataset_catalog["v2_manifest"]

    try:
        stage4_bundle = cached_load_stage4_evaluation_bundle()
    except Exception:
        stage4_bundle = None

    with st.container():
        st.markdown('<div class="narrow-column">', unsafe_allow_html=True)
        st.markdown('<h1 class="page-heading">About SIC — Neural Text Studio</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="page-subtitle">'
            "<strong>Character-Level Neural Text Generation using LSTM and GRU</strong> — "
            "Samsung Innovation Campus (SIC) Team D Capstone Project comparing recurrent architectures "
            "across Shakespearean (Version 1.0) and multi-domain English/dialogue (Version 2.0) corpora."
            "</p>",
            unsafe_allow_html=True,
        )

        labels = [
            "Samsung Innovation Campus",
            "Team D",
            "Character-Level RNNs",
            "Python 3.13",
            "TensorFlow / Keras",
            "NumPy & Pandas",
            "Streamlit & Altair",
            "Matplotlib",
            "Hugging Face Datasets",
        ]
        st.markdown(
            "".join(f'<span class="tech-pill">{lbl}</span>' for lbl in labels),
            unsafe_allow_html=True,
        )

        st.markdown('<h2 class="section-heading">Project Overview & Training Pipeline</h2>', unsafe_allow_html=True)
        st.markdown(
            "This project models text at the **individual character level** using autoregressive next-character "
            "prediction (`SparseCategoricalCrossentropy(from_logits=True)`). Every input sequence predicts shifted "
            "next-character targets across two preserved model generations:\n"
            "- **Version 1.0 (`LSTM 1.0` & `GRU 1.0`):** Trained on the `65`-character Shakespeare corpus (`100`-char context).\n"
            "- **Version 2.0 (`LSTM 2.0` & `GRU 2.0`):** Built via embedding/output expansion (`96` ASCII chars, preserving IDs `0..64` verbatim) "
            "and verbatim recurrent-weight transfer, then continued-trained on Colab Tesla T4 GPU across Shakespeare, modern English, "
            "and `USER:`/`ASSISTANT:` dialogues (`160`-char context).\n"
            "- **Important Scope Distinction:** These lightweight `115k–156k`-parameter recurrent networks demonstrate character-level style "
            "and sequence modeling locally on CPU/GPU; they do **not** use Transformers or external APIs and are **not** ChatGPT-equivalent systems."
        )

        p_cols = st.columns(5, gap="small")
        for col, step_name in zip(
            p_cols,
            [
                "1. Corpus & Cleaning",
                "2. Vocab & Sequences",
                "3. 1.0 & 2.0 Training",
                "4. Stage 4 Fair Eval",
                "5. Neural Text Studio",
            ],
        ):
            with col:
                st.markdown(f'<div class="pipeline-step">{step_name}</div>', unsafe_allow_html=True)

        st.markdown('<h2 class="section-heading">Model Versions & Architecture Comparison</h2>', unsafe_allow_html=True)
        model_rows: list[dict[str, str]] = []
        for ver_label in ALL_MODEL_VERSIONS:
            spec = MODEL_VERSION_SPECS[ver_label]
            nat_summary = "Unavailable"
            if stage4_bundle is not None and ver_label in stage4_bundle["summary"]["models"]:
                nat = stage4_bundle["summary"]["models"][ver_label]["native_test"]
                nat_summary = f"Loss {nat['test_loss']:.4f} · Acc {nat['test_accuracy']*100:.2f}% · PPL {nat['perplexity']:.2f}"
            model_rows.append(
                {
                    "Version": spec.version_label,
                    "Checkpoint": spec.checkpoint_name,
                    "Vocab": f"{spec.vocab_size} chars",
                    "Context": f"{spec.sequence_length} chars",
                    "Recurrent Layer": f"{spec.architecture}(128, return_sequences=True)",
                    "Parameters": f"{spec.parameter_count:,}",
                    "Native Held-Out Benchmark": nat_summary,
                }
            )
        st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch")

        c_v1, c_v2 = st.columns(2, gap="large")
        with c_v1:
            st.markdown(
                "**Version 1.0 Architecture (Original)**\n"
                "- `Input((100,), int32)` -> `Embedding(65, 128)`\n"
                "- `LSTM(128)` (`148,289` params · `1.726 MB`) vs `GRU(128)` (`115,777` params · `1.354 MB`)\n"
                "- `Dense(65)` logits · local training, early stopping"
            )
        with c_v2:
            st.markdown(
                "**Version 2.0 Architecture (Enhanced Continued Training)**\n"
                "- `Input((160,), int32)` -> `Embedding(96, 128)` (`0..64` warm-started)\n"
                "- `LSTM(128)` (`156,256` params · `1.818 MB`) vs `GRU(128)` (`123,744` params · `1.445 MB`)\n"
                "- `Dense(96)` logits · Colab Tesla T4 GPU (`Adam(3e-4)`), Top-K & repetition controls"
            )

        st.markdown('<h2 class="section-heading">Dataset Sources & Licenses</h2>', unsafe_allow_html=True)
        ds_rows: list[dict[str, str]] = [
            {
                "Dataset Source": v1_ds["dataset_id"],
                "Used In": "Version 1.0 & 2.0",
                "Category": "Literary / Creative",
                "License": v1_ds["license"],
                "Details": (
                    f"{v1_ds['records']:,} records · {v1_ds['cleaned_chars']:,} chars · "
                    f"1.0 split 80/10/10 ({v1_ds['splits']['train']:,} train / {v1_ds['splits']['test']:,} test)"
                ),
            }
        ]
        for key in ("wikitext2", "tinystories", "oasst1"):
            src = v2_manifest.get("sources", {}).get(key)
            if src:
                ds_rows.append(
                    {
                        "Dataset Source": f"{src['hf_id']} ({src.get('config', 'default')})",
                        "Used In": "Version 2.0 Only",
                        "Category": src.get("category", ""),
                        "License": src.get("license", "Verify upstream"),
                        "Details": (
                            f"{src.get('records_total', 0):,} sampled blocks · "
                            f"{src.get('chars_total', 0):,} chars"
                        ),
                    }
                )
        st.dataframe(pd.DataFrame(ds_rows), hide_index=True, width="stretch")
        if v2_manifest.get("splits"):
            sp = v2_manifest["splits"]
            st.caption(
                f"Version 2.0 Combined Splits (`seq_len={v2_manifest.get('sequence_length', 160)}`): "
                f"{sp['train']['num_sequences']:,} train (`stride={sp['train']['stride']}`), "
                f"{sp['val']['num_sequences']:,} val, {sp['test']['num_sequences']:,} test sequences."
            )

        st.markdown('<h2 class="section-heading">Team Contributions (Samsung Innovation Campus · Team D)</h2>', unsafe_allow_html=True)
        st.caption(
            "Baseline Version 1.0 roles reflect committed project records (`README.md` / `docs/meeting_notes.md`). "
            "Cells marked with `[Editable placeholder: ...]` can be updated directly below for presentation without "
            "fabricating unrecorded individual contributions or institutional metadata."
        )
        edited_inst = st.text_input(
            "Institution / Cohort / Mentor Context (Editable)",
            key="about_institution_note",
        )
        _ = edited_inst
        edited_team = st.data_editor(
            st.session_state["about_team_rows"],
            key="about_team_editor",
            hide_index=True,
            width="stretch",
            disabled=["Member", "Primary Branch", "Baseline Role (Committed README)"],
        )
        st.session_state["about_team_rows"] = edited_team
        st.button(
            "Reset Team Placeholders",
            icon=":material/restart_alt:",
            key="about_reset_placeholders_btn",
            on_click=_reset_team_placeholders,
        )

        st.markdown('<h2 class="section-heading">Model Limitations & Scope</h2>', unsafe_allow_html=True)
        lim1, lim2 = st.columns(2, gap="large")
        with lim1:
            st.markdown(
                "**Architectural & Conversational Limits**\n"
                "- **Small Context Horizon:** Limited strictly to `100` (`1.0`) or `160` (`2.0`) recent characters.\n"
                "- **Non-ChatGPT Capability:** Models learn character probabilities and formatting, not factual reasoning or verified Q&A.\n"
                "- **Strict No-Mutation Vocab:** Unsupported chars (`\"`, digits `0,1,2,4-9` in `1.0`; non-ASCII Unicode in `2.0`) are rejected cleanly."
            )
        with lim2:
            st.markdown(
                "**Evaluation & Telemetry Caveats**\n"
                "- **Version 1.0 Train Time:** Marked `Unavailable` because training duration was not logged in `1.0` histories.\n"
                "- **Native vs Common Benchmarks:** Native `1.0` (`110,717` seqs) and `2.0` (`200,285` seqs) test sets are non-comparable; common evaluation (`88,263` unseen `0..64` seqs) places `1.0` out-of-domain on modern prose.\n"
                "- **Automated Text Metrics:** Higher TTR can reflect noisy invented words at high temperatures."
            )

        st.markdown('<h2 class="section-heading">GitHub Repository & Reproducibility</h2>', unsafe_allow_html=True)
        st.markdown(
            f"- **GitHub Repository:** [{PROJECT_GITHUB_URL}]({PROJECT_GITHUB_URL})\n"
            "- **Run Streamlit App Locally:** `streamlit run app/app.py`\n"
            "- **Reproduce Stage 4 Evaluation:** `python -m src.stage4_evaluation`\n"
            "- **Run Automated Test Suite:** `python -m unittest discover -s tests -v`"
        )

        st.divider()
        st.caption(
            "Built with Python, TensorFlow/Keras, NumPy, Pandas, Altair, Matplotlib, and Streamlit · "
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
