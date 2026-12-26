"""SIC — Neural Text Studio: ChatGPT-inspired Streamlit frontend for LSTM vs GRU."""

from __future__ import annotations

from pathlib import Path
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
        DEFAULT_TEMPERATURE,
        MAX_GEN_LENGTH,
        MAX_RANDOM_SEED,
        MAX_TEMPERATURE,
        MIN_GEN_LENGTH,
        MIN_TEMPERATURE,
        SEQUENCE_LENGTH,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        VOCAB_SIZE,
        GenerationResult,
        cached_load_evaluation_bundle,
        cached_load_model,
        cached_load_vocabularies,
        format_comparison_download_txt,
        format_generation_download_txt,
        generate_text_with_fallback,
        get_preset_prompts,
        validate_prompt,
    )
except ModuleNotFoundError:
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from ui_helpers import (  # type: ignore[no-redef] # noqa: E402
        DEFAULT_GEN_LENGTH,
        DEFAULT_RANDOM_SEED,
        DEFAULT_TEMPERATURE,
        MAX_GEN_LENGTH,
        MAX_RANDOM_SEED,
        MAX_TEMPERATURE,
        MIN_GEN_LENGTH,
        MIN_TEMPERATURE,
        SEQUENCE_LENGTH,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        VOCAB_SIZE,
        GenerationResult,
        cached_load_evaluation_bundle,
        cached_load_model,
        cached_load_vocabularies,
        format_comparison_download_txt,
        format_generation_download_txt,
        generate_text_with_fallback,
        get_preset_prompts,
        validate_prompt,
    )


NAV_PAGES = [
    "New Generation",
    "Model Comparison",
    "Evaluation & Analytics",
    "About Project",
]

MODEL_PARAM_COUNTS = {
    "LSTM": 148289,
    "GRU": 115777,
}


st.set_page_config(
    page_title="SIC — Neural Text Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# SCOPED DESIGN SYSTEM & CSS
# ==========================================

def _inject_studio_css() -> None:
    """Apply restrained, ChatGPT-inspired neutral styling scoped to the app."""
    st.markdown(
        """
        <style>
        /* Main workspace sizing & clean light background */
        .stApp {
            background-color: #FFFFFF;
            color: #111827;
        }
        [data-testid="stAppViewContainer"] > .main .block-container {
            max-width: 980px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        @media (max-width: 900px) {
            [data-testid="stAppViewContainer"] > .main .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }

        /* Dark charcoal sidebar matching modern AI studio aesthetic */
        section[data-testid="stSidebar"] {
            background-color: #171717 !important;
            border-right: 1px solid #2A2A2E;
            min-width: 260px;
            max-width: 290px;
        }
        section[data-testid="stSidebar"] * {
            color: #ECECF1;
        }
        section[data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.10);
            margin: 0.9rem 0;
        }
        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: #FFFFFF !important;
            margin-bottom: 0.15rem;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #9CA3AF !important;
            letter-spacing: 0.03em;
            margin-bottom: 0.9rem;
        }
        .sidebar-section-label {
            font-size: 0.70rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #8E8EA0 !important;
            margin: 0.6rem 0 0.4rem 0;
        }
        .sidebar-spec-list {
            font-size: 0.84rem;
            line-height: 1.65;
            color: #D1D5DB !important;
        }
        .sidebar-footer {
            font-size: 0.78rem;
            line-height: 1.5;
            color: #9CA3AF !important;
            padding-top: 0.4rem;
        }

        /* Sidebar navigation radio styled as clean dark pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.25rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: transparent;
            border-radius: 8px;
            padding: 0.45rem 0.65rem;
            margin: 0;
            transition: background-color 0.15s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: #242428;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background-color: #2D2D32;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none;
        }
        section[data-testid="stSidebar"] button {
            background-color: #212125 !important;
            color: #ECECF1 !important;
            border: 1px solid #34343B !important;
            border-radius: 10px !important;
        }
        section[data-testid="stSidebar"] button:hover {
            background-color: #2C2C32 !important;
            border-color: #4B4B55 !important;
        }

        /* Studio header */
        .studio-topbar {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            border-bottom: 1px solid #E5E7EB;
            padding-bottom: 0.75rem;
            margin-bottom: 1.25rem;
        }
        .studio-title {
            font-size: 1.35rem;
            font-weight: 600;
            color: #111827;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .studio-subtitle {
            font-size: 0.85rem;
            color: #6B7280;
            margin: 0;
        }

        /* Centered welcome hero when chat history is empty */
        .welcome-shell {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 3.5rem 1rem 1.75rem 1rem;
        }
        .welcome-badge {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #4B5563;
            background-color: #F3F4F6;
            border: 1px solid #E5E7EB;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            margin-bottom: 1rem;
        }
        .welcome-heading {
            font-size: 2rem;
            font-weight: 600;
            color: #111827;
            letter-spacing: -0.025em;
            margin: 0 0 0.6rem 0;
        }
        .welcome-copy {
            max-width: 600px;
            font-size: 0.96rem;
            line-height: 1.6;
            color: #4B5563;
            margin: 0 auto 1.25rem auto;
        }

        /* Preset suggestion buttons */
        .st-key-preset_cards button {
            background-color: #F9FAFB !important;
            color: #111827 !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 14px !important;
            padding: 0.75rem 0.9rem !important;
            text-align: left !important;
            font-size: 0.86rem !important;
            min-height: 4.1rem !important;
            transition: background-color 0.15s ease, border-color 0.15s ease !important;
        }
        .st-key-preset_cards button:hover {
            background-color: #F3F4F6 !important;
            border-color: #D1D5DB !important;
        }

        /* Rounded bottom prompt composer */
        .st-key-prompt_composer {
            background-color: #FFFFFF;
            border: 1px solid #D1D5DB !important;
            border-radius: 20px !important;
            padding: 0.9rem 1.05rem 0.85rem 1.05rem !important;
            box-shadow: 0 2px 12px rgba(17, 24, 39, 0.05);
            margin-top: 1.25rem;
        }
        .st-key-prompt_composer textarea {
            background-color: #F9FAFB !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 14px !important;
            color: #111827 !important;
            font-size: 0.95rem !important;
        }
        .st-key-prompt_composer button[kind="primary"] {
            border-radius: 999px !important;
            background-color: #111827 !important;
            color: #FFFFFF !important;
            border: none !important;
            font-weight: 500 !important;
        }
        .st-key-prompt_composer button[kind="primary"]:hover:not(:disabled) {
            background-color: #1F2937 !important;
        }
        .st-key-prompt_composer button[kind="primary"]:disabled {
            background-color: #E5E7EB !important;
            color: #9CA3AF !important;
        }

        /* Rounded neutral buttons & chat messages */
        [data-testid="stChatMessage"] {
            background-color: #FAFAFB;
            border: 1px solid #ECEEF2;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.85rem;
        }
        .model-label-pill {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            color: #111827;
            background-color: #F3F4F6;
            border: 1px solid #E5E7EB;
            border-radius: 999px;
            padding: 0.18rem 0.6rem;
            margin-bottom: 0.5rem;
        }
        .meta-line {
            font-size: 0.80rem;
            color: #6B7280;
            margin: 0.35rem 0 0.55rem 0;
        }
        .stDownloadButton button {
            border-radius: 10px !important;
            border: 1px solid #D1D5DB !important;
            background-color: #FFFFFF !important;
            color: #111827 !important;
            font-size: 0.84rem !important;
        }
        .stDownloadButton button:hover {
            background-color: #F3F4F6 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# SESSION STATE & SIDEBAR NAVIGATION
# ==========================================

def _init_session_state(presets: dict[str, str]) -> None:
    """Initialize Streamlit session state defaults safely across page navigation."""
    default_prompt = next(iter(presets.values()), "To be, or not to be")

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "New Generation"
    if "prompt_text" not in st.session_state:
        st.session_state["prompt_text"] = default_prompt
    if "compare_prompt_text" not in st.session_state:
        st.session_state["compare_prompt_text"] = default_prompt
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "last_generation" not in st.session_state:
        st.session_state["last_generation"] = None
    if "last_comparison" not in st.session_state:
        st.session_state["last_comparison"] = None


def _start_new_conversation() -> None:
    """Reset conversation turns cleanly without unloading cached models."""
    st.session_state["chat_history"] = []
    st.session_state["last_generation"] = None
    st.session_state["nav_page"] = "New Generation"


def _apply_prompt_preset(target_key: str, prompt_value: str) -> None:
    """Populate the target prompt input with a preset Shakespeare prompt."""
    st.session_state[target_key] = prompt_value


def _render_sidebar(char_to_id: dict[str, int]) -> str:
    """Render the dark charcoal navigation sidebar and project reference."""
    with st.sidebar:
        st.markdown('<div class="sidebar-brand-title">SIC Neural Text Studio</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-brand-sub">LSTM × GRU</div>', unsafe_allow_html=True)

        if st.session_state.get("chat_history"):
            st.button(
                "+ New Generation",
                key="sidebar_reset_chat",
                on_click=_start_new_conversation,
                width="stretch",
            )

        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)
        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="sidebar-section-label">Model Information</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sidebar-spec-list">'
            f"LSTM — {MODEL_PARAM_COUNTS['LSTM']:,} parameters<br>"
            f"GRU — {MODEL_PARAM_COUNTS['GRU']:,} parameters<br>"
            f"Vocabulary — {VOCAB_SIZE} characters<br>"
            f"Context Length — {SEQUENCE_LENGTH} characters"
            f"</div>",
            unsafe_allow_html=True,
        )

        with st.expander("Supported Characters (65)", expanded=False):
            printable = []
            for ch in char_to_id:
                if ch == "\n":
                    printable.append("\\n")
                elif ch == " ":
                    printable.append("<space>")
                else:
                    printable.append(ch)
            st.code(" ".join(printable), language=None, wrap_lines=True)

        st.divider()
        st.markdown(
            '<div class="sidebar-footer">'
            "<strong>Samsung Innovation Campus</strong><br>"
            "Team D Project"
            "</div>",
            unsafe_allow_html=True,
        )

    return str(selected_page)


def _render_studio_header() -> None:
    """Render the restrained studio header bar."""
    st.markdown(
        '<div class="studio-topbar">'
        '<h1 class="studio-title">SIC — Neural Text Studio</h1>'
        '<p class="studio-subtitle">Character-Level Text Generation using LSTM and GRU</p>'
        "</div>",
        unsafe_allow_html=True,
    )


# ==========================================
# SHARED GENERATION EXECUTION & MESSAGE CARDS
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
    """Load cached model(s) and generate text via generate_text_with_fallback."""
    selected_models = ["LSTM", "GRU"] if mode == "Compare Both" else [mode]
    outputs: dict[str, GenerationResult] = {}

    for model_name in selected_models:
        with st.spinner(f"Running {model_name} ({num_chars} characters)..."):
            model = cached_load_model(model_name)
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
        "num_chars": num_chars,
        "temperature": temperature,
        "random_seed": random_seed if use_seed else None,
        "outputs": outputs,
    }


def _render_assistant_response_card(
    result: GenerationResult,
    key_prefix: str,
    show_param_count: bool = False,
) -> None:
    """Render one model's generated text, timing metadata, copy block, and .txt download."""
    param_note = (
        f" · {MODEL_PARAM_COUNTS[result.model_name]:,} params"
        if show_param_count
        else ""
    )
    st.markdown(
        f'<span class="model-label-pill">{result.model_name} · {result.checkpoint_name}{param_note}</span>',
        unsafe_allow_html=True,
    )

    st.code(result.full_text, language=None, wrap_lines=True)

    seed_txt = f"Seed {result.random_seed}" if result.random_seed is not None else "Random seed"
    st.markdown(
        f'<div class="meta-line">'
        f"Generation time: <strong>{result.elapsed_seconds:.3f} s</strong> "
        f"({result.chars_per_second:.1f} chars/s) · "
        f"Characters generated: <strong>{result.num_chars_generated}</strong> · "
        f"Temperature: {result.temperature} · {seed_txt} · "
        f"TTR: {result.metrics['type_token_ratio']:.3f}"
        f"</div>",
        unsafe_allow_html=True,
    )

    col_exp, col_dl = st.columns([2, 1])
    with col_exp:
        with st.expander("View Prompt vs Continuation", expanded=False):
            st.caption("Hover the output block above and click its copy icon to copy.")
            st.markdown("**Prompt**")
            st.code(result.prompt, language=None, wrap_lines=True)
            st.markdown("**Continuation**")
            st.code(result.continuation, language=None, wrap_lines=True)
    with col_dl:
        st.download_button(
            label=f"Download {result.model_name} (.txt)",
            data=format_generation_download_txt(result),
            file_name=f"{result.model_name.lower()}_generated_text.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_{result.model_name.lower()}",
            on_click="ignore",
            width="stretch",
        )


def _render_conversation_turn(turn_idx: int, turn: dict[str, Any]) -> None:
    """Render one user prompt turn and its corresponding assistant response(s)."""
    seed_label = f"Seed {turn['random_seed']}" if turn["random_seed"] is not None else "Random"
    with st.chat_message("user"):
        st.text(turn["prompt"])
        st.caption(
            f"Mode: {turn['mode']} · Length: {turn['num_chars']} chars · "
            f"Temp: {turn['temperature']} · {seed_label}"
        )

    outputs: dict[str, GenerationResult] = turn["outputs"]
    if turn["mode"] == "Compare Both" and "LSTM" in outputs and "GRU" in outputs:
        col_l, col_g = st.columns(2)
        with col_l:
            with st.chat_message("assistant"):
                _render_assistant_response_card(outputs["LSTM"], key_prefix=f"turn_{turn_idx}_l")
        with col_g:
            with st.chat_message("assistant"):
                _render_assistant_response_card(outputs["GRU"], key_prefix=f"turn_{turn_idx}_g")

        st.caption(
            "Both models ran under identical prompt, length, temperature, and seed settings. "
            "Identical seeds provide controlled sampling per model and do not guarantee identical "
            "generated text across different architectures."
        )
        st.download_button(
            label="Download Combined Comparison (.txt)",
            data=format_comparison_download_txt(outputs["LSTM"], outputs["GRU"]),
            file_name=f"lstm_vs_gru_turn_{turn_idx + 1}.txt",
            mime="text/plain",
            key=f"turn_{turn_idx}_dl_combined",
            on_click="ignore",
        )
    else:
        for model_key, res in outputs.items():
            with st.chat_message("assistant"):
                _render_assistant_response_card(
                    res,
                    key_prefix=f"turn_{turn_idx}_{model_key.lower()}",
                )


# ==========================================
# PAGE 1: NEW GENERATION (CHATGPT-INSPIRED)
# ==========================================

def _render_welcome_screen(presets: dict[str, str]) -> None:
    """Render the centered empty-state hero and three clickable preset prompts."""
    st.markdown(
        '<div class="welcome-shell">'
        '<div class="welcome-badge">Shakespeare Corpus · 65-Char Vocab · 100-Char Context</div>'
        '<h2 class="welcome-heading">What would you like to generate?</h2>'
        '<p class="welcome-copy">'
        "Enter a starting prompt below or pick a Shakespeare line to generate text "
        "character by character with trained <strong>LSTM</strong> (148,289 params) and "
        "<strong>GRU</strong> (115,777 params) models."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="preset_cards"):
        cols = st.columns(len(presets))
        for idx, (col, (label, prompt_val)) in enumerate(zip(cols, presets.items())):
            with col:
                st.button(
                    label,
                    key=f"welcome_preset_{idx}",
                    on_click=_apply_prompt_preset,
                    args=("prompt_text", prompt_val),
                    width="stretch",
                )


def _render_prompt_composer(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
) -> None:
    """Render the wide, rounded bottom prompt composer with compact settings."""
    with st.container(border=True, key="prompt_composer"):
        prompt_text = st.text_area(
            "Starting Seed Prompt",
            key="prompt_text",
            height=90,
            label_visibility="collapsed",
            placeholder="Write a Shakespeare-style prompt (e.g., To be, or not to be)...",
        )

        prompt_status = validate_prompt(prompt_text, char_to_id)
        if not prompt_status.is_valid:
            st.error(prompt_status.error_message)
        elif prompt_status.is_short_prompt:
            st.caption(
                f"{prompt_status.char_count} chars — left-padded with "
                f"{prompt_status.padding_chars_needed} space(s) to reach {SEQUENCE_LENGTH} chars."
            )
        elif prompt_status.truncated_chars > 0:
            st.caption(
                f"{prompt_status.char_count} chars — trailing {SEQUENCE_LENGTH} chars used as context."
            )

        with st.expander("Generation Settings", expanded=False):
            s_col1, s_col2, s_col3 = st.columns([2, 2, 1.5])
            with s_col1:
                num_chars = st.slider(
                    "Generation Length (characters)",
                    min_value=MIN_GEN_LENGTH,
                    max_value=MAX_GEN_LENGTH,
                    value=DEFAULT_GEN_LENGTH,
                    step=STEP_GEN_LENGTH,
                    key="gen_length_slider",
                )
            with s_col2:
                temperature = st.slider(
                    "Sampling Temperature",
                    min_value=MIN_TEMPERATURE,
                    max_value=MAX_TEMPERATURE,
                    value=DEFAULT_TEMPERATURE,
                    step=STEP_TEMPERATURE,
                    key="temperature_slider",
                    help="Lower values are more conservative; higher values increase diversity.",
                )
            with s_col3:
                use_seed = st.checkbox(
                    "Fix Random Seed",
                    value=True,
                    key="use_seed_checkbox",
                )
                seed_value = st.number_input(
                    "Random Seed",
                    min_value=0,
                    max_value=MAX_RANDOM_SEED,
                    value=DEFAULT_RANDOM_SEED,
                    step=1,
                    disabled=not use_seed,
                    key="seed_input",
                )

        act_col1, act_col2 = st.columns([3, 1])
        with act_col1:
            mode = st.radio(
                "Model",
                options=["LSTM", "GRU", "Compare Both"],
                horizontal=True,
                key="model_mode",
                label_visibility="collapsed",
            )
        with act_col2:
            generate_clicked = st.button(
                "Generate",
                type="primary",
                disabled=not prompt_status.is_valid,
                width="stretch",
                key="generate_button",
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
    """Render the default ChatGPT-inspired conversation workspace."""
    conversation_area = st.container()
    _render_prompt_composer(char_to_id, id_to_char)

    with conversation_area:
        history: list[dict[str, Any]] = st.session_state["chat_history"]
        if not history:
            _render_welcome_screen(presets)
        else:
            for idx, turn in enumerate(history):
                _render_conversation_turn(idx, turn)


# ==========================================
# PAGE 2: MODEL COMPARISON
# ==========================================

def _on_compare_preset_change(presets: dict[str, str]) -> None:
    """Update comparison prompt only when the comparison preset dropdown changes."""
    selected = st.session_state.get("compare_preset_select")
    if selected in presets:
        st.session_state["compare_prompt_text"] = presets[selected]


def _render_model_comparison_page(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    presets: dict[str, str],
) -> None:
    """Render a dedicated side-by-side LSTM vs GRU comparison page."""
    st.subheader("Model Comparison — LSTM vs GRU")
    st.markdown(
        "Compare **LSTM** (`148,289` parameters) and **GRU** (`115,777` parameters) side-by-side "
        "on identical prompts, generation lengths, temperatures, and random seeds."
    )

    with st.container(border=True):
        p_col, b_col = st.columns([3, 1])
        with p_col:
            st.selectbox(
                "Preset Prompt",
                options=["Custom prompt", *presets.keys()],
                key="compare_preset_select",
                on_change=_on_compare_preset_change,
                args=(presets,),
            )

            comp_prompt = st.text_area(
                "Comparison Prompt",
                key="compare_prompt_text",
                height=85,
            )
            comp_status = validate_prompt(comp_prompt, char_to_id)
            if not comp_status.is_valid:
                st.error(comp_status.error_message)
        with b_col:
            comp_len = st.slider(
                "Length",
                min_value=MIN_GEN_LENGTH,
                max_value=MAX_GEN_LENGTH,
                value=DEFAULT_GEN_LENGTH,
                step=STEP_GEN_LENGTH,
                key="compare_len_slider",
            )
            comp_temp = st.slider(
                "Temperature",
                min_value=MIN_TEMPERATURE,
                max_value=MAX_TEMPERATURE,
                value=DEFAULT_TEMPERATURE,
                step=STEP_TEMPERATURE,
                key="compare_temp_slider",
            )
            comp_use_seed = st.checkbox("Fix Seed", value=True, key="compare_use_seed")
            comp_seed = st.number_input(
                "Seed",
                min_value=0,
                max_value=MAX_RANDOM_SEED,
                value=DEFAULT_RANDOM_SEED,
                step=1,
                disabled=not comp_use_seed,
                key="compare_seed_input",
            )

        run_compare = st.button(
            "Compare LSTM & GRU",
            type="primary",
            disabled=not comp_status.is_valid,
            width="stretch",
            key="compare_run_button",
        )

    if run_compare and comp_status.is_valid:
        try:
            st.session_state["last_comparison"] = _run_generation_request(
                mode="Compare Both",
                prompt_text=comp_prompt,
                char_to_id=char_to_id,
                id_to_char=id_to_char,
                num_chars=int(comp_len),
                temperature=float(comp_temp),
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

        st.divider()
        st.info(
            "Controlled sampling note: both models ran with the same prompt, length, temperature, "
            "and seed. Identical seeds control RNG repeatability per model rather than guaranteeing "
            "identical generated text between LSTM and GRU."
        )

        col_l, col_g = st.columns(2)
        with col_l:
            _render_assistant_response_card(
                lstm_res,
                key_prefix="comp_page_lstm",
                show_param_count=True,
            )
        with col_g:
            _render_assistant_response_card(
                gru_res,
                key_prefix="comp_page_gru",
                show_param_count=True,
            )

        summary_rows = [
            {"Metric": "Model Parameters", "LSTM": f"{MODEL_PARAM_COUNTS['LSTM']:,}", "GRU": f"{MODEL_PARAM_COUNTS['GRU']:,}"},
            {"Metric": "Generation Time (s)", "LSTM": f"{lstm_res.elapsed_seconds:.3f}", "GRU": f"{gru_res.elapsed_seconds:.3f}"},
            {"Metric": "Speed (chars/s)", "LSTM": f"{lstm_res.chars_per_second:.1f}", "GRU": f"{gru_res.chars_per_second:.1f}"},
            {"Metric": "Characters Generated", "LSTM": str(lstm_res.num_chars_generated), "GRU": str(gru_res.num_chars_generated)},
            {"Metric": "Word Diversity (TTR)", "LSTM": f"{lstm_res.metrics['type_token_ratio']:.4f}", "GRU": f"{gru_res.metrics['type_token_ratio']:.4f}"},
            {"Metric": "3-Gram Repetition Rate", "LSTM": f"{lstm_res.metrics['repetition_rate_3gram']:.4f}", "GRU": f"{gru_res.metrics['repetition_rate_3gram']:.4f}"},
        ]
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

        st.download_button(
            label="Download Combined Comparison (.txt)",
            data=format_comparison_download_txt(lstm_res, gru_res),
            file_name="lstm_vs_gru_comparison.txt",
            mime="text/plain",
            key="comp_page_dl_combined",
            on_click="ignore",
            width="stretch",
        )
    else:
        st.caption("Run a comparison above or select Compare Both on New Generation to view outputs.")


# ==========================================
# PAGE 3: EVALUATION & ANALYTICS
# ==========================================

def _render_history_charts(histories: dict[str, dict[str, Any]]) -> None:
    """Plot clean interactive epoch curves for training and validation loss/accuracy."""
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
            loss_rows.append({"Epoch": ep, "Series": f"{model_name} Val", "Loss": va_l})
            acc_rows.append({"Epoch": ep, "Series": f"{model_name} Train", "Accuracy": tr_a})
            acc_rows.append({"Epoch": ep, "Series": f"{model_name} Val", "Accuracy": va_a})

    color_scale = alt.Scale(
        domain=["LSTM Train", "LSTM Val", "GRU Train", "GRU Val"],
        range=["#1F2937", "#6B7280", "#2563EB", "#93C5FD"],
    )

    col_loss, col_acc = st.columns(2)
    with col_loss:
        chart_loss = (
            alt.Chart(pd.DataFrame(loss_rows))
            .mark_line(point=True)
            .encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Loss:Q", title="Cross-Entropy Loss (nats)", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=color_scale, title="Curve"),
                tooltip=["Epoch", "Series", alt.Tooltip("Loss:Q", format=".4f")],
            )
            .properties(height=300, title="Training & Validation Loss")
        )
        st.altair_chart(chart_loss, width="stretch")

    with col_acc:
        chart_acc = (
            alt.Chart(pd.DataFrame(acc_rows))
            .mark_line(point=True)
            .encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Accuracy:Q", title="Character Accuracy", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=color_scale, title="Curve"),
                tooltip=["Epoch", "Series", alt.Tooltip("Accuracy:Q", format=".4f")],
            )
            .properties(height=300, title="Training & Validation Accuracy")
        )
        st.altair_chart(chart_acc, width="stretch")


def _render_temperature_analytics(generation_analysis: dict[str, Any]) -> None:
    """Display committed temperature diversity metrics and bar charts."""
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
    st.dataframe(summary_df, hide_index=True, width="stretch")

    model_colors = alt.Scale(domain=["LSTM", "GRU"], range=["#1F2937", "#2563EB"])
    c_ttr, c_rep = st.columns(2)
    with c_ttr:
        ttr_chart = (
            alt.Chart(summary_df)
            .mark_bar()
            .encode(
                x=alt.X("Temperature:N", title="Temperature"),
                y=alt.Y("Word Diversity (TTR):Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N", scale=model_colors),
                xOffset="Model:N",
                tooltip=["Temperature", "Model", "Word Diversity (TTR)", "Known Word Ratio"],
            )
            .properties(height=270, title="Word Diversity (TTR) vs Temperature")
        )
        st.altair_chart(ttr_chart, width="stretch")

    with c_rep:
        rep_chart = (
            alt.Chart(summary_df)
            .mark_bar()
            .encode(
                x=alt.X("Temperature:N", title="Temperature"),
                y=alt.Y("3-Gram Rep Rate:Q"),
                color=alt.Color("Model:N", scale=model_colors),
                xOffset="Model:N",
                tooltip=["Temperature", "Model", "3-Gram Rep Rate", "Unique Chars"],
            )
            .properties(height=270, title="3-Gram Repetition Rate vs Temperature")
        )
        st.altair_chart(rep_chart, width="stretch")


def _render_evaluation_page() -> None:
    """Render the Evaluation & Analytics page from committed project artifacts."""
    st.subheader("Evaluation & Analytics")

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

    lstm_m = comp_metrics["LSTM"]
    gru_m = comp_metrics["GRU"]
    meta = comp_metrics.get("evaluation_metadata", {})

    st.caption(
        f"Evaluated on {meta.get('test_sequences', 110717):,} unseen test sequences "
        f"(fingerprint `{meta.get('test_dataset_fingerprint', 'N/A')}`) using "
        "`LSTM_best.keras` and `GRU_best.keras`."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Test Loss (GRU / LSTM)", f"{gru_m['test_loss']:.4f}", f"LSTM {lstm_m['test_loss']:.4f}", delta_color="off")
    k2.metric("Test Accuracy", f"{gru_m['test_accuracy']:.4f}", f"LSTM {lstm_m['test_accuracy']:.4f}", delta_color="off")
    k3.metric("Perplexity (GRU / LSTM)", f"{gru_m['perplexity']:.4f}", f"LSTM {lstm_m['perplexity']:.4f}", delta_color="off")
    k4.metric("Parameters (GRU / LSTM)", f"{gru_m['total_parameters']:,}", f"LSTM {lstm_m['total_parameters']:,}", delta_color="off")
    k5.metric("Checkpoint Size", f"{gru_m['model_file_size_mb']:.3f} MB", f"LSTM {lstm_m['model_file_size_mb']:.3f} MB", delta_color="off")

    st.markdown("#### Committed Model Comparison (`results/comparison.csv`)")
    st.dataframe(comp_df, hide_index=True, width="stretch")
    st.info(
        "**Training Time:** `Unavailable` — training duration was not recorded in "
        "`src/train_models.py` or `models/*_history.json`."
    )

    st.markdown("#### Training & Validation Progression")
    _render_history_charts(histories)

    st.markdown("#### Generation Diversity Metrics")
    _render_temperature_analytics(gen_analysis)

    st.markdown("#### Saved Evaluation Graphs (11)")
    categories = ["Test Performance", "Efficiency & Size", "Training Dynamics", "Generation Behavior"]
    for idx, category in enumerate(categories):
        cat_graphs = [g for g in graphs if g["category"] == category]
        if not cat_graphs:
            continue
        with st.expander(f"{category} ({len(cat_graphs)} graphs)", expanded=(idx == 0)):
            for i in range(0, len(cat_graphs), 2):
                cols = st.columns(2)
                for col, graph in zip(cols, cat_graphs[i:i + 2]):
                    with col:
                        st.markdown(f"**{graph['title']}**")
                        st.image(str(graph["path"]), caption=graph["caption"], width="stretch")


# ==========================================
# PAGE 4: ABOUT PROJECT
# ==========================================

def _render_about_page() -> None:
    """Render verified project, architecture, dataset, and team documentation."""
    st.subheader("About Project")

    st.markdown(
        "#### Project Overview\n"
        "**SIC — Neural Text Studio** is the Samsung Innovation Campus (SIC) Team D capstone "
        "interface for **Character-Level Text Generation using LSTM and GRU**. The project "
        "trains and compares two recurrent neural network architectures on the same Shakespeare "
        "dataset and integrates the trained checkpoints into an interactive application."
    )

    st.markdown(
        "#### Character-Level Text Generation\n"
        "Instead of predicting whole words, the models operate character by character over a "
        "sorted **65-character** vocabulary (`\\n`, space, punctuation, `'3'`, `A–Z`, `a–z`). "
        "Given a **100-character** context window, the model outputs raw next-character logits "
        "at each step, scales them by temperature, and samples the next character iteratively."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            "#### LSTM Architecture (`LSTM_Model`)\n"
            "- **Input:** `(None, 100)` (`int32`)\n"
            "- **Embedding:** `input_dim=65`, `output_dim=128` (`8,320` params)\n"
            "- **Recurrent Layer:** `LSTM(128, return_sequences=True)` (`131,584` params)\n"
            "- **Output Layer:** `Dense(65, activation='linear')` (`8,385` params)\n"
            "- **Total Parameters:** `148,289` (`1.726 MB` `.keras`)\n"
            "- **Best Checkpoint:** Epoch `2` (early stopped after `5` epochs)"
        )
    with col_b:
        st.markdown(
            "#### GRU Architecture (`GRU_Model`)\n"
            "- **Input:** `(None, 100)` (`int32`)\n"
            "- **Embedding:** `input_dim=65`, `output_dim=128` (`8,320` params)\n"
            "- **Recurrent Layer:** `GRU(128, return_sequences=True)` (`99,072` params)\n"
            "- **Output Layer:** `Dense(65, activation='linear')` (`8,385` params)\n"
            "- **Total Parameters:** `115,777` (`1.354 MB` `.keras`, `21.92%` fewer params)\n"
            "- **Best Checkpoint:** Epoch `1` (early stopped after `4` epochs)"
        )

    st.markdown(
        "#### Dataset & Preprocessing\n"
        "- **Dataset:** `sarnab/Shakespeare_Corpus` (`shakespeare.csv`, `7,222` records, `1,108,170` cleaned characters)\n"
        "- **Vocabulary Size:** `65` unique characters (`char_to_id.json` / `id_to_char.json`)\n"
        "- **Sequence Length & Stride:** `100` characters, stride `1`, `int32`\n"
        "- **Contiguous Split (`80:10:10`):** Training `(886,436, 100)`, Validation `(110,717, 100)`, Testing `(110,717, 100)`"
    )

    st.markdown("#### Team D — Samsung Innovation Campus")
    team_df = pd.DataFrame(
        [
            {"Team Member": "Keerthan", "Branch": "feature/streamlit-ui", "Responsibility": "Streamlit UI and Integration"},
            {"Team Member": "Deepraj", "Branch": "feature/model-engine", "Responsibility": "LSTM and GRU Implementation"},
            {"Team Member": "Aditi", "Branch": "feature/data-pipeline", "Responsibility": "Dataset Processing"},
            {"Team Member": "Deepthi", "Branch": "feature/evaluation", "Responsibility": "Model Evaluation"},
            {"Team Member": "Bharath", "Branch": "feature/docs-qa", "Responsibility": "Documentation and Quality Assurance"},
        ]
    )
    st.dataframe(team_df, hide_index=True, width="stretch")


# ==========================================
# MAIN ENTRYPOINT
# ==========================================

def main() -> None:
    """Run the redesigned SIC — Neural Text Studio application."""
    _inject_studio_css()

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
    active_page = _render_sidebar(char_to_id)
    _render_studio_header()

    if active_page == "New Generation":
        _render_new_generation_page(char_to_id, id_to_char, presets)
    elif active_page == "Model Comparison":
        _render_model_comparison_page(char_to_id, id_to_char, presets)
    elif active_page == "Evaluation & Analytics":
        _render_evaluation_page()
    else:
        _render_about_page()


if __name__ == "__main__":
    main()
