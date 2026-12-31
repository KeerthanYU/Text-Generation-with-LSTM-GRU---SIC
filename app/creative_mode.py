"""Natural text generation workspace supporting Original (65) and Enhanced (96) models."""

from __future__ import annotations

import html
from pathlib import Path
import sys
from typing import Any, Callable

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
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
        GenerationResult,
        cached_load_enhanced_model,
        cached_load_enhanced_vocabularies,
        cached_load_model,
        format_comparison_download_txt,
        format_generation_download_txt,
        generate_text_enhanced_for_ui,
        generate_text_with_fallback,
        get_enhanced_preset_prompts,
        validate_enhanced_prompt,
        validate_prompt,
    )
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
        GenerationResult,
        cached_load_enhanced_model,
        cached_load_enhanced_vocabularies,
        cached_load_model,
        format_comparison_download_txt,
        format_generation_download_txt,
        generate_text_enhanced_for_ui,
        generate_text_with_fallback,
        get_enhanced_preset_prompts,
        validate_enhanced_prompt,
        validate_prompt,
    )


BASELINE_PARAM_COUNTS: dict[str, int] = {"LSTM": 148289, "GRU": 115777}
ENHANCED_PARAM_COUNTS: dict[str, int] = {"LSTM": 156256, "GRU": 123744}


def run_generation_for_variant(
    *,
    variant: str,
    mode: str,
    prompt_text: str,
    orig_char_to_id: dict[str, int],
    orig_id_to_char: dict[int, str],
    num_chars: int,
    temperature: float,
    top_k: int = DEFAULT_TOP_K,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    stop_on_sentence_end: bool = False,
    random_seed: int | None,
    use_seed: bool,
) -> dict[str, Any]:
    """Execute single-model or Compare Both generation for Original or Enhanced checkpoints."""
    is_enhanced = variant == VARIANT_ENHANCED
    selected_models = ["LSTM", "GRU"] if mode == "Compare Both" else [mode]
    outputs: dict[str, GenerationResult] = {}

    if is_enhanced:
        enh_c2i, enh_i2c = cached_load_enhanced_vocabularies()
        for model_name in selected_models:
            with st.spinner(f"Generating {num_chars} chars with Enhanced {model_name}..."):
                model = cached_load_enhanced_model(model_name)
                st.session_state["loaded_models"].add(f"{model_name} (Enh)")
                outputs[model_name] = generate_text_enhanced_for_ui(
                    model=model,
                    model_name=model_name,
                    seed_text=prompt_text,
                    char_to_id=enh_c2i,
                    id_to_char=enh_i2c,
                    num_chars=num_chars,
                    temperature=temperature,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    stop_on_sentence_end=stop_on_sentence_end,
                    random_seed=random_seed,
                    use_seed=use_seed,
                )
    else:
        for model_name in selected_models:
            with st.spinner(f"Generating {num_chars} characters with {model_name}..."):
                model = cached_load_model(model_name)
                st.session_state["loaded_models"].add(model_name)
                outputs[model_name] = generate_text_with_fallback(
                    model=model,
                    model_name=model_name,
                    seed_text=prompt_text,
                    char_to_id=orig_char_to_id,
                    id_to_char=orig_id_to_char,
                    num_chars=num_chars,
                    temperature=temperature,
                    random_seed=random_seed,
                    use_seed=use_seed,
                )

    return {
        "variant": variant,
        "mode": mode,
        "prompt": prompt_text.replace("\r\n", "\n"),
        "num_chars": int(num_chars),
        "temperature": float(temperature),
        "top_k": int(top_k) if is_enhanced else 0,
        "repetition_penalty": float(repetition_penalty) if is_enhanced else 1.0,
        "random_seed": int(random_seed) if (use_seed and random_seed is not None) else None,
        "outputs": outputs,
    }


def _render_badge(model_name: str, model_variant: str = "Original", show_params: bool = False) -> None:
    cls = "model-badge-lstm" if model_name == "LSTM" else "model-badge-gru"
    tag = f"{model_name} Enhanced" if model_variant == "Enhanced" else model_name
    counts = ENHANCED_PARAM_COUNTS if model_variant == "Enhanced" else BASELINE_PARAM_COUNTS
    params = f" · {counts[model_name]:,} params" if show_params else ""
    st.markdown(
        f'<span class="model-badge {cls}">{html.escape(tag)}{params}</span>',
        unsafe_allow_html=True,
    )


def render_generated_output_card(
    result: GenerationResult,
    key_prefix: str,
    show_params: bool = False,
) -> None:
    """Render borderless generated text with model metadata, Copy popover, and Download."""
    _render_badge(result.model_name, model_variant=result.model_variant, show_params=show_params)

    safe_seed = html.escape(result.prompt)
    safe_cont = html.escape(result.continuation)
    st.markdown(
        f'<div class="generated-prose">'
        f'<span class="generated-prose-seed">{safe_seed}</span>{safe_cont}'
        f"</div>",
        unsafe_allow_html=True,
    )

    seed_part = f"Seed {result.random_seed}" if result.random_seed is not None else "Random seed"
    meta_parts = [
        f"{result.num_chars_generated} characters",
        f"{result.elapsed_seconds:.2f}s",
        f"Temp {result.temperature:.2f}",
    ]
    if result.model_variant == "Enhanced":
        topk_txt = f"Top-K {result.top_k}" if result.top_k > 0 else "Top-K Off"
        meta_parts.extend([topk_txt, f"Rep {result.repetition_penalty:.2f}", "160 ctx"])
    meta_parts.append(seed_part)

    st.markdown(
        f'<div class="inline-meta">{" · ".join(meta_parts)}</div>',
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
        suffix = "enhanced" if result.model_variant == "Enhanced" else "generated"
        st.download_button(
            label="Download",
            icon=":material/download:",
            data=format_generation_download_txt(result),
            file_name=f"{result.model_name.lower()}_{suffix}_text.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_{result.model_name.lower()}",
            on_click="ignore",
            width="content",
        )


def render_generation_turn(turn_idx: int, turn: dict[str, Any], is_restored: bool = False) -> None:
    """Render user prompt bubble and assistant generation output(s) for a conversation turn."""
    safe_prompt = html.escape(turn["prompt"])
    seed_lbl = f"Seed {turn['random_seed']}" if turn["random_seed"] is not None else "Random"
    restored_tag = " · Restored" if is_restored else ""
    variant_lbl = "Enhanced (96)" if turn.get("variant") == VARIANT_ENHANCED else "Original (65)"
    extra_meta = (
        f" · Top-K {turn.get('top_k', 12)} · Rep {turn.get('repetition_penalty', 1.15):.2f}"
        if turn.get("variant") == VARIANT_ENHANCED
        else ""
    )

    st.markdown(
        f'<div class="user-prompt-row">'
        f'<div class="user-prompt-bubble">{safe_prompt}'
        f'<div class="user-prompt-meta">{turn["mode"]} · {variant_lbl} · '
        f'{turn["num_chars"]} chars · Temp {turn["temperature"]:.2f}{extra_meta} · '
        f'{seed_lbl}{restored_tag}</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    outputs: dict[str, GenerationResult] = turn["outputs"]
    if turn["mode"] == "Compare Both" and "LSTM" in outputs and "GRU" in outputs:
        col_l, col_g = st.columns(2, gap="large")
        with col_l:
            render_generated_output_card(outputs["LSTM"], key_prefix=f"turn_{turn_idx}_l")
        with col_g:
            st.markdown('<div class="compare-col-divider">', unsafe_allow_html=True)
            render_generated_output_card(outputs["GRU"], key_prefix=f"turn_{turn_idx}_g")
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
            render_generated_output_card(res, key_prefix=f"turn_{turn_idx}_{model_key.lower()}")

    st.divider()


def _render_welcome_screen(
    *,
    variant: str,
    orig_presets: dict[str, str],
    on_pick_preset: Callable[[str, str], None],
) -> None:
    """Render centered Gemini-style welcome heading and starter prompt suggestions."""
    if variant == VARIANT_ENHANCED:
        subtitle = (
            "Explore modern English, storytelling, and Shakespeare generation with our "
            "continued-trained 96-char, 160-context LSTM and GRU networks."
        )
        try:
            enh_c2i, _ = cached_load_enhanced_vocabularies()
            active_presets = get_enhanced_preset_prompts(enh_c2i)
        except Exception:
            active_presets = dict(ENHANCED_PRESET_PROMPTS)
        key_prefix = "welcome_enh_preset_"
    else:
        subtitle = (
            "Explore next-character predictions with LSTM and GRU networks trained on the "
            "Shakespeare corpus."
        )
        active_presets = orig_presets
        key_prefix = "welcome_preset_"

    st.markdown(
        '<div class="welcome-wrap">'
        '<h1 class="welcome-title">Generate character-level text</h1>'
        f'<p class="welcome-subtitle">{html.escape(subtitle)}</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="starter_chips"):
        cols = st.columns(len(active_presets))
        for idx, (col, (label, prompt_val)) in enumerate(zip(cols, active_presets.items())):
            with col:
                st.button(
                    label,
                    key=f"{key_prefix}{idx}",
                    on_click=on_pick_preset,
                    args=("prompt_text", prompt_val),
                    width="stretch",
                )


def render_new_generation_workspace(
    *,
    orig_char_to_id: dict[str, int],
    orig_id_to_char: dict[int, str],
    orig_presets: dict[str, str],
    on_pick_preset: Callable[[str, str], None],
    on_randomize_seed: Callable[[str, str], None],
) -> None:
    """Render the complete Natural Text Generation workspace (Original & Enhanced)."""
    conversation_slot = st.container(key="conversation_thread")

    variant = str(st.session_state.get("gen_variant_select", VARIANT_ORIGINAL))
    is_enhanced = variant == VARIANT_ENHANCED

    active_c2i = orig_char_to_id
    active_seq_len = SEQUENCE_LENGTH
    if is_enhanced:
        try:
            active_c2i, _ = cached_load_enhanced_vocabularies()
            active_seq_len = ENHANCED_SEQUENCE_LENGTH
        except FileNotFoundError as file_err:
            st.error(f"Enhanced vocabulary file missing: {file_err}")
            return

    with st.container(border=True, key="prompt_composer"):
        st.radio(
            "Model Version",
            options=[VARIANT_ORIGINAL, VARIANT_ENHANCED],
            horizontal=True,
            key="gen_variant_select",
            label_visibility="collapsed",
        )
        variant = str(st.session_state.get("gen_variant_select", VARIANT_ORIGINAL))
        is_enhanced = variant == VARIANT_ENHANCED
        if is_enhanced:
            active_c2i, _ = cached_load_enhanced_vocabularies()
            active_seq_len = ENHANCED_SEQUENCE_LENGTH
            placeholder = (
                "Enter modern English, a story opening, dialogue, or Shakespeare text "
                "(supports A-Z, a-z, 0-9, quotes, and standard punctuation)..."
            )
        else:
            active_c2i = orig_char_to_id
            active_seq_len = SEQUENCE_LENGTH
            placeholder = "Enter a Shakespeare prompt to continue (e.g., To be, or not to be)..."

        prompt_text = st.text_area(
            "Starting Seed Prompt",
            key="prompt_text",
            height=84,
            label_visibility="collapsed",
            placeholder=placeholder,
        )

        prompt_status = (
            validate_enhanced_prompt(prompt_text, active_c2i, sequence_length=active_seq_len)
            if is_enhanced
            else validate_prompt(prompt_text, active_c2i)
        )
        if not prompt_status.is_valid:
            st.error(prompt_status.error_message)
        elif prompt_status.is_short_prompt:
            st.caption(
                f"{prompt_status.char_count} chars · left-padded with "
                f"{prompt_status.padding_chars_needed} space(s) to {active_seq_len} chars"
            )
        elif prompt_status.truncated_chars > 0:
            st.caption(
                f"{prompt_status.char_count} chars · trailing {active_seq_len} chars used"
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
            cur_topk = int(st.session_state.get("top_k_slider", DEFAULT_TOP_K))
            cur_rep = float(st.session_state.get("rep_penalty_slider", DEFAULT_REPETITION_PENALTY))
            seed_summary = f"Seed {cur_seed}" if cur_use_seed else "Random"
            if is_enhanced:
                topk_lbl = f"Top-K {cur_topk}" if cur_topk > 0 else "Top-K Off"
                popover_label = f"Temp {cur_temp:.1f} · Len {cur_len} · {topk_lbl} · {seed_summary}"
            else:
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
                if is_enhanced:
                    top_k = st.slider(
                        "Top-K Filter (0 disables filtering)",
                        min_value=MIN_TOP_K,
                        max_value=MAX_TOP_K,
                        step=1,
                        key="top_k_slider",
                    )
                    rep_penalty = st.slider(
                        "Repetition Penalty",
                        min_value=MIN_REPETITION_PENALTY,
                        max_value=MAX_REPETITION_PENALTY,
                        step=0.05,
                        key="rep_penalty_slider",
                    )
                    stop_sentence = st.checkbox(
                        "Stop cleanly at sentence ending",
                        key="stop_sentence_checkbox",
                    )
                else:
                    top_k = 0
                    rep_penalty = 1.0
                    stop_sentence = False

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
                        on_click=on_randomize_seed,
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
                turn_result = run_generation_for_variant(
                    variant=variant,
                    mode=mode,
                    prompt_text=prompt_text,
                    orig_char_to_id=orig_char_to_id,
                    orig_id_to_char=orig_id_to_char,
                    num_chars=int(num_chars),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    repetition_penalty=float(rep_penalty),
                    stop_on_sentence_end=bool(stop_sentence),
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

    with conversation_slot:
        history: list[dict[str, Any]] = st.session_state.get("chat_history", [])
        if not history:
            _render_welcome_screen(
                variant=variant,
                orig_presets=orig_presets,
                on_pick_preset=on_pick_preset,
            )
        else:
            active_idx = st.session_state.get("active_turn_index")
            for idx, turn in enumerate(history):
                render_generation_turn(
                    idx,
                    turn,
                    is_restored=(active_idx == idx and len(history) > 1),
                )
