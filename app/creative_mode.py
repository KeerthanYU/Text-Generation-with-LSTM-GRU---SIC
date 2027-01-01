"""Natural text generation workspace styled as an editorial letterpress studio."""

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
    from app.theme import (  # noqa: E402
        SPRIG_SVG,
        render_editorial_marquee,
        render_model_cards_grid,
        render_section_heading,
        rotating_seal_svg,
    )
    from app.ui_helpers import (  # noqa: E402
        ALL_MODEL_VERSIONS,
        DEFAULT_GEN_LENGTH,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REPETITION_PENALTY,
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        ENHANCED_PRESET_PROMPTS,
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
        NEW_GEN_SELECTOR_OPTIONS,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        GenerationResult,
        cached_load_enhanced_vocabularies,
        format_generation_download_txt,
        format_multi_comparison_download_txt,
        generate_for_model_version,
        get_enhanced_preset_prompts,
        get_model_version_spec,
        validate_prompt_per_model_version,
    )
except ModuleNotFoundError:
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from theme import (  # type: ignore[no-redef] # noqa: E402
        SPRIG_SVG,
        render_editorial_marquee,
        render_model_cards_grid,
        render_section_heading,
        rotating_seal_svg,
    )
    from ui_helpers import (  # type: ignore[no-redef] # noqa: E402
        ALL_MODEL_VERSIONS,
        DEFAULT_GEN_LENGTH,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REPETITION_PENALTY,
        DEFAULT_TEMPERATURE,
        DEFAULT_TOP_K,
        ENHANCED_PRESET_PROMPTS,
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
        NEW_GEN_SELECTOR_OPTIONS,
        STEP_GEN_LENGTH,
        STEP_TEMPERATURE,
        GenerationResult,
        cached_load_enhanced_vocabularies,
        format_generation_download_txt,
        format_multi_comparison_download_txt,
        generate_for_model_version,
        get_enhanced_preset_prompts,
        get_model_version_spec,
        validate_prompt_per_model_version,
    )


def _clear_prompt_input() -> None:
    """Clear the prompt desk text cleanly via callback."""
    st.session_state["prompt_text"] = ""


def run_generation_for_versions(
    *,
    mode_label: str,
    version_labels: list[str],
    prompt_text: str,
    num_chars: int,
    temperature: float,
    top_k: int = DEFAULT_TOP_K,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    stop_on_sentence_end: bool = False,
    random_seed: int | None,
    use_seed: bool,
) -> dict[str, Any]:
    """Validate per model and run only eligible versions using isolated vocabs/models."""
    mixed = validate_prompt_per_model_version(
        prompt_text,
        version_labels,
        use_streamlit_cache=True,
    )
    if not mixed.has_any_valid:
        raise ValueError(mixed.summary_error_message or "No selected model supports this prompt.")

    outputs: dict[str, GenerationResult] = {}
    has_v2 = any(get_model_version_spec(v).generation == "2.0" for v in mixed.eligible_versions)

    for ver in mixed.eligible_versions:
        spec = get_model_version_spec(ver)
        with st.spinner(f"Composing {num_chars} characters with {spec.version_label}..."):
            outputs[spec.version_label] = generate_for_model_version(
                spec.version_label,
                prompt_text=prompt_text,
                num_chars=num_chars,
                temperature=temperature,
                top_k=top_k if spec.generation == "2.0" else 0,
                repetition_penalty=repetition_penalty if spec.generation == "2.0" else 1.0,
                stop_on_sentence_end=stop_on_sentence_end if spec.generation == "2.0" else False,
                random_seed=random_seed,
                use_seed=use_seed,
                use_streamlit_cache=True,
            )
            st.session_state["loaded_models"].add(spec.version_label)

    skipped_payload = [
        {
            "version_label": s.version_label,
            "checkpoint_name": s.checkpoint_name,
            "vocab_size": s.vocab_size,
            "unsupported_chars": list(s.unsupported_chars),
            "reason": s.reason,
        }
        for s in mixed.skipped_models
    ]

    return {
        "mode": mode_label,
        "requested_versions": [get_model_version_spec(v).version_label for v in dict.fromkeys(version_labels)],
        "versions": list(mixed.eligible_versions),
        "skipped": skipped_payload,
        "prompt": mixed.normalized_prompt,
        "num_chars": int(num_chars),
        "temperature": float(temperature),
        "top_k": int(top_k) if has_v2 else 0,
        "repetition_penalty": float(repetition_penalty) if has_v2 else 1.0,
        "random_seed": int(random_seed) if (use_seed and random_seed is not None) else None,
        "outputs": outputs,
    }


def _badge_markup(result: GenerationResult, show_params: bool = False) -> str:
    cls = "model-badge-lstm" if result.model_name == "LSTM" else "model-badge-gru"
    version_tag = result.model_version or result.model_name
    spec = MODEL_VERSION_SPECS.get(version_tag)
    if show_params and spec is not None:
        tag_text = f"{version_tag} · {spec.parameter_count:,} params"
    else:
        tag_text = version_tag
    return f'<span class="model-badge {cls}">{html.escape(tag_text)}</span>'


def render_generated_output_card(
    result: GenerationResult,
    key_prefix: str,
    show_params: bool = False,
) -> None:
    """Render an archival printed dispatch slip with tabular telemetry & Copy/Download pills."""
    version_tag = result.model_version or result.model_name
    spec = MODEL_VERSION_SPECS.get(version_tag)
    seed_part = f"Seed {result.random_seed}" if result.random_seed is not None else "Random seed"
    meta_parts = [
        f"{result.num_chars_generated} characters",
        f"{result.elapsed_seconds:.2f}s ({result.chars_per_second:.1f} chars/s)",
        f"Temp {result.temperature:.2f}",
    ]
    if spec is not None and spec.generation == "2.0":
        topk_txt = f"Top-K {result.top_k}" if result.top_k > 0 else "Top-K Off"
        meta_parts.extend([topk_txt, f"Rep {result.repetition_penalty:.2f}", f"{spec.sequence_length} ctx"])
    elif spec is not None:
        meta_parts.append(f"{spec.sequence_length} ctx")
    meta_parts.append(seed_part)

    safe_seed = html.escape(result.prompt)
    safe_cont = html.escape(result.continuation)
    badge_html = _badge_markup(result, show_params=show_params)
    slip_cls = "output-slip-card-lstm" if result.model_name == "LSTM" else "output-slip-card-gru"
    folio_edition = f"EDITION {spec.generation}" if spec is not None else "SPECIMEN"

    st.markdown(
        f'<div class="output-slip-card {slip_cls}">'
        '<div class="slip-header-row">'
        f"<div>{badge_html}</div>"
        f'<div class="slip-edition">SPECIMEN · {html.escape(folio_edition)}</div>'
        "</div>"
        f'<div class="generated-prose"><span class="generated-prose-seed">{safe_seed}</span>{safe_cont}</div>'
        f'<div class="inline-meta">{" · ".join(meta_parts)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    slug = (result.model_version or result.model_name).lower().replace(" ", "_").replace(".", "_")
    with st.container(
        horizontal=True,
        horizontal_alignment="left",
        vertical_alignment="center",
        gap="small",
        key=f"output_actions_{key_prefix}_{slug}",
    ):
        with st.popover("Copy", icon=":material/content_copy:", width="content"):
            st.caption("Click the copy icon in the top-right corner of the text block below.")
            st.code(result.full_text, language=None, wrap_lines=True)
        st.download_button(
            label="Download",
            icon=":material/download:",
            data=format_generation_download_txt(result),
            file_name=f"{slug}_generated_text.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_{slug}",
            on_click="ignore",
            width="content",
        )


def render_generation_grid(
    ordered_results: list[GenerationResult],
    key_prefix: str,
    show_params: bool = False,
) -> None:
    """Render 1, 2, 3, or 4 versioned model outputs cleanly in responsive pairs."""
    for row_start in range(0, len(ordered_results), 2):
        row_items = ordered_results[row_start : row_start + 2]
        if len(row_items) == 1:
            render_generated_output_card(
                row_items[0],
                key_prefix=f"{key_prefix}_{row_start}",
                show_params=show_params,
            )
            continue
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            render_generated_output_card(
                row_items[0],
                key_prefix=f"{key_prefix}_{row_start}_a",
                show_params=show_params,
            )
        with col_right:
            st.markdown('<div class="compare-col-divider">', unsafe_allow_html=True)
            render_generated_output_card(
                row_items[1],
                key_prefix=f"{key_prefix}_{row_start}_b",
                show_params=show_params,
            )
            st.markdown("</div>", unsafe_allow_html=True)


def render_generation_turn(turn_idx: int, turn: dict[str, Any], is_restored: bool = False) -> None:
    """Render a user prompt slip and its corresponding printed model specimen(s)."""
    safe_prompt = html.escape(turn["prompt"])
    seed_lbl = f"Seed {turn['random_seed']}" if turn["random_seed"] is not None else "Random"
    restored_tag = " · Restored" if is_restored else ""
    versions = list(turn.get("versions") or turn["outputs"].keys())
    has_v2 = any("2.0" in v for v in versions)
    extra_meta = (
        f" · Top-K {turn.get('top_k', 12)} · Rep {turn.get('repetition_penalty', 1.15):.2f}"
        if has_v2
        else ""
    )
    ver_summary = " vs ".join(versions) if len(versions) > 1 else versions[0]

    st.markdown(
        '<div class="user-prompt-row">'
        f'<div class="user-prompt-bubble">{safe_prompt}'
        f'<div class="user-prompt-meta">{html.escape(ver_summary)} · '
        f'{turn["num_chars"]} chars · Temp {turn["temperature"]:.2f}{extra_meta} · '
        f'{seed_lbl}{restored_tag}</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    ordered_results = [turn["outputs"][v] for v in versions if v in turn["outputs"]]
    skipped = list(turn.get("skipped") or [])
    if skipped:
        generated_str = ", ".join(versions)
        skip_lines = "\n".join(f"- {s['reason']}" for s in skipped)
        st.info(f"**Generated successfully:** {generated_str}")
        st.warning(f"**Skipped models (prompt incompatible):**\n{skip_lines}")
    elif len(ordered_results) > 1:
        st.caption(f"Generated successfully: {', '.join(versions)}")

    if len(ordered_results) > 1:
        render_generation_grid(ordered_results, key_prefix=f"turn_{turn_idx}", show_params=False)
        st.markdown(
            '<div class="inline-meta" style="margin-top:0.35rem;">'
            "Each model version runs strictly with its own vocabulary (1.0: 65 chars / 100 ctx; "
            "2.0: 96 chars / 160 ctx) and learned logit distribution."
            "</div>",
            unsafe_allow_html=True,
        )
        st.download_button(
            label="Download Combined Comparison (.txt)",
            icon=":material/download:",
            data=format_multi_comparison_download_txt(ordered_results, skipped_models=skipped),
            file_name=f"model_comparison_turn_{turn_idx + 1}.txt",
            mime="text/plain",
            key=f"turn_{turn_idx}_dl_combined",
            on_click="ignore",
        )
    elif len(ordered_results) == 1:
        render_generated_output_card(ordered_results[0], key_prefix=f"turn_{turn_idx}_single")

    st.divider()


def _render_welcome_screen(
    *,
    target_versions: list[str],
    is_v2_only: bool,
    orig_presets: dict[str, str],
    on_pick_preset: Callable[[str, str], None],
) -> None:
    """Render reference-inspired editorial cover, botanical sprigs, marquee & numbered deck."""
    if is_v2_only:
        subtitle = (
            "Write modern English, dialogue, or creative prose using our Enhanced Version 2.0 "
            "recurrent networks across a 96-character vocabulary and 160-step memory horizon."
        )
        try:
            enh_c2i, _ = cached_load_enhanced_vocabularies()
            active_presets = get_enhanced_preset_prompts(enh_c2i)
        except Exception:
            active_presets = dict(ENHANCED_PRESET_PROMPTS)
        key_prefix = "welcome_enh_preset_"
    else:
        subtitle = (
            "A handcrafted character-level laboratory pairing Original Version 1.0 (Shakespeare) "
            "with Enhanced Version 2.0 (Modern English & Dialogue) LSTM and GRU editions."
        )
        active_presets = orig_presets
        key_prefix = "welcome_preset_"

    with st.expander("Atelier Edition Cover · A Note from Team D", expanded=False):
        st.markdown(
            '<div class="ed-cover-card">'
            '<div class="ed-cover-eyebrow">A character-level specimen, composed for exploration</div>'
            '<div class="ed-cover-seal">NN</div>'
            '<div style="font-size:0.74rem; letter-spacing:0.22em; text-transform:uppercase; color:#E5C678; margin-top:0.55rem;">'
            "FOUR TRAINED EDITIONS · SHAKESPEARE TO MODERN DIALOGUE"
            "</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="welcome-wrap">'
        '<div class="hero-kicker">SAMSUNG INNOVATION CAMPUS · TEAM D EDITION</div>'
        '<div class="welcome-italic-pre">Character-level neural composition</div>'
        '<div class="hero-centerpiece">'
        f'<div style="transform:rotate(-12deg);">{SPRIG_SVG}</div>'
        '<div><h1 class="welcome-title">Generate <span class="ed-gold-foil">character-level</span> text</h1></div>'
        f'<div style="transform:scaleX(-1) rotate(-12deg);">{SPRIG_SVG}</div>'
        "</div>"
        f'<p class="welcome-subtitle">{html.escape(subtitle)}</p>'
        "</div>"
        '<div class="hero-foot-ornament">'
        '<div class="ed-scroll-cue"><span class="ed-scroll-line"></span><span>COMPOSE BELOW</span></div>'
        f'<div class="ed-seal-wrap">{rotating_seal_svg()}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    render_editorial_marquee()

    render_section_heading("Four Editions, Dealt Face Up", index_label="01.")
    render_model_cards_grid(MODEL_VERSION_SPECS, active_versions=target_versions)

    render_section_heading("Manuscript Starter Slips", index_label="02.")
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

    with st.container(key="welcome_overview_panel"):
        with st.expander("Project Overview & Model Version Guide (1.0 vs 2.0)", expanded=False):
            st.markdown(
                "**SIC — Neural Text Studio** demonstrates autoregressive **character-level text generation** "
                "using matched **LSTM** and **GRU** TensorFlow/Keras models trained end-to-end across two generations:\n\n"
                "| Version | Domain & Dataset | Vocabulary | Context | Parameters |\n"
                "|---|---|---:|---:|---:|\n"
                "| **LSTM 1.0** (`LSTM_best.keras`) | Shakespeare Corpus | 65 chars | 100 chars | 148,289 |\n"
                "| **GRU 1.0** (`GRU_best.keras`) | Shakespeare Corpus | 65 chars | 100 chars | 115,777 |\n"
                "| **LSTM 2.0** (`lstm_enhanced.keras`) | Shakespeare + WikiText-2 + TinyStories + OpenAssistant | 96 chars | 160 chars | 156,256 |\n"
                "| **GRU 2.0** (`gru_enhanced.keras`) | Shakespeare + WikiText-2 + TinyStories + OpenAssistant | 96 chars | 160 chars | 123,744 |\n\n"
                "All models run locally on integer character IDs without Transformers or external APIs and are "
                "scoped to character-level pattern continuation rather than ChatGPT-scale reasoning. "
                "Open **03 Evaluation** for Stage 4 benchmarks or **04 Models & Info** for full pipeline & license details."
            )


def render_new_generation_workspace(
    *,
    orig_presets: dict[str, str],
    on_pick_preset: Callable[[str, str], None],
    on_randomize_seed: Callable[[str, str], None],
) -> None:
    """Render the New Generation page with explicit 1.0, 2.0, and Compare Models selection."""
    conversation_slot = st.container(key="conversation_thread")

    render_section_heading("Writing Folio & Model Controls", index_label="03.")
    with st.container(border=True, key="prompt_composer"):
        mode = str(
            st.radio(
                "Select Edition",
                options=list(NEW_GEN_SELECTOR_OPTIONS),
                horizontal=True,
                key="model_mode",
            )
        )
        st.session_state["model_mode_last"] = mode

        if mode == "Compare Models":
            selected_compare = list(
                st.multiselect(
                    "Editions to Compare Side-by-Side",
                    options=list(ALL_MODEL_VERSIONS),
                    key="new_gen_compare_versions",
                    help="Compare any 2 to 4 versions across Version 1.0 and Version 2.0.",
                )
            )
            target_versions = selected_compare
        else:
            target_versions = [mode]

        has_v2 = any(
            get_model_version_spec(v).generation == "2.0"
            for v in target_versions
            if v in MODEL_VERSION_SPECS
        )
        is_v2_only = bool(target_versions) and all(
            get_model_version_spec(v).generation == "2.0"
            for v in target_versions
            if v in MODEL_VERSION_SPECS
        )

        placeholder = (
            'Begin writing: "In 2026, artificial intelligence assists researchers..." (Version 2.0 · 96 ASCII chars)'
            if is_v2_only
            else 'Begin writing: "To be, or not to be" or "First Citizen:\\nBefore we proceed" (Version 1.0 · 65 chars)'
        )

        prompt_text = st.text_area(
            "Starting Seed Prompt",
            key="prompt_text",
            height=96,
            label_visibility="collapsed",
            placeholder=placeholder,
        )

        prompt_valid = False
        prompt_err_msg: str | None = None
        if mode == "Compare Models" and len(target_versions) < 2:
            st.warning("Select at least two model versions above to compare outputs side-by-side.")
        else:
            try:
                mixed_val = validate_prompt_per_model_version(prompt_text, target_versions)
                prompt_valid = mixed_val.has_any_valid
                prompt_err_msg = mixed_val.summary_error_message
                if not mixed_val.has_any_valid:
                    st.error(mixed_val.summary_error_message)
                elif mixed_val.skipped_models:
                    eligible_str = ", ".join(mixed_val.eligible_versions)
                    skip_lines = "\n".join(f"- {s.reason}" for s in mixed_val.skipped_models)
                    st.warning(
                        f"**Will generate:** {eligible_str}\n\n"
                        f"**Will skip (incompatible vocabulary):**\n{skip_lines}"
                    )
                else:
                    first_status = mixed_val.per_model_results[mixed_val.eligible_versions[0]]
                    if first_status.is_short_prompt:
                        st.caption(
                            f"{first_status.char_count} chars · padded independently "
                            f"(up to {mixed_val.active_sequence_length} chars)"
                        )
                    elif len(mixed_val.normalized_prompt) > mixed_val.active_sequence_length:
                        st.caption(
                            f"{len(mixed_val.normalized_prompt)} chars · trailing "
                            f"{mixed_val.active_sequence_length} chars used"
                        )
            except FileNotFoundError as file_err:
                prompt_err_msg = f"Required vocabulary file missing: {file_err}"
                st.error(prompt_err_msg)

        c_info, c_params, c_clear, c_send = st.columns([1.65, 2.45, 0.90, 1.15], vertical_alignment="center")
        with c_info:
            if target_versions:
                if mode == "Compare Models":
                    st.caption(f"Comparing: {', '.join(target_versions)}")
                else:
                    spec = get_model_version_spec(target_versions[0])
                    st.caption(
                        f"{spec.version_label} · {spec.vocab_size} chars · "
                        f"{spec.sequence_length} ctx · {spec.parameter_count:,} params"
                    )

        with c_params:
            cur_temp = float(st.session_state.get("temperature_slider", DEFAULT_TEMPERATURE))
            cur_len = int(st.session_state.get("gen_length_slider", DEFAULT_GEN_LENGTH))
            cur_use_seed = bool(st.session_state.get("use_seed_checkbox", True))
            cur_seed = int(st.session_state.get("seed_input", DEFAULT_RANDOM_SEED))
            cur_topk = int(st.session_state.get("top_k_slider", DEFAULT_TOP_K))
            seed_summary = f"Seed {cur_seed}" if cur_use_seed else "Random"
            if has_v2:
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
                if has_v2:
                    top_k = st.slider(
                        "Top-K Filter (2.0 models; 0 disables)",
                        min_value=MIN_TOP_K,
                        max_value=MAX_TOP_K,
                        step=1,
                        key="top_k_slider",
                    )
                    rep_penalty = st.slider(
                        "Repetition Penalty (2.0 models)",
                        min_value=MIN_REPETITION_PENALTY,
                        max_value=MAX_REPETITION_PENALTY,
                        step=0.05,
                        key="rep_penalty_slider",
                    )
                    stop_sentence = st.checkbox(
                        "Stop cleanly at sentence ending (2.0 models)",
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

        with c_clear:
            st.button(
                "Clear",
                icon=":material/close:",
                key="clear_prompt_btn",
                on_click=_clear_prompt_input,
                disabled=not bool(prompt_text),
                width="stretch",
            )

        with c_send:
            generate_clicked = st.button(
                "Generate",
                icon=":material/edit:",
                type="primary",
                disabled=not prompt_valid,
                key="generate_button",
                width="stretch",
            )

    if generate_clicked:
        if not prompt_valid:
            st.error(prompt_err_msg or "Invalid prompt input.")
        else:
            try:
                effective_seed = int(seed_value) if use_seed else None
                turn_result = run_generation_for_versions(
                    mode_label=mode,
                    version_labels=target_versions,
                    prompt_text=prompt_text,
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
                if len(target_versions) > 1:
                    st.session_state["last_comparison"] = turn_result
            except ValueError as val_err:
                st.error(f"Input validation error: {val_err}")
            except FileNotFoundError as file_err:
                st.error(
                    f"Required model or vocabulary file is missing: {file_err}. "
                    "Verify you are launching from the repository root with all `models/` and `data/` files present."
                )
            except Exception:
                st.error(
                    "An unexpected error occurred while loading the model or generating text. "
                    "Please check your inputs or switch model versions and try again."
                )

    with conversation_slot:
        history: list[dict[str, Any]] = st.session_state.get("chat_history", [])
        if not history:
            _render_welcome_screen(
                target_versions=target_versions,
                is_v2_only=is_v2_only,
                orig_presets=orig_presets,
                on_pick_preset=on_pick_preset,
            )
        else:
            active_idx = st.session_state.get("active_turn_index")
            render_section_heading("Printed Specimens", index_label="I.")
            for idx, turn in enumerate(history):
                render_generation_turn(
                    idx,
                    turn,
                    is_restored=(active_idx == idx and len(history) > 1),
                )
