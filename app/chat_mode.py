"""Multi-turn Conversational AI page using Enhanced character-level LSTM and GRU."""

from __future__ import annotations

import html
from pathlib import Path
import random
import sys
from typing import Any

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from app.theme import lucide_svg, render_glass_page_header  # noqa: E402
    from app.ui_helpers import (  # noqa: E402
        CHAT_STARTER_PROMPTS,
        CONVERSATIONAL_MODEL_VERSIONS,
        DEFAULT_CHAT_LENGTH,
        DEFAULT_CHAT_REPETITION_PENALTY,
        DEFAULT_CHAT_TEMPERATURE,
        DEFAULT_CHAT_TOP_K,
        DEFAULT_RANDOM_SEED,
        ENHANCED_SEQUENCE_LENGTH,
        MAX_CHAT_LENGTH,
        MAX_RANDOM_SEED,
        MAX_REPETITION_PENALTY,
        MAX_TEMPERATURE,
        MAX_TOP_K,
        MIN_CHAT_LENGTH,
        MIN_REPETITION_PENALTY,
        MIN_TEMPERATURE,
        MIN_TOP_K,
        STEP_TEMPERATURE,
        cached_load_enhanced_model,
        cached_load_enhanced_vocabularies,
        format_chat_transcript_txt,
        generate_chat_reply,
        get_chat_starter_prompts,
        get_model_version_spec,
        validate_enhanced_prompt,
    )
except ModuleNotFoundError:
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    from theme import lucide_svg, render_glass_page_header  # type: ignore[no-redef] # noqa: E402
    from ui_helpers import (  # type: ignore[no-redef] # noqa: E402
        CHAT_STARTER_PROMPTS,
        CONVERSATIONAL_MODEL_VERSIONS,
        DEFAULT_CHAT_LENGTH,
        DEFAULT_CHAT_REPETITION_PENALTY,
        DEFAULT_CHAT_TEMPERATURE,
        DEFAULT_CHAT_TOP_K,
        DEFAULT_RANDOM_SEED,
        ENHANCED_SEQUENCE_LENGTH,
        MAX_CHAT_LENGTH,
        MAX_RANDOM_SEED,
        MAX_REPETITION_PENALTY,
        MAX_TEMPERATURE,
        MAX_TOP_K,
        MIN_CHAT_LENGTH,
        MIN_REPETITION_PENALTY,
        MIN_TEMPERATURE,
        MIN_TOP_K,
        STEP_TEMPERATURE,
        cached_load_enhanced_model,
        cached_load_enhanced_vocabularies,
        format_chat_transcript_txt,
        generate_chat_reply,
        get_chat_starter_prompts,
        get_model_version_spec,
        validate_enhanced_prompt,
    )


def _apply_chat_starter(text_value: str) -> None:
    st.session_state["chat_input_text"] = text_value


def _clear_conversation() -> None:
    st.session_state["convo_messages"] = []


def _randomize_chat_seed() -> None:
    st.session_state["chat_use_seed"] = True
    st.session_state["chat_seed_input"] = random.randint(0, 99999)


def _ensure_chat_state() -> None:
    defaults: dict[str, Any] = {
        "convo_messages": [],
        "chat_input_text": "",
        "chat_model_select": CONVERSATIONAL_MODEL_VERSIONS[0],
        "chat_temp_slider": DEFAULT_CHAT_TEMPERATURE,
        "chat_max_len_slider": DEFAULT_CHAT_LENGTH,
        "chat_topk_slider": DEFAULT_CHAT_TOP_K,
        "chat_rep_slider": DEFAULT_CHAT_REPETITION_PENALTY,
        "chat_stop_sentence": True,
        "chat_use_seed": True,
        "chat_seed_input": DEFAULT_RANDOM_SEED,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if st.session_state.pop("_chat_reset_input", False):
        st.session_state["chat_input_text"] = ""


def _render_chat_welcome(char_to_id: dict[str, int]) -> None:
    """Render Liquid Glass welcome heading and starter conversation chips."""
    try:
        starters = get_chat_starter_prompts(char_to_id)
    except Exception:
        starters = dict(CHAT_STARTER_PROMPTS)

    kicker_svg = lucide_svg("message_square", size=14, stroke_width=2.0)
    st.markdown(
        '<div class="welcome-wrap">'
        f'<div class="hero-kicker">{kicker_svg}<span>Enhanced v2.0 Dialogue Workspace</span></div>'
        '<h1 class="welcome-title">Conversational AI (Character-Level)</h1>'
        '<p class="welcome-subtitle">'
        "Test local multi-turn pattern generation (<code>USER:</code> / <code>ASSISTANT:</code> over a "
        "160-character context) using our Enhanced <strong>LSTM 2.0</strong> and "
        "<strong>GRU 2.0</strong> recurrent networks."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="chat_starter_chips"):
        cols = st.columns(len(starters))
        for idx, (col, (label, msg)) in enumerate(zip(cols, starters.items())):
            with col:
                st.button(
                    label,
                    key=f"chat_starter_{idx}",
                    on_click=_apply_chat_starter,
                    args=(msg,),
                    width="stretch",
                )


def _render_chat_turns(turns: list[dict[str, Any]]) -> None:
    """Render chronological USER/ASSISTANT turns in frosted Liquid Glass panels."""
    for idx, turn in enumerate(turns):
        safe_user = html.escape(turn["user_message"])
        st.markdown(
            f'<div class="user-prompt-row">'
            f'<div class="user-prompt-bubble">{safe_user}'
            f'<div class="user-prompt-meta">USER · Turn {idx + 1}</div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )

        m_name = turn["model_name"]
        m_version = turn.get("model_version") or f"{m_name} 2.0"
        badge_cls = "model-badge-lstm" if m_name == "LSTM" else "model-badge-gru"
        icon_html = lucide_svg("cpu" if m_name == "LSTM" else "zap", size=12, stroke_width=2.0)

        seed_txt = f"Seed {turn['random_seed']}" if turn["random_seed"] is not None else "Random"
        elapsed = float(turn.get("elapsed_seconds", 0.0))
        cps = (turn["num_chars_generated"] / elapsed) if elapsed > 0 else 0.0

        st.markdown(
            '<div class="output-glass-panel">'
            f'<div><span class="model-badge {badge_cls}">{icon_html}<span>{html.escape(m_version)}</span></span></div>'
            f'<div class="generated-prose">{html.escape(turn["reply"])}</div>'
            f'<div class="inline-meta">'
            f"{turn['num_chars_generated']} chars · {elapsed:.2f}s ({cps:.1f} chars/s) · "
            f"Temp {turn['temperature']:.2f} · Top-K {turn['top_k'] or 'Off'} · "
            f"Rep {turn['repetition_penalty']:.2f} · Context {turn['context_chars_used']}/{ENHANCED_SEQUENCE_LENGTH} chars · "
            f"Stop: {turn['stop_reason']} · {seed_txt}"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        with st.container(
            horizontal=True,
            horizontal_alignment="left",
            vertical_alignment="center",
            gap="small",
            key=f"chat_actions_{idx}",
        ):
            with st.popover("Copy", icon=":material/content_copy:", width="content"):
                st.code(turn["reply"], language=None, wrap_lines=True)
        st.divider()


def render_conversational_ai_page() -> None:
    """Render Page 5: transparent character-level LSTM/GRU Conversational AI workspace."""
    _ensure_chat_state()

    render_glass_page_header(
        "Conversational AI",
        "Interactive character-level <code>USER:</code> / <code>ASSISTANT:</code> pattern generation powered by "
        "<strong>LSTM 2.0</strong> and <strong>GRU 2.0</strong> (96-char vocabulary, 160-char context window).",
        icon_name="message_square",
        badge_text="Local RNN Dialogue Mode",
    )

    try:
        enh_c2i, enh_i2c = cached_load_enhanced_vocabularies()
    except FileNotFoundError as err:
        st.error(f"Enhanced vocabulary file is missing: {err}")
        return
    except Exception:
        st.error("Unable to load enhanced 96-character vocabulary.")
        return

    st.info(
        "**Model Scope Notice:** Replies are generated locally character-by-character by "
        "**LSTM 2.0** (`156,256` params) or **GRU 2.0** (`123,744` params) using the `96`-char "
        "expanded vocabulary and a `160`-character sliding context window (`USER:` / `ASSISTANT:`). "
        "These compact recurrent models demonstrate conversational style adaptation within "
        "their size limits and do **not** use Transformers, external LLM APIs, or ChatGPT-level "
        "factual reasoning."
    )

    chat_thread_slot = st.container(key="chat_thread_container")

    with st.container(border=True, key="chat_composer"):
        user_msg = st.text_area(
            "Your Message",
            key="chat_input_text",
            height=82,
            label_visibility="collapsed",
            placeholder="Ask a short question or start a greeting (printable ASCII, newlines supported)...",
        )

        msg_stripped = user_msg.strip()
        msg_status = validate_enhanced_prompt(user_msg, enh_c2i) if msg_stripped else None
        if msg_status is not None and not msg_status.is_valid:
            st.error(msg_status.error_message)

        c_model, c_opts, c_clear, c_send = st.columns([1.6, 2.0, 1.0, 1.0], vertical_alignment="center")
        with c_model:
            model_choice = str(
                st.radio(
                    "Model Version",
                    options=list(CONVERSATIONAL_MODEL_VERSIONS),
                    horizontal=True,
                    key="chat_model_select",
                    label_visibility="collapsed",
                )
            )
        with c_opts:
            cur_t = float(st.session_state.get("chat_temp_slider", DEFAULT_CHAT_TEMPERATURE))
            cur_k = int(st.session_state.get("chat_topk_slider", DEFAULT_CHAT_TOP_K))
            cur_r = float(st.session_state.get("chat_rep_slider", DEFAULT_CHAT_REPETITION_PENALTY))
            with st.popover(f"Temp {cur_t:.2f} · Top-K {cur_k} · Rep {cur_r:.2f}", icon=":material/tune:", width="stretch"):
                temp_val = st.slider(
                    "Temperature",
                    min_value=MIN_TEMPERATURE,
                    max_value=MAX_TEMPERATURE,
                    step=STEP_TEMPERATURE,
                    key="chat_temp_slider",
                )
                max_chars = st.slider(
                    "Max Reply Length (chars)",
                    min_value=MIN_CHAT_LENGTH,
                    max_value=MAX_CHAT_LENGTH,
                    step=20,
                    key="chat_max_len_slider",
                )
                top_k_val = st.slider(
                    "Top-K Filter (0 disables)",
                    min_value=MIN_TOP_K,
                    max_value=MAX_TOP_K,
                    step=1,
                    key="chat_topk_slider",
                )
                rep_val = st.slider(
                    "Repetition Penalty",
                    min_value=MIN_REPETITION_PENALTY,
                    max_value=MAX_REPETITION_PENALTY,
                    step=0.05,
                    key="chat_rep_slider",
                )
                stop_sent = st.checkbox(
                    "Stop at sentence ending",
                    key="chat_stop_sentence",
                )
                use_seed = st.checkbox("Fix random seed", key="chat_use_seed")
                s_col, r_col = st.columns([2, 1], vertical_alignment="bottom")
                with s_col:
                    seed_val = st.number_input(
                        "Random Seed",
                        min_value=0,
                        max_value=MAX_RANDOM_SEED,
                        step=1,
                        disabled=not use_seed,
                        key="chat_seed_input",
                    )
                with r_col:
                    st.button(
                        "Shuffle",
                        icon=":material/shuffle:",
                        key="chat_randomize_seed_btn",
                        on_click=_randomize_chat_seed,
                        width="stretch",
                    )
        with c_clear:
            st.button(
                "Clear",
                icon=":material/delete:",
                key="chat_clear_btn",
                on_click=_clear_conversation,
                disabled=not bool(st.session_state.get("convo_messages")),
                width="stretch",
            )
        with c_send:
            can_send = bool(msg_stripped) and (msg_status is not None and msg_status.is_valid)
            send_clicked = st.button(
                "Send",
                icon=":material/send:",
                type="primary",
                key="chat_send_btn",
                disabled=not can_send,
                width="stretch",
            )

    if send_clicked:
        try:
            turns_raw: list[tuple[str, str]] = [
                (t["user_message"], t["reply"])
                for t in st.session_state.get("convo_messages", [])
            ]
            spec = get_model_version_spec(model_choice)
            if spec.generation != "2.0":
                raise ValueError(f"Conversational AI requires a Version 2.0 model, got {model_choice!r}.")
            with st.spinner(f"Synthesizing reply with {spec.version_label}..."):
                enh_model = cached_load_enhanced_model(spec.architecture)
                st.session_state["loaded_models"].add(spec.version_label)
                reply_res = generate_chat_reply(
                    model=enh_model,
                    model_name=spec.architecture,
                    user_message=user_msg,
                    history_turns=turns_raw,
                    char_to_id=enh_c2i,
                    id_to_char=enh_i2c,
                    max_chars=int(max_chars),
                    temperature=float(temp_val),
                    top_k=int(top_k_val),
                    repetition_penalty=float(rep_val),
                    stop_on_sentence_end=bool(stop_sent),
                    random_seed=int(seed_val) if use_seed else None,
                    use_seed=use_seed,
                )
            st.session_state["convo_messages"].append(
                {
                    "model_name": reply_res.model_name,
                    "model_version": spec.version_label,
                    "user_message": reply_res.user_message,
                    "reply": reply_res.reply,
                    "num_chars_generated": reply_res.num_chars_generated,
                    "elapsed_seconds": reply_res.elapsed_seconds,
                    "temperature": reply_res.temperature,
                    "top_k": reply_res.top_k,
                    "repetition_penalty": reply_res.repetition_penalty,
                    "context_chars_used": reply_res.context_chars_used,
                    "stop_reason": reply_res.stop_reason,
                    "random_seed": reply_res.random_seed,
                }
            )
            st.session_state["_chat_reset_input"] = True
            st.rerun()
        except ValueError as val_err:
            st.error(f"Input validation error: {val_err}")
        except FileNotFoundError as file_err:
            st.error(f"Required enhanced checkpoint missing: {file_err}")
        except Exception:
            st.error("Unable to generate chat response cleanly. Please try again.")

    with chat_thread_slot:
        convo: list[dict[str, Any]] = st.session_state.get("convo_messages", [])
        if not convo:
            _render_chat_welcome(enh_c2i)
        else:
            _render_chat_turns(convo)
            st.download_button(
                label="Download Chat Transcript (.txt)",
                icon=":material/download:",
                data=format_chat_transcript_txt(convo),
                file_name="conversational_ai_transcript.txt",
                mime="text/plain",
                key="chat_download_transcript_btn",
                on_click="ignore",
            )
