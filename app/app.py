"""Streamlit web application for Character-Level Text Generation using LSTM and GRU."""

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


st.set_page_config(
    page_title="Text Generation Using LSTM and GRU",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# SESSION STATE & SIDEBAR
# ==========================================

def _init_session_state(presets: dict[str, str]) -> None:
    """Initialize Streamlit session state defaults safely."""
    preset_labels = list(presets.keys())
    default_label = preset_labels[0] if preset_labels else "Custom prompt"
    default_prompt = presets.get(default_label, "To be, or not to be")

    if "preset_choice" not in st.session_state:
        st.session_state["preset_choice"] = default_label
    if "prompt_text" not in st.session_state:
        st.session_state["prompt_text"] = default_prompt
    if "last_generation" not in st.session_state:
        st.session_state["last_generation"] = None


def _on_preset_change(presets: dict[str, str]) -> None:
    """Update prompt text area when a user selects one of the preset prompts."""
    selected = st.session_state.get("preset_choice")
    if selected in presets:
        st.session_state["prompt_text"] = presets[selected]


def _render_sidebar(char_to_id: dict[str, int]) -> None:
    """Render sidebar architecture reference and vocabulary guide."""
    with st.sidebar:
        st.header("Project Reference")
        st.markdown(
            "**Samsung Innovation Campus (SIC)**  \n"
            "Character-Level Text Generation on `sarnab/Shakespeare_Corpus`."
        )

        st.subheader("Model Configuration")
        st.markdown(
            f"- **Vocabulary size:** `{VOCAB_SIZE}` characters\n"
            f"- **Sequence length:** `{SEQUENCE_LENGTH}` characters\n"
            "- **Embedding dimension:** `128`\n"
            "- **Hidden units:** `128`\n"
            "- **LSTM params:** `148,289` (`LSTM_best.keras`)\n"
            "- **GRU params:** `115,777` (`GRU_best.keras`)"
        )

        with st.expander("Supported Characters (65)", expanded=False):
            printable_chars = []
            for ch in char_to_id:
                if ch == "\n":
                    printable_chars.append("\\n")
                elif ch == " ":
                    printable_chars.append("<space>")
                else:
                    printable_chars.append(ch)
            st.code(" ".join(printable_chars), language=None, wrap_lines=True)
            st.caption(
                "Prompts containing digits other than '3' or unsupported symbols "
                "(such as double quotes, parentheses, or tabs) will be blocked with "
                "a validation message."
            )


def _render_project_intro() -> None:
    """Render Section A: project title and concise architecture overview."""
    st.title("Text Generation Using LSTM and GRU")
    st.markdown(
        "This application demonstrates **character-level text generation** trained on the "
        "Shakespeare corpus (`sarnab/Shakespeare_Corpus`). Given an initial seed prompt, "
        "a recurrent neural network predicts probability scores (logits) across all **65** "
        "characters over a sliding **100-character** context window and samples one character "
        "at a time using temperature scaling.\n\n"
        "You can generate text with either **LSTM** (`LSTM_best.keras`) or **GRU** "
        "(`GRU_best.keras`), compare both architectures side-by-side under identical settings, "
        "and inspect the committed test evaluation results."
    )


# ==========================================
# TEXT GENERATION & COMPARISON VIEWS
# ==========================================

def _render_single_result(
    result: GenerationResult,
    download_key: str,
    show_title: bool = True,
) -> None:
    """Display generated text, runtime metrics, and plain .txt download button."""
    if show_title:
        st.subheader(f"{result.model_name} Output (`{result.checkpoint_name}`)")

    col_time, col_speed, col_chars, col_ttr = st.columns(4)
    col_time.metric("Generation Time", f"{result.elapsed_seconds:.2f} s")
    col_speed.metric("Speed", f"{result.chars_per_second:.1f} chars/s")
    col_chars.metric("New Characters", f"{result.num_chars_generated}")
    col_ttr.metric("Word Diversity (TTR)", f"{result.metrics['type_token_ratio']:.3f}")

    st.code(result.full_text, language=None, wrap_lines=True)

    with st.expander("Prompt vs Generated Continuation", expanded=False):
        st.markdown("**Seed Prompt**")
        st.code(result.prompt, language=None, wrap_lines=True)
        st.markdown("**Generated Continuation**")
        st.code(result.continuation, language=None, wrap_lines=True)
        rep3 = result.metrics["repetition_rate_3gram"]
        unique_c = result.metrics["unique_chars"]
        word_cnt = result.metrics["word_count"]
        st.caption(
            f"Continuation stats — Unique characters: {unique_c} | "
            f"Words: {word_cnt} | 3-gram repetition rate: {rep3:.4f}"
        )

    download_payload = format_generation_download_txt(result)
    st.download_button(
        label=f"Download {result.model_name} Output (.txt)",
        data=download_payload,
        file_name=f"{result.model_name.lower()}_generated_text.txt",
        mime="text/plain",
        key=download_key,
        on_click="ignore",
        width="stretch",
    )


def _render_comparison_results(
    lstm_result: GenerationResult,
    gru_result: GenerationResult,
) -> None:
    """Display side-by-side LSTM vs GRU outputs and measured generation comparison."""
    st.subheader("Side-by-Side Comparison: LSTM vs GRU")
    st.info(
        "Both models ran with the exact same prompt, temperature, generation length, "
        "and sampling seed configuration. Note that identical random seeds provide "
        "controlled sampling conditions within each model, **not** identical generated "
        "text between LSTM and GRU because the two architectures learn different logit "
        "distributions."
    )

    col_lstm, col_gru = st.columns(2)
    with col_lstm:
        _render_single_result(
            lstm_result,
            download_key="download_compare_lstm",
            show_title=True,
        )
    with col_gru:
        _render_single_result(
            gru_result,
            download_key="download_compare_gru",
            show_title=True,
        )

    st.markdown("#### Measured Generation Comparison")
    comp_rows = [
        {
            "Metric": "Generation Time (s)",
            "LSTM": f"{lstm_result.elapsed_seconds:.3f}",
            "GRU": f"{gru_result.elapsed_seconds:.3f}",
        },
        {
            "Metric": "Generation Speed (chars/s)",
            "LSTM": f"{lstm_result.chars_per_second:.1f}",
            "GRU": f"{gru_result.chars_per_second:.1f}",
        },
        {
            "Metric": "Characters Generated",
            "LSTM": f"{lstm_result.num_chars_generated}",
            "GRU": f"{gru_result.num_chars_generated}",
        },
        {
            "Metric": "Unique Characters (Continuation)",
            "LSTM": f"{lstm_result.metrics['unique_chars']}",
            "GRU": f"{gru_result.metrics['unique_chars']}",
        },
        {
            "Metric": "Word Count (Continuation)",
            "LSTM": f"{lstm_result.metrics['word_count']}",
            "GRU": f"{gru_result.metrics['word_count']}",
        },
        {
            "Metric": "Word Diversity (Type-Token Ratio)",
            "LSTM": f"{lstm_result.metrics['type_token_ratio']:.4f}",
            "GRU": f"{gru_result.metrics['type_token_ratio']:.4f}",
        },
        {
            "Metric": "3-Gram Repetition Rate (Lower = Less Repetitive)",
            "LSTM": f"{lstm_result.metrics['repetition_rate_3gram']:.4f}",
            "GRU": f"{gru_result.metrics['repetition_rate_3gram']:.4f}",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

    combined_txt = format_comparison_download_txt(lstm_result, gru_result)
    st.download_button(
        label="Download Combined LSTM vs GRU Comparison (.txt)",
        data=combined_txt,
        file_name="lstm_vs_gru_comparison.txt",
        mime="text/plain",
        key="download_compare_combined",
        on_click="ignore",
        width="stretch",
    )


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
    """Load selected model(s) via cache and execute generation with error handling."""
    selected_models = ["LSTM", "GRU"] if mode == "Compare Both" else [mode]
    outputs: dict[str, GenerationResult] = {}

    for model_name in selected_models:
        with st.spinner(f"Loading {model_name} and generating {num_chars} characters..."):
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

    return {"mode": mode, "outputs": outputs}


def _render_generator_section(
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    presets: dict[str, str],
) -> None:
    """Render Sections B and C: Text Generator and Side-by-Side Comparison."""
    st.header("Text Generator & Live Model Comparison")

    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        preset_options = [*presets.keys(), "Custom prompt"]
        st.selectbox(
            "Preset Shakespeare Prompts",
            options=preset_options,
            key="preset_choice",
            on_change=_on_preset_change,
            args=(presets,),
            help="Select one of the project's evaluation prompts or edit freely below.",
        )

        prompt_text = st.text_area(
            "Starting Seed Prompt",
            key="prompt_text",
            height=115,
            placeholder="Enter starting Shakespeare-style text...",
        )

        prompt_status = validate_prompt(prompt_text, char_to_id)
        if not prompt_status.is_valid:
            st.error(prompt_status.error_message)
        elif prompt_status.is_short_prompt:
            st.info(
                f"Prompt length is {prompt_status.char_count} characters. "
                f"Per the model's inference pipeline, it will be left-padded with "
                f"{prompt_status.padding_chars_needed} space(s) to reach {SEQUENCE_LENGTH} characters."
            )
        elif prompt_status.truncated_chars > 0:
            st.info(
                f"Prompt length is {prompt_status.char_count} characters. "
                f"Only the trailing {SEQUENCE_LENGTH} characters will be used as initial context."
            )

    with ctrl_col2:
        mode = st.radio(
            "Model Selection",
            options=["LSTM", "GRU", "Compare Both"],
            horizontal=False,
            key="model_mode",
        )
        num_chars = st.slider(
            "Generation Length (characters)",
            min_value=MIN_GEN_LENGTH,
            max_value=MAX_GEN_LENGTH,
            value=DEFAULT_GEN_LENGTH,
            step=STEP_GEN_LENGTH,
            key="gen_length_slider",
        )
        temperature = st.slider(
            "Sampling Temperature",
            min_value=MIN_TEMPERATURE,
            max_value=MAX_TEMPERATURE,
            value=DEFAULT_TEMPERATURE,
            step=STEP_TEMPERATURE,
            key="temperature_slider",
            help="Lower values are more conservative and repetitive; higher values are more creative and erratic.",
        )
        use_seed = st.checkbox(
            "Enable Reproducible Random Seed",
            value=True,
            key="use_seed_checkbox",
            help="Fixes TensorFlow's sampling seed for repeatable output per model.",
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

    generate_clicked = st.button(
        "Generate Text",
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
                st.session_state["last_generation"] = _run_generation_request(
                    mode=mode,
                    prompt_text=prompt_text,
                    char_to_id=char_to_id,
                    id_to_char=id_to_char,
                    num_chars=int(num_chars),
                    temperature=float(temperature),
                    random_seed=effective_seed,
                    use_seed=use_seed,
                )
            except ValueError as val_err:
                st.error(f"Input validation error: {val_err}")
            except FileNotFoundError as file_err:
                st.error(f"Required model or vocabulary file is missing: {file_err}")
            except Exception:
                st.error(
                    "An unexpected error occurred while loading the model or generating text. "
                    "Please verify the environment and try again."
                )

    last_gen = st.session_state.get("last_generation")
    if last_gen:
        st.divider()
        outputs: dict[str, GenerationResult] = last_gen["outputs"]
        if last_gen["mode"] == "Compare Both" and "LSTM" in outputs and "GRU" in outputs:
            _render_comparison_results(outputs["LSTM"], outputs["GRU"])
        elif "LSTM" in outputs:
            _render_single_result(outputs["LSTM"], download_key="download_single_lstm")
        elif "GRU" in outputs:
            _render_single_result(outputs["GRU"], download_key="download_single_gru")


# ==========================================
# EVALUATION DASHBOARD VIEW
# ==========================================

def _render_metric_definitions() -> None:
    """Explain evaluation metrics clearly without cluttering the main view."""
    with st.expander("Metric Definitions & Interpretation", expanded=False):
        st.markdown(
            "- **Test Loss (Sparse Categorical Cross-Entropy):** Measures next-character "
            "prediction error on unseen test sequences (`110,717` sequences). Lower is better.\n"
            "- **Test Accuracy:** Fraction of character positions where the highest-probability "
            "predicted character matches the ground-truth next character. Higher is better.\n"
            "- **Perplexity (`exp(test_loss)`):** Effective branching factor (average number of "
            "equally likely next characters). Lower indicates more confident predictions.\n"
            "- **Type-Token Ratio (TTR):** `unique_words / total_words` in generated continuations; "
            "higher values indicate greater vocabulary diversity.\n"
            "- **3-Gram Repetition Rate:** Fraction of repeated 3-character sequences; lower "
            "values indicate less repetitive output.\n"
            "- **Training Time:** Displayed as `Unavailable` because `src/train_models.py` and "
            "saved `*_history.json` files do not record wall-clock training duration."
        )


def _render_history_charts(histories: dict[str, dict[str, Any]]) -> None:
    """Plot interactive epoch-by-epoch training and validation loss/accuracy curves."""
    loss_rows: list[dict[str, Any]] = []
    acc_rows: list[dict[str, Any]] = []

    for model_name in ["LSTM", "GRU"]:
        raw = histories[model_name]["raw"]
        epochs = range(1, len(raw["loss"]) + 1)
        for ep, tr_l, va_l, tr_a, va_a in zip(
            epochs,
            raw["loss"],
            raw["val_loss"],
            raw["accuracy"],
            raw["val_accuracy"],
        ):
            loss_rows.append({"Epoch": ep, "Series": f"{model_name} Train", "Loss": tr_l})
            loss_rows.append({"Epoch": ep, "Series": f"{model_name} Validation", "Loss": va_l})
            acc_rows.append({"Epoch": ep, "Series": f"{model_name} Train", "Accuracy": tr_a})
            acc_rows.append({"Epoch": ep, "Series": f"{model_name} Validation", "Accuracy": va_a})

    col_loss, col_acc = st.columns(2)
    with col_loss:
        st.markdown("**Training & Validation Loss**")
        loss_chart = (
            alt.Chart(pd.DataFrame(loss_rows))
            .mark_line(point=True)
            .encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Loss:Q", title="Cross-Entropy Loss (nats)", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", title="Curve"),
                tooltip=["Epoch", "Series", alt.Tooltip("Loss:Q", format=".4f")],
            )
            .properties(height=320)
        )
        st.altair_chart(loss_chart, width="stretch")

    with col_acc:
        st.markdown("**Training & Validation Accuracy**")
        acc_chart = (
            alt.Chart(pd.DataFrame(acc_rows))
            .mark_line(point=True)
            .encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Accuracy:Q", title="Character Accuracy", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", title="Curve"),
                tooltip=["Epoch", "Series", alt.Tooltip("Accuracy:Q", format=".4f")],
            )
            .properties(height=320)
        )
        st.altair_chart(acc_chart, width="stretch")

    lstm_sum = histories["LSTM"]["summary"]
    gru_sum = histories["GRU"]["summary"]
    st.caption(
        f"Early stopping summary — LSTM completed {lstm_sum['epochs_completed']} epochs "
        f"(best val_loss={lstm_sum['best_val_loss']:.4f} at Epoch {lstm_sum['best_epoch']}); "
        f"GRU completed {gru_sum['epochs_completed']} epochs "
        f"(best val_loss={gru_sum['best_val_loss']:.4f} at Epoch {gru_sum['best_epoch']})."
    )

    with st.expander("Epoch-by-Epoch History Tables", expanded=False):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("**LSTM Training History**")
            lstm_df = pd.DataFrame(histories["LSTM"]["raw"])
            lstm_df.insert(0, "epoch", range(1, len(lstm_df) + 1))
            st.dataframe(lstm_df, hide_index=True, width="stretch")
        with t_col2:
            st.markdown("**GRU Training History**")
            gru_df = pd.DataFrame(histories["GRU"]["raw"])
            gru_df.insert(0, "epoch", range(1, len(gru_df) + 1))
            st.dataframe(gru_df, hide_index=True, width="stretch")


def _render_temperature_analysis(generation_analysis: dict[str, Any]) -> None:
    """Render committed temperature diversity & repetition metrics and sample explorer."""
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

    c_ttr, c_rep = st.columns(2)
    with c_ttr:
        ttr_chart = (
            alt.Chart(summary_df)
            .mark_bar()
            .encode(
                x=alt.X("Temperature:N", title="Temperature"),
                y=alt.Y("Word Diversity (TTR):Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N"),
                xOffset="Model:N",
                tooltip=["Temperature", "Model", "Word Diversity (TTR)", "Known Word Ratio"],
            )
            .properties(height=280, title="Word Diversity (TTR) vs Temperature")
        )
        st.altair_chart(ttr_chart, width="stretch")

    with c_rep:
        rep_chart = (
            alt.Chart(summary_df)
            .mark_bar()
            .encode(
                x=alt.X("Temperature:N", title="Temperature"),
                y=alt.Y("3-Gram Rep Rate:Q"),
                color=alt.Color("Model:N"),
                xOffset="Model:N",
                tooltip=["Temperature", "Model", "3-Gram Rep Rate", "Unique Chars"],
            )
            .properties(height=280, title="3-Gram Repetition Rate vs Temperature")
        )
        st.altair_chart(rep_chart, width="stretch")

    experiments = generation_analysis.get("experiments", {})
    if experiments:
        with st.expander("Explore Committed Temperature Evaluation Samples", expanded=False):
            sel_col1, sel_col2 = st.columns(2)
            temp_keys = list(experiments.keys())
            with sel_col1:
                chosen_temp = st.selectbox(
                    "Evaluation Temperature",
                    options=temp_keys,
                    key="eval_sample_temp",
                )
            prompt_keys = list(experiments[chosen_temp].keys())
            with sel_col2:
                chosen_prompt_key = st.selectbox(
                    "Evaluation Seed Prompt",
                    options=prompt_keys,
                    format_func=lambda k: experiments[chosen_temp][k]["seed_text"].replace("\n", " / "),
                    key="eval_sample_prompt",
                )

            sample_entry = experiments[chosen_temp][chosen_prompt_key]
            st.caption(
                f"Seed prompt: {sample_entry['seed_text']!r} | "
                f"Random seed: {sample_entry['random_seed']} | "
                "300 newly generated characters"
            )
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                st.markdown("**LSTM Evaluation Sample**")
                st.code(sample_entry["LSTM"]["generated_text"], language=None, wrap_lines=True)
            with s_col2:
                st.markdown("**GRU Evaluation Sample**")
                st.code(sample_entry["GRU"]["generated_text"], language=None, wrap_lines=True)


def _render_static_graphs(graphs: list[dict[str, Any]]) -> None:
    """Display the 11 committed evaluation PNG charts grouped by category."""
    if not graphs:
        st.warning("No evaluation graph PNGs were found in results/.")
        return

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
                        st.image(
                            str(graph["path"]),
                            caption=graph["caption"],
                            width="stretch",
                        )


def _render_evaluation_dashboard() -> None:
    """Render Section D: committed metrics, histories, diversity stats, and PNG gallery."""
    st.header("Evaluation Dashboard: LSTM vs GRU")

    try:
        bundle = cached_load_evaluation_bundle()
    except FileNotFoundError as err:
        st.error(f"Evaluation artifact missing: {err}")
        return
    except Exception:
        st.error("Unable to load evaluation metrics and charts.")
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
        f"Evaluated on {meta.get('test_sequences', 110717):,} held-out test sequences "
        f"(fingerprint `{meta.get('test_dataset_fingerprint', 'N/A')}`) using "
        f"`LSTM_best.keras` and `GRU_best.keras`."
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Test Loss (GRU vs LSTM)",
        f"{gru_m['test_loss']:.4f}",
        delta=f"{gru_m['test_loss'] - lstm_m['test_loss']:.4f} vs LSTM",
        delta_color="inverse",
    )
    k2.metric(
        "Test Accuracy (GRU / LSTM)",
        f"{gru_m['test_accuracy']:.4f}",
        delta=f"{lstm_m['test_accuracy']:.4f} LSTM",
        delta_color="off",
    )
    k3.metric(
        "Perplexity (GRU vs LSTM)",
        f"{gru_m['perplexity']:.4f}",
        delta=f"{gru_m['perplexity'] - lstm_m['perplexity']:.4f} vs LSTM",
        delta_color="inverse",
    )
    k4.metric(
        "Parameters (GRU vs LSTM)",
        f"{gru_m['total_parameters']:,}",
        delta=f"{gru_m['total_parameters'] - lstm_m['total_parameters']:,} (-21.92%)",
        delta_color="off",
    )
    k5.metric(
        "Model File Size",
        f"{gru_m['model_file_size_mb']:.3f} MB",
        delta=f"LSTM: {lstm_m['model_file_size_mb']:.3f} MB",
        delta_color="off",
    )
    k6.metric(
        "Test Eval Time (CPU)",
        f"{gru_m['test_eval_seconds']:.2f} s",
        delta=f"LSTM: {lstm_m['test_eval_seconds']:.2f} s",
        delta_color="off",
    )

    st.subheader("Official Comparison Table (`results/comparison.csv`)")
    st.dataframe(comp_df, hide_index=True, width="stretch")
    st.info(
        "**Training Time:** `Unavailable` — training duration was not recorded in "
        "`src/train_models.py` or `models/*_history.json`."
    )

    _render_metric_definitions()

    st.subheader("Training & Validation Curves")
    _render_history_charts(histories)

    st.subheader("Generation Diversity & Speed Across Temperatures")
    _render_temperature_analysis(gen_analysis)

    st.subheader("Committed Evaluation Comparison Graphs")
    _render_static_graphs(graphs)


# ==========================================
# MAIN ENTRYPOINT
# ==========================================

def main() -> None:
    """Run the Streamlit application."""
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
    _render_sidebar(char_to_id)
    _render_project_intro()

    tab_generate, tab_dashboard = st.tabs(
        ["Text Generator & Model Comparison", "Evaluation Dashboard"]
    )

    with tab_generate:
        _render_generator_section(char_to_id, id_to_char, presets)

    with tab_dashboard:
        _render_evaluation_dashboard()


if __name__ == "__main__":
    main()
