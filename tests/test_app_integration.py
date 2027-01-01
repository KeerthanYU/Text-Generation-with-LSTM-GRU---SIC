"""Automated unit, model-compatibility, equivalence, and Streamlit UI tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import ui_helpers as h  # noqa: E402


class TestVocabularyAndValidation(unittest.TestCase):
    """Tests for vocabulary integrity, parameter bounds, and prompt validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.char_to_id, cls.id_to_char = h.load_vocabularies()

    def test_vocabulary_size_and_bijectivity(self) -> None:
        self.assertTrue(h.check_constants_alignment())
        self.assertEqual(len(self.char_to_id), 65)
        self.assertEqual(len(self.id_to_char), 65)
        self.assertEqual(set(self.id_to_char.keys()), set(range(65)))
        self.assertEqual(set(self.char_to_id.values()), set(range(65)))
        for ch, idx in self.char_to_id.items():
            self.assertEqual(self.id_to_char[idx], ch)

    def test_preset_prompts_are_valid(self) -> None:
        presets = h.get_preset_prompts(self.char_to_id)
        self.assertEqual(len(presets), 3)
        for prompt in presets.values():
            res = h.validate_prompt(prompt, self.char_to_id)
            self.assertTrue(res.is_valid)

    def test_backend_parameter_validation(self) -> None:
        self.assertEqual(h.validate_model_name(" lstm "), "LSTM")
        self.assertEqual(h.validate_model_name("GRU"), "GRU")
        for bad_model in ("RNN", "", 123):
            with self.assertRaises(ValueError):
                h.validate_model_name(bad_model)  # type: ignore[arg-type]

        self.assertEqual(h.validate_generation_length(50), 50)
        self.assertEqual(h.validate_generation_length(200), 200)
        self.assertEqual(h.validate_generation_length(500), 500)
        for bad_len in (0, -50, 49, 501, 200.0, True):
            with self.assertRaises(ValueError):
                h.validate_generation_length(bad_len)

        self.assertEqual(h.validate_temperature(0.2), 0.2)
        self.assertEqual(h.validate_temperature(0.2 + 0.1), 0.3)
        self.assertEqual(h.validate_temperature(1.5), 1.5)
        for bad_temp in (0.0, -0.5, 0.19, 1.51, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                h.validate_temperature(bad_temp)

        self.assertIsNone(h.validate_random_seed(None, use_seed=False))
        self.assertEqual(h.validate_random_seed(42, use_seed=True), 42)
        for bad_seed in (None, -1, True, "42"):
            with self.assertRaises(ValueError):
                h.validate_random_seed(bad_seed, use_seed=True)

    def test_prompt_validation_and_padding(self) -> None:
        for empty_prompt in ("", "   \n  "):
            res = h.validate_prompt(empty_prompt, self.char_to_id)
            self.assertFalse(res.is_valid)
            with self.assertRaises(ValueError):
                h.require_valid_prompt(empty_prompt, self.char_to_id)

        bad_res = h.validate_prompt('Hello "12"\t!', self.char_to_id)
        self.assertFalse(bad_res.is_valid)
        self.assertEqual(bad_res.unsupported_chars, ['"', "1", "2", "\t"])
        self.assertIn("1", bad_res.error_message or "")

        crlf_res = h.require_valid_prompt("First Citizen:\r\nBefore we proceed", self.char_to_id)
        self.assertEqual(crlf_res.normalized_prompt, "First Citizen:\nBefore we proceed")
        self.assertTrue(crlf_res.is_short_prompt)
        self.assertEqual(crlf_res.padding_chars_needed, 68)

        ids = h.prepare_input_ids(crlf_res.normalized_prompt, self.char_to_id)
        self.assertEqual(len(ids), 100)
        self.assertEqual(ids[:68], [self.char_to_id[" "]] * 68)

        long_prompt = "A" * 125
        long_res = h.require_valid_prompt(long_prompt, self.char_to_id)
        self.assertEqual(long_res.truncated_chars, 25)
        self.assertEqual(len(h.prepare_input_ids(long_res.normalized_prompt, self.char_to_id)), 100)


class TestModelsEquivalenceAndGeneration(unittest.TestCase):
    """Tests for model loading, compiled logit equivalence, generation, and export."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.char_to_id, cls.id_to_char = h.load_vocabularies()
        cls.lstm_model = h.load_trained_model("LSTM")
        cls.gru_model = h.load_trained_model("GRU")
        h.warmup_compiled_model(cls.lstm_model)
        h.warmup_compiled_model(cls.gru_model)
        cls.models = {"LSTM": cls.lstm_model, "GRU": cls.gru_model}
        cls.x_test = np.load(PROJECT_ROOT / "data" / "processed" / "X_test.npy", mmap_mode="r")

    def test_model_shapes_and_parameter_counts(self) -> None:
        self.assertEqual(tuple(self.lstm_model.input_shape), (None, 100))
        self.assertEqual(tuple(self.lstm_model.output_shape), (None, 100, 65))
        self.assertEqual(self.lstm_model.count_params(), 148289)

        self.assertEqual(tuple(self.gru_model.input_shape), (None, 100))
        self.assertEqual(tuple(self.gru_model.output_shape), (None, 100, 65))
        self.assertEqual(self.gru_model.count_params(), 115777)

    def test_compiled_logits_numerical_equivalence(self) -> None:
        windows = [
            h.prepare_input_ids("To be, or not to be", self.char_to_id),
            self.x_test[0].tolist(),
            self.x_test[5000].tolist(),
        ]
        for model_name, model in self.models.items():
            for win in windows:
                base_logits = model(np.array([win], dtype=np.int32), training=False)[0, -1, :].numpy()
                opt_logits = h.predict_next_logits_compiled(model, win)
                self.assertTrue(
                    np.allclose(base_logits, opt_logits, rtol=1e-5, atol=1e-5),
                    f"Logits mismatch for {model_name}",
                )

    def test_optimized_generation_matches_baseline_and_reproduces(self) -> None:
        prompt = "To be, or not to be"
        for model_name, model in self.models.items():
            base_res = h.generate_text_baseline(
                model,
                model_name,
                prompt,
                self.char_to_id,
                self.id_to_char,
                num_chars=50,
                temperature=0.8,
                random_seed=42,
                use_seed=True,
            )
            opt_res = h.generate_text_optimized(
                model,
                model_name,
                prompt,
                self.char_to_id,
                self.id_to_char,
                num_chars=50,
                temperature=0.8,
                random_seed=42,
                use_seed=True,
            )
            repeat_res = h.generate_text_with_fallback(
                model,
                model_name,
                prompt,
                self.char_to_id,
                self.id_to_char,
                num_chars=50,
                temperature=0.8,
                random_seed=42,
                use_seed=True,
            )
            self.assertEqual(opt_res.full_text, base_res.full_text)
            self.assertEqual(repeat_res.full_text, opt_res.full_text)
            self.assertEqual(opt_res.num_chars_generated, 50)
            self.assertTrue(opt_res.full_text.startswith(prompt))
            self.assertTrue(set(opt_res.full_text).issubset(self.char_to_id.keys()))

    def test_fallback_to_baseline_on_compiled_error(self) -> None:
        with patch.object(h, "generate_text_optimized", side_effect=RuntimeError("Trace failure")):
            res = h.generate_text_with_fallback(
                self.lstm_model,
                "LSTM",
                "To be, or not to be",
                self.char_to_id,
                self.id_to_char,
                num_chars=50,
                temperature=0.8,
                random_seed=42,
                use_seed=True,
            )
        self.assertEqual(res.engine_used, "baseline_src_generation")
        self.assertEqual(res.num_chars_generated, 50)

    def test_evaluation_bundle_and_download_formatting(self) -> None:
        bundle = h.load_evaluation_bundle()
        self.assertEqual(bundle["comparison_df"].shape, (9, 3))
        self.assertEqual(set(bundle["histories"].keys()), {"LSTM", "GRU"})
        self.assertEqual(len(bundle["graphs"]), 11)
        self.assertTrue(all(g["path"].is_file() for g in bundle["graphs"]))

        res = h.generate_text_optimized(
            self.lstm_model,
            "LSTM",
            "To be, or not to be",
            self.char_to_id,
            self.id_to_char,
            num_chars=50,
            temperature=0.8,
            random_seed=42,
            use_seed=True,
        )
        txt = h.format_generation_download_txt(res)
        self.assertIn("Model: LSTM (LSTM_best.keras)", txt)
        self.assertIn("Temperature: 0.8", txt)
        self.assertIn("Generation Length: 50 characters", txt)
        self.assertIn("Random Seed: 42", txt)
        self.assertIn(res.full_text, txt)


class TestStreamlitAppEndToEnd(unittest.TestCase):
    """Headless end-to-end UI tests using Streamlit AppTest."""

    def test_app_import_with_app_dir_first_in_sys_path(self) -> None:
        """Simulate `streamlit run app/app.py` where app/ starts at sys.path[0]."""
        import runpy

        app_dir = str(PROJECT_ROOT / "app")
        orig_path = list(sys.path)
        try:
            sys.path.insert(0, app_dir)
            ns = runpy.run_path(str(PROJECT_ROOT / "app" / "app.py"), run_name="not_main")
            self.assertIn("main", ns)
        finally:
            sys.path[:] = orig_path

    def test_streamlit_ui_flows_and_error_handling(self) -> None:
        app_path = str(PROJECT_ROOT / "app" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nav_page"], "New Generation")
        self.assertTrue(any("Generate character-level text" in md.value for md in at.markdown))

        # Verify custom CSS is inside a valid <style> block without indented code-block markdown or escapes
        css_blocks = [md for md in at.markdown if "<style>" in md.value]
        self.assertEqual(len(css_blocks), 1)
        css_body = css_blocks[0].value
        self.assertTrue(css_blocks[0].allow_html)
        self.assertTrue(css_body.startswith("<style>") and css_body.endswith("</style>"))
        self.assertFalse(any(line.startswith("    ") for line in css_body.splitlines()))
        self.assertFalse(any(esc in css_body for esc in (r"\*", r"\_", r"\:")))
        link_blocks = [md for md in at.markdown if "<link " in md.value]
        self.assertEqual(len(link_blocks), 1)
        self.assertTrue(link_blocks[0].allow_html)
        self.assertFalse(any(line.startswith("    ") for line in link_blocks[0].value.splitlines()))
        self.assertEqual(len(at.get("text")), 0)
        self.assertEqual(len(at.get("code")), 0)

        # Click starter prompt chip on welcome screen
        at.button(key="welcome_preset_1").click().run()
        self.assertEqual(at.session_state["prompt_text"], "First Citizen:\nBefore we proceed")

        # Verify Randomize seed button works cleanly
        at.button(key="randomize_seed_btn").click().run()
        self.assertTrue(at.session_state["use_seed_checkbox"])
        self.assertGreaterEqual(at.session_state["seed_input"], 0)

        # Restore preset 0 and run single LSTM 1.0 generation
        at.button(key="welcome_preset_0").click().run()
        at.radio(key="model_mode").set_value("LSTM 1.0")
        at.slider(key="gen_length_slider").set_value(50)
        at.slider(key="temperature_slider").set_value(0.8)
        at.number_input(key="seed_input").set_value(42)
        at.button(key="generate_button").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["last_generation"]["outputs"]["LSTM 1.0"].num_chars_generated, 50)
        self.assertEqual(len(at.session_state["chat_history"]), 1)
        self.assertGreaterEqual(len(at.get("code")), 1)

        # Single GRU 1.0 generation appends to conversation history
        at.radio(key="model_mode").set_value("GRU 1.0").run()
        at.button(key="generate_button").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["last_generation"]["outputs"]["GRU 1.0"].num_chars_generated, 50)
        self.assertEqual(len(at.session_state["chat_history"]), 2)

        # Compare Models (default LSTM 1.0 vs GRU 1.0) + downloads + history preserved
        at.radio(key="model_mode").set_value("Compare Models").run()
        at.button(key="generate_button").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(
            set(at.session_state["last_generation"]["outputs"].keys()),
            {"LSTM 1.0", "GRU 1.0"},
        )
        self.assertEqual(len(at.session_state["chat_history"]), 3)
        self.assertGreaterEqual(len(at.get("download_button")), 5)
        self.assertGreaterEqual(len(at.get("code")), 4)

        # Restore previous generation turn from sidebar Recent history
        at.button(key="hist_btn_0").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_turn_index"], 0)
        self.assertEqual(at.session_state["last_generation"]["mode"], "LSTM 1.0")

        # Clear history button clears conversation history and active turn
        at.button(key="clear_history_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["chat_history"], [])
        self.assertIsNone(at.session_state["active_turn_index"])
        self.assertIsNone(at.session_state["last_generation"])

        # Invalid prompt disables generate button
        at.text_area(key="prompt_text").set_value('Invalid "123"\t').run()
        self.assertTrue(any("Unsupported character" in e.value for e in at.error))
        self.assertTrue(at.button(key="generate_button").disabled)

        # Graceful model-loading error handling
        st.cache_resource.clear()
        with patch.object(h, "load_trained_model", side_effect=FileNotFoundError("Missing file")):
            at.text_area(key="prompt_text").set_value("To be, or not to be").run()
            at.radio(key="model_mode").set_value("LSTM 1.0").run()
            at.button(key="generate_button").click().run()
        st.cache_resource.clear()
        self.assertFalse(at.exception)
        self.assertTrue(any("missing" in e.value.lower() for e in at.error))

        # Verify Model Comparison, Evaluation & Analytics, and About Project navigation
        at.button(key="nav_btn_1").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nav_page"], "Model Comparison")
        at.slider(key="compare_len_slider").set_value(50)
        at.button(key="compare_run_button").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(
            set(at.session_state["last_comparison"]["outputs"].keys()),
            {"LSTM 1.0", "GRU 1.0"},
        )

        at.button(key="nav_btn_2").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nav_page"], "Evaluation & Analytics")
        # Option 1 defaults Evaluation & Analytics to Stage 4; switch to Baseline 1.0 Study for 11-graph regression checks
        at.radio(key="eval_scope_selector").set_value("Baseline 1.0 Study (11 Graphs)").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("arrow_vega_lite_chart")), 4)
        self.assertEqual(
            [t.label for t in at.tabs],
            [
                "Training & Convergence",
                "Model Comparison",
                "Diversity & Sampling",
                "Diagnostics & All Graphs",
            ],
        )
        total_imgs = sum(len(blk.proto.imgs) for blk in at.get("imgs"))
        # 11 tab-specific graphs + 11 continuous gallery graphs in Tab 4 = 22 image elements
        self.assertEqual(total_imgs, 22)
        self.assertTrue(any("Unavailable" in info.value for info in at.info))

        at.button(key="nav_btn_3").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nav_page"], "About Project")
        self.assertTrue(any("About SIC — Neural Text Studio" in md.value for md in at.markdown))

        # Reset conversation cleanly via + New generation button
        at.button(key="new_gen_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nav_page"], "New Generation")
        self.assertEqual(at.session_state["chat_history"], [])

    def test_versioned_models_creative_comparison_and_chat_ui(self) -> None:
        app_path = str(PROJECT_ROOT / "app" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=120)
        at.run()
        self.assertFalse(at.exception)

        # Verify selector exposes all 5 options: LSTM 1.0, GRU 1.0, LSTM 2.0, GRU 2.0, Compare Models
        self.assertEqual(
            list(at.radio(key="model_mode").options),
            ["LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0", "Compare Models"],
        )

        # 1. Select LSTM 2.0 on New Generation & verify modern preset + Top-K controls work
        at.radio(key="model_mode").set_value("LSTM 2.0").run()
        self.assertFalse(at.exception)
        at.button(key="welcome_enh_preset_0").click().run()
        self.assertIn("2026", at.session_state["prompt_text"])
        at.slider(key="gen_length_slider").set_value(50)
        at.slider(key="top_k_slider").set_value(10)
        at.slider(key="rep_penalty_slider").set_value(1.15)
        at.button(key="generate_button").click().run()
        self.assertFalse(at.exception)
        last_l2 = at.session_state["last_generation"]
        self.assertEqual(last_l2["outputs"]["LSTM 2.0"].model_version, "LSTM 2.0")
        self.assertEqual(last_l2["outputs"]["LSTM 2.0"].num_chars_generated, 50)

        # Also test GRU 2.0 cleanly on the same modern prompt
        at.radio(key="model_mode").set_value("GRU 2.0").run()
        at.button(key="generate_button").click().run()
        self.assertFalse(at.exception)
        last_g2 = at.session_state["last_generation"]
        self.assertEqual(last_g2["outputs"]["GRU 2.0"].model_version, "GRU 2.0")
        self.assertEqual(last_g2["outputs"]["GRU 2.0"].num_chars_generated, 50)

        # 2. Navigate to Model Comparison & run All 4 Versions (LSTM 1.0, GRU 1.0, LSTM 2.0, GRU 2.0)
        at.button(key="nav_btn_1").click().run()
        self.assertFalse(at.exception)
        at.button(key="comp_quick_all4").click().run()
        at.text_area(key="compare_prompt_text").set_value("First Citizen:\nBefore we proceed")
        at.slider(key="compare_len_slider").set_value(50)
        at.button(key="compare_run_button").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(
            set(at.session_state["last_comparison"]["outputs"].keys()),
            {"LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"},
        )

        # 3. Navigate to Conversational AI (nav_btn_4) -> LSTM 2.0 & GRU 2.0 multi-turn chat
        at.button(key="nav_btn_4").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nav_page"], "Conversational AI")
        self.assertEqual(list(at.radio(key="chat_model_select").options), ["LSTM 2.0", "GRU 2.0"])
        self.assertTrue(any("160" in info.value and "character" in info.value.lower() for info in at.info))

        # Turn 1 with LSTM 2.0
        at.button(key="chat_starter_1").click().run()
        at.slider(key="chat_max_len_slider").set_value(40)
        at.radio(key="chat_model_select").set_value("LSTM 2.0")
        at.button(key="chat_send_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["convo_messages"]), 1)
        self.assertEqual(at.session_state["convo_messages"][0]["model_version"], "LSTM 2.0")

        # Turn 2 with GRU 2.0
        at.text_area(key="chat_input_text").set_value("Tell me a short fact about oceans.")
        at.radio(key="chat_model_select").set_value("GRU 2.0")
        at.button(key="chat_send_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["convo_messages"]), 2)
        self.assertEqual(at.session_state["convo_messages"][1]["model_version"], "GRU 2.0")
        self.assertTrue(any("transcript" in btn.label.lower() for btn in at.get("download_button")))

        # Unsupported character in chat blocks Send cleanly
        at.text_area(key="chat_input_text").set_value("Hello \u2603").run()
        self.assertTrue(any("Unsupported character" in err.value for err in at.error))
        self.assertTrue(at.button(key="chat_send_btn").disabled)

        # Clear conversation button resets thread cleanly
        at.button(key="chat_clear_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["convo_messages"], [])

    def test_mixed_version_prompt_validation_ui(self) -> None:
        app_path = str(PROJECT_ROOT / "app" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        self.assertFalse(at.exception)

        # A. Model Comparison page: All 4 Versions with a Version-2.0-only prompt
        at.button(key="nav_btn_1").click().run()
        self.assertFalse(at.exception)
        at.button(key="comp_quick_all4").click().run()

        v2_prompt = "In 2026, AI helps (100%)"
        at.text_area(key="compare_prompt_text").set_value(v2_prompt).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.button(key="compare_run_button").disabled)
        self.assertEqual(len(at.error), 0)
        self.assertTrue(any("Skipped models" in w.value and "LSTM 1.0" in w.value and "GRU 1.0" in w.value for w in at.warning))

        at.slider(key="compare_len_slider").set_value(50)
        at.button(key="compare_run_button").click().run()
        self.assertFalse(at.exception)
        comp = at.session_state["last_comparison"]
        self.assertEqual(set(comp["outputs"].keys()), {"LSTM 2.0", "GRU 2.0"})
        self.assertEqual([s["version_label"] for s in comp["skipped"]], ["LSTM 1.0", "GRU 1.0"])
        self.assertEqual(comp["prompt"], v2_prompt)
        for out in comp["outputs"].values():
            self.assertEqual(out.prompt, v2_prompt)
            self.assertTrue(out.full_text.startswith(v2_prompt))
        self.assertTrue(any("Generated successfully" in i.value and "LSTM 2.0" in i.value and "GRU 2.0" in i.value for i in at.info))
        self.assertTrue(any("Skipped models (prompt incompatible)" in w.value and "LSTM 1.0" in w.value for w in at.warning))

        # Prompt unsupported by ALL selected models blocks comparison cleanly
        at.text_area(key="compare_prompt_text").set_value("Hello \u2603").run()
        self.assertTrue(at.button(key="compare_run_button").disabled)
        self.assertTrue(len(at.error) >= 1)

        # B. New Generation Compare Models (1.0 + 2.0 mix) and individual 1.0 preservation
        at.button(key="nav_btn_0").click().run()
        self.assertFalse(at.exception)
        at.radio(key="model_mode").set_value("Compare Models").run()
        at.multiselect(key="new_gen_compare_versions").set_value(["LSTM 1.0", "LSTM 2.0"]).run()
        mix_prompt = "Year 2026 AI"
        at.text_area(key="prompt_text").set_value(mix_prompt).run()
        self.assertFalse(at.button(key="generate_button").disabled)
        self.assertEqual(len(at.error), 0)
        self.assertTrue(any("Will skip" in w.value and "LSTM 1.0" in w.value for w in at.warning))

        at.slider(key="gen_length_slider").set_value(50)
        at.button(key="generate_button").click().run()
        self.assertFalse(at.exception)
        last_mix = at.session_state["last_generation"]
        self.assertEqual(list(last_mix["outputs"].keys()), ["LSTM 2.0"])
        self.assertEqual([s["version_label"] for s in last_mix["skipped"]], ["LSTM 1.0"])
        self.assertEqual(last_mix["outputs"]["LSTM 2.0"].prompt, mix_prompt)
        self.assertTrue(any("Generated successfully" in i.value and "LSTM 2.0" in i.value for i in at.info))
        self.assertTrue(any("Skipped models (prompt incompatible)" in w.value and "LSTM 1.0" in w.value for w in at.warning))

        # Universal unsupported prompt blocks New Generation Compare Models
        at.text_area(key="prompt_text").set_value("Hello \u2603").run()
        self.assertTrue(at.button(key="generate_button").disabled)
        self.assertTrue(len(at.error) >= 1)

        # Individual LSTM 1.0 preserves strict 65-char rejection
        at.radio(key="model_mode").set_value("LSTM 1.0").run()
        at.text_area(key="prompt_text").set_value("Year 2026").run()
        self.assertTrue(at.button(key="generate_button").disabled)
        self.assertTrue(any("Unsupported character" in err.value for err in at.error))

    def test_stage4_evaluation_dashboard_ui(self) -> None:
        app_path = str(PROJECT_ROOT / "app" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        self.assertFalse(at.exception)

        # Option 1: Navigating to Evaluation & Analytics defaults directly to All 4 Versions — Stage 4 Evaluation
        at.button(key="nav_btn_2").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["nav_page"], "Evaluation & Analytics")
        self.assertEqual(
            list(at.radio(key="eval_scope_selector").options),
            ["All 4 Versions — Stage 4 Evaluation", "Baseline 1.0 Study (11 Graphs)"],
        )
        self.assertEqual(
            at.radio(key="eval_scope_selector").value,
            "All 4 Versions — Stage 4 Evaluation",
        )
        self.assertTrue(any("Fair Evaluation Notice" in info.value for info in at.info))
        self.assertEqual(len(at.get("arrow_vega_lite_chart")), 6)
        total_imgs = sum(len(blk.proto.imgs) for blk in at.get("imgs"))
        self.assertEqual(total_imgs, 4)
        self.assertTrue(any("stage 4 results csv" in b.label.lower() for b in at.get("download_button")))
        self.assertTrue(any("stage 4 report" in b.label.lower() for b in at.get("download_button")))
        self.assertTrue(any("Four-Model Performance Comparison" in md.value for md in at.markdown))
        self.assertTrue(any("Evaluation Methodology & Limitations" in md.value for md in at.markdown))

        # Switch Stage 4 sample case to a 96-char Version-2.0-only prompt to inspect skip disclosure
        at.selectbox(key="stage4_sample_case_select").set_value(4).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Strict non-substitution skip" in w.value for w in at.warning))

    def test_stage5_about_overview_and_ux_polish(self) -> None:
        from app import ui_helpers as h

        catalog = h.load_project_dataset_catalog()
        self.assertEqual(catalog["v1"]["dataset_id"], "sarnab/Shakespeare_Corpus")
        self.assertEqual(catalog["v1"]["license"], "MIT")
        self.assertIn("sources", catalog["v2_manifest"])
        report_texts = h.load_stage4_report_texts()
        self.assertIn("report_md", report_texts)

        app_path = str(PROJECT_ROOT / "app" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        self.assertFalse(at.exception)

        # New Generation welcome overview guide renders cleanly
        self.assertTrue(any("LSTM 1.0" in md.value and "LSTM 2.0" in md.value and "160 chars" in md.value for md in at.markdown))

        # Model Comparison quick switch resets preset dropdown cleanly
        at.button(key="nav_btn_1").click().run()
        at.button(key="comp_quick_v2").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(list(at.session_state["compare_models_multiselect"]), ["LSTM 2.0", "GRU 2.0"])
        self.assertEqual(at.session_state["compare_preset_select"], "Custom prompt")

        # About Project renders all 4 model specs, dataset licenses, editable placeholders, and GitHub URL
        at.button(key="nav_btn_3").click().run()
        self.assertFalse(at.exception)
        md_blob = "\n".join(m.value for m in at.markdown)
        self.assertIn("About SIC — Neural Text Studio", md_blob)
        self.assertIn("Version 1.0 Architecture", md_blob)
        self.assertIn("Version 2.0 Architecture", md_blob)
        self.assertIn("Model Limitations & Scope", md_blob)
        self.assertIn("KeerthanYU/Text-Generation-with-LSTM-GRU---SIC", md_blob)
        self.assertIn("not", md_blob.lower())
        self.assertIn("ChatGPT-equivalent", md_blob)
        self.assertIn("[Editable placeholder:", at.session_state["about_institution_note"])

        at.text_input(key="about_institution_note").set_value("SIC Batch 2027 · Demo").run()
        self.assertEqual(at.session_state["about_institution_note"], "SIC Batch 2027 · Demo")
        at.button(key="about_reset_placeholders_btn").click().run()
        self.assertFalse(at.exception)
        self.assertIn("[Editable placeholder:", at.session_state["about_institution_note"])

        # Conversational AI renders clean heading and valid HTML tags (no literal backticks in subtitle HTML)
        at.button(key="nav_btn_4").click().run()
        self.assertFalse(at.exception)
        chat_mds = "\n".join(m.value for m in at.markdown)
        self.assertIn("Conversational AI", chat_mds)
        self.assertIn("<code>USER:</code>", chat_mds)

    def test_editorial_theme_toggle_and_clear_prompt(self) -> None:
        from app.theme import build_editorial_css

        for mode in ("light", "dark"):
            css = build_editorial_css(theme=mode, reduced_motion=False)
            self.assertTrue(css.startswith("<style>") and css.endswith("</style>"))
            self.assertFalse(any(line.startswith("    ") for line in css.splitlines()))
            self.assertFalse(any(esc in css for esc in (r"\*", r"\_", r"\:")))

        app_path = str(PROJECT_ROOT / "app" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["ui_theme"], "light")

        # Verify editorial masthead, marquee, sprigs, 4 numbered edition cards & espresso footer
        all_mds = "\n".join(m.value for m in at.markdown)
        self.assertIn("ed-masthead-bar", all_mds)
        self.assertIn("ed-marquee", all_mds)
        self.assertIn("model-cards-grid", all_mds)
        self.assertIn("ed-footer-band", all_mds)
        self.assertIn("<svg", all_mds)
        light_css = [m.value for m in at.markdown if "<style>" in m.value][0]
        self.assertIn("color-scheme: light", light_css)
        self.assertIn("#F6EEDF", light_css)

        # Toggle Espresso Dark theme + Reduced Motion cleanly
        at.radio(key="ui_theme_toggle").set_value("Dark").run()
        at.checkbox(key="ui_reduced_motion").set_value(True).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["ui_theme"], "dark")
        dark_css = [m.value for m in at.markdown if "<style>" in m.value][0]
        self.assertIn("color-scheme: dark", dark_css)
        self.assertIn("#1A110C", dark_css)

        # Verify Clear Prompt button empties prompt_text and disables Generate cleanly
        at.button(key="clear_prompt_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["prompt_text"], "")
        self.assertTrue(at.button(key="generate_button").disabled)

        # Restore preset & switch back to Light Parchment mode cleanly across navigation
        at.button(key="welcome_preset_0").click().run()
        at.radio(key="ui_theme_toggle").set_value("Light").run()
        at.button(key="nav_btn_1").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["ui_theme"], "light")


if __name__ == "__main__":
    unittest.main()
