"""Unit and verification tests for Stage 1 multi-domain data loader and weight transfer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.continued_training import (  # noqa: E402
    ENHANCED_SEQUENCE_LENGTH,
    MODELS_DIR,
    ORIG_DATA_DIR,
    ORIGINAL_MODEL_PATHS,
    plot_training_histories,
    prepare_and_verify_enhanced_models,
    train_enhanced_model,
)
from src.conversation import (  # noqa: E402
    ENHANCED_MODEL_PATHS,
    ENHANCED_VOCAB_SIZE,
    _trim_stop_marker,
    apply_repetition_penalty_to_logits,
    apply_top_k_to_logits,
    decode_enhanced_ids,
    encode_enhanced_text,
    format_conversation_context,
    generate_chat_reply,
    generate_enhanced_text,
    get_chat_starter_prompts,
    get_enhanced_preset_prompts,
    load_enhanced_model,
    load_enhanced_vocabularies,
    prepare_enhanced_input_ids,
    validate_enhanced_generation_params,
    validate_enhanced_prompt,
)
from src.data_loader import (  # noqa: E402
    ENHANCED_CHAR_TO_ID_PATH,
    ENHANCED_DATA_DIR,
    ENHANCED_ID_TO_CHAR_PATH,
    ENHANCED_MANIFEST_PATH,
    build_expanded_vocabulary,
    encode_split_text,
    load_original_vocab,
    normalize_to_clean_ascii,
    split_records_80_10_10,
    write_sequence_memmaps,
)


class TestDataLoaderAndExpandedVocab(unittest.TestCase):
    """Verify multi-source normalization, expanded vocab preservation, and memmaps."""

    def test_normalization_and_unicode_folding(self) -> None:
        raw = "Hello \u201cworld\u201d \u2014 it\u2019s 2026!\r\nCaf\u00e9 & 100% fun.\n\n\n"
        norm = normalize_to_clean_ascii(raw)
        self.assertEqual(norm, 'Hello "world" - it\'s 2026!\nCafe & 100% fun.')
        self.assertIsNone(normalize_to_clean_ascii("   \r\n  "))
        self.assertIsNone(normalize_to_clean_ascii("\u4e2d\u6587\u65e5\u672c\u8a9e"))

    def test_expanded_vocab_preserves_original_0_to_64(self) -> None:
        orig_c2i = load_original_vocab()
        sample_texts = [
            "USER: What is 2 + 2?\nASSISTANT: It is 4! (See \"math\" & 100%.)",
            "First Citizen:\nBefore we proceed, $50 or 3.",
        ]
        new_c2i, new_i2c = build_expanded_vocabulary(sample_texts, orig_c2i)
        self.assertGreater(len(new_c2i), 65)
        self.assertEqual(len(new_c2i), len(new_i2c))
        for ch, idx in orig_c2i.items():
            self.assertEqual(new_c2i[ch], idx)
            self.assertEqual(new_i2c[idx], ch)
        for added in ('"', "0", "1", "2", "4", "(", ")", "+", "%"):
            self.assertIn(added, new_c2i)
            self.assertGreaterEqual(new_c2i[added], 65)

    def test_memmap_sequence_window_shift(self) -> None:
        orig_c2i = load_original_vocab()
        sample = ["Line " + chr(65 + i) for i in range(20)]
        tr, va, te = split_records_80_10_10(sample, seed=42)
        self.assertEqual((len(tr), len(va), len(te)), (16, 2, 2))
        self.assertEqual(set(tr) | set(va) | set(te), set(sample))

        c2i, _ = build_expanded_vocabulary([" ".join(sample)], orig_c2i)
        encoded = encode_split_text(" ".join(sample), c2i)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            x_path, y_path = tmp / "X.npy", tmp / "y.npy"
            info = write_sequence_memmaps(encoded, x_path, y_path, sequence_length=12, stride=2)
            x = np.load(x_path, mmap_mode="r")
            y = np.load(y_path, mmap_mode="r")
            try:
                self.assertEqual(x.shape, (info["num_sequences"], 12))
                self.assertEqual(y.shape, (info["num_sequences"], 12))
                self.assertEqual(x.dtype, np.int32)
                self.assertTrue(np.array_equal(x[0, 1:], y[0, :-1]))
            finally:
                if getattr(x, "_mmap", None) is not None:
                    x._mmap.close()
                if getattr(y, "_mmap", None) is not None:
                    y._mmap.close()
                del x, y

    def test_generated_enhanced_dataset_artifacts(self) -> None:
        self.assertTrue(ENHANCED_CHAR_TO_ID_PATH.is_file(), "Enhanced char_to_id.json missing")
        self.assertTrue(ENHANCED_ID_TO_CHAR_PATH.is_file(), "Enhanced id_to_char.json missing")
        self.assertTrue(ENHANCED_MANIFEST_PATH.is_file(), "dataset_manifest.json missing")

        orig_c2i = load_original_vocab(ORIG_DATA_DIR / "char_to_id.json")
        with open(ENHANCED_CHAR_TO_ID_PATH, "r", encoding="utf-8") as fh:
            enh_c2i = {str(k): int(v) for k, v in json.load(fh).items()}
        with open(ENHANCED_ID_TO_CHAR_PATH, "r", encoding="utf-8") as fh:
            enh_i2c = {int(k): str(v) for k, v in json.load(fh).items()}
        with open(ENHANCED_MANIFEST_PATH, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        self.assertEqual(len(enh_c2i), len(enh_i2c))
        self.assertEqual(set(enh_c2i.values()), set(range(len(enh_c2i))))
        for ch, idx in orig_c2i.items():
            self.assertEqual(enh_c2i[ch], idx)
            self.assertEqual(enh_i2c[idx], ch)

        self.assertEqual(manifest["sequence_length"], ENHANCED_SEQUENCE_LENGTH)
        self.assertTrue(manifest["preserved_original_ids"])
        for split in ("train", "val", "test"):
            x = np.load(ENHANCED_DATA_DIR / f"X_{split}.npy", mmap_mode="r")
            y = np.load(ENHANCED_DATA_DIR / f"y_{split}.npy", mmap_mode="r")
            try:
                self.assertEqual(x.shape[1], ENHANCED_SEQUENCE_LENGTH)
                self.assertEqual(x.shape, y.shape)
                self.assertEqual(x.dtype, np.int32)
                self.assertLess(int(np.max(x)), len(enh_c2i))
                self.assertTrue(np.array_equal(x[0, 1:], y[0, :-1]))
            finally:
                if getattr(x, "_mmap", None) is not None:
                    x._mmap.close()
                if getattr(y, "_mmap", None) is not None:
                    y._mmap.close()
                del x, y


class TestWeightTransferCompatibility(unittest.TestCase):
    """Verify verbatim recurrent weight copy, Embedding/Dense slices, and pre-train logits."""

    def test_baseline_checkpoints_untouched_and_transfer_verified(self) -> None:
        for path in ORIGINAL_MODEL_PATHS.values():
            self.assertTrue(path.is_file())

        report = prepare_and_verify_enhanced_models()
        self.assertGreater(report["enhanced_vocab_size"], 65)
        self.assertEqual(report["enhanced_sequence_length"], ENHANCED_SEQUENCE_LENGTH)

        for model_type in ("LSTM", "GRU"):
            res = report["models"][model_type]
            self.assertEqual(res["baseline_input_shape"], [None, 100])
            self.assertEqual(res["enhanced_input_shape"], [None, 160])
            self.assertEqual(res["baseline_output_shape"], [None, 100, 65])
            self.assertEqual(
                res["enhanced_output_shape"],
                [None, 160, report["enhanced_vocab_size"]],
            )
            self.assertTrue(res["preserved_ids_0_to_64"])
            self.assertTrue(res["recurrent_weights_identical"])
            self.assertEqual(res["recurrent_max_abs_diff"], 0.0)
            self.assertTrue(res["embedding_shared_rows_identical"])
            self.assertEqual(res["embedding_shared_max_abs_diff"], 0.0)
            self.assertTrue(res["dense_shared_cols_identical"])
            self.assertTrue(res["dense_shared_bias_identical"])
            self.assertEqual(res["dense_shared_w_max_abs_diff"], 0.0)
            self.assertEqual(res["dense_shared_b_max_abs_diff"], 0.0)
            self.assertTrue(res["pretrain_logit_slice_allclose"])
            self.assertTrue(res["enhanced_160_logits_finite"])


class TestStage2TrainingSmokeAndRecovery(unittest.TestCase):
    """Run small local CPU smoke training in temp dirs and verify checkpoint recovery."""

    def test_colab_notebook_schema_is_valid(self) -> None:
        import nbformat

        nb_path = PROJECT_ROOT / "notebooks" / "06_enhanced_continued_training.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        self.assertEqual(len(nb.cells), 19)

    def test_local_cpu_smoke_training_and_resume_in_tempdir(self) -> None:
        def _snapshot_checkpoints() -> dict[Path, tuple[bool, int | None, int | None, str | None]]:
            snap: dict[Path, tuple[bool, int | None, int | None, str | None]] = {}
            for p in (
                MODELS_DIR / "LSTM_best.keras",
                MODELS_DIR / "LSTM_final.keras",
                MODELS_DIR / "GRU_best.keras",
                MODELS_DIR / "GRU_final.keras",
                MODELS_DIR / "lstm_enhanced.keras",
                MODELS_DIR / "gru_enhanced.keras",
            ):
                if p.is_file():
                    st_info = p.stat()
                    digest = hashlib.sha256(p.read_bytes()).hexdigest()
                    snap[p] = (True, int(st_info.st_size), int(st_info.st_mtime_ns), digest)
                else:
                    snap[p] = (False, None, None, None)
            return snap

        before_snapshot = _snapshot_checkpoints()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            tmp_models = tmp_root / "models"
            tmp_ckpt = tmp_root / "checkpoints"
            tmp_drive = tmp_root / "drive_backup"
            tmp_results = tmp_root / "results"

            # 1) LSTM: 1 epoch x 20 batches (640 samples, batch_size=32)
            lstm_state = train_enhanced_model(
                "LSTM",
                models_dir=tmp_models,
                checkpoint_dir=tmp_ckpt,
                drive_backup_dir=tmp_drive,
                epochs=1,
                batch_size=32,
                freeze_recurrent_epochs=0,
                max_train_samples=640,
                max_val_samples=128,
                resume_from_checkpoint=False,
                seed=42,
                save_artifacts=True,
            )
            self.assertTrue(lstm_state["finished"])
            self.assertEqual(lstm_state["epochs_completed"], 1)
            self.assertEqual(len(lstm_state["history"]["loss"]), 1)
            self.assertEqual(len(lstm_state["history"]["val_loss"]), 1)
            self.assertTrue((tmp_models / "lstm_enhanced.keras").is_file())
            self.assertTrue((tmp_models / "lstm_enhanced_history.json").is_file())
            self.assertTrue((tmp_drive / "lstm_enhanced.keras").is_file())
            self.assertTrue(lstm_state["reload_verification"]["logits_finite"])

            # 2) GRU: Interrupted after warmup epoch 1 (10 batches), then resumed to epoch 2 (+10 batches = 20 total)
            gru_part1 = train_enhanced_model(
                "GRU",
                models_dir=tmp_models,
                checkpoint_dir=tmp_ckpt,
                drive_backup_dir=tmp_drive,
                epochs=1,
                batch_size=32,
                freeze_recurrent_epochs=1,
                max_train_samples=320,
                max_val_samples=128,
                resume_from_checkpoint=False,
                seed=42,
                save_artifacts=True,
            )
            self.assertEqual(gru_part1["epochs_completed"], 1)
            self.assertTrue((tmp_ckpt / "gru_resume.keras").is_file())

            gru_part2 = train_enhanced_model(
                "GRU",
                models_dir=tmp_models,
                checkpoint_dir=tmp_ckpt,
                drive_backup_dir=tmp_drive,
                epochs=2,
                batch_size=32,
                freeze_recurrent_epochs=1,
                max_train_samples=320,
                max_val_samples=128,
                resume_from_checkpoint=True,
                seed=42,
                save_artifacts=True,
            )
            self.assertTrue(gru_part2["resumed_from_checkpoint"])
            self.assertTrue(gru_part2["finished"])
            self.assertEqual(gru_part2["epochs_completed"], 2)
            self.assertEqual(len(gru_part2["history"]["loss"]), 2)
            self.assertEqual(len(gru_part2["history"]["val_loss"]), 2)
            self.assertTrue(gru_part2["reload_verification"]["logits_finite"])

            curves_png = plot_training_histories(
                {
                    "LSTM": tmp_models / "lstm_enhanced_history.json",
                    "GRU": tmp_models / "gru_enhanced_history.json",
                },
                output_path=tmp_results / "smoke_curves.png",
            )
            self.assertTrue(curves_png.is_file() and curves_png.stat().st_size > 1000)

        # Verify neither original checkpoints nor real Colab enhanced checkpoints changed in SHA-256/size/mtime.
        after_snapshot = _snapshot_checkpoints()
        self.assertEqual(before_snapshot, after_snapshot)


class TestStage3ConversationAndGeneration(unittest.TestCase):
    """Tests for Stage 3 expanded inference, top-k, repetition control, and chat logic."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.c2i, cls.i2c = load_enhanced_vocabularies()
        cls.lstm = load_enhanced_model("LSTM")
        cls.gru = load_enhanced_model("GRU")

    def test_vocab_encoding_decoding_and_validation(self) -> None:
        self.assertEqual(len(self.c2i), ENHANCED_VOCAB_SIZE)
        self.assertEqual(len(self.i2c), ENHANCED_VOCAB_SIZE)
        self.assertEqual(set(self.c2i.values()), set(range(ENHANCED_VOCAB_SIZE)))
        self.assertTrue((MODELS_DIR / "lstm_enhanced.keras").is_file())
        self.assertTrue((MODELS_DIR / "gru_enhanced.keras").is_file())
        self.assertTrue(all(d in self.c2i for d in "0123456789"))

        sample = 'In 2026: "AI & ML" works (100%)!\r\nSecond line?'
        encoded = encode_enhanced_text(sample, self.c2i)
        self.assertEqual(decode_enhanced_ids(encoded, self.i2c), sample.replace("\r\n", "\n"))

        bad = validate_enhanced_prompt("Hello \u2603 world\t!", self.c2i)
        self.assertFalse(bad.is_valid)
        self.assertEqual(bad.unsupported_chars, ["\u2603", "\t"])

        empty = validate_enhanced_prompt("  \n ", self.c2i)
        self.assertFalse(empty.is_valid)

        ids_160 = prepare_enhanced_input_ids("Hello 2026!", self.c2i)
        self.assertEqual(len(ids_160), ENHANCED_SEQUENCE_LENGTH)
        self.assertTrue(all(i == self.c2i[" "] for i in ids_160[:-11]))

        long_ids = prepare_enhanced_input_ids("A" * 200, self.c2i)
        self.assertEqual(len(long_ids), ENHANCED_SEQUENCE_LENGTH)

    def test_topk_repetition_and_turn_stopping_logic(self) -> None:
        with self.assertRaises(ValueError):
            validate_enhanced_generation_params(num_chars=10, temperature=0.8, top_k=10, repetition_penalty=1.0)
        with self.assertRaises(ValueError):
            validate_enhanced_generation_params(num_chars=100, temperature=0.8, top_k=999, repetition_penalty=1.0)
        with self.assertRaises(ValueError):
            validate_enhanced_generation_params(num_chars=100, temperature=0.8, top_k=10, repetition_penalty=0.8)

        logits = np.array([1.0, -2.0, 5.0, 3.0, 4.0, -0.5], dtype=np.float32)
        masked = apply_top_k_to_logits(logits, top_k=3)
        self.assertEqual(set(np.where(masked > -1e8)[0].tolist()), {2, 3, 4})
        self.assertTrue(np.array_equal(apply_top_k_to_logits(logits, top_k=0), logits))

        unpenalized = apply_repetition_penalty_to_logits(logits, [2, 1], repetition_penalty=1.0)
        self.assertTrue(np.allclose(unpenalized, logits))
        penalized = apply_repetition_penalty_to_logits(logits, [2, 1], repetition_penalty=1.5)
        self.assertLess(penalized[2], logits[2])
        self.assertLess(penalized[1], logits[1])  # Negative logit grows more negative.
        self.assertEqual(penalized[4], logits[4])

        trimmed, marker = _trim_stop_marker("Sure, here is a helpful summary.\nUSER: Thanks!")
        self.assertEqual(trimmed, "Sure, here is a helpful summary.")
        self.assertEqual(marker, "\nUSER:")

    def test_enhanced_lstm_and_gru_generation_and_chat(self) -> None:
        self.assertEqual(tuple(self.lstm.input_shape), (None, 160))
        self.assertEqual(tuple(self.lstm.output_shape), (None, 160, 96))
        self.assertEqual(self.lstm.count_params(), 156256)
        self.assertEqual(tuple(self.gru.input_shape), (None, 160))
        self.assertEqual(tuple(self.gru.output_shape), (None, 160, 96))
        self.assertEqual(self.gru.count_params(), 123744)

        get_enhanced_preset_prompts(self.c2i)
        get_chat_starter_prompts(self.c2i)

        for m_name, model in (("LSTM", self.lstm), ("GRU", self.gru)):
            res_a = generate_enhanced_text(
                model,
                m_name,
                "In 2026, machine learning ",
                self.c2i,
                self.i2c,
                num_chars=60,
                temperature=0.7,
                top_k=10,
                repetition_penalty=1.15,
                random_seed=42,
                use_seed=True,
            )
            res_b = generate_enhanced_text(
                model,
                m_name,
                "In 2026, machine learning ",
                self.c2i,
                self.i2c,
                num_chars=60,
                temperature=0.7,
                top_k=10,
                repetition_penalty=1.15,
                random_seed=42,
                use_seed=True,
            )
            self.assertEqual(res_a.full_text, res_b.full_text)
            self.assertEqual(res_a.num_chars_generated, 60)
            self.assertTrue(set(res_a.full_text).issubset(self.c2i.keys()))

            chat_res = generate_chat_reply(
                model,
                m_name,
                "Hello! How are you?",
                [("Hi", "Hello there!")],
                self.c2i,
                self.i2c,
                max_chars=80,
                temperature=0.65,
                top_k=10,
                repetition_penalty=1.2,
                random_seed=42,
                use_seed=True,
            )
            self.assertGreater(len(chat_res.reply), 0)
            self.assertLessEqual(chat_res.context_chars_used, ENHANCED_SEQUENCE_LENGTH)
            self.assertTrue(set(chat_res.reply).issubset(self.c2i.keys()))

    def test_conversation_context_window_clipping(self) -> None:
        long_history = [
            ("First old user turn that takes some space.", "First old assistant answer with details."),
            ("Second recent question?", "Second recent concise answer."),
        ]
        ctx, included, dropped = format_conversation_context(
            long_history,
            "Latest question?",
            sequence_length=160,
        )
        self.assertLessEqual(len(ctx), 160)
        self.assertTrue(ctx.endswith("USER: Latest question?\nASSISTANT: "))
        self.assertGreaterEqual(included, 1)

        huge_ctx, inc2, drop2 = format_conversation_context(
            long_history,
            "X" * 200,
            sequence_length=160,
        )
        self.assertEqual(len(huge_ctx), 160)
        self.assertEqual(inc2, 0)
        self.assertEqual(drop2, 2)


class TestModelVersioningIsolation(unittest.TestCase):
    """Verify independent loading, vocab isolation, and generation across all 4 versions."""

    def test_all_four_versions_load_independently_with_strict_vocab_isolation(self) -> None:
        from app import ui_helpers as h

        self.assertEqual(h.ALL_MODEL_VERSIONS, ("LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"))
        for final_ckpt in ("LSTM_final.keras", "GRU_final.keras"):
            self.assertTrue((MODELS_DIR / final_ckpt).is_file())

        loaded: dict[str, object] = {}
        for ver in h.ALL_MODEL_VERSIONS:
            spec = h.get_model_version_spec(ver)
            c2i, i2c = h.load_vocabularies_for_version(ver)
            model = h.load_model_for_version(ver)
            loaded[ver] = model

            self.assertEqual(len(c2i), spec.vocab_size)
            self.assertEqual(len(i2c), spec.vocab_size)
            self.assertEqual(tuple(model.input_shape), (None, spec.sequence_length))
            self.assertEqual(tuple(model.output_shape), (None, spec.sequence_length, spec.vocab_size))
            self.assertEqual(model.count_params(), spec.parameter_count)
            self.assertTrue((MODELS_DIR / spec.checkpoint_name).is_file())

        self.assertIsNot(loaded["LSTM 1.0"], loaded["LSTM 2.0"])
        self.assertIsNot(loaded["GRU 1.0"], loaded["GRU 2.0"])

        # Cross-version prompt validation never relaxes 1.0 models onto the 96-char vocabulary.
        bad_mix, seq_len_mix = h.validate_prompt_for_versions("Year 2026 @ AI", ["LSTM 1.0", "LSTM 2.0"])
        self.assertFalse(bad_mix.is_valid)
        self.assertIn("LSTM 1.0", bad_mix.error_message or "")
        self.assertEqual(seq_len_mix, 100)

        ok_v2_only, seq_len_v2 = h.validate_prompt_for_versions("Year 2026 @ AI", ["LSTM 2.0", "GRU 2.0"])
        self.assertTrue(ok_v2_only.is_valid)
        self.assertEqual(seq_len_v2, 160)

    def test_all_four_versions_generate_text_independently(self) -> None:
        from app import ui_helpers as h

        prompts = {
            "LSTM 1.0": "To be, or not to be",
            "GRU 1.0": "To be, or not to be",
            "LSTM 2.0": "In 2026, science and art ",
            "GRU 2.0": "In 2026, science and art ",
        }
        for ver, prompt in prompts.items():
            spec = h.get_model_version_spec(ver)
            res = h.generate_for_model_version(
                ver,
                prompt_text=prompt,
                num_chars=50,
                temperature=0.8,
                top_k=10 if spec.generation == "2.0" else 0,
                repetition_penalty=1.15 if spec.generation == "2.0" else 1.0,
                random_seed=42,
                use_seed=True,
                use_streamlit_cache=False,
            )
            self.assertEqual(res.model_version, ver)
            self.assertEqual(res.checkpoint_name, spec.checkpoint_name)
            self.assertEqual(res.num_chars_generated, 50)
            c2i, _ = h.load_vocabularies_for_version(ver)
            self.assertTrue(set(res.full_text).issubset(c2i.keys()))
            dl_txt = h.format_generation_download_txt(res)
            self.assertIn(f"Model: {ver} ({spec.checkpoint_name})", dl_txt)

    def test_mixed_version_independent_validation_and_skip_reporting(self) -> None:
        from app import ui_helpers as h

        # 1. Prompt supported by all four models proceeds for every version.
        prompt_all = "To be, or not to be"
        res_all = h.validate_prompt_per_model_version(
            prompt_all,
            list(h.ALL_MODEL_VERSIONS),
            use_streamlit_cache=False,
        )
        self.assertTrue(res_all.all_valid)
        self.assertTrue(res_all.has_any_valid)
        self.assertEqual(res_all.eligible_versions, list(h.ALL_MODEL_VERSIONS))
        self.assertEqual(res_all.skipped_models, [])
        self.assertEqual(res_all.normalized_prompt, prompt_all)

        batch_all = h.run_generation_batch_for_versions(
            version_labels=list(h.ALL_MODEL_VERSIONS),
            prompt_text=prompt_all,
            num_chars=50,
            temperature=0.8,
            random_seed=42,
            use_seed=True,
            use_streamlit_cache=False,
        )
        self.assertEqual(batch_all["versions"], list(h.ALL_MODEL_VERSIONS))
        self.assertEqual(batch_all["skipped"], [])
        self.assertEqual(set(batch_all["outputs"].keys()), set(h.ALL_MODEL_VERSIONS))
        for ver, out in batch_all["outputs"].items():
            self.assertEqual(out.prompt, prompt_all)
            self.assertEqual(out.num_chars_generated, 50)

        # 2. Prompt supported only by Version 2.0 skips Version 1.0 without altering the prompt.
        prompt_v2 = 'In 2026: "AI" (100%)'
        res_v2 = h.validate_prompt_per_model_version(
            prompt_v2,
            list(h.ALL_MODEL_VERSIONS),
            use_streamlit_cache=False,
        )
        self.assertFalse(res_v2.all_valid)
        self.assertTrue(res_v2.has_any_valid)
        self.assertEqual(res_v2.eligible_versions, ["LSTM 2.0", "GRU 2.0"])
        self.assertEqual([s.version_label for s in res_v2.skipped_models], ["LSTM 1.0", "GRU 1.0"])
        self.assertEqual(res_v2.normalized_prompt, prompt_v2)
        for skipped in res_v2.skipped_models:
            self.assertEqual(skipped.vocab_size, 65)
            for ch in ["2", "0", "6", '"', "(", "1", "%", ")"]:
                self.assertIn(ch, skipped.unsupported_chars)
            self.assertIn(skipped.version_label, skipped.reason)
            self.assertIn("65-char", skipped.reason)

        batch_v2 = h.run_generation_batch_for_versions(
            version_labels=list(h.ALL_MODEL_VERSIONS),
            prompt_text=prompt_v2,
            num_chars=50,
            temperature=0.8,
            top_k=10,
            repetition_penalty=1.15,
            random_seed=42,
            use_seed=True,
            use_streamlit_cache=False,
        )
        self.assertEqual(batch_v2["requested_versions"], list(h.ALL_MODEL_VERSIONS))
        self.assertEqual(batch_v2["versions"], ["LSTM 2.0", "GRU 2.0"])
        self.assertEqual([s["version_label"] for s in batch_v2["skipped"]], ["LSTM 1.0", "GRU 1.0"])
        self.assertEqual(set(batch_v2["outputs"].keys()), {"LSTM 2.0", "GRU 2.0"})
        for out in batch_v2["outputs"].values():
            # Verify no silent character substitution or removal in prompt.
            self.assertEqual(out.prompt, prompt_v2)
            self.assertTrue(out.full_text.startswith(prompt_v2))
            self.assertEqual(out.num_chars_generated, 50)

        dl_multi = h.format_multi_comparison_download_txt(
            list(batch_v2["outputs"].values()),
            skipped_models=batch_v2["skipped"],
        )
        self.assertIn("Models Generated: LSTM 2.0, GRU 2.0", dl_multi)
        self.assertIn("Skipped Models:", dl_multi)
        self.assertIn("LSTM 1.0", dl_multi)
        self.assertIn("GRU 1.0", dl_multi)

        # Partial 2-model cross-version mix runs compatible model and skips incompatible one.
        batch_pair = h.run_generation_batch_for_versions(
            version_labels=["LSTM 1.0", "LSTM 2.0"],
            prompt_text="In 2026",
            num_chars=50,
            temperature=0.8,
            random_seed=42,
            use_seed=True,
            use_streamlit_cache=False,
        )
        self.assertEqual(batch_pair["versions"], ["LSTM 2.0"])
        self.assertEqual([s["version_label"] for s in batch_pair["skipped"]], ["LSTM 1.0"])
        self.assertEqual(list(batch_pair["outputs"].keys()), ["LSTM 2.0"])
        self.assertEqual(batch_pair["outputs"]["LSTM 2.0"].prompt, "In 2026")

        # 3. Prompt unsupported by all models blocks generation completely.
        bad_prompt = "Hello \u2603"
        res_bad = h.validate_prompt_per_model_version(
            bad_prompt,
            list(h.ALL_MODEL_VERSIONS),
            use_streamlit_cache=False,
        )
        self.assertFalse(res_bad.has_any_valid)
        self.assertFalse(res_bad.all_valid)
        self.assertEqual(res_bad.eligible_versions, [])
        self.assertEqual(len(res_bad.skipped_models), 4)
        self.assertEqual(res_bad.normalized_prompt, bad_prompt)
        self.assertIsNotNone(res_bad.summary_error_message)
        with self.assertRaises(ValueError):
            h.run_generation_batch_for_versions(
                version_labels=list(h.ALL_MODEL_VERSIONS),
                prompt_text=bad_prompt,
                num_chars=50,
                use_streamlit_cache=False,
            )

        # Empty / whitespace-only prompt also blocks all models cleanly.
        res_empty = h.validate_prompt_per_model_version(
            "  \n ",
            list(h.ALL_MODEL_VERSIONS),
            use_streamlit_cache=False,
        )
        self.assertFalse(res_empty.has_any_valid)
        self.assertEqual(res_empty.eligible_versions, [])
        self.assertIsNotNone(res_empty.summary_error_message)


class TestStage4EvaluationSuite(unittest.TestCase):
    """Verify Stage 4 four-model deliverables, vocabulary isolation, and finite evaluation."""

    def test_stage4_deliverables_and_finite_metrics(self) -> None:
        import math
        import pandas as pd

        stage4_dir = PROJECT_ROOT / "results_stage4"
        required_files = [
            stage4_dir / "model_evaluation_results.csv",
            stage4_dir / "stage4_evaluation_summary.json",
            stage4_dir / "model_evaluation_report.md",
            stage4_dir / "generation_quality_examples.md",
            stage4_dir / "model_comparison_metrics.png",
            stage4_dir / "efficiency_and_speed_comparison.png",
            stage4_dir / "generation_diversity_and_quality.png",
            stage4_dir / "training_convergence_all_versions.png",
        ]
        for path in required_files:
            self.assertTrue(path.is_file(), f"Missing Stage 4 deliverable: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty Stage 4 file: {path}")

        df = pd.read_csv(stage4_dir / "model_evaluation_results.csv")
        self.assertEqual(
            list(df["model_version"]),
            ["LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"],
        )
        self.assertEqual(list(df["vocab_size"]), [65, 65, 96, 96])
        self.assertEqual(list(df["sequence_length"]), [100, 100, 160, 160])
        self.assertEqual(list(df["total_parameters"]), [148289, 115777, 156256, 123744])

        for numeric_col in (
            "native_test_loss",
            "native_test_accuracy",
            "native_perplexity",
            "common_aligned100_loss",
            "common_aligned100_accuracy",
            "common_final_step_loss",
            "common_final_step_accuracy",
            "generation_chars_per_sec",
        ):
            vals = df[numeric_col].astype(float).tolist()
            self.assertTrue(all(math.isfinite(v) and v > 0 for v in vals), numeric_col)

        for _, row in df.iterrows():
            self.assertAlmostEqual(
                float(row["native_perplexity"]),
                math.exp(float(row["native_test_loss"])),
                delta=0.01,
            )

        with open(stage4_dir / "stage4_evaluation_summary.json", "r", encoding="utf-8") as fh:
            summary = json.load(fh)
        common_meta = summary["common_eval_metadata"]
        self.assertTrue(common_meta["shared_vocab_verified"])
        self.assertGreater(common_meta["v1_overlap_excluded_count"], 0)
        self.assertGreater(common_meta["common_leak_free_count"], 50000)

    def test_stage4_independent_loaders_and_micro_common_eval(self) -> None:
        from app import ui_helpers as h
        from src import stage4_evaluation as s4

        bundle = h.load_stage4_evaluation_bundle()
        self.assertEqual(len(bundle["results_df"]), 4)
        self.assertEqual(len(bundle["graphs"]), 4)

        loaded_models = {}
        for cfg in s4.MODEL_EVAL_CONFIGS:
            model, c2i, i2c, meta = s4.verify_and_load_version_assets(cfg)
            self.assertEqual(len(c2i), cfg.vocab_size)
            self.assertEqual(len(i2c), cfg.vocab_size)
            self.assertEqual(tuple(model.input_shape), (None, cfg.sequence_length))
            self.assertEqual(tuple(model.output_shape), (None, cfg.sequence_length, cfg.vocab_size))
            self.assertEqual(meta["trainable_parameters"], meta["total_parameters"])
            loaded_models[cfg.version_label] = model

        # Run live Stage 4 common evaluator on 8 valid shared-vocabulary (0..64) sequences
        x2_te = np.load(PROJECT_ROOT / "data" / "processed_enhanced" / "X_test.npy", mmap_mode="r")
        y2_te = np.load(PROJECT_ROOT / "data" / "processed_enhanced" / "y_test.npy", mmap_mode="r")
        compat = np.nonzero((x2_te.max(axis=1) <= 64) & (y2_te.max(axis=1) <= 64))[0][:8]
        micro_res = s4.evaluate_on_common_shared_vocab_subset(loaded_models, compat, batch_size=4)
        self.assertEqual(set(micro_res.keys()), {"LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"})
        for ver, metrics in micro_res.items():
            self.assertEqual(metrics["num_common_sequences"], len(compat))
            self.assertTrue(np.isfinite(metrics["aligned_100_loss"]), ver)
            self.assertTrue(0.0 <= metrics["aligned_100_accuracy"] <= 1.0, ver)
            self.assertTrue(np.isfinite(metrics["final_step_loss"]), ver)


if __name__ == "__main__":
    unittest.main()
