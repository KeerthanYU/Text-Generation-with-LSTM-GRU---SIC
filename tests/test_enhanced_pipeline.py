"""Unit and verification tests for Stage 1 multi-domain data loader and weight transfer."""

from __future__ import annotations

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

        # Repo models/ directory must stay free of smoke outputs and untouched on original files.
        self.assertFalse((MODELS_DIR / "lstm_enhanced.keras").exists())
        self.assertFalse((MODELS_DIR / "gru_enhanced.keras").exists())


if __name__ == "__main__":
    unittest.main()
