"""Comprehensive QA tests for data pipeline, models, evaluation, and documentation links."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import types
import unittest

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# `src.data_preprocessing` imports `datasets` at module import time; allow testing pure
# cleaning/vocabulary functions even in minimal UI environments where `datasets` is omitted.
_DATASETS_AVAILABLE = True
if "datasets" not in sys.modules:
    try:
        import datasets as _real_datasets  # noqa: F401
    except ModuleNotFoundError:
        _DATASETS_AVAILABLE = False
        _stub = types.ModuleType("datasets")
        _stub.load_dataset = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sys.modules["datasets"] = _stub

from src.data_preprocessing import (  # noqa: E402
    build_vocabulary,
    clean_text,
    create_mappings,
    encode_text as dp_encode_text,
)
from src.evaluation import (  # noqa: E402
    calculate_perplexity,
    compare_model_weights,
    compute_dataset_fingerprint,
    evaluate_generated_text,
    load_keras_model,
    load_training_history,
    summarize_history,
    validate_sequence_pair,
)
from src.generation import generate_text  # noqa: E402
from src.model_factory import build_gru_model, build_lstm_model  # noqa: E402
from src.sequence_builder import (  # noqa: E402
    create_sequences,
    encode_text as sb_encode_text,
    split_corpus,
)


class TestDataAndSequencePipelineQA(unittest.TestCase):
    """Verify preprocessing, vocabulary generation, splitting, and committed arrays."""

    def test_clean_build_vocab_and_encode(self) -> None:
        df = pd.DataFrame(
            {
                "text": [
                    "First Citizen:\r",
                    "  Before we proceed  ",
                    None,
                    "   ",
                    "First Citizen:",
                ]
            }
        )
        cleaned = clean_text(df)
        self.assertEqual(cleaned, "First Citizen:\nBefore we proceed\nFirst Citizen:")

        vocab = build_vocabulary(cleaned)
        self.assertEqual(vocab, sorted(set(cleaned)))
        c2i, i2c = create_mappings(vocab)
        self.assertEqual(len(c2i), len(i2c))
        ids = dp_encode_text("First", c2i)
        self.assertEqual("".join(i2c[i] for i in ids), "First")

        with self.assertRaises(ValueError):
            dp_encode_text("First@", c2i)
        with self.assertRaises(ValueError):
            build_vocabulary("")

    def test_split_corpus_and_create_sequences(self) -> None:
        text = "".join(chr(65 + (i % 26)) for i in range(500))
        vocab = build_vocabulary(text)
        c2i, _ = create_mappings(vocab)
        encoded = sb_encode_text(text, c2i)
        self.assertEqual(encoded.dtype, np.int32)

        tr, va, te = split_corpus(encoded)
        self.assertEqual((len(tr), len(va), len(te)), (400, 50, 50))
        self.assertTrue(np.array_equal(np.concatenate([tr, va, te]), encoded))

        x, y = create_sequences(tr, sequence_length=100, stride=1)
        self.assertEqual(x.shape, (300, 100))
        self.assertEqual(y.shape, (300, 100))
        self.assertEqual(x.dtype, np.int32)
        self.assertTrue(np.array_equal(x[:, 1:], y[:, :-1]))

        with self.assertRaises(ValueError):
            create_sequences(tr, sequence_length=0, stride=1)
        with self.assertRaises(ValueError):
            split_corpus(encoded[:50])

    def test_committed_val_and_test_sequence_arrays(self) -> None:
        for split in ("val", "test"):
            x_path = PROJECT_ROOT / "data" / "processed" / f"X_{split}.npy"
            y_path = PROJECT_ROOT / "data" / "processed" / f"y_{split}.npy"
            self.assertTrue(x_path.is_file(), f"Missing {x_path}")
            self.assertTrue(y_path.is_file(), f"Missing {y_path}")
            x = np.load(x_path, mmap_mode="r")
            y = np.load(y_path, mmap_mode="r")
            self.assertEqual(x.shape, (110717, 100))
            self.assertEqual(y.shape, (110717, 100))
            self.assertEqual(x.dtype, np.int32)
            self.assertEqual(y.dtype, np.int32)
            validate_sequence_pair(x, y, name=split)
            self.assertGreaterEqual(int(x[:64].min()), 0)
            self.assertLessEqual(int(x[:64].max()), 64)

        x_test = np.load(PROJECT_ROOT / "data" / "processed" / "X_test.npy", mmap_mode="r")
        y_test = np.load(PROJECT_ROOT / "data" / "processed" / "y_test.npy", mmap_mode="r")
        self.assertEqual(compute_dataset_fingerprint(x_test, y_test), "4497644dee827a92")


class TestModelAndEvaluationQA(unittest.TestCase):
    """Verify model architectures, checkpoints, baseline generation, and evaluation metrics."""

    def test_model_factory_and_checkpoint_equivalence(self) -> None:
        lstm_built = build_lstm_model()
        gru_built = build_gru_model()
        self.assertEqual(tuple(lstm_built.input_shape), (None, 100))
        self.assertEqual(tuple(lstm_built.output_shape), (None, 100, 65))
        self.assertEqual(lstm_built.count_params(), 148289)
        self.assertEqual(tuple(gru_built.input_shape), (None, 100))
        self.assertEqual(tuple(gru_built.output_shape), (None, 100, 65))
        self.assertEqual(gru_built.count_params(), 115777)

        lstm_best = load_keras_model(PROJECT_ROOT / "models" / "LSTM_best.keras", compile_for_eval=False)
        lstm_final = load_keras_model(PROJECT_ROOT / "models" / "LSTM_final.keras", compile_for_eval=False)
        gru_best = load_keras_model(PROJECT_ROOT / "models" / "GRU_best.keras", compile_for_eval=False)
        gru_final = load_keras_model(PROJECT_ROOT / "models" / "GRU_final.keras", compile_for_eval=False)

        l_chk = compare_model_weights(lstm_best, lstm_final)
        g_chk = compare_model_weights(gru_best, gru_final)
        self.assertTrue(l_chk["weights_equivalent"])
        self.assertEqual(l_chk["max_abs_diff"], 0.0)
        self.assertTrue(g_chk["weights_equivalent"])
        self.assertEqual(g_chk["max_abs_diff"], 0.0)

    def test_baseline_generation_and_validation_errors(self) -> None:
        with open(PROJECT_ROOT / "data" / "processed" / "char_to_id.json", encoding="utf-8") as f:
            c2i = json.load(f)
        with open(PROJECT_ROOT / "data" / "processed" / "id_to_char.json", encoding="utf-8") as f:
            i2c = {int(k): v for k, v in json.load(f).items()}

        lstm_best = load_keras_model(PROJECT_ROOT / "models" / "LSTM_best.keras", compile_for_eval=False)
        gru_best = load_keras_model(PROJECT_ROOT / "models" / "GRU_best.keras", compile_for_eval=False)

        for model in (lstm_best, gru_best):
            out = generate_text(model, "To be", c2i, i2c, num_chars=25, temperature=0.8)
            self.assertEqual(len(out), len("To be") + 25)
            self.assertTrue(out.startswith("To be"))
            self.assertTrue(set(out).issubset(c2i.keys()))

        with self.assertRaises(ValueError):
            generate_text(lstm_best, "", c2i, i2c, num_chars=10, temperature=0.8)
        with self.assertRaises(ValueError):
            generate_text(lstm_best, "To be", c2i, i2c, num_chars=10, temperature=0.0)
        with self.assertRaises(ValueError):
            generate_text(lstm_best, "To be @", c2i, i2c, num_chars=10, temperature=0.8)

    def test_evaluation_calculations_and_histories(self) -> None:
        self.assertAlmostEqual(calculate_perplexity(1.7825605869293213), 5.945059787896832, places=6)

        lstm_hist = load_training_history(PROJECT_ROOT / "models" / "LSTM_history.json")
        gru_hist = load_training_history(PROJECT_ROOT / "models" / "GRU_history.json")
        l_sum = summarize_history(lstm_hist, "LSTM")
        g_sum = summarize_history(gru_hist, "GRU")
        self.assertEqual(l_sum["best_epoch"], 2)
        self.assertEqual(g_sum["best_epoch"], 1)

        metrics = evaluate_generated_text("to be or not to be")
        self.assertEqual(metrics["char_count"], 18)
        self.assertEqual(metrics["word_count"], 6)
        self.assertGreater(metrics["type_token_ratio"], 0.0)


class TestDocsAndRepositoryConsistencyQA(unittest.TestCase):
    """Verify documentation completeness, relative Markdown links, and dependencies."""

    def test_required_documentation_and_relative_links(self) -> None:
        required_docs = [
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "docs" / "architecture.md",
            PROJECT_ROOT / "docs" / "dataset.md",
            PROJECT_ROOT / "docs" / "model_documentation.md",
            PROJECT_ROOT / "docs" / "evaluation_report.md",
            PROJECT_ROOT / "docs" / "streamlit_guide.md",
            PROJECT_ROOT / "docs" / "QA_Report.md",
            PROJECT_ROOT / "docs" / "test_cases.md",
            PROJECT_ROOT / "docs" / "project_links.md",
            PROJECT_ROOT / "results" / "README.md",
            PROJECT_ROOT / "data" / "README.md",
            PROJECT_ROOT / "models" / "README.md",
        ]
        for path in required_docs:
            self.assertTrue(path.is_file(), f"Missing documentation file: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty documentation file: {path}")

        link_pattern = re.compile(r"!?\[[^\]]+\]\(([^)]+)\)")
        for md_path in sorted(PROJECT_ROOT.rglob("*.md")):
            if ".git" in md_path.parts:
                continue
            text = md_path.read_text(encoding="utf-8")
            for target in link_pattern.findall(text):
                clean_target = target.split("#", 1)[0].strip()
                if not clean_target or clean_target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (md_path.parent / clean_target).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken relative link in {md_path.relative_to(PROJECT_ROOT)}: {target} -> {resolved}",
                )

    def test_requirements_have_no_duplicates(self) -> None:
        for req_name in ("requirements.txt", "requirements-ui.txt"):
            req_path = PROJECT_ROOT / req_name
            self.assertTrue(req_path.is_file())
            pkgs = []
            for raw_line in req_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                pkg = re.split(r"[=<>!~]", line, maxsplit=1)[0].strip().lower()
                pkgs.append(pkg)
            self.assertEqual(len(pkgs), len(set(pkgs)), f"Duplicate package entries in {req_name}")
            for required_ui_pkg in ("tensorflow", "numpy", "pandas", "streamlit", "altair", "pillow"):
                self.assertIn(required_ui_pkg, pkgs, f"{required_ui_pkg} missing from {req_name}")


if __name__ == "__main__":
    unittest.main()
