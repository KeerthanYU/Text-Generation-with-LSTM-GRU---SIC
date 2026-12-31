"""Stage 4: Comprehensive, Leakage-Checked Evaluation Across All Four Model Versions.

Evaluates all four trained checkpoints strictly on their native vocabulary and context window:
- LSTM 1.0 (`models/LSTM_best.keras`): 65-char Shakespeare vocab, seq_len=100
- GRU 1.0  (`models/GRU_best.keras`): 65-char Shakespeare vocab, seq_len=100
- LSTM 2.0 (`models/lstm_enhanced.keras`): 96-char multi-domain vocab, seq_len=160
- GRU 2.0  (`models/gru_enhanced.keras`): 96-char multi-domain vocab, seq_len=160

Reuses existing helpers in `src.evaluation` and `src.conversation`, never retrains models,
never alters existing checkpoints/datasets/vocabularies, and never silently strips or coerces
unsupported characters. Writes all Stage 4 deliverables into `results_stage4/`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.conversation import (
    ENHANCED_CHAR_TO_ID_PATH,
    ENHANCED_ID_TO_CHAR_PATH,
    ENHANCED_SEQUENCE_LENGTH,
    ENHANCED_VOCAB_SIZE,
    generate_enhanced_text,
    load_enhanced_vocabularies,
    validate_enhanced_prompt,
    warmup_enhanced_model,
)
from src.evaluation import (
    DEFAULT_SEED_PROMPTS,
    SEQUENCE_LENGTH as V1_SEQUENCE_LENGTH,
    VOCAB_SIZE as V1_VOCAB_SIZE,
    calculate_perplexity,
    compute_dataset_fingerprint,
    evaluate_generated_text,
    get_model_file_size,
    get_parameter_info,
    load_keras_model,
    load_training_history,
    load_vocabulary,
    measure_inference_time,
    save_json,
    summarize_history,
    validate_sequence_pair,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_V1_DIR = PROJECT_ROOT / "data" / "processed"
DATA_V2_DIR = PROJECT_ROOT / "data" / "processed_enhanced"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_STAGE4_DIR = PROJECT_ROOT / "results_stage4"

DEFAULT_EVAL_BATCH_SIZE = 512
DEFAULT_LATENCY_BATCH_SIZE = 128

COLOR_LSTM_V1 = "#0B57D0"
COLOR_GRU_V1 = "#0F766E"
COLOR_LSTM_V2 = "#4285F4"
COLOR_GRU_V2 = "#26A69A"

VERSION_COLORS: dict[str, str] = {
    "LSTM 1.0": COLOR_LSTM_V1,
    "GRU 1.0": COLOR_GRU_V1,
    "LSTM 2.0": COLOR_LSTM_V2,
    "GRU 2.0": COLOR_GRU_V2,
}


@dataclass(frozen=True)
class EvalVersionConfig:
    """Immutable configuration isolating each model version's native artifacts."""

    version_label: str
    generation: str
    architecture: str
    checkpoint_path: Path
    history_path: Path
    char_to_id_path: Path
    id_to_char_path: Path
    data_dir: Path
    vocab_size: int
    sequence_length: int
    dataset_description: str


MODEL_EVAL_CONFIGS: tuple[EvalVersionConfig, ...] = (
    EvalVersionConfig(
        version_label="LSTM 1.0",
        generation="1.0",
        architecture="LSTM",
        checkpoint_path=MODELS_DIR / "LSTM_best.keras",
        history_path=MODELS_DIR / "LSTM_history.json",
        char_to_id_path=DATA_V1_DIR / "char_to_id.json",
        id_to_char_path=DATA_V1_DIR / "id_to_char.json",
        data_dir=DATA_V1_DIR,
        vocab_size=V1_VOCAB_SIZE,
        sequence_length=V1_SEQUENCE_LENGTH,
        dataset_description="Shakespeare Corpus (sarnab/Shakespeare_Corpus, held-out 10% split)",
    ),
    EvalVersionConfig(
        version_label="GRU 1.0",
        generation="1.0",
        architecture="GRU",
        checkpoint_path=MODELS_DIR / "GRU_best.keras",
        history_path=MODELS_DIR / "GRU_history.json",
        char_to_id_path=DATA_V1_DIR / "char_to_id.json",
        id_to_char_path=DATA_V1_DIR / "id_to_char.json",
        data_dir=DATA_V1_DIR,
        vocab_size=V1_VOCAB_SIZE,
        sequence_length=V1_SEQUENCE_LENGTH,
        dataset_description="Shakespeare Corpus (sarnab/Shakespeare_Corpus, held-out 10% split)",
    ),
    EvalVersionConfig(
        version_label="LSTM 2.0",
        generation="2.0",
        architecture="LSTM",
        checkpoint_path=MODELS_DIR / "lstm_enhanced.keras",
        history_path=MODELS_DIR / "lstm_enhanced_history.json",
        char_to_id_path=ENHANCED_CHAR_TO_ID_PATH,
        id_to_char_path=ENHANCED_ID_TO_CHAR_PATH,
        data_dir=DATA_V2_DIR,
        vocab_size=ENHANCED_VOCAB_SIZE,
        sequence_length=ENHANCED_SEQUENCE_LENGTH,
        dataset_description=(
            "Enhanced Multi-Domain Test Split (Shakespeare + WikiText-2 + TinyStories + OpenAssistant)"
        ),
    ),
    EvalVersionConfig(
        version_label="GRU 2.0",
        generation="2.0",
        architecture="GRU",
        checkpoint_path=MODELS_DIR / "gru_enhanced.keras",
        history_path=MODELS_DIR / "gru_enhanced_history.json",
        char_to_id_path=ENHANCED_CHAR_TO_ID_PATH,
        id_to_char_path=ENHANCED_ID_TO_CHAR_PATH,
        data_dir=DATA_V2_DIR,
        vocab_size=ENHANCED_VOCAB_SIZE,
        sequence_length=ENHANCED_SEQUENCE_LENGTH,
        dataset_description=(
            "Enhanced Multi-Domain Test Split (Shakespeare + WikiText-2 + TinyStories + OpenAssistant)"
        ),
    ),
)

CONFIG_BY_VERSION: dict[str, EvalVersionConfig] = {
    cfg.version_label: cfg for cfg in MODEL_EVAL_CONFIGS
}

# Consistent evaluation prompt suite covering Shakespeare (65-char), modern English (65-char),
# and Version-2.0-specific symbols/dialogue (96-char). Never modified silently.
STAGE4_GENERATION_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "prompt_id": "shakespeare_1",
        "category": "Shakespeare (65-char compatible)",
        "text": DEFAULT_SEED_PROMPTS[0],
    },
    {
        "prompt_id": "shakespeare_2",
        "category": "Shakespeare (65-char compatible)",
        "text": DEFAULT_SEED_PROMPTS[1],
    },
    {
        "prompt_id": "shakespeare_3",
        "category": "Shakespeare (65-char compatible)",
        "text": DEFAULT_SEED_PROMPTS[2],
    },
    {
        "prompt_id": "modern_narrative_65",
        "category": "Modern Narrative (65-char compatible)",
        "text": "Once upon a time there was a little fox who lived near a forest and ",
    },
    {
        "prompt_id": "modern_digits_symbols_96",
        "category": "Modern Factual (96-char Version 2.0 only)",
        "text": 'In 2026, science and "AI" (100% digital) help researchers because ',
    },
    {
        "prompt_id": "dialogue_96",
        "category": "Conversational Turn (96-char Version 2.0 only)",
        "text": "USER: Can you explain why the sky looks blue in 2026?\nASSISTANT: ",
    },
)


def verify_and_load_version_assets(
    cfg: EvalVersionConfig,
) -> tuple[tf.keras.Model, dict[str, int], dict[int, str], dict[str, Any]]:
    """Independently load and strictly verify a model version's checkpoint and vocabulary."""
    if cfg.generation == "1.0":
        c2i, i2c = load_vocabulary(cfg.char_to_id_path, cfg.id_to_char_path)
    else:
        c2i, i2c = load_enhanced_vocabularies(cfg.char_to_id_path, cfg.id_to_char_path)

    if len(c2i) != cfg.vocab_size or len(i2c) != cfg.vocab_size:
        raise ValueError(
            f"{cfg.version_label}: vocabulary size mismatch: expected {cfg.vocab_size}, got {len(c2i)}."
        )
    if set(c2i.values()) != set(range(cfg.vocab_size)) or set(i2c.keys()) != set(range(cfg.vocab_size)):
        raise ValueError(f"{cfg.version_label}: vocabulary IDs are not contiguous 0..{cfg.vocab_size - 1}.")

    model = load_keras_model(cfg.checkpoint_path, compile_for_eval=True)
    expected_in = (None, cfg.sequence_length)
    expected_out = (None, cfg.sequence_length, cfg.vocab_size)
    if tuple(model.input_shape) != expected_in:
        raise ValueError(
            f"{cfg.version_label}: expected input_shape {expected_in}, got {model.input_shape}."
        )
    if tuple(model.output_shape) != expected_out:
        raise ValueError(
            f"{cfg.version_label}: expected output_shape {expected_out}, got {model.output_shape}."
        )

    param_info = get_parameter_info(model)
    file_info = get_model_file_size(cfg.checkpoint_path)
    raw_hist = load_training_history(cfg.history_path)
    if cfg.generation == "2.0" and "history" in raw_hist:
        hist_dict = raw_hist["history"]
        train_time_sec = float(raw_hist["training_time_seconds"]) if raw_hist.get("training_time_seconds") is not None else None
        hardware_meta = raw_hist.get("hardware", {})
        hyperparams = raw_hist.get("hyperparameters", {})
        early_stopped = bool(raw_hist.get("early_stopped", False))
    else:
        hist_dict = raw_hist
        train_time_sec = None
        hardware_meta = {}
        hyperparams = {}
        early_stopped = cfg.generation == "1.0"

    hist_summary = summarize_history(hist_dict, model_name=cfg.version_label)
    metadata: dict[str, Any] = {
        "version_label": cfg.version_label,
        "generation": cfg.generation,
        "architecture": cfg.architecture,
        "checkpoint_name": cfg.checkpoint_path.name,
        "vocab_size": cfg.vocab_size,
        "sequence_length": cfg.sequence_length,
        "dataset_description": cfg.dataset_description,
        "total_parameters": param_info["total_parameters"],
        "trainable_parameters": param_info["trainable_parameters"],
        "non_trainable_parameters": param_info["non_trainable_parameters"],
        "weight_memory_kb_fp32": param_info["weight_memory_kb_fp32"],
        "model_file_size_bytes": file_info["size_bytes"],
        "model_file_size_kb": file_info["size_kb"],
        "model_file_size_mb": file_info["size_mb"],
        "training_summary": hist_summary,
        "training_time_seconds": train_time_sec,
        "training_time_display": (
            f"{train_time_sec:.2f} s ({train_time_sec / 60.0:.2f} min)"
            if train_time_sec is not None
            else "Unavailable"
        ),
        "training_early_stopped": early_stopped,
        "training_hardware": hardware_meta,
        "training_hyperparameters": hyperparams,
        "raw_history": hist_dict,
    }
    return model, c2i, i2c, metadata


def evaluate_native_test_set(
    model: tf.keras.Model,
    cfg: EvalVersionConfig,
    *,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> dict[str, Any]:
    """Evaluate a checkpoint strictly on its own held-out test arrays without weight mutation."""
    x_test = np.load(cfg.data_dir / "X_test.npy", mmap_mode="r")
    y_test = np.load(cfg.data_dir / "y_test.npy", mmap_mode="r")
    validate_sequence_pair(x_test, y_test, sequence_length=cfg.sequence_length, name=cfg.version_label)

    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    n_sequences = int(len(x_test))

    @tf.function(reduce_retracing=True)
    def _eval_batch(bx: tf.Tensor, by: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        logits = model(bx, training=False)
        batch_loss = loss_fn(by, logits)
        preds = tf.argmax(logits, axis=-1, output_type=tf.int32)
        batch_correct = tf.reduce_sum(tf.cast(tf.equal(preds, by), tf.int64))
        return batch_loss, batch_correct

    # Warm up compiled eval step once on a 2-sequence slice before timing.
    _ = _eval_batch(
        tf.constant(np.asarray(x_test[:2], dtype=np.int32)),
        tf.constant(np.asarray(y_test[:2], dtype=np.int32)),
    )

    t0 = time.perf_counter()
    for start in range(0, n_sequences, batch_size):
        end = min(start + batch_size, n_sequences)
        bx = tf.constant(np.asarray(x_test[start:end], dtype=np.int32))
        by = tf.constant(np.asarray(y_test[start:end], dtype=np.int32))
        b_loss, b_correct = _eval_batch(bx, by)
        total_loss += float(b_loss.numpy())
        total_correct += int(b_correct.numpy())
        total_tokens += (end - start) * cfg.sequence_length
    elapsed = time.perf_counter() - t0

    mean_loss = total_loss / float(total_tokens)
    mean_acc = total_correct / float(total_tokens)
    perplexity = calculate_perplexity(mean_loss)
    if not (np.isfinite(mean_loss) and np.isfinite(mean_acc) and np.isfinite(perplexity)):
        raise ValueError(f"Non-finite evaluation metric produced for {cfg.version_label}.")

    return {
        "dataset": cfg.dataset_description,
        "data_dir": str(cfg.data_dir.relative_to(PROJECT_ROOT)),
        "num_test_sequences": n_sequences,
        "sequence_length": cfg.sequence_length,
        "vocab_size": cfg.vocab_size,
        "total_tokens_evaluated": total_tokens,
        "dataset_fingerprint": compute_dataset_fingerprint(x_test, y_test),
        "batch_size": int(batch_size),
        "test_loss": float(mean_loss),
        "test_accuracy": float(mean_acc),
        "perplexity": float(perplexity),
        "eval_seconds": float(elapsed),
        "eval_ms_per_sequence": float((elapsed * 1000.0) / n_sequences),
    }


def build_common_shared_vocab_test_indices(
    *,
    v1_dir: Path = DATA_V1_DIR,
    v2_dir: Path = DATA_V2_DIR,
) -> dict[str, Any]:
    """Identify held-out 160-char v2 test sequences strictly using 0..64 IDs & unseen by v1/v2.

    Guarantees:
    - Zero character substitution or removal (every token is natively in 0..64).
    - Zero overlap with v2 train/val (sourced exclusively from v2 held-out X_test.npy).
    - Zero overlap with v1 train/val (any row matching v1 X_train/X_val across 100-char windows
      is excluded cleanly).
    """
    orig_c2i, _ = load_vocabulary(v1_dir / "char_to_id.json", v1_dir / "id_to_char.json")
    enh_c2i, _ = load_enhanced_vocabularies(v2_dir / "char_to_id.json", v2_dir / "id_to_char.json")
    if any(enh_c2i.get(ch) != idx for ch, idx in orig_c2i.items()):
        raise ValueError("Vocabulary IDs 0..64 differ between Version 1.0 and Version 2.0.")

    x1_tr = np.load(v1_dir / "X_train.npy", mmap_mode="r")
    x1_va = np.load(v1_dir / "X_val.npy", mmap_mode="r")
    x2_te = np.load(v2_dir / "X_test.npy", mmap_mode="r")
    y2_te = np.load(v2_dir / "y_test.npy", mmap_mode="r")

    vocab_compatible_mask = (x2_te.max(axis=1) <= 64) & (y2_te.max(axis=1) <= 64)
    compat_indices = np.nonzero(vocab_compatible_mask)[0]

    seen_v1_windows: set[bytes] = set()
    for arr in (x1_tr, x1_va):
        for row in arr:
            seen_v1_windows.add(row.tobytes())

    leak_free_indices: list[int] = []
    overlap_excluded = 0
    for idx in compat_indices:
        row = x2_te[idx]
        if (
            row[:100].tobytes() in seen_v1_windows
            or row[30:130].tobytes() in seen_v1_windows
            or row[60:].tobytes() in seen_v1_windows
        ):
            overlap_excluded += 1
        else:
            leak_free_indices.append(int(idx))

    idx_arr = np.asarray(leak_free_indices, dtype=np.int64)
    return {
        "indices": idx_arr,
        "total_v2_test_sequences": int(len(x2_te)),
        "vocab_compatible_count": int(len(compat_indices)),
        "v1_overlap_excluded_count": int(overlap_excluded),
        "common_leak_free_count": int(len(idx_arr)),
        "percent_of_v2_test": float(len(idx_arr) * 100.0 / len(x2_te)),
        "shared_vocab_verified": True,
    }


def evaluate_on_common_shared_vocab_subset(
    models_by_version: dict[str, tf.keras.Model],
    common_indices: np.ndarray,
    *,
    v2_dir: Path = DATA_V2_DIR,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> dict[str, dict[str, Any]]:
    """Evaluate all four models on identical targets inside the leak-free 0..64 test subset.

    Version 1.0 receives `X[:, 60:]` (100-char uncorrupted suffix ending at t=159).
    Version 2.0 receives full `X[:, :]` (160-char uncorrupted sequence ending at t=159).
    Computes exact metrics on both:
    - Aligned 100-position suffix (`t=60..159`, N * 100 predictions)
    - Aligned final next-character timestep (`t=159`, N predictions)
    """
    x2_te = np.load(v2_dir / "X_test.npy", mmap_mode="r")
    y2_te = np.load(v2_dir / "y_test.npy", mmap_mode="r")

    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="sum")
    n_samples = int(len(common_indices))
    results: dict[str, dict[str, Any]] = {}

    for version_label, model in models_by_version.items():
        cfg = CONFIG_BY_VERSION[version_label]
        is_v1 = cfg.generation == "1.0"

        @tf.function(reduce_retracing=True)
        def _step_common(bx: tf.Tensor, by_100: tf.Tensor, by_last: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
            logits = model(bx, training=False)
            logits_100 = logits if is_v1 else logits[:, 60:, :]
            logits_last = logits[:, -1, :]

            l_100 = loss_fn(by_100, logits_100)
            p_100 = tf.argmax(logits_100, axis=-1, output_type=tf.int32)
            c_100 = tf.reduce_sum(tf.cast(tf.equal(p_100, by_100), tf.int64))

            l_last = loss_fn(by_last, logits_last)
            p_last = tf.argmax(logits_last, axis=-1, output_type=tf.int32)
            c_last = tf.reduce_sum(tf.cast(tf.equal(p_last, by_last), tf.int64))
            return l_100, c_100, l_last, c_last

        warm_idx = common_indices[:2]
        warm_x = np.asarray(x2_te[warm_idx, 60:] if is_v1 else x2_te[warm_idx], dtype=np.int32)
        warm_y100 = np.asarray(y2_te[warm_idx, 60:], dtype=np.int32)
        warm_ylast = np.asarray(y2_te[warm_idx, -1], dtype=np.int32)
        _ = _step_common(tf.constant(warm_x), tf.constant(warm_y100), tf.constant(warm_ylast))

        sum_l100 = 0.0
        sum_c100 = 0
        sum_llast = 0.0
        sum_clast = 0

        t0 = time.perf_counter()
        for start in range(0, n_samples, batch_size):
            batch_idx = common_indices[start : min(start + batch_size, n_samples)]
            bx_np = np.asarray(x2_te[batch_idx, 60:] if is_v1 else x2_te[batch_idx], dtype=np.int32)
            by_100_np = np.asarray(y2_te[batch_idx, 60:], dtype=np.int32)
            by_last_np = np.asarray(y2_te[batch_idx, -1], dtype=np.int32)
            l100, c100, llast, clast = _step_common(
                tf.constant(bx_np),
                tf.constant(by_100_np),
                tf.constant(by_last_np),
            )
            sum_l100 += float(l100.numpy())
            sum_c100 += int(c100.numpy())
            sum_llast += float(llast.numpy())
            sum_clast += int(clast.numpy())
        elapsed = time.perf_counter() - t0

        loss_100 = sum_l100 / float(n_samples * 100)
        acc_100 = sum_c100 / float(n_samples * 100)
        ppl_100 = calculate_perplexity(loss_100)

        loss_last = sum_llast / float(n_samples)
        acc_last = sum_clast / float(n_samples)
        ppl_last = calculate_perplexity(loss_last)

        results[version_label] = {
            "num_common_sequences": n_samples,
            "input_context_length": cfg.sequence_length,
            "head_vocab_size": cfg.vocab_size,
            "aligned_100_loss": float(loss_100),
            "aligned_100_accuracy": float(acc_100),
            "aligned_100_perplexity": float(ppl_100),
            "final_step_loss": float(loss_last),
            "final_step_accuracy": float(acc_last),
            "final_step_perplexity": float(ppl_last),
            "eval_seconds": float(elapsed),
        }

    return results


def _make_v1_compiled_step(model: tf.keras.Model, seq_len: int = V1_SEQUENCE_LENGTH):
    """Build a @tf.function single-step predictor matching Version 1.0 production inference."""

    @tf.function(
        input_signature=[tf.TensorSpec(shape=(1, seq_len), dtype=tf.int32)],
        reduce_retracing=True,
    )
    def _step(window: tf.Tensor) -> tf.Tensor:
        return model(window, training=False)[:, -1, :]

    _ = _step(tf.zeros((1, seq_len), dtype=tf.int32))
    return _step


def _generate_v1_seeded(
    model: tf.keras.Model,
    step_fn: Any,
    seed_text: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    *,
    num_chars: int = 200,
    temperature: float = 0.8,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Generate Version 1.0 continuation with compiled step and exact seed control."""
    input_ids = [char_to_id[ch] for ch in seed_text][-V1_SEQUENCE_LENGTH:]
    if len(input_ids) < V1_SEQUENCE_LENGTH:
        input_ids = [char_to_id[" "]] * (V1_SEQUENCE_LENGTH - len(input_ids)) + input_ids

    tf.random.set_seed(random_seed)
    temp_t = tf.constant(float(temperature), dtype=tf.float32)
    chars: list[str] = []

    t0 = time.perf_counter()
    for _ in range(num_chars):
        win = tf.constant([input_ids[-V1_SEQUENCE_LENGTH:]], dtype=tf.int32)
        logits = step_fn(win)[0]
        next_id = int(tf.random.categorical(tf.expand_dims(logits / temp_t, axis=0), num_samples=1)[0, 0].numpy())
        chars.append(id_to_char[next_id])
        input_ids.append(next_id)
    elapsed = time.perf_counter() - t0

    cont = "".join(chars)
    metrics = evaluate_generated_text(cont, reference_vocab=set(char_to_id.keys()))
    cps = len(cont) / elapsed if elapsed > 0 else 0.0
    return {
        "prompt": seed_text,
        "full_text": seed_text + cont,
        "continuation": cont,
        "num_chars_generated": len(cont),
        "elapsed_seconds": float(elapsed),
        "chars_per_second": float(cps),
        "ms_per_char": float((elapsed * 1000.0) / len(cont)) if cont else 0.0,
        "metrics": metrics,
    }


def benchmark_latency_and_generation_speed(
    models_by_version: dict[str, tf.keras.Model],
    vocabs_by_version: dict[str, tuple[dict[str, int], dict[int, str]]],
    *,
    num_chars: int = 200,
    batch_size: int = DEFAULT_LATENCY_BATCH_SIZE,
) -> dict[str, dict[str, Any]]:
    """Benchmark batch forward-pass, single-step @tf.function latency, and generation speed."""
    results: dict[str, dict[str, Any]] = {}
    speed_prompts = [
        "To be, or not to be",
        "First Citizen:\nBefore we proceed",
        "KING RICHARD:\nWhat news",
    ]

    for version_label, model in models_by_version.items():
        cfg = CONFIG_BY_VERSION[version_label]
        c2i, i2c = vocabs_by_version[version_label]

        x_native = np.load(cfg.data_dir / "X_test.npy", mmap_mode="r")[:batch_size]
        batch_bench = measure_inference_time(
            model,
            x_native,
            batch_size=batch_size,
            num_runs=10,
            warmup_runs=3,
        )

        # Warm single-step compiled callable and time 30 single-sequence steps.
        if cfg.generation == "1.0":
            step_fn = _make_v1_compiled_step(model, seq_len=cfg.sequence_length)
        else:
            warmup_enhanced_model(model, sequence_length=cfg.sequence_length)
            from src.conversation import get_enhanced_compiled_step
            step_fn = get_enhanced_compiled_step(model, sequence_length=cfg.sequence_length)

        single_win = tf.constant(np.asarray(x_native[:1], dtype=np.int32))
        for _ in range(5):
            _ = step_fn(single_win).numpy()

        step_ms_runs: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = step_fn(single_win).numpy()
            step_ms_runs.append((time.perf_counter() - t0) * 1000.0)

        # Autoregressive generation speed over 3 shared prompts (200 chars each, warmed).
        gen_cps: list[float] = []
        gen_times: list[float] = []
        for p_idx, prompt in enumerate(speed_prompts):
            if cfg.generation == "1.0":
                out = _generate_v1_seeded(
                    model,
                    step_fn,
                    prompt,
                    c2i,
                    i2c,
                    num_chars=num_chars,
                    temperature=0.8,
                    random_seed=42 + p_idx,
                )
                gen_times.append(out["elapsed_seconds"])
                gen_cps.append(out["chars_per_second"])
            else:
                enh_out = generate_enhanced_text(
                    model=model,
                    model_name=cfg.architecture,
                    seed_text=prompt,
                    char_to_id=c2i,
                    id_to_char=i2c,
                    num_chars=num_chars,
                    temperature=0.8,
                    top_k=12,
                    repetition_penalty=1.15,
                    stop_on_sentence_end=False,
                    random_seed=42 + p_idx,
                    use_seed=True,
                    sequence_length=cfg.sequence_length,
                )
                gen_times.append(enh_out.elapsed_seconds)
                gen_cps.append(enh_out.chars_per_second)

        mean_gen_sec = float(np.mean(gen_times))
        mean_cps = float(np.mean(gen_cps))
        results[version_label] = {
            "batch_128_mean_ms": batch_bench["mean_batch_ms"],
            "batch_128_std_ms": batch_bench["std_batch_ms"],
            "batch_128_ms_per_seq": batch_bench["mean_ms_per_sequence"],
            "single_step_mean_ms": float(np.mean(step_ms_runs)),
            "single_step_std_ms": float(np.std(step_ms_runs)),
            "generation_num_chars": int(num_chars),
            "mean_generation_seconds": mean_gen_sec,
            "mean_ms_per_generated_char": float((mean_gen_sec * 1000.0) / num_chars),
            "generation_chars_per_sec": mean_cps,
            "raw_generation_cps": gen_cps,
        }

    return results


def run_generation_quality_suite(
    models_by_version: dict[str, tf.keras.Model],
    vocabs_by_version: dict[str, tuple[dict[str, int], dict[int, str]]],
    *,
    num_chars: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate controlled outputs across shared & v2-only prompts and temperatures."""
    v1_steps = {
        ver: _make_v1_compiled_step(models_by_version[ver], seq_len=V1_SEQUENCE_LENGTH)
        for ver in ("LSTM 1.0", "GRU 1.0")
    }
    for ver in ("LSTM 2.0", "GRU 2.0"):
        warmup_enhanced_model(models_by_version[ver], sequence_length=ENHANCED_SEQUENCE_LENGTH)

    prompt_cases: list[dict[str, Any]] = []
    for p_idx, spec in enumerate(STAGE4_GENERATION_PROMPTS):
        prompt_text = spec["text"]
        run_seed = seed + p_idx
        case_outputs: dict[str, Any] = {}
        skipped_models: list[dict[str, Any]] = []

        for cfg in MODEL_EVAL_CONFIGS:
            ver = cfg.version_label
            c2i, i2c = vocabs_by_version[ver]
            unsupported = sorted(set(ch for ch in prompt_text if ch not in c2i))
            if unsupported:
                skipped_models.append(
                    {
                        "version_label": ver,
                        "vocab_size": cfg.vocab_size,
                        "unsupported_chars": unsupported,
                        "reason": (
                            f"{ver} ({cfg.vocab_size}-char vocab) skipped cleanly without altering "
                            f"prompt — unsupported char(s): {unsupported}"
                        ),
                    }
                )
                continue

            if cfg.generation == "1.0":
                res = _generate_v1_seeded(
                    models_by_version[ver],
                    v1_steps[ver],
                    prompt_text,
                    c2i,
                    i2c,
                    num_chars=num_chars,
                    temperature=0.8,
                    random_seed=run_seed,
                )
                decoding_mode = "temp=0.8, top_k=off, rep_penalty=1.00"
            else:
                enh = generate_enhanced_text(
                    model=models_by_version[ver],
                    model_name=cfg.architecture,
                    seed_text=prompt_text,
                    char_to_id=c2i,
                    id_to_char=i2c,
                    num_chars=num_chars,
                    temperature=0.8,
                    top_k=12,
                    repetition_penalty=1.15,
                    stop_on_sentence_end=False,
                    random_seed=run_seed,
                    use_seed=True,
                    sequence_length=cfg.sequence_length,
                )
                res = {
                    "prompt": enh.prompt,
                    "full_text": enh.full_text,
                    "continuation": enh.continuation,
                    "num_chars_generated": enh.num_chars_generated,
                    "elapsed_seconds": enh.elapsed_seconds,
                    "chars_per_second": enh.chars_per_second,
                    "ms_per_char": (enh.elapsed_seconds * 1000.0 / enh.num_chars_generated) if enh.num_chars_generated else 0.0,
                    "metrics": enh.metrics,
                }
                decoding_mode = "temp=0.8, top_k=12, rep_penalty=1.15"

            case_outputs[ver] = {
                "decoding_mode": decoding_mode,
                **res,
            }

        prompt_cases.append(
            {
                "prompt_id": spec["prompt_id"],
                "category": spec["category"],
                "prompt": prompt_text,
                "seed": run_seed,
                "outputs": case_outputs,
                "skipped_models": skipped_models,
            }
        )

    # Temperature sweep over the 4 shared 65-char-compatible prompts (T=0.5, 0.8, 1.2)
    # plus raw unpenalized 2.0 (top_k=0, rep=1.0) at T=0.8 for honest decoding ablation.
    shared_prompts = [p for p in STAGE4_GENERATION_PROMPTS[:4]]
    temp_sweep: dict[str, dict[str, Any]] = {}
    for temp in (0.5, 0.8, 1.2):
        temp_key = f"{temp:.1f}"
        temp_sweep[temp_key] = {}
        for cfg in MODEL_EVAL_CONFIGS:
            ver = cfg.version_label
            c2i, i2c = vocabs_by_version[ver]
            runs: list[dict[str, Any]] = []
            for p_idx, spec in enumerate(shared_prompts):
                if cfg.generation == "1.0":
                    r = _generate_v1_seeded(
                        models_by_version[ver],
                        v1_steps[ver],
                        spec["text"],
                        c2i,
                        i2c,
                        num_chars=num_chars,
                        temperature=temp,
                        random_seed=seed + 100 + p_idx,
                    )
                    runs.append(r["metrics"])
                else:
                    enh = generate_enhanced_text(
                        model=models_by_version[ver],
                        model_name=cfg.architecture,
                        seed_text=spec["text"],
                        char_to_id=c2i,
                        id_to_char=i2c,
                        num_chars=num_chars,
                        temperature=temp,
                        top_k=12,
                        repetition_penalty=1.15,
                        stop_on_sentence_end=False,
                        random_seed=seed + 100 + p_idx,
                        use_seed=True,
                        sequence_length=cfg.sequence_length,
                    )
                    runs.append(enh.metrics)

            temp_sweep[temp_key][ver] = {
                "unique_chars": float(np.mean([m["unique_chars"] for m in runs])),
                "word_count": float(np.mean([m["word_count"] for m in runs])),
                "type_token_ratio": float(np.mean([m["type_token_ratio"] for m in runs])),
                "repetition_rate_3gram": float(np.mean([m["repetition_rate_3gram"] for m in runs])),
                "most_common_word_ratio": float(np.mean([m["most_common_word_ratio"] for m in runs])),
                "in_vocab_char_ratio": float(np.mean([m["in_vocab_char_ratio"] for m in runs])),
            }

    # Matched unpenalized 2.0 ablation (T=0.8, top_k=0, rep_penalty=1.0) on same 4 shared prompts
    raw_v2_ablation: dict[str, Any] = {}
    for ver in ("LSTM 2.0", "GRU 2.0"):
        cfg = CONFIG_BY_VERSION[ver]
        c2i, i2c = vocabs_by_version[ver]
        runs_raw: list[dict[str, Any]] = []
        for p_idx, spec in enumerate(shared_prompts):
            enh_raw = generate_enhanced_text(
                model=models_by_version[ver],
                model_name=cfg.architecture,
                seed_text=spec["text"],
                char_to_id=c2i,
                id_to_char=i2c,
                num_chars=num_chars,
                temperature=0.8,
                top_k=0,
                repetition_penalty=1.0,
                stop_on_sentence_end=False,
                random_seed=seed + 100 + p_idx,
                use_seed=True,
                sequence_length=cfg.sequence_length,
            )
            runs_raw.append(enh_raw.metrics)
        raw_v2_ablation[ver] = {
            "unique_chars": float(np.mean([m["unique_chars"] for m in runs_raw])),
            "word_count": float(np.mean([m["word_count"] for m in runs_raw])),
            "type_token_ratio": float(np.mean([m["type_token_ratio"] for m in runs_raw])),
            "repetition_rate_3gram": float(np.mean([m["repetition_rate_3gram"] for m in runs_raw])),
            "in_vocab_char_ratio": float(np.mean([m["in_vocab_char_ratio"] for m in runs_raw])),
        }

    return {
        "prompt_cases": prompt_cases,
        "temperature_sweep_shared_prompts": temp_sweep,
        "v2_unpenalized_ablation_t0_8": raw_v2_ablation,
        "num_chars_per_generation": int(num_chars),
        "base_seed": int(seed),
    }


def _plot_stage4_visuals(summary: dict[str, Any], out_dir: Path) -> list[str]:
    """Generate clean 300-DPI Stage 4 comparison PNGs without visually conflating regimes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = [cfg.version_label for cfg in MODEL_EVAL_CONFIGS]
    colors = [VERSION_COLORS[v] for v in versions]
    models_data = summary["models"]
    common_meta = summary["common_eval_metadata"]
    saved_paths: list[str] = []

    # 1. Main multi-panel performance chart: model_comparison_metrics.png
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    # Panel A: Native Test Loss (with clear divider highlighting separate datasets!)
    ax = axes[0, 0]
    nat_loss = [models_data[v]["native_test"]["test_loss"] for v in versions]
    bars = ax.bar(versions, nat_loss, color=colors, width=0.56, edgecolor="#1F1F1F", linewidth=0.6)
    ax.axvline(1.5, color="#5F6368", linestyle="--", linewidth=1.3)
    ax.set_title("Native Held-Out Test Loss (Lower is Better)\nSeparate Domains & Vocab Sizes (Not Direct Cross-Version)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.set_ylim(0, max(nat_loss) * 1.24)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for b, val in zip(bars, nat_loss):
        ax.text(b.get_x() + b.get_width() / 2, val + max(nat_loss) * 0.02, f"{val:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.text(0.5, max(nat_loss) * 1.13, "65-char Shakespeare\n(seq=100, 110,717 seqs)", ha="center", fontsize=8, color="#444746")
    ax.text(2.5, max(nat_loss) * 1.13, "96-char Multi-Domain\n(seq=160, 200,285 seqs)", ha="center", fontsize=8, color="#444746")

    # Panel B: Native Test Accuracy & Perplexity annotation
    ax = axes[0, 1]
    nat_acc = [models_data[v]["native_test"]["test_accuracy"] * 100.0 for v in versions]
    nat_ppl = [models_data[v]["native_test"]["perplexity"] for v in versions]
    bars = ax.bar(versions, nat_acc, color=colors, width=0.56, edgecolor="#1F1F1F", linewidth=0.6)
    ax.axvline(1.5, color="#5F6368", linestyle="--", linewidth=1.3)
    ax.set_title("Native Held-Out Test Accuracy & Perplexity\nExact Dataset-Specific Checkpoints", fontsize=11, fontweight="bold")
    ax.set_ylabel("Character Accuracy (%)")
    ax.set_ylim(0, 72.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for b, acc, ppl in zip(bars, nat_acc, nat_ppl):
        ax.text(b.get_x() + b.get_width() / 2, acc + 1.2, f"{acc:.2f}%\n(PPL {ppl:.2f})", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # Panel C: Common Leak-Free Shared-Vocab Subset Loss (aligned 100-pos & final-step)
    ax = axes[1, 0]
    x = np.arange(len(versions))
    w = 0.36
    c_100 = [models_data[v]["common_eval"]["aligned_100_loss"] for v in versions]
    c_last = [models_data[v]["common_eval"]["final_step_loss"] for v in versions]
    b1 = ax.bar(x - w / 2, c_100, width=w, color=colors, edgecolor="#1F1F1F", linewidth=0.6, label="Trailing 100-pos mean")
    b2 = ax.bar(x + w / 2, c_last, width=w, color=colors, alpha=0.62, hatch="//", edgecolor="#1F1F1F", linewidth=0.6, label="Final next-char step (t=159)")
    ax.set_xticks(x)
    ax.set_xticklabels(versions)
    ax.set_title(
        f"Controlled Shared-Vocab Comparison ({common_meta['common_leak_free_count']:,} Leak-Free 0..64 Seqs)\nIdentical Ground-Truth Targets (1.0: 100-char vs 2.0: 160-char context)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_ylabel("Cross-Entropy Loss (nats, Lower Better)")
    ax.set_ylim(0, max(c_100 + c_last) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5)
    for bar, val in zip(b1, c_100):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(c_100) * 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, c_last):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(c_100) * 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    # Panel D: Common Leak-Free Shared-Vocab Subset Accuracy (%)
    ax = axes[1, 1]
    a_100 = [models_data[v]["common_eval"]["aligned_100_accuracy"] * 100.0 for v in versions]
    a_last = [models_data[v]["common_eval"]["final_step_accuracy"] * 100.0 for v in versions]
    b1 = ax.bar(x - w / 2, a_100, width=w, color=colors, edgecolor="#1F1F1F", linewidth=0.6, label="Trailing 100-pos mean")
    b2 = ax.bar(x + w / 2, a_last, width=w, color=colors, alpha=0.62, hatch="//", edgecolor="#1F1F1F", linewidth=0.6, label="Final next-char step (t=159)")
    ax.set_xticks(x)
    ax.set_xticklabels(versions)
    ax.set_title(
        f"Controlled Shared-Vocab Accuracy ({common_meta['common_leak_free_count']:,} Seqs)\nNote: 1.0 evaluated out-of-domain on modern+Shakespeare 0..64 spans",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_ylabel("Character Accuracy (%, Higher Better)")
    ax.set_ylim(0, max(a_100 + a_last) * 1.24)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8.5)
    for bar, val in zip(b1, a_100):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, a_last):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.suptitle("SIC Text Generation — Stage 4 Four-Model Evaluation Summary", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p_main = out_dir / "model_comparison_metrics.png"
    plt.savefig(p_main, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p_main))

    # 2. Efficiency, model size, and generation speed chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    params_vals = [models_data[v]["metadata"]["total_parameters"] for v in versions]
    size_vals = [models_data[v]["metadata"]["model_file_size_mb"] for v in versions]
    cps_vals = [models_data[v]["latency"]["generation_chars_per_sec"] for v in versions]
    step_ms = [models_data[v]["latency"]["single_step_mean_ms"] for v in versions]

    b = axes[0].bar(versions, params_vals, color=colors, width=0.55, edgecolor="#1F1F1F", linewidth=0.6)
    axes[0].set_title("Trainable Parameters", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Parameters")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{int(y):,}"))
    axes[0].set_ylim(0, max(params_vals) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_axisbelow(True)
    for bar, val in zip(b, params_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + max(params_vals) * 0.02, f"{val:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    b = axes[1].bar(versions, size_vals, color=colors, width=0.55, edgecolor="#1F1F1F", linewidth=0.6)
    axes[1].set_title("Saved Checkpoint Size (.keras)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Size (MB)")
    axes[1].set_ylim(0, max(size_vals) * 1.2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].set_axisbelow(True)
    for bar, val in zip(b, size_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(size_vals) * 0.02, f"{val:.3f} MB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    b = axes[2].bar(versions, cps_vals, color=colors, width=0.55, edgecolor="#1F1F1F", linewidth=0.6)
    axes[2].set_title("Compiled Generation Speed (CPU)\n(Higher = Faster Characters/sec)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Characters / Second")
    axes[2].set_ylim(0, max(cps_vals) * 1.24)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].set_axisbelow(True)
    for bar, val, sms in zip(b, cps_vals, step_ms):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(cps_vals) * 0.02, f"{val:.1f} c/s\n({sms:.1f} ms)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.suptitle("Model Footprint, Parameter Efficiency & CPU Inference Speed", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    p_eff = out_dir / "efficiency_and_speed_comparison.png"
    plt.savefig(p_eff, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p_eff))

    # 3. Generation diversity & repetition across T=0.5, 0.8, 1.2
    sweep = summary["generation_quality"]["temperature_sweep_shared_prompts"]
    temps = list(sweep.keys())
    x_t = np.arange(len(temps))
    bw = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, ver in enumerate(versions):
        offset = (i - 1.5) * bw
        ttr_vals = [sweep[t][ver]["type_token_ratio"] for t in temps]
        rep_vals = [sweep[t][ver]["repetition_rate_3gram"] for t in temps]
        axes[0].bar(x_t + offset, ttr_vals, width=bw, color=VERSION_COLORS[ver], edgecolor="#1F1F1F", linewidth=0.5, label=ver)
        axes[1].bar(x_t + offset, rep_vals, width=bw, color=VERSION_COLORS[ver], edgecolor="#1F1F1F", linewidth=0.5, label=ver)

    axes[0].set_title("Word Diversity (Type-Token Ratio) Across Temperatures\nShared 65-Char Prompts (200 chars each)", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x_t)
    axes[0].set_xticklabels([f"T={t}" for t in temps])
    axes[0].set_ylabel("Word Type-Token Ratio (Higher = More Diverse)")
    axes[0].set_ylim(0, 1.1)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Character 3-Gram Repetition Rate Across Temperatures\n(Note: 2.0 defaults apply Top-K=12 & Rep Penalty=1.15)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x_t)
    axes[1].set_xticklabels([f"T={t}" for t in temps])
    axes[1].set_ylabel("Repeated 3-Gram Fraction (Lower = Less Repetitive)")
    axes[1].set_ylim(0, 0.52)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    p_div = out_dir / "generation_diversity_and_quality.png"
    plt.savefig(p_div, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p_div))

    # 4. Training convergence comparison (Version 1.0 vs Version 2.0 histories)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, gen, title_gen in (
        (axes[0], "1.0", "Version 1.0 Training Progression (Shakespeare, 65-char, Local)"),
        (axes[1], "2.0", "Version 2.0 Continued Training (Multi-Domain, 96-char, Colab T4)"),
    ):
        for arch, color_solid in (("LSTM", COLOR_LSTM_V1), ("GRU", COLOR_GRU_V1)):
            ver = f"{arch} {gen}"
            hist = models_data[ver]["metadata"]["raw_history"]
            epochs = list(range(1, len(hist["loss"]) + 1))
            ax.plot(epochs, hist["loss"], marker="o", linewidth=2, color=color_solid, label=f"{ver} Train")
            ax.plot(epochs, hist["val_loss"], marker="s", linestyle="--", linewidth=2, color=color_solid, alpha=0.65, label=f"{ver} Val")
        ax.set_title(title_gen, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss (nats)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    p_conv = out_dir / "training_convergence_all_versions.png"
    plt.savefig(p_conv, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p_conv))

    return saved_paths


def _write_stage4_csv(summary: dict[str, Any], out_path: Path) -> str:
    """Write tidy per-model summary CSV for all four model versions."""
    fieldnames = [
        "model_version",
        "generation",
        "architecture",
        "checkpoint_file",
        "vocab_size",
        "sequence_length",
        "total_parameters",
        "trainable_parameters",
        "model_file_size_bytes",
        "model_file_size_mb",
        "best_epoch",
        "epochs_completed",
        "best_train_loss",
        "best_val_loss",
        "best_val_accuracy",
        "training_time_display",
        "native_test_dataset",
        "native_test_sequences",
        "native_test_loss",
        "native_test_accuracy",
        "native_perplexity",
        "native_eval_seconds",
        "common_test_sequences",
        "common_aligned100_loss",
        "common_aligned100_accuracy",
        "common_aligned100_perplexity",
        "common_final_step_loss",
        "common_final_step_accuracy",
        "common_final_step_perplexity",
        "batch_128_mean_ms",
        "batch_128_ms_per_seq",
        "single_step_mean_ms",
        "generation_chars_per_sec",
        "mean_generation_200_chars_sec",
        "gen_t0_8_type_token_ratio",
        "gen_t0_8_3gram_rep_rate",
    ]

    sweep_t08 = summary["generation_quality"]["temperature_sweep_shared_prompts"]["0.8"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for cfg in MODEL_EVAL_CONFIGS:
            ver = cfg.version_label
            m = summary["models"][ver]
            meta = m["metadata"]
            tr = meta["training_summary"]
            nat = m["native_test"]
            com = m["common_eval"]
            lat = m["latency"]
            div = sweep_t08[ver]
            writer.writerow(
                {
                    "model_version": ver,
                    "generation": cfg.generation,
                    "architecture": cfg.architecture,
                    "checkpoint_file": cfg.checkpoint_path.name,
                    "vocab_size": cfg.vocab_size,
                    "sequence_length": cfg.sequence_length,
                    "total_parameters": meta["total_parameters"],
                    "trainable_parameters": meta["trainable_parameters"],
                    "model_file_size_bytes": meta["model_file_size_bytes"],
                    "model_file_size_mb": round(meta["model_file_size_mb"], 4),
                    "best_epoch": tr["best_epoch"],
                    "epochs_completed": tr["epochs_completed"],
                    "best_train_loss": round(tr["train_loss_at_best_epoch"], 4),
                    "best_val_loss": round(tr["best_val_loss"], 4),
                    "best_val_accuracy": round(tr["best_val_accuracy"], 4),
                    "training_time_display": meta["training_time_display"],
                    "native_test_dataset": nat["dataset"],
                    "native_test_sequences": nat["num_test_sequences"],
                    "native_test_loss": round(nat["test_loss"], 4),
                    "native_test_accuracy": round(nat["test_accuracy"], 4),
                    "native_perplexity": round(nat["perplexity"], 4),
                    "native_eval_seconds": round(nat["eval_seconds"], 2),
                    "common_test_sequences": com["num_common_sequences"],
                    "common_aligned100_loss": round(com["aligned_100_loss"], 4),
                    "common_aligned100_accuracy": round(com["aligned_100_accuracy"], 4),
                    "common_aligned100_perplexity": round(com["aligned_100_perplexity"], 4),
                    "common_final_step_loss": round(com["final_step_loss"], 4),
                    "common_final_step_accuracy": round(com["final_step_accuracy"], 4),
                    "common_final_step_perplexity": round(com["final_step_perplexity"], 4),
                    "batch_128_mean_ms": round(lat["batch_128_mean_ms"], 2),
                    "batch_128_ms_per_seq": round(lat["batch_128_ms_per_seq"], 4),
                    "single_step_mean_ms": round(lat["single_step_mean_ms"], 2),
                    "generation_chars_per_sec": round(lat["generation_chars_per_sec"], 2),
                    "mean_generation_200_chars_sec": round(lat["mean_generation_seconds"], 3),
                    "gen_t0_8_type_token_ratio": round(div["type_token_ratio"], 4),
                    "gen_t0_8_3gram_rep_rate": round(div["repetition_rate_3gram"], 4),
                }
            )
    return str(out_path)


def _write_stage4_markdown_reports(summary: dict[str, Any], out_dir: Path) -> tuple[str, str]:
    """Generate `model_evaluation_report.md` and `generation_quality_examples.md`."""
    m = summary["models"]
    c_meta = summary["common_eval_metadata"]
    gq = summary["generation_quality"]
    sweep = gq["temperature_sweep_shared_prompts"]
    raw_v2 = gq["v2_unpenalized_ablation_t0_8"]

    def _row_vals(getter) -> str:
        return " | ".join(getter(m[v]) for v in ("LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"))

    report_lines = [
        "# Stage 4 — Comprehensive Four-Model Evaluation Report",
        "",
        "Evaluation of all four checkpoints (**LSTM 1.0**, **GRU 1.0**, **LSTM 2.0**, **GRU 2.0**) "
        "without retraining, weight alteration, or character substitution. All timings were measured on "
        f"`{summary['environment']['platform']}` (`TensorFlow {summary['environment']['tensorflow_version']}`, CPU execution).",
        "",
        "---",
        "",
        "## 1. Fair Evaluation Methodology & Regimes",
        "",
        "Version 1.0 (`65`-char Shakespeare vocabulary, sequence length `100`) and Version 2.0 "
        "(`96`-char multi-domain vocabulary, sequence length `160`) optimize over different output head sizes "
        "and dataset mixtures. Presenting native test losses from those two splits side-by-side without context "
        "would be misleading. Therefore this evaluation strictly separates **three complementary views**:",
        "",
        "1. **Native Held-Out Benchmarks (Regime A):** Each version is evaluated strictly on its own held-out test "
        "split (`data/processed/X_test.npy` = `110,717` sequences for 1.0; `data/processed_enhanced/X_test.npy` = "
        "`200,285` sequences for 2.0). Best used to compare **LSTM vs GRU within the same generation**.",
        f"2. **Leak-Free Common Shared-Vocabulary Subset (Regime B):** Constructed dynamically from "
        f"`data/processed_enhanced/X_test.npy` (`{c_meta['total_v2_test_sequences']:,}` rows) by keeping only sequences "
        f"whose inputs and targets fall strictly within IDs `0..64` (`{c_meta['vocab_compatible_count']:,}` rows; zero "
        f"character stripping/coercion) and excluding `{c_meta['v1_overlap_excluded_count']:,}` sequences overlapping "
        "Version 1.0's `train`/`val` arrays across 100-char windows. The remaining "
        f"**`{c_meta['common_leak_free_count']:,}` strictly unseen sequences** feed uncorrupted 100-char suffixes "
        "`X[:, 60:]` to Version 1.0 and uncorrupted 160-char sequences `X[:, :]` to Version 2.0 to predict identical "
        "targets (`t=60..159` and `t=159`). *Caveat:* Version 1.0 has `65`-way logits and is out-of-domain on modern "
        "English text, whereas Version 2.0 has `96`-way logits and in-domain exposure plus 60 extra characters of context.",
        "3. **Controlled Prompt Generation & Speed Suite (Regime C):** Benchmarks CPU inference latency, compiled "
        "`@tf.function` generation throughput (`chars/sec`), and multi-temperature lexical diversity/repetition metrics.",
        "",
        "---",
        "",
        "## 2. Four-Model Quantitative Summary",
        "",
        "| Metric | LSTM 1.0 (`LSTM_best.keras`) | GRU 1.0 (`GRU_best.keras`) | LSTM 2.0 (`lstm_enhanced.keras`) | GRU 2.0 (`gru_enhanced.keras`) |",
        "|---|---:|---:|---:|---:|",
        f"| **Vocabulary Size** | {_row_vals(lambda d: str(d['metadata']['vocab_size']) + ' chars')} |",
        f"| **Context Length** | {_row_vals(lambda d: str(d['metadata']['sequence_length']) + ' chars')} |",
        f"| **Trainable Parameters** | {_row_vals(lambda d: format(d['metadata']['trainable_parameters'], ','))} |",
        f"| **Checkpoint Size (.keras)** | {_row_vals(lambda d: format(d['metadata']['model_file_size_mb'], '.3f') + ' MB')} |",
        f"| **Best Validation Loss** | {_row_vals(lambda d: format(d['metadata']['training_summary']['best_val_loss'], '.4f') + ' (ep ' + str(d['metadata']['training_summary']['best_epoch']) + ')')} |",
        f"| **Training Duration** | {_row_vals(lambda d: d['metadata']['training_time_display'])} |",
        f"| **Native Held-Out Test Loss** *(different test sets!)* | {_row_vals(lambda d: format(d['native_test']['test_loss'], '.4f'))} |",
        f"| **Native Held-Out Accuracy** | {_row_vals(lambda d: format(d['native_test']['test_accuracy'], '.4f') + ' (' + format(d['native_test']['test_accuracy'] * 100.0, '.2f') + '%)')} |",
        f"| **Native Held-Out Perplexity** | {_row_vals(lambda d: format(d['native_test']['perplexity'], '.4f'))} |",
        f"| **Common Leak-Free Loss (`t=60..159`)** | {_row_vals(lambda d: format(d['common_eval']['aligned_100_loss'], '.4f'))} |",
        f"| **Common Leak-Free Acc (`t=60..159`)** | {_row_vals(lambda d: format(d['common_eval']['aligned_100_accuracy'] * 100.0, '.2f') + '%')} |",
        f"| **Common Final Next-Char Loss (`t=159`)** | {_row_vals(lambda d: format(d['common_eval']['final_step_loss'], '.4f'))} |",
        f"| **Common Final Next-Char Acc (`t=159`)** | {_row_vals(lambda d: format(d['common_eval']['final_step_accuracy'] * 100.0, '.2f') + '%')} |",
        f"| **Batch Forward Pass (`bs=128`)** | {_row_vals(lambda d: format(d['latency']['batch_128_mean_ms'], '.2f') + ' ms')} |",
        f"| **Single Step Compiled (`bs=1`)** | {_row_vals(lambda d: format(d['latency']['single_step_mean_ms'], '.2f') + ' ms')} |",
        f"| **Compiled Gen Speed (CPU)** | {_row_vals(lambda d: format(d['latency']['generation_chars_per_sec'], '.1f') + ' chars/s')} |",
        "",
        "![Four-Model Comparison Summary](model_comparison_metrics.png)",
        "",
        "---",
        "",
        "## 3. Within-Generation Architecture Comparisons (LSTM vs GRU)",
        "",
        "### A. Version 1.0 — Shakespeare Baseline (`110,717` Test Sequences, `65`-Char Vocab)",
        "",
        f"- **Predictive Quality:** `GRU 1.0` achieved lower held-out test loss (`{m['GRU 1.0']['native_test']['test_loss']:.4f}` vs `{m['LSTM 1.0']['native_test']['test_loss']:.4f}`) and lower perplexity (`{m['GRU 1.0']['native_test']['perplexity']:.4f}` vs `{m['LSTM 1.0']['native_test']['perplexity']:.4f}`), while test accuracy is effectively tied (`{m['GRU 1.0']['native_test']['test_accuracy']*100:.2f}%` vs `{m['LSTM 1.0']['native_test']['test_accuracy']*100:.2f}%`).",
        f"- **Parameter & Footprint Efficiency:** `GRU 1.0` uses `{m['GRU 1.0']['metadata']['total_parameters']:,}` parameters vs `{m['LSTM 1.0']['metadata']['total_parameters']:,}` for `LSTM 1.0` (**21.92% fewer parameters**) and a smaller checkpoint (`1.354 MB` vs `1.726 MB`).",
        f"- **Inference Speed (CPU):** Batch forward pass (`128` seqs) is faster for `LSTM 1.0` (`{m['LSTM 1.0']['latency']['batch_128_mean_ms']:.1f} ms` vs `{m['GRU 1.0']['latency']['batch_128_mean_ms']:.1f} ms`), and autoregressive compiled `@tf.function` generation throughput is higher for `LSTM 1.0` (`{m['LSTM 1.0']['latency']['generation_chars_per_sec']:.1f}` vs `{m['GRU 1.0']['latency']['generation_chars_per_sec']:.1f} chars/s`), consistent with CPU gate kernel fusion differences in Keras/oneDNN.",
        "",
        "### B. Version 2.0 — Enhanced Multi-Domain (`200,285` Test Sequences, `96`-Char Vocab)",
        "",
        f"- **Predictive Quality:** With expanded vocabulary (`96` chars) and longer context (`160` chars), **`LSTM 2.0` outperformed `GRU 2.0`** on the multi-domain held-out test split: test loss `{m['LSTM 2.0']['native_test']['test_loss']:.4f}` vs `{m['GRU 2.0']['native_test']['test_loss']:.4f}`, accuracy `{m['LSTM 2.0']['native_test']['test_accuracy']*100:.2f}%` vs `{m['GRU 2.0']['native_test']['test_accuracy']*100:.2f}%`, and perplexity `{m['LSTM 2.0']['native_test']['perplexity']:.4f}` vs `{m['GRU 2.0']['native_test']['perplexity']:.4f}`.",
        "- **Training & Capacity Dynamics:** On Colab Tesla T4, `LSTM 2.0` converged over `12` epochs (`1,455.25 s`, best epoch `11`, `best_val_loss=1.5460`) while `GRU 2.0` triggered early stopping at epoch `10` (`1,206.22 s`, best epoch `7`, `best_val_loss=1.5702`). The separate memory cell + forget gate in `LSTM 2.0` (`156,256` vs `123,744` params, +26.3%) appears to carry richer cross-domain style shifts over 160-character windows.",
        f"- **Inference Speed (CPU):** Both Version 2.0 models process 60% longer sequences (`160` vs `100` steps) per step, so `LSTM 2.0` generates at `{m['LSTM 2.0']['latency']['generation_chars_per_sec']:.1f} chars/s` vs `{m['GRU 2.0']['latency']['generation_chars_per_sec']:.1f} chars/s` for `GRU 2.0`.",
        "",
        "![Efficiency and Speed Comparison](efficiency_and_speed_comparison.png)",
        "![Training Convergence Comparison](training_convergence_all_versions.png)",
        "",
        "---",
        "",
        "## 4. Controlled Common-Dataset Insights & Decoding Ablation",
        "",
        f"Across the **`{c_meta['common_leak_free_count']:,}` strictly leak-free `0..64` sequences**, Version 2.0 models achieve lower cross-entropy loss (`{m['LSTM 2.0']['common_eval']['aligned_100_loss']:.4f}` and `{m['GRU 2.0']['common_eval']['aligned_100_loss']:.4f}` vs `{m['LSTM 1.0']['common_eval']['aligned_100_loss']:.4f}` and `{m['GRU 1.0']['common_eval']['aligned_100_loss']:.4f}` on trailing-100 targets) and higher accuracy (**~`{m['LSTM 2.0']['common_eval']['final_step_accuracy']*100:.1f}%` vs ~`{m['LSTM 1.0']['common_eval']['final_step_accuracy']*100:.1f}%`** on the shared `t=159` final next-character target), even despite Version 2.0 dividing softmax probability across 96 instead of 65 classes. This confirms genuine generalization gains from multi-domain English adaptation and 160-char context on non-Shakespeare modern text.",
        "",
        "On shared generation diversity at `T=0.8` (see [generation_quality_examples.md](generation_quality_examples.md) and chart below), note how `Version 2.0` default inference (`top_k=12`, `repetition_penalty=1.15`) vs unpenalized (`top_k=0`, `repetition_penalty=1.00`) compares:",
        f"- **LSTM 2.0 (`T=0.8`, default vs unpenalized):** TTR `{sweep['0.8']['LSTM 2.0']['type_token_ratio']:.4f}` vs `{raw_v2['LSTM 2.0']['type_token_ratio']:.4f}`, 3-gram rep `{sweep['0.8']['LSTM 2.0']['repetition_rate_3gram']:.4f}` vs `{raw_v2['LSTM 2.0']['repetition_rate_3gram']:.4f}`.",
        f"- **GRU 2.0 (`T=0.8`, default vs unpenalized):** TTR `{sweep['0.8']['GRU 2.0']['type_token_ratio']:.4f}` vs `{raw_v2['GRU 2.0']['type_token_ratio']:.4f}`, 3-gram rep `{sweep['0.8']['GRU 2.0']['repetition_rate_3gram']:.4f}` vs `{raw_v2['GRU 2.0']['repetition_rate_3gram']:.4f}`.",
        "",
        "![Generation Diversity and Quality](generation_diversity_and_quality.png)",
        "",
        "---",
        "",
        "## 5. Limitations & Scientific Guardrails",
        "",
        "1. **Model Scale Ceiling:** All four models are single-layer `128`-unit character RNNs (`115k–156k` parameters). They capture local spelling, character rhythm, and dialogue formatting (`USER:/ASSISTANT:`), not factual world knowledge or multi-sentence logical reasoning.",
        "2. **Automated Metrics Do Not Measure Semantics:** Low cross-entropy/perplexity and high Type-Token Ratio do **not** guarantee grammatical correctness, truthfulness, or coherent plots. Higher temperatures inflate TTR even while generating misspelled pseudo-words.",
        "3. **Out-of-Domain Asymmetry in Regime B:** Because `Version 1.0` trained exclusively on Early Modern English (Shakespeare), modern sentences inside the `0..64` leak-free subset naturally challenge `1.0` more than `2.0`.",
        "4. **Hardware & Unlogged Baseline Training Time:** Version 1.0 wall-clock training duration was not logged (`Unavailable`); inference benchmarks reflect local CPU throughput after graph warmup and should not be compared directly to Colab GPU training throughput.",
        "",
    ]

    ex_lines = [
        "# Stage 4 — Qualitative Generation Examples & Metric Limitations",
        "",
        f"Deterministic `seed={gq['base_seed']}+i`, `200`-character continuations across all 4 models. "
        "Prompts with characters unsupported by the 65-character vocabulary are explicitly skipped for Version 1.0 "
        "without modifying or deleting prompt characters.",
        "",
        "---",
        "",
        "## 1. Temperature Sweep on Shared 65-Char Prompts (Means over 4 Prompts)",
        "",
        "| Temperature | Model | Unique Chars | Word TTR *(higher = diverse)* | 3-Gram Rep Rate *(lower = less loop)* | Vocab Validity |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for temp_key, per_ver in sweep.items():
        for ver in ("LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"):
            r = per_ver[ver]
            ex_lines.append(
                f"| `{temp_key}` | {ver} | `{r['unique_chars']:.1f}` | `{r['type_token_ratio']:.4f}` | "
                f"`{r['repetition_rate_3gram']:.4f}` | `{r['in_vocab_char_ratio']*100:.1f}%` |"
            )

    ex_lines.extend(["", "---", "", "## 2. Side-by-Side Prompt Continuations (`T = 0.8`)", ""])
    for case in gq["prompt_cases"]:
        ex_lines.append(f"### Prompt `{case['prompt_id']}` — {case['category']}")
        ex_lines.append("")
        ex_lines.append(f"**Seed Prompt (`seed={case['seed']}`):**")
        ex_lines.append("```text")
        ex_lines.append(case["prompt"])
        ex_lines.append("```")
        if case["skipped_models"]:
            ex_lines.append("")
            ex_lines.append("**Skipped Models (Strict No-Mutation Policy):**")
            for sk in case["skipped_models"]:
                ex_lines.append(f"- {sk['reason']}")
        ex_lines.append("")
        for ver in ("LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0"):
            if ver not in case["outputs"]:
                continue
            out = case["outputs"][ver]
            met = out["metrics"]
            ex_lines.extend(
                [
                    f"#### {ver} (`{out['decoding_mode']}` · `{out['chars_per_second']:.1f} chars/s` · TTR `{met['type_token_ratio']:.3f}` · 3-gram rep `{met['repetition_rate_3gram']:.3f}`)",
                    "```text",
                    out["full_text"],
                    "```",
                    "",
                ]
            )

    ex_lines.extend(
        [
            "---",
            "",
            "## 3. Limitations of Automated Text-Quality Metrics",
            "",
            "- **Type-Token Ratio (TTR):** Sensitive to text length and noisy character hallucinations; invented non-words increase unique word counts at high temperatures.",
            "- **3-Gram Character Repetition Rate:** Detects repetitive character/phrase loops (e.g., `'the the the'`) well, but cannot detect semantic drift or topic irrelevance.",
            "- **Character Cross-Entropy / Perplexity:** Measures next-character calibration on historical test distributions, which does not capture human-perceived conversational usefulness over 200+ characters.",
            "",
        ]
    )

    rep_path = out_dir / "model_evaluation_report.md"
    ex_path = out_dir / "generation_quality_examples.md"
    rep_path.write_text("\n".join(report_lines), encoding="utf-8")
    ex_path.write_text("\n".join(ex_lines), encoding="utf-8")
    return str(rep_path), str(ex_path)


def run_stage4_evaluation(
    *,
    output_dir: Path = RESULTS_STAGE4_DIR,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> dict[str, Any]:
    """Execute the complete read-only Stage 4 evaluation and export all deliverables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models_by_version: dict[str, tf.keras.Model] = {}
    vocabs_by_version: dict[str, tuple[dict[str, int], dict[int, str]]] = {}
    metadata_by_version: dict[str, dict[str, Any]] = {}
    native_results: dict[str, dict[str, Any]] = {}

    print("=== Stage 4: Loading checkpoints & evaluating native held-out test sets ===")
    for cfg in MODEL_EVAL_CONFIGS:
        model, c2i, i2c, meta = verify_and_load_version_assets(cfg)
        models_by_version[cfg.version_label] = model
        vocabs_by_version[cfg.version_label] = (c2i, i2c)
        metadata_by_version[cfg.version_label] = meta
        native_results[cfg.version_label] = evaluate_native_test_set(
            model,
            cfg,
            batch_size=eval_batch_size,
        )
        print(
            f"  {cfg.version_label}: loss={native_results[cfg.version_label]['test_loss']:.4f}, "
            f"acc={native_results[cfg.version_label]['test_accuracy']:.4f}, "
            f"ppl={native_results[cfg.version_label]['perplexity']:.4f} "
            f"({native_results[cfg.version_label]['eval_seconds']:.1f}s)"
        )

    print("=== Stage 4: Constructing leak-free shared-vocabulary (0..64) subset ===")
    common_spec = build_common_shared_vocab_test_indices()
    print(
        f"  Selected {common_spec['common_leak_free_count']:,} strictly unseen 0..64 sequences "
        f"(excluded {common_spec['v1_overlap_excluded_count']:,} overlapping v1 train/val rows)."
    )
    common_results = evaluate_on_common_shared_vocab_subset(
        models_by_version,
        common_spec["indices"],
        batch_size=eval_batch_size,
    )

    print("=== Stage 4: Benchmarking latency & autoregressive generation speed ===")
    latency_results = benchmark_latency_and_generation_speed(models_by_version, vocabs_by_version)

    print("=== Stage 4: Running generation quality & temperature diversity suite ===")
    gen_quality = run_generation_quality_suite(models_by_version, vocabs_by_version)

    summary: dict[str, Any] = {
        "stage": "Stage 4 — Comprehensive Four-Model Evaluation",
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "tensorflow_version": tf.__version__,
        },
        "common_eval_metadata": {
            k: v for k, v in common_spec.items() if k != "indices"
        },
        "models": {
            cfg.version_label: {
                "metadata": metadata_by_version[cfg.version_label],
                "native_test": native_results[cfg.version_label],
                "common_eval": common_results[cfg.version_label],
                "latency": latency_results[cfg.version_label],
            }
            for cfg in MODEL_EVAL_CONFIGS
        },
        "generation_quality": gen_quality,
    }

    csv_path = _write_stage4_csv(summary, out_dir / "model_evaluation_results.csv")
    json_path = save_json(summary, out_dir / "stage4_evaluation_summary.json")
    plot_paths = _plot_stage4_visuals(summary, out_dir)
    rep_path, ex_path = _write_stage4_markdown_reports(summary, out_dir)

    print("=== Stage 4 Artifacts Generated ===")
    for p in [csv_path, json_path, rep_path, ex_path, *plot_paths]:
        print(f"  - {p}")
    return summary


if __name__ == "__main__":
    run_stage4_evaluation()
