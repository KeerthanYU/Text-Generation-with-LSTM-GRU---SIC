"""
evaluation.py
=============
Reusable evaluation module for comparing trained LSTM and GRU models
for character-level text generation on the Shakespeare corpus.

Author: Deepthi (Evaluation Engineer - SIC Team D)

Design notes:
- Standalone: does NOT modify or depend on editing Deepraj's existing
  training modules (train_models.py, model_factory.py, generation.py).
- Uses the exact same dataset format (shape=(N, 100), dtype=int32),
  loss definition (SparseCategoricalCrossentropy(from_logits=True)),
  metric (SparseCategoricalAccuracy), and perplexity formula (exp(loss)).
- Never overwrites Deepraj's existing results unless the caller explicitly
  points output_dir at the same folder.
"""

from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


# ==========================================
# PROJECT CONSTANTS (matched to preprocessing_config.json & model_factory.py)
# ==========================================

SEQUENCE_LENGTH = 100
VOCAB_SIZE = 65
DEFAULT_BATCH_SIZE = 128
DEFAULT_TEMPERATURES = [0.5, 1.0, 1.5]
DEFAULT_SEED_PROMPTS = [
    "To be, or not to be",
    "First Citizen:\nBefore we proceed",
    "KING RICHARD:\nWhat news",
]


# ==========================================
# 1. DATA & VOCABULARY LOADING
# ==========================================

def load_processed_data(data_dir, load_train_val=False):
    """
    Loads processed NumPy arrays using memory mapping (low RAM usage).

    Args:
        data_dir: Folder containing X_test.npy and y_test.npy
                  (and optionally train/val arrays).
        load_train_val: If True, also loads train and val arrays.

    Returns:
        If load_train_val is False: (X_test, y_test)
        If load_train_val is True: (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    data_dir = Path(data_dir)

    X_test = np.load(data_dir / "X_test.npy", mmap_mode="r")
    y_test = np.load(data_dir / "y_test.npy", mmap_mode="r")

    validate_sequence_pair(X_test, y_test, name="Test")

    if not load_train_val:
        return X_test, y_test

    X_train = np.load(data_dir / "X_train.npy", mmap_mode="r")
    y_train = np.load(data_dir / "y_train.npy", mmap_mode="r")
    X_val = np.load(data_dir / "X_val.npy", mmap_mode="r")
    y_val = np.load(data_dir / "y_val.npy", mmap_mode="r")

    validate_sequence_pair(X_train, y_train, name="Train")
    validate_sequence_pair(X_val, y_val, name="Validation")

    return X_train, y_train, X_val, y_val, X_test, y_test


def validate_sequence_pair(X, y, sequence_length=SEQUENCE_LENGTH, name="Dataset"):
    """Checks shapes, matching lengths, and next-character shift alignment."""
    if len(X) != len(y):
        raise ValueError(f"{name}: X length ({len(X)}) != y length ({len(y)}).")
    if X.ndim != 2 or y.ndim != 2:
        raise ValueError(f"{name}: expected 2D arrays, got {X.ndim}D and {y.ndim}D.")
    if X.shape[1] != sequence_length or y.shape[1] != sequence_length:
        raise ValueError(
            f"{name}: expected sequence length {sequence_length}, "
            f"got {X.shape[1]} and {y.shape[1]}."
        )
    if len(X) > 0 and not np.array_equal(X[0, 1:], y[0, :-1]):
        raise ValueError(f"{name}: first sequence does not satisfy X[0, 1:] == y[0, :-1].")


def compute_dataset_fingerprint(X, y):
    """
    Computes a lightweight SHA-256 fingerprint from dataset metadata and
    boundary slices to verify both models are evaluated on the exact same data.
    """
    hasher = hashlib.sha256()
    hasher.update(f"{X.shape}|{X.dtype}|{y.shape}|{y.dtype}".encode("utf-8"))
    if len(X) > 0:
        hasher.update(np.asarray(X[0], dtype=np.int32).tobytes())
        hasher.update(np.asarray(X[-1], dtype=np.int32).tobytes())
        hasher.update(np.asarray(y[0], dtype=np.int32).tobytes())
        hasher.update(np.asarray(y[-1], dtype=np.int32).tobytes())
    return hasher.hexdigest()[:16]


def create_eval_dataset(X, y, batch_size=DEFAULT_BATCH_SIZE, sequence_length=SEQUENCE_LENGTH):
    """
    Creates an unshuffled, memory-friendly tf.data.Dataset matching
    Deepraj's create_dataset(shuffle=False) batching logic.
    """
    validate_sequence_pair(X, y, sequence_length=sequence_length)

    def batch_generator():
        n_samples = len(X)
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            X_batch = np.asarray(X[start:end], dtype=np.int32)
            y_batch = np.asarray(y[start:end], dtype=np.int32)
            yield X_batch, y_batch

    dataset = tf.data.Dataset.from_generator(
        batch_generator,
        output_signature=(
            tf.TensorSpec(shape=(None, sequence_length), dtype=tf.int32),
            tf.TensorSpec(shape=(None, sequence_length), dtype=tf.int32),
        ),
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def load_vocabulary(char_to_id_path, id_to_char_path):
    """
    Loads character-to-ID and ID-to-character mappings and converts JSON
    string keys in id_to_char back to integers.
    """
    with open(char_to_id_path, "r", encoding="utf-8") as file:
        char_to_id = json.load(file)

    with open(id_to_char_path, "r", encoding="utf-8") as file:
        raw_id_to_char = json.load(file)

    id_to_char = {int(key): value for key, value in raw_id_to_char.items()}

    if len(char_to_id) != len(id_to_char):
        raise ValueError("Vocabulary mismatch: char_to_id and id_to_char lengths differ.")

    return char_to_id, id_to_char


# ==========================================
# 2. MODEL LOADING, FILE SIZE & WEIGHT CHECKS
# ==========================================

def load_keras_model(model_path, compile_for_eval=True):
    """
    Loads a saved .keras model safely. If compile_for_eval is True, ensures
    it is compiled with the exact loss and metric used during training.
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load without optimizer state if recompiling for clean, version-safe evaluation
    model = tf.keras.models.load_model(str(model_path), compile=not compile_for_eval)

    if compile_for_eval:
        model.compile(
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )

    return model


def get_model_file_size(model_path):
    """Returns actual on-disk file size in bytes, KB, and MB."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    size_bytes = int(os.path.getsize(model_path))
    return {
        "file_path": str(model_path),
        "size_bytes": size_bytes,
        "size_kb": size_bytes / 1024.0,
        "size_mb": size_bytes / (1024.0 ** 2),
    }


def get_parameter_info(model):
    """Extracts total, trainable, non-trainable parameter counts and raw float32 memory."""
    total_params = int(model.count_params())
    trainable_params = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
    non_trainable_params = int(sum(tf.size(w).numpy() for w in model.non_trainable_weights))
    # Approximate raw float32 weight memory (4 bytes per parameter)
    weight_memory_kb = (total_params * 4) / 1024.0

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": non_trainable_params,
        "weight_memory_kb_fp32": weight_memory_kb,
    }


def compare_model_weights(model_a, model_b, rtol=1e-5, atol=1e-6):
    """
    Compares two Keras models (e.g. *_best.keras vs *_final.keras) layer by layer
    to verify whether they hold equivalent weights.
    """
    weights_a = model_a.get_weights()
    weights_b = model_b.get_weights()

    if len(weights_a) != len(weights_b):
        return {
            "weights_equivalent": False,
            "reason": f"Different number of weight tensors: {len(weights_a)} vs {len(weights_b)}",
            "num_tensors_compared": 0,
            "max_abs_diff": None,
        }

    all_equal = True
    max_abs_diff = 0.0
    mismatched_indices = []

    for idx, (wa, wb) in enumerate(zip(weights_a, weights_b)):
        if wa.shape != wb.shape:
            return {
                "weights_equivalent": False,
                "reason": f"Shape mismatch at tensor {idx}: {wa.shape} vs {wb.shape}",
                "num_tensors_compared": idx,
                "max_abs_diff": None,
            }
        diff = float(np.max(np.abs(wa - wb)))
        max_abs_diff = max(max_abs_diff, diff)
        if not np.allclose(wa, wb, rtol=rtol, atol=atol):
            all_equal = False
            mismatched_indices.append(idx)

    return {
        "weights_equivalent": all_equal,
        "num_tensors_compared": len(weights_a),
        "max_abs_diff": max_abs_diff,
        "mismatched_tensor_indices": mismatched_indices,
        "rtol": rtol,
        "atol": atol,
    }


# ==========================================
# 3. QUANTITATIVE MODEL EVALUATION & TIMING
# ==========================================

def calculate_perplexity(loss_value):
    """
    Calculates perplexity from natural-log cross-entropy loss (nats).
    Capped at 700 to avoid float64 overflow in math.exp().
    """
    return float(math.exp(min(float(loss_value), 700.0)))


def evaluate_model(
    model,
    X_test,
    y_test,
    model_name="model",
    batch_size=DEFAULT_BATCH_SIZE,
    model_path=None,
    sequence_length=SEQUENCE_LENGTH,
):
    """
    Evaluates a trained model on unseen test data and measures:
    - test loss (SparseCategoricalCrossentropy, from_logits=True)
    - test accuracy (character-level SparseCategoricalAccuracy)
    - perplexity (exp(test_loss))
    - parameter counts
    - actual .keras file size (if model_path is provided)
    - test-set evaluation / inference time (seconds and ms/sample)
    """
    test_dataset = create_eval_dataset(
        X_test,
        y_test,
        batch_size=batch_size,
        sequence_length=sequence_length,
    )

    print(f"\nEvaluating {model_name} on {len(X_test):,} test sequences...")

    # Ensure model is compiled with exact metric names
    if model.loss is None:
        model.compile(
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )

    # Measure evaluation wall-clock time
    start_time = time.perf_counter()
    metrics = model.evaluate(test_dataset, verbose=1, return_dict=True)
    eval_seconds = time.perf_counter() - start_time

    # Defensive metric lookup (handles Keras version naming differences)
    test_loss = float(metrics["loss"])
    if "accuracy" in metrics:
        test_accuracy = float(metrics["accuracy"])
    elif "sparse_categorical_accuracy" in metrics:
        test_accuracy = float(metrics["sparse_categorical_accuracy"])
    else:
        raise KeyError(
            f"Could not find accuracy metric in {list(metrics.keys())}. "
            "Ensure model is compiled with SparseCategoricalAccuracy(name='accuracy')."
        )

    perplexity = calculate_perplexity(test_loss)
    param_info = get_parameter_info(model)

    results = {
        "model": model_name,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "perplexity": perplexity,
        "total_parameters": param_info["total_parameters"],
        "trainable_parameters": param_info["trainable_parameters"],
        "non_trainable_parameters": param_info["non_trainable_parameters"],
        "weight_memory_kb_fp32": param_info["weight_memory_kb_fp32"],
        "num_test_sequences": int(len(X_test)),
        "test_dataset_fingerprint": compute_dataset_fingerprint(X_test, y_test),
        "test_eval_seconds": float(eval_seconds),
        "test_eval_ms_per_sequence": float((eval_seconds * 1000.0) / len(X_test)),
    }

    if model_path is not None:
        file_info = get_model_file_size(model_path)
        results["model_file_size_bytes"] = file_info["size_bytes"]
        results["model_file_size_kb"] = file_info["size_kb"]
        results["model_file_size_mb"] = file_info["size_mb"]

    print(f"\n{model_name} Results")
    print("-" * 35)
    print(f"Test Loss:          {test_loss:.4f}")
    print(f"Test Accuracy:      {test_accuracy:.4f}")
    print(f"Perplexity:         {perplexity:.4f}")
    print(f"Total Parameters:   {param_info['total_parameters']:,}")
    print(f"Eval Time (test):   {eval_seconds:.2f} s ({results['test_eval_ms_per_sequence']:.4f} ms/seq)")
    if model_path is not None:
        print(f"Model File Size:    {results['model_file_size_mb']:.3f} MB ({results['model_file_size_kb']:.2f} KB)")

    return results


def measure_inference_time(
    model,
    X_sample,
    batch_size=DEFAULT_BATCH_SIZE,
    num_runs=5,
    warmup_runs=2,
):
    """
    Benchmarks pure forward-pass inference time (model(batch, training=False))
    with warmup runs to exclude graph-tracing / GPU initialization overhead.
    """
    sample = np.asarray(X_sample[:batch_size], dtype=np.int32)

    # Warmup passes
    for _ in range(warmup_runs):
        _ = model(sample, training=False)

    # Timed passes
    timings_ms = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = model(sample, training=False)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms.append(elapsed_ms)

    mean_batch_ms = float(np.mean(timings_ms))
    std_batch_ms = float(np.std(timings_ms))
    mean_seq_ms = mean_batch_ms / len(sample)

    return {
        "batch_size": int(len(sample)),
        "num_runs": int(num_runs),
        "warmup_runs": int(warmup_runs),
        "mean_batch_ms": mean_batch_ms,
        "std_batch_ms": std_batch_ms,
        "mean_ms_per_sequence": mean_seq_ms,
        "raw_batch_ms": [float(t) for t in timings_ms],
    }


def compare_models(lstm_results, gru_results):
    """Prints a side-by-side comparison table and highlights key differences."""
    print("\n" + "=" * 62)
    print(f"{'Metric':<28}{'LSTM':>16}{'GRU':>16}")
    print("=" * 62)

    rows = [
        ("Test Loss (lower better)", "test_loss", ".4f"),
        ("Test Accuracy (higher better)", "test_accuracy", ".4f"),
        ("Perplexity (lower better)", "perplexity", ".4f"),
        ("Total Parameters", "total_parameters", ","),
        ("Trainable Parameters", "trainable_parameters", ","),
        ("File Size (MB)", "model_file_size_mb", ".3f"),
        ("Test Eval Time (s)", "test_eval_seconds", ".2f"),
    ]

    for label, key, fmt in rows:
        if key in lstm_results and key in gru_results:
            l_val = format(lstm_results[key], fmt)
            g_val = format(gru_results[key], fmt)
            print(f"{label:<28}{l_val:>16}{g_val:>16}")

    print("=" * 62)

    # Parameter efficiency note
    l_params = lstm_results["total_parameters"]
    g_params = gru_results["total_parameters"]
    pct_diff = ((l_params - g_params) / l_params) * 100.0
    print(f"GRU uses {l_params - g_params:,} fewer parameters ({pct_diff:.2f}% reduction).")

    # Verify same dataset fingerprint if available
    if "test_dataset_fingerprint" in lstm_results and "test_dataset_fingerprint" in gru_results:
        same_data = (
            lstm_results["test_dataset_fingerprint"] == gru_results["test_dataset_fingerprint"]
        )
        print(f"Same test dataset verified: {same_data}")


# ==========================================
# 4. TRAINING HISTORY ANALYSIS
# ==========================================

def load_training_history(history_path):
    """Loads a saved Keras history JSON file."""
    history_path = Path(history_path)
    if not history_path.is_file():
        raise FileNotFoundError(f"History file not found: {history_path}")
    with open(history_path, "r", encoding="utf-8") as file:
        return json.load(file)


def summarize_history(history, model_name="model"):
    """
    Extracts epoch counts, best epoch (lowest val_loss), final epoch values,
    and overfitting indicators (train vs val gap).
    """
    losses = history["loss"]
    val_losses = history["val_loss"]
    accs = history["accuracy"]
    val_accs = history["val_accuracy"]
    lrs = history.get("learning_rate", history.get("lr", []))

    best_idx = int(np.argmin(val_losses))
    final_idx = len(losses) - 1

    return {
        "model": model_name,
        "epochs_completed": len(losses),
        "best_epoch": best_idx + 1,
        "best_val_loss": float(val_losses[best_idx]),
        "best_val_accuracy": float(val_accs[best_idx]),
        "train_loss_at_best_epoch": float(losses[best_idx]),
        "train_accuracy_at_best_epoch": float(accs[best_idx]),
        "final_train_loss": float(losses[final_idx]),
        "final_val_loss": float(val_losses[final_idx]),
        "final_train_accuracy": float(accs[final_idx]),
        "final_val_accuracy": float(val_accs[final_idx]),
        "val_minus_train_loss_gap_final": float(val_losses[final_idx] - losses[final_idx]),
        "val_minus_train_loss_gap_best": float(val_losses[best_idx] - losses[best_idx]),
        "learning_rates": [float(lr) for lr in lrs],
        "overfitting_detected": bool(val_losses[final_idx] > val_losses[best_idx]),
    }


# ==========================================
# 5. REPRODUCIBLE TEXT GENERATION & METRICS
# ==========================================

def generate_text_seeded(
    model,
    seed_text,
    char_to_id,
    id_to_char,
    num_chars=300,
    temperature=1.0,
    seed=42,
    sequence_length=SEQUENCE_LENGTH,
):
    """
    Reproducible wrapper matching Deepraj's generation.py logic, adding a
    fixed random seed so LSTM and GRU can be compared fairly.
    """
    if not seed_text:
        raise ValueError("Seed text cannot be empty.")
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    # Convert JSON string keys to int if needed
    id_to_char = {int(k): v for k, v in id_to_char.items()}

    # Validate prompt characters
    try:
        input_ids = [char_to_id[ch] for ch in seed_text]
    except KeyError as err:
        raise ValueError(f"Character {err.args[0]!r} is not in the vocabulary.")

    # Trim or left-pad to match sequence_length (matches generation.py)
    input_ids = input_ids[-sequence_length:]
    if len(input_ids) < sequence_length:
        pad_id = char_to_id[" "]
        input_ids = [pad_id] * (sequence_length - len(input_ids)) + input_ids

    # Set TensorFlow seed for reproducibility
    tf.random.set_seed(seed)

    generated_continuation = []
    start_time = time.perf_counter()

    for _ in range(num_chars):
        model_input = np.array([input_ids[-sequence_length:]], dtype=np.int32)
        predictions = model(model_input, training=False)
        logits = predictions[0, -1, :] / float(temperature)
        predicted_id = int(
            tf.random.categorical(tf.expand_dims(logits, axis=0), num_samples=1)[0, 0].numpy()
        )
        generated_continuation.append(id_to_char[predicted_id])
        input_ids.append(predicted_id)

    gen_seconds = time.perf_counter() - start_time
    continuation_str = "".join(generated_continuation)
    return seed_text + continuation_str, continuation_str, gen_seconds


def evaluate_generated_text(continuation_text, reference_vocab=None, reference_words=None):
    """
    Computes objective text-generation metrics on the NEWLY GENERATED
    continuation (excluding the seed prompt so prompts don't skew scores).

    Metrics:
    - char_count, unique_chars, unique_char_ratio
    - word_count, unique_words, type_token_ratio (word diversity)
    - repetition_rate_3gram (repeated 3-character n-gram fraction)
    - avg_word_length
    - in_vocab_char_ratio (consistency with training vocabulary)
    - known_word_ratio (optional: fraction of generated words seen in training corpus)
    """
    char_count = len(continuation_text)
    unique_chars = len(set(continuation_text))
    unique_char_ratio = unique_chars / char_count if char_count else 0.0

    # Extract simple alphabetic/apostrophe words (case-insensitive for vocabulary checks)
    words = re.findall(r"[A-Za-z']+", continuation_text.lower())
    word_count = len(words)
    unique_words = len(set(words))
    type_token_ratio = unique_words / word_count if word_count else 0.0
    avg_word_length = (
        float(np.mean([len(w) for w in words])) if word_count else 0.0
    )

    # Character 3-gram repetition rate (higher = more repetitive)
    if char_count >= 3:
        trigrams = [continuation_text[i:i + 3] for i in range(char_count - 2)]
        trigram_counts = Counter(trigrams)
        repeated_trigrams = sum(c - 1 for c in trigram_counts.values() if c > 1)
        repetition_rate_3gram = repeated_trigrams / len(trigrams)
    else:
        repetition_rate_3gram = 0.0

    # Vocabulary character consistency
    if reference_vocab is not None and char_count > 0:
        valid_chars = sum(1 for ch in continuation_text if ch in reference_vocab)
        in_vocab_char_ratio = valid_chars / char_count
    else:
        in_vocab_char_ratio = None

    # Training corpus word overlap (simple readability/consistency proxy)
    if reference_words is not None and word_count > 0:
        known_words = sum(1 for w in words if w in reference_words)
        known_word_ratio = known_words / word_count
    else:
        known_word_ratio = None

    # Top repeated words check
    most_common_word_ratio = (
        Counter(words).most_common(1)[0][1] / word_count if word_count else 0.0
    )

    return {
        "char_count": int(char_count),
        "unique_chars": int(unique_chars),
        "unique_char_ratio": float(unique_char_ratio),
        "word_count": int(word_count),
        "unique_words": int(unique_words),
        "type_token_ratio": float(type_token_ratio),
        "avg_word_length": float(avg_word_length),
        "repetition_rate_3gram": float(repetition_rate_3gram),
        "most_common_word_ratio": float(most_common_word_ratio),
        "in_vocab_char_ratio": (
            float(in_vocab_char_ratio) if in_vocab_char_ratio is not None else None
        ),
        "known_word_ratio": (
            float(known_word_ratio) if known_word_ratio is not None else None
        ),
    }


def run_temperature_experiments(
    lstm_model,
    gru_model,
    char_to_id,
    id_to_char,
    seed_prompts=None,
    temperatures=None,
    num_chars=300,
    base_seed=42,
    reference_corpus_text=None,
):
    """
    Runs fair, reproducible text-generation experiments comparing LSTM and GRU
    on identical seed prompts across multiple temperature values (default: 0.5, 1.0, 1.5).
    """
    if seed_prompts is None:
        seed_prompts = DEFAULT_SEED_PROMPTS
    if temperatures is None:
        temperatures = DEFAULT_TEMPERATURES

    ref_vocab = set(char_to_id.keys())
    ref_words = None
    if reference_corpus_text:
        ref_words = set(re.findall(r"[A-Za-z']+", reference_corpus_text.lower()))

    results = {
        "metadata": {
            "seed_prompts": seed_prompts,
            "temperatures": [float(t) for t in temperatures],
            "num_new_chars": int(num_chars),
            "base_seed": int(base_seed),
            "sequence_length": SEQUENCE_LENGTH,
        },
        "experiments": {},
        "summary_by_temperature": {},
    }

    for temp in temperatures:
        temp_key = f"{temp:.1f}"
        results["experiments"][temp_key] = {}
        lstm_metrics_list = []
        gru_metrics_list = []

        for prompt_idx, prompt in enumerate(seed_prompts):
            prompt_key = f"prompt_{prompt_idx + 1}"
            run_seed = base_seed + prompt_idx

            lstm_full, lstm_cont, lstm_sec = generate_text_seeded(
                lstm_model, prompt, char_to_id, id_to_char,
                num_chars=num_chars, temperature=temp, seed=run_seed,
            )
            gru_full, gru_cont, gru_sec = generate_text_seeded(
                gru_model, prompt, char_to_id, id_to_char,
                num_chars=num_chars, temperature=temp, seed=run_seed,
            )

            lstm_m = evaluate_generated_text(lstm_cont, ref_vocab, ref_words)
            lstm_m["generation_seconds"] = float(lstm_sec)
            lstm_m["ms_per_char"] = float((lstm_sec * 1000.0) / num_chars)

            gru_m = evaluate_generated_text(gru_cont, ref_vocab, ref_words)
            gru_m["generation_seconds"] = float(gru_sec)
            gru_m["ms_per_char"] = float((gru_sec * 1000.0) / num_chars)

            lstm_metrics_list.append(lstm_m)
            gru_metrics_list.append(gru_m)

            results["experiments"][temp_key][prompt_key] = {
                "seed_text": prompt,
                "random_seed": run_seed,
                "LSTM": {
                    "generated_text": lstm_full,
                    "continuation_only": lstm_cont,
                    "metrics": lstm_m,
                },
                "GRU": {
                    "generated_text": gru_full,
                    "continuation_only": gru_cont,
                    "metrics": gru_m,
                },
            }

        # Aggregate mean metrics across all prompts for this temperature
        def _mean_dict(items):
            keys = [k for k in items[0].keys() if items[0][k] is not None]
            return {k: float(np.mean([d[k] for d in items])) for k in keys}

        results["summary_by_temperature"][temp_key] = {
            "LSTM": _mean_dict(lstm_metrics_list),
            "GRU": _mean_dict(gru_metrics_list),
        }

    return results


# ==========================================
# 6. GRAPH GENERATION
# ==========================================

LSTM_COLOR = "#1f77b4"  # Blue
GRU_COLOR = "#ff7f0e"   # Orange


def _save_bar_chart(labels, values, title, ylabel, output_path, fmt="{:.4f}", note=None):
    """Helper to generate a clean, labelled two-bar comparison chart."""
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=[LSTM_COLOR, GRU_COLOR], width=0.55, edgecolor="#333333", linewidth=0.6)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Model Architecture", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # Give slight headroom above tallest bar for numerical labels
    max_val = max(values) if values else 1.0
    ax.set_ylim(0, max_val * 1.15)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + (max_val * 0.02),
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    if note:
        fig.text(0.5, 0.01, note, ha="center", fontsize=8.5, color="#555555", style="italic")
        plt.tight_layout(rect=[0, 0.04, 1, 1])
    else:
        plt.tight_layout()

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def generate_all_graphs(
    lstm_results,
    gru_results,
    lstm_history=None,
    gru_history=None,
    output_dir="results/graphs",
    training_time_seconds=None,
    training_time_note=None,
    generation_results=None,
):
    """
    Generates all required evaluation comparison graphs and saves them as
    300-DPI PNG files inside output_dir.

    Returns:
        List of saved image paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    models = ["LSTM", "GRU"]

    # 1. Test Loss Comparison
    saved.append(_save_bar_chart(
        models,
        [lstm_results["test_loss"], gru_results["test_loss"]],
        "LSTM vs GRU — Test Loss (Lower is Better)",
        "Sparse Categorical Cross-Entropy Loss (nats)",
        output_dir / "test_loss_comparison.png",
        fmt="{:.4f}",
    ))

    # 2. Test Accuracy Comparison
    saved.append(_save_bar_chart(
        models,
        [lstm_results["test_accuracy"], gru_results["test_accuracy"]],
        "LSTM vs GRU — Test Accuracy (Higher is Better)",
        "Character-Level Accuracy",
        output_dir / "test_accuracy_comparison.png",
        fmt="{:.4f}",
    ))

    # 3. Perplexity Comparison
    saved.append(_save_bar_chart(
        models,
        [lstm_results["perplexity"], gru_results["perplexity"]],
        "LSTM vs GRU — Perplexity (Lower is Better)",
        "Perplexity = exp(Test Loss)",
        output_dir / "perplexity_comparison.png",
        fmt="{:.4f}",
    ))

    # 4. Total Parameters Comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    param_vals = [lstm_results["total_parameters"], gru_results["total_parameters"]]
    bars = ax.bar(models, param_vals, color=[LSTM_COLOR, GRU_COLOR], width=0.55, edgecolor="#333333", linewidth=0.6)
    ax.set_title("LSTM vs GRU — Total Parameters", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Model Architecture", fontsize=11)
    ax.set_ylabel("Number of Trainable Parameters", fontsize=11)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(param_vals) * 1.15)
    for bar, value in zip(bars, param_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(param_vals) * 0.02,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    plt.tight_layout()
    p_path = output_dir / "parameter_comparison.png"
    plt.savefig(p_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p_path))

    # 5–8. History Curves (only if histories are supplied)
    if lstm_history is not None and gru_history is not None:
        lstm_epochs = list(range(1, len(lstm_history["loss"]) + 1))
        gru_epochs = list(range(1, len(gru_history["loss"]) + 1))
        max_epoch = max(len(lstm_epochs), len(gru_epochs))

        # 5. Training Loss Comparison
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(lstm_epochs, lstm_history["loss"], marker="o", linewidth=2.2, color=LSTM_COLOR, label="LSTM Train Loss")
        ax.plot(gru_epochs, gru_history["loss"], marker="s", linewidth=2.2, color=GRU_COLOR, label="GRU Train Loss")
        ax.set_title("Training Loss Comparison (LSTM vs GRU)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Loss (nats)", fontsize=11)
        ax.set_xticks(range(1, max_epoch + 1))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=10)
        for x, y in zip(lstm_epochs, lstm_history["loss"]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=LSTM_COLOR)
        for x, y in zip(gru_epochs, gru_history["loss"]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=GRU_COLOR)
        plt.tight_layout()
        tl_path = output_dir / "training_loss_comparison.png"
        plt.savefig(tl_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(tl_path))

        # 6. Validation Loss Comparison
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(lstm_epochs, lstm_history["val_loss"], marker="o", linewidth=2.2, color=LSTM_COLOR, label="LSTM Val Loss")
        ax.plot(gru_epochs, gru_history["val_loss"], marker="s", linewidth=2.2, color=GRU_COLOR, label="GRU Val Loss")
        # Mark best epochs (minimum val_loss)
        l_best = int(np.argmin(lstm_history["val_loss"]))
        g_best = int(np.argmin(gru_history["val_loss"]))
        ax.scatter([lstm_epochs[l_best]], [lstm_history["val_loss"][l_best]], s=110, facecolors="none", edgecolors=LSTM_COLOR, linewidths=2, zorder=5, label=f"LSTM Best (Epoch {l_best + 1})")
        ax.scatter([gru_epochs[g_best]], [gru_history["val_loss"][g_best]], s=110, facecolors="none", edgecolors=GRU_COLOR, linewidths=2, zorder=5, label=f"GRU Best (Epoch {g_best + 1})")
        ax.set_title("Validation Loss Comparison (LSTM vs GRU)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Validation Loss (nats)", fontsize=11)
        ax.set_xticks(range(1, max_epoch + 1))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9.5)
        for x, y in zip(lstm_epochs, lstm_history["val_loss"]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=LSTM_COLOR)
        for x, y in zip(gru_epochs, gru_history["val_loss"]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=GRU_COLOR)
        plt.tight_layout()
        vl_path = output_dir / "validation_loss_comparison.png"
        plt.savefig(vl_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(vl_path))

        # 7. Combined Training & Validation Loss Curves (side by side)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, name, epochs, hist, color in [
            (axes[0], "LSTM", lstm_epochs, lstm_history, LSTM_COLOR),
            (axes[1], "GRU", gru_epochs, gru_history, GRU_COLOR),
        ]:
            ax.plot(epochs, hist["loss"], marker="o", linewidth=2.2, color=color, label="Training Loss")
            ax.plot(epochs, hist["val_loss"], marker="s", linewidth=2.2, linestyle="--", color="#d62728", label="Validation Loss")
            best_i = int(np.argmin(hist["val_loss"]))
            ax.axvline(epochs[best_i], color="#2ca02c", linestyle=":", linewidth=1.6, label=f"Best Epoch ({best_i + 1})")
            ax.set_title(f"{name}: Training vs Validation Loss", fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=10.5)
            ax.set_xticks(epochs)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=9.5)
        axes[0].set_ylabel("Loss (nats)", fontsize=11)
        fig.suptitle("Training & Validation Loss Curves (Overfitting Check)", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        tv_path = output_dir / "train_val_loss_curves.png"
        plt.savefig(tv_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(tv_path))

        # 8. Training & Validation Accuracy Curves
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, name, epochs, hist, color in [
            (axes[0], "LSTM", lstm_epochs, lstm_history, LSTM_COLOR),
            (axes[1], "GRU", gru_epochs, gru_history, GRU_COLOR),
        ]:
            ax.plot(epochs, hist["accuracy"], marker="o", linewidth=2.2, color=color, label="Training Accuracy")
            ax.plot(epochs, hist["val_accuracy"], marker="s", linewidth=2.2, linestyle="--", color="#2ca02c", label="Validation Accuracy")
            ax.set_title(f"{name}: Training vs Validation Accuracy", fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=10.5)
            ax.set_xticks(epochs)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=9.5)
        axes[0].set_ylabel("Character-Level Accuracy", fontsize=11)
        fig.suptitle("Training & Validation Accuracy Curves", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        tva_path = output_dir / "train_val_accuracy_curves.png"
        plt.savefig(tva_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(tva_path))

    # 9. Model File Size Comparison (only when real disk sizes are present)
    if "model_file_size_mb" in lstm_results and "model_file_size_mb" in gru_results:
        saved.append(_save_bar_chart(
            models,
            [lstm_results["model_file_size_mb"], gru_results["model_file_size_mb"]],
            "LSTM vs GRU — Saved Model File Size (.keras)",
            "File Size (MB)",
            output_dir / "model_file_size_comparison.png",
            fmt="{:.3f} MB",
        ))

    # 10. Training Time Comparison (only when real timing is supplied)
    if training_time_seconds and "LSTM" in training_time_seconds and "GRU" in training_time_seconds:
        saved.append(_save_bar_chart(
            models,
            [training_time_seconds["LSTM"], training_time_seconds["GRU"]],
            "LSTM vs GRU — Total Training Time (Early Stopping)",
            "Total Time (seconds)",
            output_dir / "training_time_comparison.png",
            fmt="{:.0f} s",
            note=training_time_note,
        ))

    # 11. Test Evaluation Time Comparison (if measured)
    if "test_eval_seconds" in lstm_results and "test_eval_seconds" in gru_results:
        saved.append(_save_bar_chart(
            models,
            [lstm_results["test_eval_seconds"], gru_results["test_eval_seconds"]],
            "LSTM vs GRU — Test Set Evaluation Time",
            "Elapsed Time (seconds)",
            output_dir / "inference_time_comparison.png",
            fmt="{:.2f} s",
        ))

    # 12. Text Generation Diversity & Repetition vs Temperature (if available)
    if generation_results and "summary_by_temperature" in generation_results:
        summary = generation_results["summary_by_temperature"]
        temps = list(summary.keys())
        x = np.arange(len(temps))
        width = 0.35

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # Word diversity (Type-Token Ratio)
        lstm_ttr = [summary[t]["LSTM"]["type_token_ratio"] for t in temps]
        gru_ttr = [summary[t]["GRU"]["type_token_ratio"] for t in temps]
        axes[0].bar(x - width / 2, lstm_ttr, width, color=LSTM_COLOR, label="LSTM")
        axes[0].bar(x + width / 2, gru_ttr, width, color=GRU_COLOR, label="GRU")
        axes[0].set_title("Word Diversity vs Temperature (Higher = More Diverse)", fontsize=11.5, fontweight="bold")
        axes[0].set_xlabel("Temperature", fontsize=10.5)
        axes[0].set_ylabel("Type-Token Ratio (unique words / total words)", fontsize=10)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(temps)
        axes[0].set_ylim(0, 1.05)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        axes[0].legend()

        # Character 3-gram repetition rate
        lstm_rep = [summary[t]["LSTM"]["repetition_rate_3gram"] for t in temps]
        gru_rep = [summary[t]["GRU"]["repetition_rate_3gram"] for t in temps]
        axes[1].bar(x - width / 2, lstm_rep, width, color=LSTM_COLOR, label="LSTM")
        axes[1].bar(x + width / 2, gru_rep, width, color=GRU_COLOR, label="GRU")
        axes[1].set_title("3-Gram Repetition Rate vs Temperature (Lower = Less Repetitive)", fontsize=11.5, fontweight="bold")
        axes[1].set_xlabel("Temperature", fontsize=10.5)
        axes[1].set_ylabel("Repeated Character 3-Gram Fraction", fontsize=10)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(temps)
        axes[1].set_ylim(0, max(lstm_rep + gru_rep + [0.1]) * 1.25)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        axes[1].legend()

        fig.suptitle("Text Generation Behavior Across Temperatures", fontsize=13.5, fontweight="bold", y=1.02)
        plt.tight_layout()
        gd_path = output_dir / "generation_diversity_comparison.png"
        plt.savefig(gd_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(gd_path))

    return saved


# ==========================================
# 7. SAVING STRUCTURED RESULTS (JSON & CSV)
# ==========================================

def save_json(data, output_path):
    """Saves a Python dictionary to a formatted UTF-8 JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)
    print(f"Saved JSON: {output_path}")
    return str(output_path)


def create_comparison_csv(
    lstm_results,
    gru_results,
    lstm_summary=None,
    gru_summary=None,
    training_time_labels=None,
    inference_time_labels=None,
    output_path="results/comparison.csv",
):
    """
    Creates the final required comparison.csv table with all 9 project metrics:
    Training loss, Validation loss, Test loss, Test accuracy, Perplexity,
    Training time, Total parameters, Model file size, Inference time.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(value, pattern="{:.4f}", fallback="Unavailable"):
        return pattern.format(value) if value is not None else fallback

    train_loss_l = (
        f"{lstm_summary['train_loss_at_best_epoch']:.4f} (best epoch {lstm_summary['best_epoch']})"
        if lstm_summary else "Unavailable"
    )
    train_loss_g = (
        f"{gru_summary['train_loss_at_best_epoch']:.4f} (best epoch {gru_summary['best_epoch']})"
        if gru_summary else "Unavailable"
    )
    val_loss_l = (
        f"{lstm_summary['best_val_loss']:.4f} (epoch {lstm_summary['best_epoch']})"
        if lstm_summary else "Unavailable"
    )
    val_loss_g = (
        f"{gru_summary['best_val_loss']:.4f} (epoch {gru_summary['best_epoch']})"
        if gru_summary else "Unavailable"
    )

    train_time_l = (
        training_time_labels["LSTM"]
        if training_time_labels and "LSTM" in training_time_labels
        else "Unavailable"
    )
    train_time_g = (
        training_time_labels["GRU"]
        if training_time_labels and "GRU" in training_time_labels
        else "Unavailable"
    )

    size_l = (
        f"{lstm_results['model_file_size_mb']:.3f} MB ({lstm_results['model_file_size_bytes']:,} bytes)"
        if "model_file_size_mb" in lstm_results
        else "Unavailable"
    )
    size_g = (
        f"{gru_results['model_file_size_mb']:.3f} MB ({gru_results['model_file_size_bytes']:,} bytes)"
        if "model_file_size_mb" in gru_results
        else "Unavailable"
    )

    if inference_time_labels:
        inf_l = inference_time_labels.get("LSTM", "Unavailable")
        inf_g = inference_time_labels.get("GRU", "Unavailable")
    elif "test_eval_seconds" in lstm_results and "test_eval_seconds" in gru_results:
        inf_l = f"{lstm_results['test_eval_seconds']:.2f} s ({lstm_results['test_eval_ms_per_sequence']:.4f} ms/seq)"
        inf_g = f"{gru_results['test_eval_seconds']:.2f} s ({gru_results['test_eval_ms_per_sequence']:.4f} ms/seq)"
    else:
        inf_l = "Unavailable"
        inf_g = "Unavailable"

    rows = [
        ("Training loss", train_loss_l, train_loss_g),
        ("Validation loss", val_loss_l, val_loss_g),
        ("Test loss", _fmt(lstm_results.get("test_loss")), _fmt(gru_results.get("test_loss"))),
        ("Test accuracy", _fmt(lstm_results.get("test_accuracy")), _fmt(gru_results.get("test_accuracy"))),
        ("Perplexity", _fmt(lstm_results.get("perplexity")), _fmt(gru_results.get("perplexity"))),
        ("Training time", train_time_l, train_time_g),
        ("Total parameters", _fmt(lstm_results.get("total_parameters"), "{:,}"), _fmt(gru_results.get("total_parameters"), "{:,}")),
        ("Model file size", size_l, size_g),
        ("Inference time", inf_l, inf_g),
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Metric", "LSTM", "GRU"])
        writer.writerows(rows)

    print(f"Saved CSV: {output_path}")
    return str(output_path)


if __name__ == "__main__":
    print("evaluation.py module loaded successfully. Import its functions from 03_model_evaluation.ipynb.")
