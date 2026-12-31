"""Continued training / domain adaptation module for Enhanced LSTM and GRU models.

Preserves original checkpoints (`models/LSTM_best.keras`, `models/GRU_best.keras`) intact,
rebuilds models for the expanded vocabulary and 160-character context length, transfers
recurrent weights verbatim, warm-starts shared character embeddings and output projections,
and provides strict numerical verification prior to continued training.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import time
from typing import Any

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ORIG_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ENHANCED_DATA_DIR = PROJECT_ROOT / "data" / "processed_enhanced"
ENHANCED_RESULTS_DIR = PROJECT_ROOT / "results_enhanced"

ENHANCED_SEQUENCE_LENGTH = 160
EMBEDDING_DIM = 128
HIDDEN_UNITS = 128
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_BATCH_SIZE = 128

ORIGINAL_MODEL_PATHS: dict[str, Path] = {
    "LSTM": MODELS_DIR / "LSTM_best.keras",
    "GRU": MODELS_DIR / "GRU_best.keras",
}

ENHANCED_MODEL_PATHS: dict[str, Path] = {
    "LSTM": MODELS_DIR / "lstm_enhanced.keras",
    "GRU": MODELS_DIR / "gru_enhanced.keras",
}

ENHANCED_HISTORY_PATHS: dict[str, Path] = {
    "LSTM": MODELS_DIR / "lstm_enhanced_history.json",
    "GRU": MODELS_DIR / "gru_enhanced_history.json",
}

ENHANCED_CONFIG_PATH = MODELS_DIR / "enhanced_config.json"


def detect_hardware_info() -> dict[str, Any]:
    """Detect runtime CPU/GPU hardware and TensorFlow/Keras versions without fabrication."""
    gpus = tf.config.list_physical_devices("GPU")
    gpu_details: list[dict[str, Any]] = []
    for dev in gpus:
        info: dict[str, Any] = {"name": getattr(dev, "name", str(dev)), "device_type": "GPU"}
        try:
            details = tf.config.experimental.get_device_details(dev)
            if isinstance(details, dict):
                info.update({str(k): str(v) for k, v in details.items()})
        except Exception:
            pass
        gpu_details.append(info)

    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "keras_version": getattr(tf.keras, "__version__", "unknown"),
        "cpu_count": os.cpu_count(),
        "gpu_available": len(gpus) > 0,
        "gpu_count": len(gpus),
        "gpus": gpu_details,
        "accelerator_summary": (
            gpu_details[0].get("device_name", gpu_details[0]["name"]) if gpu_details else "CPU only"
        ),
    }


def _load_vocab(path: Path) -> dict[str, int]:
    """Load character-to-ID mapping with explicit integer indices."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {str(k): int(v) for k, v in raw.items()}


def _recurrent_layer_name(model_type: str) -> str:
    upper = model_type.strip().upper()
    if upper not in ("LSTM", "GRU"):
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'LSTM' or 'GRU'.")
    return "lstm" if upper == "LSTM" else "gru"


def build_enhanced_model(
    model_type: str,
    vocab_size: int,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    hidden_units: int = HIDDEN_UNITS,
) -> tf.keras.Model:
    """Construct Enhanced LSTM or GRU keeping baseline layer topology & naming."""
    upper = model_type.strip().upper()
    rnn_name = _recurrent_layer_name(upper)

    inputs = tf.keras.Input(shape=(sequence_length,), dtype="int32", name="input")
    x = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        name="embedding",
    )(inputs)

    if upper == "LSTM":
        x = tf.keras.layers.LSTM(hidden_units, return_sequences=True, name=rnn_name)(x)
        model_name = "LSTM_Enhanced_Model"
    else:
        x = tf.keras.layers.GRU(hidden_units, return_sequences=True, name=rnn_name)(x)
        model_name = "GRU_Enhanced_Model"

    outputs = tf.keras.layers.Dense(vocab_size, name="character_prediction")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=model_name)


def compile_enhanced_model(
    model: tf.keras.Model,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> tf.keras.Model:
    """Compile model with Adam and logits SparseCategoricalCrossentropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def transfer_pretrained_weights(
    baseline_model: tf.keras.Model,
    enhanced_model: tf.keras.Model,
    orig_char_to_id: dict[str, int],
    enh_char_to_id: dict[str, int],
    model_type: str,
    seed: int = 42,
) -> None:
    """Copy recurrent weights verbatim and warm-start shared vocab rows in Embedding & Dense."""
    rnn_name = _recurrent_layer_name(model_type)
    rng = np.random.default_rng(seed)

    # 1. Verbatim recurrent layer transfer (shape is invariant to vocab_size & sequence_length).
    orig_rnn_weights = baseline_model.get_layer(rnn_name).get_weights()
    enhanced_model.get_layer(rnn_name).set_weights([np.array(w, copy=True) for w in orig_rnn_weights])

    # 2. Embedding layer warm-start preserving learned vectors for every original character.
    orig_emb = baseline_model.get_layer("embedding").get_weights()[0]
    new_vocab_size, emb_dim = enhanced_model.get_layer("embedding").get_weights()[0].shape
    emb_mean = orig_emb.mean(axis=0, keepdims=True)
    emb_std = float(orig_emb.std()) * 0.1
    new_emb = (emb_mean + rng.normal(0.0, emb_std, size=(new_vocab_size, emb_dim))).astype(orig_emb.dtype)
    for ch, old_id in orig_char_to_id.items():
        if ch not in enh_char_to_id:
            raise ValueError(f"Original character {ch!r} missing from expanded vocabulary.")
        new_emb[enh_char_to_id[ch]] = orig_emb[old_id]
    enhanced_model.get_layer("embedding").set_weights([new_emb])

    # 3. Output Dense projection warm-start preserving learned logit hyperplanes & biases.
    orig_dense_w, orig_dense_b = baseline_model.get_layer("character_prediction").get_weights()
    hidden_dim, _ = orig_dense_w.shape
    new_dense_w = rng.normal(0.0, 0.02, size=(hidden_dim, new_vocab_size)).astype(orig_dense_w.dtype)
    # Bias newly added character logits slightly below original mean so early predictions stay clean.
    new_dense_b = np.full(
        (new_vocab_size,),
        fill_value=float(orig_dense_b.mean()) - 1.0,
        dtype=orig_dense_b.dtype,
    )
    for ch, old_id in orig_char_to_id.items():
        new_id = enh_char_to_id[ch]
        new_dense_w[:, new_id] = orig_dense_w[:, old_id]
        new_dense_b[new_id] = orig_dense_b[old_id]
    enhanced_model.get_layer("character_prediction").set_weights([new_dense_w, new_dense_b])


def verify_weight_transfer(
    model_type: str,
    baseline_model: tf.keras.Model,
    enhanced_model: tf.keras.Model,
    orig_char_to_id: dict[str, int],
    enh_char_to_id: dict[str, int],
    sample_prompt: str = "First Citizen:\nBefore we proceed any further, hear me speak.",
) -> dict[str, Any]:
    """Independently verify exact weight equality and pre-training logit compatibility."""
    rnn_name = _recurrent_layer_name(model_type)

    # Check IDs 0..64 preserved verbatim.
    preserved_ids = all(enh_char_to_id.get(ch) == idx for ch, idx in orig_char_to_id.items())
    if not preserved_ids:
        raise AssertionError("Original vocabulary IDs 0..64 were not preserved identically.")

    # Check recurrent weights verbatim equality.
    orig_rnn = baseline_model.get_layer(rnn_name).get_weights()
    enh_rnn = enhanced_model.get_layer(rnn_name).get_weights()
    if len(orig_rnn) != len(enh_rnn):
        raise AssertionError(f"Recurrent tensor count mismatch for {model_type}.")
    rnn_max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(orig_rnn, enh_rnn))
    rnn_exact = all(np.array_equal(a, b) for a, b in zip(orig_rnn, enh_rnn))

    # Check shared embedding rows verbatim equality.
    orig_emb = baseline_model.get_layer("embedding").get_weights()[0]
    enh_emb = enhanced_model.get_layer("embedding").get_weights()[0]
    emb_diffs = [
        float(np.max(np.abs(enh_emb[enh_char_to_id[ch]] - orig_emb[old_id])))
        for ch, old_id in orig_char_to_id.items()
    ]
    emb_max_diff = max(emb_diffs)
    emb_exact = all(
        np.array_equal(enh_emb[enh_char_to_id[ch]], orig_emb[old_id])
        for ch, old_id in orig_char_to_id.items()
    )

    # Check shared Dense columns & bias verbatim equality.
    orig_w, orig_b = baseline_model.get_layer("character_prediction").get_weights()
    enh_w, enh_b = enhanced_model.get_layer("character_prediction").get_weights()
    dense_w_exact = all(
        np.array_equal(enh_w[:, enh_char_to_id[ch]], orig_w[:, old_id])
        for ch, old_id in orig_char_to_id.items()
    )
    dense_b_exact = all(
        bool(enh_b[enh_char_to_id[ch]] == orig_b[old_id])
        for ch, old_id in orig_char_to_id.items()
    )
    dense_w_max_diff = max(
        float(np.max(np.abs(enh_w[:, enh_char_to_id[ch]] - orig_w[:, old_id])))
        for ch, old_id in orig_char_to_id.items()
    )
    dense_b_max_diff = max(
        float(abs(enh_b[enh_char_to_id[ch]] - orig_b[old_id]))
        for ch, old_id in orig_char_to_id.items()
    )

    # Check causal pre-training forward-pass logit equivalence on a 100-char original window.
    padded = (" " * max(0, 100 - len(sample_prompt)) + sample_prompt)[-100:]
    token_ids = np.array([[orig_char_to_id[ch] for ch in padded]], dtype=np.int32)
    orig_logits = baseline_model(token_ids, training=False).numpy()

    # Pass exact same 100-token tensor through enhanced layers cleanly (causal step-by-step).
    e_h = enhanced_model.get_layer("embedding")(token_ids, training=False)
    e_h = enhanced_model.get_layer(rnn_name)(e_h, training=False)
    enh_logits_full = enhanced_model.get_layer("character_prediction")(e_h, training=False).numpy()
    enh_logits_orig_slice = enh_logits_full[:, :, : len(orig_char_to_id)]
    logit_max_abs_diff = float(np.max(np.abs(orig_logits - enh_logits_orig_slice)))
    logits_close = bool(np.allclose(orig_logits, enh_logits_orig_slice, rtol=1e-5, atol=1e-5))

    # Verify full-length (1, 160) forward pass on enhanced InputLayer produces finite logits.
    enh_seq_len = int(enhanced_model.input_shape[1])
    padded_enh = (" " * max(0, enh_seq_len - len(sample_prompt)) + sample_prompt)[-enh_seq_len:]
    enh_ids_160 = np.array([[enh_char_to_id[ch] for ch in padded_enh]], dtype=np.int32)
    out_160 = enhanced_model(enh_ids_160, training=False).numpy()
    finite_160 = bool(np.all(np.isfinite(out_160)))

    return {
        "model_type": model_type.upper(),
        "baseline_params": int(baseline_model.count_params()),
        "enhanced_params": int(enhanced_model.count_params()),
        "baseline_input_shape": list(baseline_model.input_shape),
        "enhanced_input_shape": list(enhanced_model.input_shape),
        "baseline_output_shape": list(baseline_model.output_shape),
        "enhanced_output_shape": list(enhanced_model.output_shape),
        "preserved_ids_0_to_64": preserved_ids,
        "recurrent_weights_identical": rnn_exact,
        "recurrent_max_abs_diff": rnn_max_diff,
        "embedding_shared_rows_identical": emb_exact,
        "embedding_shared_max_abs_diff": emb_max_diff,
        "dense_shared_cols_identical": dense_w_exact,
        "dense_shared_bias_identical": dense_b_exact,
        "dense_shared_w_max_abs_diff": dense_w_max_diff,
        "dense_shared_b_max_abs_diff": dense_b_max_diff,
        "pretrain_logit_slice_allclose": logits_close,
        "pretrain_logit_slice_max_abs_diff": logit_max_abs_diff,
        "enhanced_160_forward_shape": list(out_160.shape),
        "enhanced_160_logits_finite": finite_160,
    }


def prepare_and_verify_enhanced_models(
    *,
    orig_vocab_path: Path = ORIG_DATA_DIR / "char_to_id.json",
    enh_vocab_path: Path = ENHANCED_DATA_DIR / "char_to_id.json",
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> dict[str, Any]:
    """Instantiate both enhanced models, transfer weights, and verify integrity (no training)."""
    orig_c2i = _load_vocab(orig_vocab_path)
    enh_c2i = _load_vocab(enh_vocab_path)
    enh_vocab_size = len(enh_c2i)

    reports: dict[str, Any] = {
        "original_vocab_size": len(orig_c2i),
        "enhanced_vocab_size": enh_vocab_size,
        "enhanced_sequence_length": sequence_length,
        "models": {},
    }

    for model_type, base_path in ORIGINAL_MODEL_PATHS.items():
        base_model = tf.keras.models.load_model(base_path, compile=False)
        enh_model = build_enhanced_model(
            model_type=model_type,
            vocab_size=enh_vocab_size,
            sequence_length=sequence_length,
        )
        transfer_pretrained_weights(
            baseline_model=base_model,
            enhanced_model=enh_model,
            orig_char_to_id=orig_c2i,
            enh_char_to_id=enh_c2i,
            model_type=model_type,
        )
        reports["models"][model_type] = verify_weight_transfer(
            model_type=model_type,
            baseline_model=base_model,
            enhanced_model=enh_model,
            orig_char_to_id=orig_c2i,
            enh_char_to_id=enh_c2i,
        )

    return reports


def load_memmap_datasets(
    data_dir: Path = ENHANCED_DATA_DIR,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load split arrays in read-only memory-mapped mode for minimal RAM footprint."""
    return {
        split: (
            np.load(data_dir / f"X_{split}.npy", mmap_mode="r"),
            np.load(data_dir / f"y_{split}.npy", mmap_mode="r"),
        )
        for split in ("train", "val", "test")
    }


def make_tf_dataset(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = False,
    seed: int = 42,
    max_samples: int | None = None,
) -> tf.data.Dataset:
    """Create bounded-RAM tf.data.Dataset streaming directly from memmapped arrays."""
    total = int(len(x_arr)) if max_samples is None else min(int(max_samples), int(len(x_arr)))
    seq_len = int(x_arr.shape[1])

    gen_calls = [0]

    def _batch_gen() -> Any:
        call_seed = seed + gen_calls[0]
        gen_calls[0] += 1
        indices = np.arange(total, dtype=np.int64)
        if shuffle:
            np.random.default_rng(call_seed).shuffle(indices)
        for start in range(0, total, batch_size):
            batch_idx = indices[start : start + batch_size]
            yield np.asarray(x_arr[batch_idx], dtype=np.int32), np.asarray(y_arr[batch_idx], dtype=np.int32)

    sig = (
        tf.TensorSpec(shape=(None, seq_len), dtype=tf.int32),
        tf.TensorSpec(shape=(None, seq_len), dtype=tf.int32),
    )
    return tf.data.Dataset.from_generator(_batch_gen, output_signature=sig).prefetch(tf.data.AUTOTUNE)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temporary file to prevent corruption on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp_path, path)


def _sync_files_to_backup(paths: list[Path], backup_dir: Path | None) -> None:
    """Mirror latest checkpoints/states into optional backup directory (e.g., Google Drive)."""
    if backup_dir is None:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    for src in paths:
        if src.is_file():
            shutil.copy2(src, backup_dir / src.name)


def _close_memmap_splits(splits: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Release memory-mapped array handles cleanly (important on Windows temp directories)."""
    for x_arr, y_arr in splits.values():
        for arr in (x_arr, y_arr):
            mmap_obj = getattr(arr, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()


class _EpochRecoveryCallback(tf.keras.callbacks.Callback):
    """Per-epoch recovery callback saving latest optimizer state and global-best model."""

    def __init__(
        self,
        *,
        out_model_path: Path,
        out_history_path: Path,
        resume_model_path: Path,
        resume_state_path: Path,
        state: dict[str, Any],
        phase: str,
        drive_backup_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.out_model_path = out_model_path
        self.out_history_path = out_history_path
        self.resume_model_path = resume_model_path
        self.resume_state_path = resume_state_path
        self.state = state
        self.phase = phase
        self.drive_backup_dir = drive_backup_dir
        self._epoch_t0 = time.perf_counter()

    def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        self._epoch_t0 = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs = logs or {}
        hist = self.state["history"]
        for metric_key in ("loss", "accuracy", "val_loss", "val_accuracy"):
            if metric_key in logs:
                hist[metric_key].append(float(logs[metric_key]))

        lr_val: float | None = None
        if getattr(self.model, "optimizer", None) is not None:
            try:
                lr_attr = self.model.optimizer.learning_rate
                lr_val = float(lr_attr.numpy() if hasattr(lr_attr, "numpy") else lr_attr)
            except Exception:
                lr_val = None
        if lr_val is not None:
            hist.setdefault("lr", []).append(lr_val)

        self.state["completed_epochs"] = int(epoch) + 1
        self.state["phase"] = self.phase
        self.state["training_time_seconds"] = round(
            float(self.state.get("training_time_seconds", 0.0)) + (time.perf_counter() - self._epoch_t0),
            2,
        )
        self.state["epochs_completed"] = len(hist["loss"])

        val_loss = float(logs["val_loss"]) if "val_loss" in logs else float(logs.get("loss", float("inf")))
        prev_best = self.state.get("best_val_loss")
        if prev_best is None or val_loss < float(prev_best):
            self.state["best_val_loss"] = val_loss
            self.state["best_epoch"] = self.state["completed_epochs"]
            self.out_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.out_model_path)

        self.resume_model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(self.resume_model_path)
        _atomic_write_json(self.resume_state_path, self.state)
        _atomic_write_json(self.out_history_path, self.state)
        _sync_files_to_backup(
            [self.out_model_path, self.out_history_path, self.resume_model_path, self.resume_state_path],
            self.drive_backup_dir,
        )


def verify_reloaded_checkpoint(
    model_path: Path,
    vocab_size: int,
    sequence_length: int,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    sample_prompt: str = "USER: Hello, how are you?\nASSISTANT:",
    sample_gen_chars: int = 40,
) -> dict[str, Any]:
    """Reload saved checkpoint cleanly and verify shapes, finite logits, and short sampling."""
    reloaded = tf.keras.models.load_model(model_path, compile=False)
    if tuple(reloaded.input_shape) != (None, sequence_length):
        raise AssertionError(
            f"Reloaded {model_path.name} expected input_shape (None, {sequence_length}), got {reloaded.input_shape}"
        )
    if tuple(reloaded.output_shape) != (None, sequence_length, vocab_size):
        raise AssertionError(
            f"Reloaded {model_path.name} expected output_shape (None, {sequence_length}, {vocab_size}), got {reloaded.output_shape}"
        )

    padded = (" " * max(0, sequence_length - len(sample_prompt)) + sample_prompt)[-sequence_length:]
    window = [char_to_id[ch] for ch in padded]
    logits = reloaded(np.array([window], dtype=np.int32), training=False).numpy()
    if not np.all(np.isfinite(logits)):
        raise AssertionError(f"Non-finite logits returned by reloaded checkpoint {model_path.name}.")

    generated_chars: list[str] = []
    cur_window = list(window)
    for _ in range(sample_gen_chars):
        step_logits = reloaded(np.array([cur_window], dtype=np.int32), training=False)[0, -1, :].numpy()
        next_id = int(tf.random.categorical(tf.expand_dims(step_logits / 0.8, 0), num_samples=1)[0, 0].numpy())
        generated_chars.append(id_to_char[next_id])
        cur_window = cur_window[1:] + [next_id]

    return {
        "model_path": str(model_path),
        "input_shape": list(reloaded.input_shape),
        "output_shape": list(reloaded.output_shape),
        "total_parameters": int(reloaded.count_params()),
        "logits_finite": True,
        "sample_prompt": sample_prompt,
        "sample_continuation": "".join(generated_chars),
    }


def plot_training_histories(
    history_files: dict[str, Path],
    output_path: Path = ENHANCED_RESULTS_DIR / "enhanced_training_curves.png",
) -> Path:
    """Plot actual training & validation loss and accuracy curves for enhanced LSTM & GRU."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"LSTM": "#0B57D0", "GRU": "#0F766E"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for model_name, h_path in history_files.items():
        if not h_path.is_file():
            continue
        with open(h_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        hist = payload.get("history", {})
        epochs = list(range(1, len(hist.get("loss", [])) + 1))
        if not epochs:
            continue
        c = colors.get(model_name, "#1F1F1F")
        axes[0].plot(epochs, hist["loss"], color=c, linestyle="-", label=f"{model_name} Train")
        if "val_loss" in hist and hist["val_loss"]:
            axes[0].plot(epochs, hist["val_loss"], color=c, linestyle="--", marker="o", markersize=3, label=f"{model_name} Val")
        if "accuracy" in hist and hist["accuracy"]:
            axes[1].plot(epochs, hist["accuracy"], color=c, linestyle="-", label=f"{model_name} Train")
        if "val_accuracy" in hist and hist["val_accuracy"]:
            axes[1].plot(epochs, hist["val_accuracy"], color=c, linestyle="--", marker="o", markersize=3, label=f"{model_name} Val")

    axes[0].set_title("Continued Training Loss (LSTM vs GRU)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Cross-Entropy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].set_title("Continued Training Accuracy (LSTM vs GRU)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def train_enhanced_model(
    model_type: str,
    *,
    data_dir: Path = ENHANCED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    checkpoint_dir: Path | None = None,
    drive_backup_dir: Path | None = None,
    epochs: int = 12,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    freeze_recurrent_epochs: int = 1,
    steps_per_epoch: int | None = None,
    validation_steps: int | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    resume_from_checkpoint: bool = True,
    seed: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run continued training with checkpoint recovery, keeping original checkpoints untouched."""
    upper = model_type.strip().upper()
    rnn_name = _recurrent_layer_name(upper)
    hardware = detect_hardware_info()

    orig_c2i = _load_vocab(ORIG_DATA_DIR / "char_to_id.json")
    enh_c2i = _load_vocab(data_dir / "char_to_id.json")
    with open(data_dir / "id_to_char.json", "r", encoding="utf-8") as fh:
        enh_i2c = {int(k): str(v) for k, v in json.load(fh).items()}

    out_model_path = models_dir / f"{upper.lower()}_enhanced.keras"
    out_history_path = models_dir / f"{upper.lower()}_enhanced_history.json"
    ckpt_dir = checkpoint_dir or (models_dir / "checkpoints")
    resume_model_path = ckpt_dir / f"{upper.lower()}_resume.keras"
    resume_state_path = ckpt_dir / f"{upper.lower()}_resume_state.json"

    splits = load_memmap_datasets(data_dir)
    try:
        seq_len = int(splits["train"][0].shape[1])
        train_ds = make_tf_dataset(
            *splits["train"], batch_size=batch_size, shuffle=True, seed=seed, max_samples=max_train_samples
        )
        val_ds = make_tf_dataset(
            *splits["val"], batch_size=batch_size, shuffle=False, max_samples=max_val_samples
        )

        # Optionally recover prior progress from resume checkpoint or Google Drive backup.
        if resume_from_checkpoint and not resume_state_path.is_file() and drive_backup_dir is not None:
            for fname in (resume_state_path.name, resume_model_path.name, out_model_path.name, out_history_path.name):
                src = drive_backup_dir / fname
                if src.is_file():
                    dst = (ckpt_dir if "resume" in fname else models_dir) / fname
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

        if resume_from_checkpoint and resume_model_path.is_file() and resume_state_path.is_file():
            with open(resume_state_path, "r", encoding="utf-8") as fh:
                state = json.load(fh)
            resumed_completed = int(state.get("completed_epochs", 0))
            if state.get("early_stopped") or resumed_completed >= epochs:
                reloaded_check = verify_reloaded_checkpoint(
                    out_model_path if out_model_path.is_file() else resume_model_path,
                    vocab_size=len(enh_c2i),
                    sequence_length=seq_len,
                    char_to_id=enh_c2i,
                    id_to_char=enh_i2c,
                )
                state["finished"] = True
                state["resumed_from_checkpoint"] = True
                state["reload_verification"] = reloaded_check
                return state

            enh_model = tf.keras.models.load_model(resume_model_path, compile=True)
            transfer_check = state.get("transfer_verification", {})
            state["finished"] = False
            state["target_epochs"] = int(epochs)
            state["resumed_from_checkpoint"] = True
            state["hardware"] = hardware
        else:
            base_model = tf.keras.models.load_model(ORIGINAL_MODEL_PATHS[upper], compile=False)
            enh_model = build_enhanced_model(upper, vocab_size=len(enh_c2i), sequence_length=seq_len)
            transfer_pretrained_weights(
                baseline_model=base_model,
                enhanced_model=enh_model,
                orig_char_to_id=orig_c2i,
                enh_char_to_id=enh_c2i,
                model_type=upper,
                seed=seed,
            )
            transfer_check = verify_weight_transfer(
                model_type=upper,
                baseline_model=base_model,
                enhanced_model=enh_model,
                orig_char_to_id=orig_c2i,
                enh_char_to_id=enh_c2i,
            )
            state = {
                "model_type": upper,
                "finished": False,
                "early_stopped": False,
                "resumed_from_checkpoint": False,
                "completed_epochs": 0,
                "epochs_completed": 0,
                "target_epochs": int(epochs),
                "best_epoch": None,
                "best_val_loss": None,
                "training_time_seconds": 0.0,
                "phase": "warmup" if freeze_recurrent_epochs > 0 else "main",
                "hyperparameters": {
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "learning_rate": float(learning_rate),
                    "freeze_recurrent_epochs": int(freeze_recurrent_epochs),
                    "sequence_length": seq_len,
                    "vocab_size": len(enh_c2i),
                    "seed": int(seed),
                    "steps_per_epoch": steps_per_epoch,
                    "validation_steps": validation_steps,
                    "max_train_samples": max_train_samples,
                    "max_val_samples": max_val_samples,
                },
                "hardware": hardware,
                "history": {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "lr": []},
                "transfer_verification": transfer_check,
            }

        fit_kwargs: dict[str, Any] = {}
        if steps_per_epoch is not None:
            fit_kwargs["steps_per_epoch"] = int(steps_per_epoch)
        if validation_steps is not None:
            fit_kwargs["validation_steps"] = int(validation_steps)

        # Phase A: optional head/embedding warm-up while keeping pretrained recurrent dynamics frozen.
        cur_epoch = int(state["completed_epochs"])
        if freeze_recurrent_epochs > 0 and cur_epoch < freeze_recurrent_epochs:
            enh_model.get_layer(rnn_name).trainable = False
            compile_enhanced_model(enh_model, learning_rate=learning_rate * 2.0)
            warmup_callbacks: list[tf.keras.callbacks.Callback] = []
            if save_artifacts:
                warmup_callbacks.append(
                    _EpochRecoveryCallback(
                        out_model_path=out_model_path,
                        out_history_path=out_history_path,
                        resume_model_path=resume_model_path,
                        resume_state_path=resume_state_path,
                        state=state,
                        phase="warmup",
                        drive_backup_dir=drive_backup_dir,
                    )
                )
            enh_model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=freeze_recurrent_epochs,
                initial_epoch=cur_epoch,
                shuffle=False,
                callbacks=warmup_callbacks,
                verbose=1,
                **fit_kwargs,
            )
            cur_epoch = int(state["completed_epochs"]) if save_artifacts else freeze_recurrent_epochs

        # Phase B: end-to-end continued training with EarlyStopping & ReduceLROnPlateau.
        if cur_epoch < epochs:
            was_warmup = (not state.get("resumed_from_checkpoint")) or (state.get("phase") == "warmup") or (not save_artifacts)
            enh_model.get_layer(rnn_name).trainable = True
            if was_warmup:
                compile_enhanced_model(enh_model, learning_rate=learning_rate)

            early_stop = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
            reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
            )
            main_callbacks: list[tf.keras.callbacks.Callback] = [reduce_lr]
            if save_artifacts:
                main_callbacks.append(
                    _EpochRecoveryCallback(
                        out_model_path=out_model_path,
                        out_history_path=out_history_path,
                        resume_model_path=resume_model_path,
                        resume_state_path=resume_state_path,
                        state=state,
                        phase="main",
                        drive_backup_dir=drive_backup_dir,
                    )
                )
            main_callbacks.append(early_stop)

            enh_model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                initial_epoch=cur_epoch,
                shuffle=False,
                callbacks=main_callbacks,
                verbose=1,
                **fit_kwargs,
            )
            state["early_stopped"] = bool(early_stop.stopped_epoch > 0)

        state["finished"] = True
        if save_artifacts:
            if not out_model_path.is_file():
                out_model_path.parent.mkdir(parents=True, exist_ok=True)
                enh_model.save(out_model_path)
            reload_check = verify_reloaded_checkpoint(
                out_model_path,
                vocab_size=len(enh_c2i),
                sequence_length=seq_len,
                char_to_id=enh_c2i,
                id_to_char=enh_i2c,
            )
            state["reload_verification"] = reload_check
            _atomic_write_json(resume_state_path, state)
            _atomic_write_json(out_history_path, state)
            _sync_files_to_backup(
                [out_model_path, out_history_path, resume_model_path, resume_state_path],
                drive_backup_dir,
            )
        return state
    finally:
        _close_memmap_splits(splits)


if __name__ == "__main__":
    print(json.dumps(prepare_and_verify_enhanced_models(), indent=2))
