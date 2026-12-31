"""Continued training / domain adaptation module for Enhanced LSTM and GRU models.

Preserves original checkpoints (`models/LSTM_best.keras`, `models/GRU_best.keras`) intact,
rebuilds models for the expanded vocabulary and 160-character context length, transfers
recurrent weights verbatim, warm-starts shared character embeddings and output projections,
and provides strict numerical verification prior to continued training.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ORIG_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ENHANCED_DATA_DIR = PROJECT_ROOT / "data" / "processed_enhanced"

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

    def _batch_gen() -> Any:
        indices = np.arange(total, dtype=np.int64)
        if shuffle:
            np.random.default_rng(seed).shuffle(indices)
        for start in range(0, total, batch_size):
            batch_idx = indices[start : start + batch_size]
            yield np.asarray(x_arr[batch_idx], dtype=np.int32), np.asarray(y_arr[batch_idx], dtype=np.int32)

    sig = (
        tf.TensorSpec(shape=(None, seq_len), dtype=tf.int32),
        tf.TensorSpec(shape=(None, seq_len), dtype=tf.int32),
    )
    return tf.data.Dataset.from_generator(_batch_gen, output_signature=sig).prefetch(tf.data.AUTOTUNE)


def train_enhanced_model(
    model_type: str,
    *,
    data_dir: Path = ENHANCED_DATA_DIR,
    epochs: int = 12,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    freeze_recurrent_epochs: int = 0,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    seed: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run continued training on prepared enhanced memmaps, saving artifacts separately."""
    upper = model_type.strip().upper()
    rnn_name = _recurrent_layer_name(upper)

    orig_c2i = _load_vocab(ORIG_DATA_DIR / "char_to_id.json")
    enh_c2i = _load_vocab(data_dir / "char_to_id.json")

    splits = load_memmap_datasets(data_dir)
    seq_len = int(splits["train"][0].shape[1])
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

    train_ds = make_tf_dataset(*splits["train"], batch_size=batch_size, shuffle=True, seed=seed, max_samples=max_train_samples)
    val_ds = make_tf_dataset(*splits["val"], batch_size=batch_size, shuffle=False, max_samples=max_val_samples)

    combined_history: dict[str, list[float]] = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    t0 = time.perf_counter()

    if freeze_recurrent_epochs > 0:
        enh_model.get_layer(rnn_name).trainable = False
        compile_enhanced_model(enh_model, learning_rate=learning_rate * 2.0)
        warmup_hist = enh_model.fit(train_ds, validation_data=val_ds, epochs=freeze_recurrent_epochs, verbose=1)
        for k in combined_history:
            combined_history[k].extend([float(v) for v in warmup_hist.history.get(k, [])])
        enh_model.get_layer(rnn_name).trainable = True

    remaining_epochs = max(1, epochs - freeze_recurrent_epochs)
    compile_enhanced_model(enh_model, learning_rate=learning_rate)

    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]
    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        callbacks.insert(
            0,
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(ENHANCED_MODEL_PATHS[upper]),
                monitor="val_loss",
                save_best_only=True,
            ),
        )

    main_hist = enh_model.fit(train_ds, validation_data=val_ds, epochs=remaining_epochs, callbacks=callbacks, verbose=1)
    for k in combined_history:
        combined_history[k].extend([float(v) for v in main_hist.history.get(k, [])])

    elapsed_sec = time.perf_counter() - t0
    if save_artifacts:
        if not ENHANCED_MODEL_PATHS[upper].exists():
            enh_model.save(ENHANCED_MODEL_PATHS[upper])
        payload = {
            "model_type": upper,
            "epochs_completed": len(combined_history["loss"]),
            "training_time_seconds": round(elapsed_sec, 2),
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "sequence_length": seq_len,
            "vocab_size": len(enh_c2i),
            "history": combined_history,
            "transfer_verification": transfer_check,
        }
        with open(ENHANCED_HISTORY_PATHS[upper], "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    return {
        "model_type": upper,
        "elapsed_seconds": round(elapsed_sec, 2),
        "history": combined_history,
        "transfer_verification": transfer_check,
    }


if __name__ == "__main__":
    print(json.dumps(prepare_and_verify_enhanced_models(), indent=2))
