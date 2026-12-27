# Model Documentation — LSTM and GRU

This document describes the exact neural network architectures, training configuration, saved checkpoints, and inference workflow implemented in [`src/model_factory.py`](../src/model_factory.py), [`src/train_models.py`](../src/train_models.py), [`src/generation.py`](../src/generation.py), and [`app/ui_helpers.py`](../app/ui_helpers.py).

---

## 1. Task Formulation

Both models solve **sequence-to-sequence character-level next-character prediction**. Given an integer sequence of `100` character IDs `[c_t, c_{t+1}, ..., c_{t+99}]`, the network outputs raw unnormalized logits of shape `(100, 65)` predicting `[c_{t+1}, ..., c_{t+100}]` at each timestep. During generation, logits from the final timestep (`predictions[0, -1, :]`) are scaled by temperature and sampled stochastically.

---

## 2. Model Architectures (`src/model_factory.py`)

Both architectures share the exact same vocabulary (`65`), sequence length (`100`), embedding dimension (`128`), recurrent hidden width (`128`), and output projection (`65`):

### A. LSTM Model (`LSTM_Model`)

| Layer Name | Keras Layer | Input Shape | Output Shape | Parameters |
|---|---|---|---|---:|
| `input` | `layers.Input(shape=(100,), dtype=tf.int32)` | `(None, 100)` | `(None, 100)` | `0` |
| `embedding` | `layers.Embedding(input_dim=65, output_dim=128)` | `(None, 100)` | `(None, 100, 128)` | `8,320` |
| `lstm` | `layers.LSTM(128, return_sequences=True)` | `(None, 100, 128)` | `(None, 100, 128)` | `131,584` |
| `character_prediction` | `layers.Dense(65)` (linear logits) | `(None, 100, 128)` | `(None, 100, 65)` | `8,385` |
| **Total** | | | | **`148,289` (`579.25 KB` FP32)** |

### B. GRU Model (`GRU_Model`)

| Layer Name | Keras Layer | Input Shape | Output Shape | Parameters |
|---|---|---|---|---:|
| `input` | `layers.Input(shape=(100,), dtype=tf.int32)` | `(None, 100)` | `(None, 100)` | `0` |
| `embedding` | `layers.Embedding(input_dim=65, output_dim=128)` | `(None, 100)` | `(None, 100, 128)` | `8,320` |
| `gru` | `layers.GRU(128, return_sequences=True)` | `(None, 100, 128)` | `(None, 100, 128)` | `99,072` |
| `character_prediction` | `layers.Dense(65)` (linear logits) | `(None, 100, 128)` | `(None, 100, 65)` | `8,385` |
| **Total** | | | | **`115,777` (`452.25 KB` FP32)** |

- **Architectural difference:** Replacing the 4-gate `LSTM(128)` cell (`131,584` params) with the 3-gate `GRU(128)` cell (`99,072` params) saves `32,512` recurrent parameters (`21.92%` overall parameter reduction) while keeping I/O tensors identical.
- **No softmax layer inside the model:** Both models emit raw logits so training uses numerically stable `from_logits=True` loss and inference divides logits directly by `temperature` before categorical sampling.

---

## 3. Training Configuration (`src/train_models.py`)

| Setting | Configured Value | Notes |
|---|---|---|
| **Optimizer** | `Adam(learning_rate=0.001)` | `LEARNING_RATE = 0.001` |
| **Loss Function** | `SparseCategoricalCrossentropy(from_logits=True)` | Integer target IDs (`int32`) |
| **Metric** | `SparseCategoricalAccuracy(name="accuracy")` | Per-timestep character accuracy |
| **Max Epochs** | `20` | Stopped early via `EarlyStopping` |
| **Batch Size** | `128` | Streamed from memmap `.npy` via `tf.data.Dataset.from_generator` |
| **ModelCheckpoint** | `monitor="val_loss", save_best_only=True` | Saves `{model}_best.keras` |
| **EarlyStopping** | `monitor="val_loss", patience=3, restore_best_weights=True` | Restored best weights before saving `{model}_final.keras` |
| **ReduceLROnPlateau** | `monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5` | Halved LR on final epoch of each run |

### Training Execution Summary (from `models/*_history.json`)

- **LSTM (`LSTM_history.json`):** Completed `5` epochs (best validation loss `1.5376` at **Epoch 2**, LR reduced from `0.001` to `0.0005` on Epoch 5).
- **GRU (`GRU_history.json`):** Completed `4` epochs (best validation loss `1.5455` at **Epoch 1**, LR reduced from `0.001` to `0.0005` on Epoch 4).
- **Note on Training Duration:** Wall-clock training time was not logged by `src/train_models.py` or `models/*_history.json` and is accurately reported across results and the UI as **`Unavailable`**.

---

## 4. Saved Model Artifacts (`models/`)

| Artifact | Size on Disk | Purpose & Verification |
|---|---|---|
| `models/LSTM_best.keras` | `1,810,184 bytes` (`1.726 MB`) | Best validation-loss LSTM checkpoint (**used for evaluation & UI inference**) |
| `models/LSTM_final.keras` | `1,810,184 bytes` (`1.726 MB`) | End-of-training checkpoint with restored best weights (`6` tensors, `max_abs_diff = 0.0` vs `LSTM_best`) |
| `models/LSTM_history.json` | `873 bytes` | Recorded 5-epoch training/validation loss, accuracy, and LR |
| `models/GRU_best.keras` | `1,420,032 bytes` (`1.354 MB`) | Best validation-loss GRU checkpoint (**used for evaluation & UI inference**) |
| `models/GRU_final.keras` | `1,420,032 bytes` (`1.354 MB`) | End-of-training checkpoint with restored best weights (`6` tensors, `max_abs_diff = 0.0` vs `GRU_best`) |
| `models/GRU_history.json` | `726 bytes` | Recorded 4-epoch training/validation loss, accuracy, and LR |

---

## 5. Inference & Optimization Workflow (`src/generation.py`, `app/ui_helpers.py`)

1. **Prompt Normalization & Encoding:** Normalize `\r\n` to `\n`, validate all characters against `char_to_id.json`, slice trailing `100` characters if longer, or left-pad with `' '` (`ID = 1`) if shorter.
2. **Compiled Single-Step Prediction:** `get_compiled_step_fn(model)` wraps `model(window, training=False)[:, -1, :]` in `@tf.function(input_signature=[tf.TensorSpec(shape=(1, 100), dtype=tf.int32)], reduce_retracing=True)` and caches it per model in a `WeakKeyDictionary`. Warmup runs once at model load.
3. **Temperature Sampling:** Scale logits via `logits / temperature`, sample 1 token ID with `tf.random.categorical`, decode via `id_to_char`, and append to the sliding `input_ids[-100:]` window.
4. **Reproducibility:** When `use_seed=True`, `tf.random.set_seed(random_seed)` precedes generation. Because LSTM and GRU have different learned logit distributions over the 65-character vocabulary, identical seeds produce repeatable outputs *per model* rather than identical text *across* architectures.
5. **Fallback Safety:** `generate_text_with_fallback()` automatically delegates to baseline `src.generation.generate_text` on any TensorFlow tracing error while still propagating input validation `ValueError` exceptions directly.
