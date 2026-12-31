# Model Training and Continued Fine-Tuning Guide

This technical reference details how **LSTM 1.0**, **GRU 1.0**, **LSTM 2.0**, and **GRU 2.0** were architected, trained, expanded via compatible weight transfer, and preserved as independent checkpoints. Every hyperparameter, tensor diff, and epoch log below comes verbatim from [`src/model_factory.py`](../src/model_factory.py), [`src/train_models.py`](../src/train_models.py), [`src/continued_training.py`](../src/continued_training.py), and [`models/`](../models/).

---

## 1. Version 1.0 vs Version 2.0 Architecture Comparison

All four checkpoints share an identical embedding width (`128`), single-layer recurrent width (`128`), and unnormalized logit `Dense` output head (`from_logits=True`), differing strictly in vocabulary dimensionality and training context horizon:

| Layer / Property | LSTM 1.0 (`LSTM_best.keras`) | GRU 1.0 (`GRU_best.keras`) | LSTM 2.0 (`lstm_enhanced.keras`) | GRU 2.0 (`gru_enhanced.keras`) |
|---|---|---|---|---|
| **Input Layer (`input`)** | `(None, 100)`, `int32` | `(None, 100)`, `int32` | `(None, 160)`, `int32` | `(None, 160)`, `int32` |
| **Embedding Layer (`embedding`)** | `65 -> 128` (`8,320` params) | `65 -> 128` (`8,320` params) | `96 -> 128` (`12,288` params) | `96 -> 128` (`12,288` params) |
| **Recurrent Cell** | `LSTM(128, return_sequences=True)` (`131,584`) | `GRU(128, return_sequences=True)` (`99,072`) | `LSTM(128, return_sequences=True)` (`131,584`) | `GRU(128, return_sequences=True)` (`99,072`) |
| **Output Layer (`character_prediction`)** | `Dense(65)` (`8,385` params) | `Dense(65)` (`8,385` params) | `Dense(96)` (`12,384` params) | `Dense(96)` (`12,384` params) |
| **Total Trainable Parameters** | **`148,289`** | **`115,777`** | **`156,256`** | **`123,744`** |
| **Disk Size (`.keras`)** | `1.7263 MB` (`1,810,184 B`) | `1.3542 MB` (`1,420,032 B`) | `1.8175 MB` (`1,905,799 B`) | `1.4454 MB` (`1,515,645 B`) |

---

## 2. Version 1.0 Training Configuration (`src/train_models.py`)

- **Corpus:** `data/processed/` (`sarnab/Shakespeare_Corpus`, `886,436` train / `110,717` val / `110,717` test sequences of length `100`, `stride=1`).
- **Optimization:** `Adam(learning_rate=0.001)`, `SparseCategoricalCrossentropy(from_logits=True)`, `SparseCategoricalAccuracy(name="accuracy")`, `batch_size=128`, `seed=42`.
- **Callbacks:** `ModelCheckpoint(monitor="val_loss", save_best_only=True)`, `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`, `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)`.

### Version 1.0 Epoch Summary (`LSTM_history.json` & `GRU_history.json`)

| Model | Epochs Run | Best Epoch | Train Loss (Best Ep) | Best Val Loss | Best Val Acc | LR Schedule | Training Duration |
|---|---:|---:|---:|---:|---:|---|---|
| **LSTM 1.0** | `5` | `2` | `1.3578` | `1.5376` | `0.5519` | `0.001` (ep 1–4) → `0.0005` (ep 5) | `Unavailable` *(not recorded)* |
| **GRU 1.0** | `4` | `1` | `1.4924` | `1.5455` | `0.5483` | `0.001` (ep 1–3) → `0.0005` (ep 4) | `Unavailable` *(not recorded)* |

> **Checkpoint Equivalence:** Because `EarlyStopping(..., restore_best_weights=True)` restores optimal validation weights before `model.save(...)`, `models/LSTM_final.keras` and `models/GRU_final.keras` match `LSTM_best.keras` and `GRU_best.keras` with `max_abs_diff = 0.0` across all `6` weight tensors.

---

## 3. Version 2.0 Vocabulary Expansion & Weight Transfer (`src/continued_training.py`)

Rather than training a brand-new architecture from random initialization (or claiming Transformer-specific LoRA adapters), **Version 2.0** expands the recurrent network from `65` → `96` classes while strictly preserving pretrained representations:

1. **Exact Index Preservation (`0..64`):** [`data/processed_enhanced/char_to_id.json`](../data/processed_enhanced/char_to_id.json) keeps all `65` Shakespeare tokens at their original indices `0..64` and appends `31` ASCII tokens at indices `65..95`.
2. **Recurrent Layer Verbatim Copy:** `LSTM(128)` (`131,584` params) and `GRU(128)` (`99,072` params) weights depend solely on `(128, 128)` dimensionality and are copied unchanged into Version `2.0` (`recurrent_max_abs_diff = 0.0`).
3. **Embedding & Output Head Warm-Start:** Rows `0..64` of `Embedding(96, 128)` and columns/biases `0..64` of `Dense(96)` copy pretrained `1.0` parameters verbatim (`max_abs_diff = 0.0`). Newly added slots (`65..95`) receive small seeded normal initialization (`rng(seed=42)`); new output biases start `1.0` below the original bias mean so pre-adaptation Shakespeare predictions remain intact.
4. **Verified Pre-Training Causal Equivalence (`verify_weight_transfer`):** Passing any `100`-character Shakespeare prompt through Version `2.0`'s embedding → recurrent → dense slice `[:, :, :65]` matches Version `1.0` logits with `pretrain_logit_slice_max_abs_diff = 0.0` prior to gradient updates (persisted inside both enhanced history JSONs).

---

## 4. Version 2.0 Continued Training on Google Colab T4 GPU (`notebooks/06_enhanced_continued_training.ipynb`)

- **Dataset (`data/processed_enhanced/`):** `823,479` train (`stride=2`), `206,240` val (`stride=1`), `200,285` test (`stride=1`) at `sequence_length=160` across OpenAssistant (`35.78%` chars), WikiText-2 + TinyStories (`42.78%`), and Shakespeare (`21.44%`).
- **Two-Phase Schedule (`batch_size=128`, `seed=42`):**
  - **Phase A — Head & Embedding Warmup (`Epoch 1`):** Recurrent layer frozen (`trainable = False`), `Adam(lr=6e-4)` adapts newly added token vectors (`65..95`) cleanly without destabilizing transferred recurrent gates.
  - **Phase B — Full Network Adaptation (`Epochs 2..12`):** Recurrent layer unfrozen (`trainable = True`), `Adam(lr=3e-4)` with `EarlyStopping(patience=3, restore_best_weights=True)` and `ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5)`.

### Version 2.0 Training Summary (`lstm_enhanced_history.json` & `gru_enhanced_history.json`)

| Model | Accelerator | Epochs Run | Early Stopped | Best Epoch | Train Loss (Best) | Best Val Loss | Best Val Acc | Wall-Clock Time |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **LSTM 2.0** | NVIDIA Tesla T4 (`TF 2.22.0`) | `12` | No | `11` | `1.4354` | `1.5460` | `0.5579` | `1,455.25 s` (`24.25 min`) |
| **GRU 2.0** | NVIDIA Tesla T4 (`TF 2.22.0`) | `10` | Yes | `7` | `1.4681` | `1.5702` | `0.5519` | `1,206.22 s` (`20.10 min`) |

| Four-Version Training Progression (Stage 4) | Version 2.0 Colab Training Curves |
|---|---|
| ![Convergence 1.0 & 2.0](../results_stage4/training_convergence_all_versions.png) | ![Enhanced Training Curves](../results_enhanced/enhanced_training_curves.png) |

---

## 5. Preserved Checkpoint Inventory (`models/`)

- **Version 1.0 (Preserved Untouched):** `models/LSTM_best.keras`, `models/LSTM_final.keras`, `models/LSTM_history.json`, `models/GRU_best.keras`, `models/GRU_final.keras`, `models/GRU_history.json`.
- **Version 2.0 (Independent Enhanced Outputs):** `models/lstm_enhanced.keras`, `models/lstm_enhanced_history.json`, `models/gru_enhanced.keras`, `models/gru_enhanced_history.json`, `models/enhanced_config.json`.
- Inference helpers in `app/ui_helpers.py` and `src/stage4_evaluation.py` always load each model version alongside its matching vocabulary (`65` or `96`) and sequence length (`100` or `160`).
