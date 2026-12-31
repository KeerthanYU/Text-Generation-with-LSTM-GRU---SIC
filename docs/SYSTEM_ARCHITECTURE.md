# System Architecture — Text Generation with LSTM and GRU

This document describes the complete runtime, data, training, evaluation, and frontend architecture of **Text Generation with LSTM and GRU** (**SIC — Neural Text Studio**), verified directly against the implemented codebase across `src/`, `app/`, `data/`, `models/`, and `results_stage4/`.

---

## 1. End-to-End Multi-Generation Architecture

```mermaid
flowchart LR
    D1["Shakespeare Corpus (sarnab/Shakespeare_Corpus)"] --> P1["V1 Preprocessing (65 Chars, src/data_preprocessing.py)"]
    P1 --> S1["V1 Sequences (seq_len=100, src/sequence_builder.py)"]
    S1 --> T1["V1 Training (LSTM_best.keras, GRU_best.keras)"]

    D2["4-Domain Corpus (Shakespeare + WikiText + TinyStories + OASST1)"] --> P2["V2 Loader & Vocab Expander (96 Chars, src/data_loader.py)"]
    T1 --> CT["Weight Transfer + Colab T4 Training (src/continued_training.py)"]
    P2 --> CT
    CT --> M2["V2 Checkpoints (lstm_enhanced.keras, gru_enhanced.keras)"]

    T1 --> E4["Stage 4 Evaluation Engine (src/stage4_evaluation.py)"]
    M2 --> E4
    E4 --> Out4["Stage 4 Deliverables (results_stage4/)"]

    T1 --> Studio["SIC Neural Text Studio (app/app.py & app/ui_helpers.py)"]
    M2 --> Studio
    Out4 --> Studio
```

---

## 2. Data & Sequence Pipelines

- **Version 1.0 (`data/processed/`):** [`src/data_preprocessing.py`](../src/data_preprocessing.py) cleans `7,222` Shakespeare lines into `1,108,170` characters and builds deterministic `65`-character mappings (`char_to_id.json`, `id_to_char.json`). [`src/sequence_builder.py`](../src/sequence_builder.py) encodes the stream as `np.int32`, splits contiguously `80:10:10` *prior* to windowing so sequences never cross split boundaries, and emits `(N, 100)` `X`/`y` memmap arrays (`stride=1`).
- **Version 2.0 (`data/processed_enhanced/`):** [`src/data_loader.py`](../src/data_loader.py) ingests four Hugging Face sources, applies NFKD ASCII folding and `blake2b` record deduplication, splits each source `80:10:10` at the block level before concatenation, preserves token IDs `0..64` identically while adding `31` printable ASCII IDs (`65..95`), and writes `(N, 160)` `int32` memmap splits (`train_stride=2`: `823,479` train; `eval_stride=1`: `206,240` val, `200,285` test) plus [`dataset_manifest.json`](../data/processed_enhanced/dataset_manifest.json).

---

## 3. Model Training & Weight-Transfer Pipeline

1. **Baseline Version 1.0 (`src/model_factory.py`, `src/train_models.py`):** Builds `LSTM_Model` (`148,289` params) and `GRU_Model` (`115,777` params) sharing `Embedding(65, 128)`, `128`-unit recurrent cells with `return_sequences=True`, and linear `Dense(65)` logit heads. Trained with `Adam(lr=0.001)`, `SparseCategoricalCrossentropy(from_logits=True)`, `ModelCheckpoint`, `EarlyStopping(patience=3, restore_best_weights=True)`, and `ReduceLROnPlateau`.
2. **Continued Training Version 2.0 (`src/continued_training.py`):** Reconstructs `LSTM_Enhanced_Model` (`156,256` params) and `GRU_Enhanced_Model` (`123,744` params) with `(160,)` inputs and `96`-class embeddings/heads. Copies recurrent weights verbatim (`max_abs_diff = 0.0`), warm-starts embedding rows and Dense output columns for IDs `0..64` verbatim, freezes the recurrent layer for Epoch `1` warmup (`lr=6e-4`), then trains end-to-end on NVIDIA Tesla T4 GPU at `lr=3e-4` with atomic JSON + per-epoch resume checkpoints.

---

## 4. Inference & Mixed-Version Request Flow

[`app/ui_helpers.py`](../app/ui_helpers.py) enforces strict isolation via `MODEL_VERSION_SPECS` and separate Streamlit resource/data caches for Version `1.0` (`65` chars, `100` ctx) vs Version `2.0` (`96` chars, `160` ctx):

```mermaid
sequenceDiagram
    actor User
    participant UI as "Streamlit Frontend (app/creative_mode.py or app/app.py)"
    participant Val as "validate_prompt_per_model_version()"
    participant Cache as "Isolated Caches (1.0 vs 2.0)"
    participant V1 as "@tf.function V1 + Fallback (src/generation.py)"
    participant V2 as "Enhanced Engine (src/conversation.py)"

    User->>UI: Enter prompt + select model version(s) + sampling settings
    UI->>Val: Validate prompt independently per selected vocabulary (no stripping)
    alt No selected model supports all prompt characters
        Val-->>UI: has_any_valid=False, detailed summary_error_message
        UI-->>User: Disable generation and render explicit error banner
    else At least one selected model supports prompt
        Val-->>UI: eligible_versions + skipped_models list
        loop For each eligible version
            UI->>Cache: Load version checkpoint + exact matching vocabulary
            alt Version 1.0 (LSTM 1.0 / GRU 1.0)
                Cache->>V1: Compiled (1, 100) stateless step + temperature sampling
            else Version 2.0 (LSTM 2.0 / GRU 2.0)
                Cache->>V2: Compiled (1, 160) step + rep penalty + temperature + Top-K
            end
        end
        UI-->>User: Display outputs, skipped-model notices, chars/s, Copy & Downloads
    end
```

---

## 5. Evaluation & Analytics Architecture

- **Stage 0–3 Baseline (`src/evaluation.py` → `results/`):** Stores `comparison.csv`, `lstm_gru_comparison_metrics`, `lstm_gru_generation_analysis`, and `11` comparison PNGs covering `110,717` Shakespeare test sequences.
- **Stage 4 Four-Model Evaluation (`src/stage4_evaluation.py` → `results_stage4/`):** Independently verifies all four checkpoints, evaluates native held-out splits (`110,717` vs `200,285`), dynamically constructs the `88,263`-sequence leak-free common `0..64` evaluation slice by excluding `37,299` sequences overlapping `1.0` train/val windows, benchmarks `bs=128` forward pass, `bs=1` step latency, and warmed `@tf.function` `chars/s`, runs multi-temperature diversity + unpenalized `2.0` ablation checks, and exports CSV, JSON, Markdown reports, and `4` plots consumed by `load_stage4_evaluation_bundle()` in [`app/ui_helpers.py`](../app/ui_helpers.py).

---

## 6. Streamlit Presentation Modules (`app/` & `.streamlit/`)

| Module | Path | Responsibility |
|---|---|---|
| **Application Router & Analytics** | [`app/app.py`](../app/app.py) | Gemini-inspired CSS styling, persistent sidebar & session history, **Model Comparison** (`1.0`/`2.0`/4-model), **Evaluation & Analytics** (default Stage 4 view + toggle to 11-graph baseline), and **About Project** dossier with editable team placeholders. |
| **Creative Generation View** | [`app/creative_mode.py`](../app/creative_mode.py) | Welcome chips, collapsible **Project Overview & Model Version Guide**, rounded prompt composer, version/parameter popovers, mixed-version skip notices, and side-by-side output cards with Copy popovers and `.txt` downloads. |
| **Conversational View** | [`app/chat_mode.py`](../app/chat_mode.py) | Local multi-turn `USER:`/`ASSISTANT:` pattern generation using `LSTM 2.0` & `GRU 2.0` with non-ChatGPT disclosure, `160`-char context window tracking, turn/sentence stopping, and `.txt` transcript export. |
| **Backend Helpers** | [`app/ui_helpers.py`](../app/ui_helpers.py) | Version registry, isolated loaders/caches, input/parameter validation, `@tf.function` inference, dataset manifest & Stage 4 bundle loaders, and download formatters. |
| **Theme Configuration** | [`.streamlit/config.toml`](../.streamlit/config.toml) | Light palette (`#FFFFFF`, `#F0F4F9`, `#0B57D0`, `#1F1F1F`), categorical colors, headless defaults. |
