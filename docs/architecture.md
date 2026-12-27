# System Architecture — SIC Neural Text Studio

This document describes the end-to-end architecture of **Character-Level Neural Text Generation using LSTM and GRU** (`KeerthanYU/Text-Generation-with-LSTM-GRU---SIC`), matching the verified implementation across `src/`, `data/`, `models/`, `results/`, and `app/`.

---

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    A["Hugging Face Dataset (sarnab/Shakespeare_Corpus)"] --> B["Data Cleaning & Corpus Assembly (src/data_preprocessing.py)"]
    B --> C["Character Vocabulary & Mappings (char_to_id.json / id_to_char.json)"]
    C --> D["Contiguous 80:10:10 Split & Sliding Windows (src/sequence_builder.py)"]
    D --> E["Model Architectures: LSTM & GRU (src/model_factory.py)"]
    E --> F["Training Pipeline & Callbacks (src/train_models.py)"]
    F --> G["Saved Checkpoints & Histories (models/*.keras, *_history.json)"]
    G --> H["Evaluation & Comparison Suite (src/evaluation.py)"]
    H --> I["Evaluation Artifacts (results/comparison.csv, JSON, 11 PNGs)"]
    G --> J["Streamlit Backend & Compiled Inference (app/ui_helpers.py, src/generation.py)"]
    I --> K["SIC Neural Text Studio UI (app/app.py)"]
    J --> K
```

---

## 2. Inference & Application Data Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as "app/app.py (Streamlit UI)"
    participant Helper as "app/ui_helpers.py"
    participant Model as "Keras Best Checkpoint (.keras)"
    participant Fallback as "src/generation.py"

    User->>UI: Enter seed prompt, mode (LSTM/GRU/Compare Both), length, temp, seed
    UI->>Helper: validate_prompt() & validate_generation_params()
    alt Invalid characters or empty prompt
        Helper-->>UI: PromptValidationResult(is_valid=False, unsupported_chars)
        UI-->>User: Display validation error and block generation
    else Valid 65-vocab prompt
        Helper->>Helper: prepare_input_ids() (left space-pad / tail-100 slice)
        UI->>Helper: generate_text_with_fallback()
        Helper->>Model: @tf.function stateless step (1, 100) -> logits (65,)
        alt Compilation or trace runtime exception
            Helper->>Fallback: generate_text() baseline fallback
        end
        Helper-->>UI: GenerationResult (text, timing, diversity metrics)
        UI-->>User: Render prose, metadata, Copy popover, and .txt download
    end
```

---

## 3. Module Responsibilities

| Component | Path | Responsibility |
|---|---|---|
| **Data Preprocessing** | [`src/data_preprocessing.py`](../src/data_preprocessing.py) | Downloads `shakespeare.csv`, drops null/empty lines, strips whitespace and `\r`, joins records with `\n`, extracts 65 sorted characters, and writes `char_to_id.json` & `id_to_char.json`. |
| **Sequence Builder** | [`src/sequence_builder.py`](../src/sequence_builder.py) | Encodes corpus as `int32`, performs contiguous 80:10:10 split before windowing, creates `(N, 100)` `X`/`y` sequence arrays (`stride=1`, next-char shifted by `1`) via chunked `memmap`. |
| **Model Factory** | [`src/model_factory.py`](../src/model_factory.py) | Defines `build_lstm_model()` (`148,289` params) and `build_gru_model()` (`115,777` params) sharing identical Input (`100`), Embedding (`65 -> 128`), hidden width (`128`), and Dense (`65` logits) output layers. |
| **Training Pipeline** | [`src/train_models.py`](../src/train_models.py) | Streams memmap `.npy` files via `tf.data.Dataset.from_generator`, compiles with `Adam(0.001)` & `SparseCategoricalCrossentropy(from_logits=True)`, applies `ModelCheckpoint`, `EarlyStopping`, & `ReduceLROnPlateau`, and saves checkpoints & JSON histories. |
| **Baseline Generation** | [`src/generation.py`](../src/generation.py) | Validates non-empty prompt & temperature > 0, pads/slices prompt to length 100, and runs iterative temperature-scaled categorical sampling. |
| **Evaluation Engine** | [`src/evaluation.py`](../src/evaluation.py) | Computes test loss, accuracy, perplexity (`exp(loss)`), dataset SHA-256 boundary fingerprint (`4497644dee827a92`), weight equivalence (`best` vs `final`), batch timing, temperature diversity metrics, CSV summary, and PNG plots. |
| **Streamlit Helpers** | [`app/ui_helpers.py`](../app/ui_helpers.py) | Enforces parameter/vocabulary validation, caches vocabularies/models/metrics via Streamlit decorators, executes `@tf.function` stateless sliding-window generation with baseline fallback, and formats `.txt` exports. |
| **Streamlit Frontend** | [`app/app.py`](../app/app.py) | Gemini light-mode multi-page workspace (`New Generation`, `Model Comparison`, `Evaluation & Analytics`, `About Project`) with session history, side-by-side comparison, interactive Altair charts, and static PNG gallery. |
| **Theme Config** | [`.streamlit/config.toml`](../.streamlit/config.toml) | Configures light palette (`#FFFFFF`, `#F0F4F9`, `#0B57D0`, `#1F1F1F`), categorical chart palette, disabled sidebar border, and headless server defaults. |
| **Automated Tests** | [`tests/`](../tests/) | Verifies preprocessing invariants, model shapes, checkpoint weight equivalence, `@tf.function` numerical equivalence (`atol=1e-5`), fallback safety, and end-to-end `AppTest` UI flows. |

---

## 4. Architectural Design Constraints

1. **Contiguous Pre-Window Split:** Splitting occurs on the integer-encoded character stream *before* sliding window creation so no 100-character context spans across train/validation/test boundaries.
2. **Stateless `@tf.function` Inference:** Rather than altering trained architectures or carrying unbounded recurrent states beyond the 100-character training horizon, `app/ui_helpers.py` compiles the exact stateless `(1, 100) -> (65,)` step with `@tf.function` for exact logit equivalence (`rtol=1e-5, atol=1e-5`) and falls back automatically to `src.generation.generate_text`.
3. **Checkpoint Integrity:** `LSTM_best.keras` and `GRU_best.keras` are loaded with `compile=False` for inference to avoid optimizer deserialization overhead across environments.
