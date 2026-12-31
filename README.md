# Text-Generation-with-LSTM-GRU---SIC

**Character-Level Neural Text Generation using LSTM and GRU**  
*Samsung Innovation Campus (SIC) — Team D Capstone Project*  
*Application Interface:* **SIC — Neural Text Studio**

---

## A. Project Introduction

**Text Generation with LSTM and GRU** is an end-to-end Deep Learning and Natural Language Processing (NLP) capstone project developed under the **Samsung Innovation Campus (SIC)** program by **Team D**. The project designs, trains, adapts, rigorously evaluates, and serves character-level **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** neural language models across four versioned checkpoints (**LSTM 1.0**, **GRU 1.0**, **LSTM 2.0**, and **GRU 2.0**) inside a polished Streamlit application.

### Project Objective
Build a reproducible, fair comparative study of LSTM and GRU networks for autoregressive character-level sequence prediction across both classical dramatic English (**Version 1.0**, Shakespeare) and modern multi-domain prose and dialogue (**Version 2.0**, Shakespeare + WikiText-2 + TinyStories + OpenAssistant), delivered through an accessible interactive web workspace.

### Problem Statement
Feed-forward and fixed n-gram language models struggle to track character dependencies over longer sequences spanning punctuation, casing, speaker cues, and turn structure. Comparing equivalent LSTM and GRU networks under controlled vocabularies and sequence horizons clarifies how recurrent gating mechanisms trade off cross-entropy loss, perplexity, parameter count, disk footprint, and CPU inference throughput.

### Motivation and Practical Applications
- Educational benchmark comparing recurrent gate complexity vs generalization across narrow and multi-domain corpora.
- Domain adaptation and vocabulary-preserving continued training without discarding pretrained weights.
- Prototyping lightweight offline autocomplete, creative writing starters, and style-conditioned text tools.

---

## B. Project Overview

Both model generations perform **autoregressive character-level next-character prediction**. Unlike subword or word-level models, no word tokenizer is needed; every symbol in the vocabulary (letters, digits, punctuation, spaces, and newlines) is mapped to a contiguous integer token ID.

1. **Prompt Normalization & Encoding:** Input text normalizes Windows CRLF (`\r\n`) line endings to LF (`\n`), validates every character strictly against the selected model's vocabulary without silent substitution, maps characters to integer IDs, slices trailing characters to the context length (`100` for `1.0`; `160` for `2.0`), or left-pads shorter inputs with spaces.
2. **Next-Character Prediction:** The Embedding layer converts integer IDs into `128`-dimensional dense vectors; the recurrent layer updates its hidden representation across timesteps; and the `Dense` output projection produces unnormalized logits over all vocabulary characters.
3. **Iterative Generation Loop:** Logits from the final timestep (`predictions[0, -1, :]`) are shaped by temperature (plus Top-K filtering and repetition penalty for Version `2.0`), sampled via `tf.random.categorical`, decoded back to a character, and appended onto the sliding context window for the next step until the requested length or stop rule is met.

```mermaid
flowchart LR
    Prompt["Seed Prompt Text"] --> Norm["Validate & Encode IDs (Zero Substitution)"]
    Norm --> Pad["Align Context Window (100 or 160 Chars)"]
    Pad --> Emb["Embedding Layer (128-D)"]
    Emb --> RNN["LSTM(128) or GRU(128)"]
    RNN --> Proj["Dense Output Logits (65 or 96 Classes)"]
    Proj --> Sample["Temperature / Top-K / Penalty Sampling"]
    Sample --> Append["Append Predicted Char & Slide Window"]
    Append -->|"Next Step"| Pad
```

---

## C. Model Architectures

Both recurrent architectures process `(batch, sequence_length)` `int32` sequences through identical `128`-unit embedding widths and linear vocabulary heads, isolating differences specifically in the recurrent cell:

### Long Short-Term Memory (`LSTM`)
LSTM maintains both a hidden state $h_t$ and a separate cell state $c_t$, regulated by **input**, **forget**, and **output** gates alongside a candidate cell state update ($4$ internal parameter transformations). This extra cell highway helps preserve long-range state across heterogeneous formatting shifts at the cost of roughly `33%` more recurrent parameters than GRU at the same hidden width.

### Gated Recurrent Unit (`GRU`)
GRU simplifies the recurrent cell by merging the cell and hidden states into a single vector $h_t$ governed by **update** and **reset** gates ($3$ internal transformations). This reduces parameter count, memory usage, and checkpoint footprint cleanly (`~21–22%` fewer total parameters overall).

| Feature | LSTM (`LSTM_Model` / `LSTM_Enhanced_Model`) | GRU (`GRU_Model` / `GRU_Enhanced_Model`) |
|---|---|---|
| **Gating Mechanism** | Input, Forget, Output gates + separate cell state | Update and Reset gates (merged hidden/cell state) |
| **Hidden Width** | `128` units (`return_sequences=True`) | `128` units (`return_sequences=True`) |
| **Recurrent Parameters** | `131,584` (`4` transforms) | `99,072` (`3` transforms, `-24.71%` recurrent params) |
| **Embedding Layer** | `65 -> 128` (`1.0`) / `96 -> 128` (`2.0`) | `65 -> 128` (`1.0`) / `96 -> 128` (`2.0`) |
| **Output Layer** | `Dense(65)` (`1.0`) / `Dense(96)` (`2.0`) linear logits | `Dense(65)` (`1.0`) / `Dense(96)` (`2.0`) linear logits |
| **Selection Rationale** | Strong memory capacity for multi-domain context shifts | Parameter efficiency, compact checkpoints, competitive loss |

---

## D. Model Versions

All four model checkpoints are preserved independently and strictly isolated by vocabulary and context window inside both the backend and Streamlit UI:

| Model | Version | Checkpoint File | Vocabulary | Context Length | Trainable Parameters | Checkpoint Size | Primary Domain |
|---|---|---|---:|---:|---:|---:|---|
| **LSTM** | `1.0` | `models/LSTM_best.keras` *(also `LSTM_final.keras`)* | `65` | `100` | `148,289` | `1.726 MB` (`1,810,184 B`) | Shakespeare Corpus |
| **GRU** | `1.0` | `models/GRU_best.keras` *(also `GRU_final.keras`)* | `65` | `100` | `115,777` | `1.354 MB` (`1,420,032 B`) | Shakespeare Corpus |
| **LSTM** | `2.0` | `models/lstm_enhanced.keras` | `96` | `160` | `156,256` | `1.818 MB` (`1,905,799 B`) | Multi-Domain + Dialogue |
| **GRU** | `2.0` | `models/gru_enhanced.keras` | `96` | `160` | `123,744` | `1.445 MB` (`1,515,645 B`) | Multi-Domain + Dialogue |

- **Why Original Version 1.0 Models Were Preserved:** Keeping `LSTM 1.0` and `GRU 1.0` untouched guarantees exact reproducibility of the baseline Shakespeare research, provides a clean pre-transfer reference for weight equivalence checks, and enables users to compare specialized literary generation against broader multi-domain adaptation without catastrophic forgetting concerns.
- **Checkpoint Note:** For Version `1.0`, `LSTM_final.keras` and `GRU_final.keras` are weight-identical (`max_abs_diff = 0.0` across all `6` tensors) to `LSTM_best.keras` and `GRU_best.keras` because `EarlyStopping(..., restore_best_weights=True)` restored optimal weights prior to final serialization.

---

## E. Dataset Documentation

| Dataset | Hugging Face ID | Version Used In | Category | Verified License | Records & Cleaning Notes |
|---|---|---|---|---|---|
| **Shakespeare Corpus** | `sarnab/Shakespeare_Corpus` | `1.0` & `2.0` | Literary / Creative | `MIT` *(listed on HF repo)* | `1.0`: `7,222` rows (`0` missing, `74` duplicate values / `107` duplicate rows preserved), `1,108,170` chars.<br>`2.0`: `374` grouped 8-line blocks (`439,049` chars). |
| **WikiText-2 Raw** | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | `2.0` only | Modern Encyclopedic Prose | `CC BY-SA 3.0 / GFDL` *(attribution & ShareAlike required)* | `662` filtered prose blocks (`437,973` chars); URLs, headings (`=`), and punctuation spacing tidied. |
| **TinyStories** | `roneneldan/TinyStories` | `2.0` only | Modern Narrative Fiction | `CDLA-Sharing-1.0` *(must carry CDLA-Sharing-1.0 if derivatives shared)* | `553` concise narratives (`150–1,400` chars each; `438,358` chars). |
| **OpenAssistant** | `OpenAssistant/oasst1` | `2.0` only | Conversational Dialogue | `Apache-2.0` *(retain copyright/notice)* | `1,296` formatted English `USER:`/`ASSISTANT:` threads (`732,819` chars; code fences & URLs filtered). |

- **Version 1.0 Splitting & Preprocessing ([`src/data_preprocessing.py`](src/data_preprocessing.py), [`src/sequence_builder.py`](src/sequence_builder.py)):** Contiguous `80:10:10` character stream split before sequence generation (`886,436` train / `110,717` val / `110,717` test sequences of shape `(N, 100)`, `stride=1`, `int32`).
- **Version 2.0 Splitting & Preprocessing ([`src/data_loader.py`](src/data_loader.py), [`data/processed_enhanced/dataset_manifest.json`](data/processed_enhanced/dataset_manifest.json)):** Typographic punctuation folding, NFKD accent normalization, strict ASCII filtering, per-record `blake2b` deduplication, per-source `80:10:10` block splitting before `\n\n` concatenation (`160`-char windows: `823,479` train at `stride=2`, `206,240` val at `stride=1`, `200,285` test at `stride=1`). Large `.npy` arrays (`> 100 MB`) are excluded from Git via [`.gitignore`](.gitignore) and detailed in [`docs/DATASETS_AND_LICENSES.md`](docs/DATASETS_AND_LICENSES.md).

---

## F. Training Methodology

| Hyperparameter / Configuration | Version 1.0 (`src/train_models.py`) | Version 2.0 (`src/continued_training.py`, Colab T4) |
|---|---|---|
| **Architecture** | `Embedding(65,128)` → `LSTM/GRU(128)` → `Dense(65)` | `Embedding(96,128)` → `LSTM/GRU(128)` → `Dense(96)` |
| **Loss Function** | `SparseCategoricalCrossentropy(from_logits=True)` | `SparseCategoricalCrossentropy(from_logits=True)` |
| **Optimizer & LR** | `Adam(lr=0.001)` | `Adam`: 1-ep frozen-RNN warmup (`lr=6e-4`), then `lr=3e-4` |
| **Batch Size / Seed** | `128` / `42` | `128` / `42` |
| **Callbacks** | `ModelCheckpoint`, `EarlyStopping(patience=3)`, `ReduceLROnPlateau(factor=0.5, patience=2)` | Epoch recovery + `EarlyStopping(patience=3)`, `ReduceLROnPlateau(factor=0.5, patience=2)` |
| **Epochs Executed** | **LSTM 1.0:** `5` (best Epoch `2`) · **GRU 1.0:** `4` (best Epoch `1`) | **LSTM 2.0:** `12` (best Epoch `11`) · **GRU 2.0:** `10` (early-stopped, best Epoch `7`) |
| **Best Validation Loss** | **LSTM 1.0:** `1.5376` · **GRU 1.0:** `1.5455` | **LSTM 2.0:** `1.5460` · **GRU 2.0:** `1.5702` |
| **Training Duration** | `Unavailable` *(not logged by `train_models.py`)* | **LSTM 2.0:** `1,455.25 s` (`24.25 min`) · **GRU 2.0:** `1,206.22 s` (`20.10 min`) |

---

## G. Fine-Tuning and Model Enhancement (Version 1.0 → Version 2.0)

Rather than replacing our recurrent models with Transformers or training a brand-new architecture from random initialization, **Version 2.0** applies **vocabulary-preserving architecture expansion and continued training** ([`src/continued_training.py`](src/continued_training.py), [`notebooks/06_enhanced_continued_training.ipynb`](notebooks/06_enhanced_continued_training.ipynb)):

1. **Vocabulary Expansion Preserving IDs `0..64`:** Original Shakespeare character indices (`0..64`) remain byte-identical inside [`data/processed_enhanced/char_to_id.json`](data/processed_enhanced/char_to_id.json), with `31` printable ASCII characters (`0–9` except existing `'3'`, `"`, `%`, `(`, `)`, `+`, `/`, `<=>`, `@`, brackets, etc.) appended as IDs `65..95`.
2. **Compatible Weight Transfer (`verify_weight_transfer`):** Recurrent `LSTM`/`GRU` kernel and bias tensors (`131,584` / `99,072` params) depend only on `128` hidden/embedding dimensions and are transferred **verbatim** (`max_abs_diff = 0.0`). Embedding rows `0..64` and `Dense` output columns/biases `0..64` copy pretrained `1.0` weights verbatim, while newly added rows/columns (`65..95`) are small-noise initialized cleanly.
3. **Two-Phase Continued Training on Tesla T4 GPU:** Recurrent weights are frozen during Epoch 1 (`lr=6e-4`) to stabilize newly added `65..95` character representations before unfreezing the entire network at `lr=3e-4` over `160`-character multi-domain windows.

---

## H. Model Evaluation and Results (Stage 4 Benchmark)

All metrics below are taken directly from [`results_stage4/model_evaluation_results.csv`](results_stage4/model_evaluation_results.csv), [`results_stage4/stage4_evaluation_summary.json`](results_stage4/stage4_evaluation_summary.json), and [`results_stage4/model_evaluation_report.md`](results_stage4/model_evaluation_report.md) evaluated on CPU (`Windows 11`, `TensorFlow 2.22.0`).

| Model | Vocab / Ctx | Params | Size (.keras) | Native Test Loss | Native Accuracy | Native Perplexity | Common `0..64` Loss (`t=60..159`) | Common Final Acc (`t=159`) | Warmed `bs=128` / Step (`ms`) | CPU Gen Speed (`chars/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LSTM 1.0** | `65` / `100` | `148,289` | `1.7263 MB` | `1.8347` | `0.5032` | `6.2635` | `2.1956` | `0.4426` | `223.88` / `2.34` | `265.56` |
| **GRU 1.0** | `65` / `100` | `115,777` | `1.3542 MB` | `1.7826` | `0.5032` | `5.9450` | `2.1283` | `0.4500` | `262.83` / `3.07` | `222.64` |
| **LSTM 2.0** | `96` / `160` | `156,256` | `1.8175 MB` | `1.5583` | `0.5582` | `4.7507` | `1.3956` | `0.5915` | `325.22` / `4.17` | `181.87` |
| **GRU 2.0** | `96` / `160` | `123,744` | `1.4454 MB` | `1.5798` | `0.5534` | `4.8541` | `1.4178` | `0.5876` | `429.91` / `4.72` | `160.74` |

### Key Analytical Findings
- **Within Version 1.0 (`110,717` Shakespeare test sequences):** `GRU 1.0` outperformed `LSTM 1.0` on held-out test loss (`1.7826` vs `1.8347`) and perplexity (`5.9450` vs `6.2635`) with `21.92%` fewer parameters (`115,777` vs `148,289`), while `LSTM 1.0` achieved faster CPU generation (`265.56` vs `222.64 chars/s`).
- **Within Version 2.0 (`200,285` multi-domain test sequences):** **`LSTM 2.0` outperformed `GRU 2.0`** on test loss (`1.5583` vs `1.5798`), accuracy (`55.82%` vs `55.34%`), perplexity (`4.7507` vs `4.8541`), and CPU generation speed (`181.87` vs `160.74 chars/s`), suggesting the LSTM cell state captures `160`-character multi-domain transitions more effectively.
- **Why Native Metrics Are Not a Direct Cross-Version Comparison:** Version `1.0` predicts over `65` tokens on Early Modern Shakespeare (`seq_len=100`), whereas Version `2.0` predicts over `96` tokens on a mixed 4-domain corpus (`seq_len=160`).
- **Controlled Leak-Free Common-Vocabulary Subset (`88,263` sequences):** Constructed strictly from `data/processed_enhanced/X_test.npy` (`200,285` rows) by retaining rows using only shared token IDs `0..64` (`125,562` rows; zero character replacement) and excluding `37,299` rows overlapping Version `1.0` `train`/`val` arrays across `100`-char windows. Feeding `1.0` uncorrupted `100`-char suffixes and `2.0` full `160`-char windows on the exact same `88,263` next-character targets yields ~`59.1%` vs ~`44.3–45.0%` accuracy in favor of Version `2.0`, while noting that `Version 1.0` is evaluated out-of-domain on modern prose inside this shared split.

| Four-Model Benchmark Overview | Footprint & Speed Comparison |
|---|---|
| ![Stage 4 Model Comparison](results_stage4/model_comparison_metrics.png) | ![Efficiency and Speed](results_stage4/efficiency_and_speed_comparison.png) |

---

## I. Text Generation Features

- **Temperature (`0.2` – `1.5`, default `0.8`):** Scales pre-softmax logits (`logits / temperature`) to tune conservatism vs lexical creativity.
- **Top-K Sampling (`2.0` models, `0` – `96`, default `12`):** Masks logits outside the `K` highest candidates per character step (`top_k=0` disables).
- **Repetition Penalty (`2.0` models, `1.0` – `2.0`, default `1.15`):** Dampens recently emitted token IDs (`24`-char lookback) and consecutive 4-character repeat patterns.
- **Random Seed Control:** Fixed seed (`default 42`, optional toggle) provides reproducible per-model sampling trajectories.
- **Generation Length (`50` – `500`, step `50`):** Configurable continuation character target.
- **Strict Prompt Validation & Mixed-Version Compatibility:** Normalizes `\r\n` → `\n` without stripping or substituting characters; in `Compare Models`, prompts valid only for `2.0` run `LSTM 2.0`/`GRU 2.0` while cleanly skipping `1.0` models with model-specific explanations.
- **Model Comparison & Export:** Side-by-side layout, objective metrics (TTR, 3-gram repetition rate, speed), `Copy` popovers, and `.txt`/`.csv`/`.md` downloads.

---

## J. Conversational AI (Experimental)

The **Conversational AI** workspace pairs **LSTM 2.0** and **GRU 2.0** (`160`-char sliding context formatted as `USER: ... \nASSISTANT: ...`) with multi-turn context management (`format_conversation_context` trims oldest turns cleanly to preserve the latest exchange), turn-boundary stopping (`\nUSER:`), optional sentence-ending stopping, and `.txt` transcript export.

> **Important Technical Scope Note:** Conversational AI uses `156k`- and `124k`-parameter **character-level recurrent neural networks** trained on a small English dialogue subset (`OpenAssistant/oasst1`). It demonstrates learned conversational turn patterns within its `160`-character horizon and is **not** a Transformer LLM or ChatGPT-equivalent factual reasoning system.

---

## K. Application Architecture

- **Frontend ([`app/app.py`](app/app.py), [`app/creative_mode.py`](app/creative_mode.py), [`app/chat_mode.py`](app/chat_mode.py)):** 5-view Gemini-inspired light interface (`New Generation`, `Model Comparison`, `Evaluation & Analytics`, `About Project`, `Conversational AI`) styled via `.streamlit/config.toml` and scoped CSS.
- **Backend Helpers ([`app/ui_helpers.py`](app/ui_helpers.py)):** Enforces `ModelVersionSpec` isolation, independent `@st.cache_data` / `@st.cache_resource` caches for `1.0` vs `2.0`, `@tf.function` single-step compiled inference with automatic fallback to `src/generation.py`, mixed-version prompt validation, and Stage 4/Stage 5 analytics bundle loading.
- **Core Modules (`src/`):** Preprocessing, dataset loading, sequence building, model factory, training, continued training, Stage 3 conversation, and Stage 4 evaluation.

```mermaid
flowchart TB
    UI["Streamlit Frontend (app/app.py, creative_mode.py, chat_mode.py)"] --> Helpers["Backend Helpers & Isolated Caches (app/ui_helpers.py)"]
    Helpers --> V1Gen["V1 Compiled Inference & Fallback (src/generation.py)"]
    Helpers --> V2Gen["V2 Generation & Turn Manager (src/conversation.py)"]
    Helpers --> EvalLoad["Evaluation & Manifest Loaders"]
    V1Gen --> Ckpt1["Checkpoints 1.0 (LSTM_best.keras, GRU_best.keras)"]
    V2Gen --> Ckpt2["Checkpoints 2.0 (lstm_enhanced.keras, gru_enhanced.keras)"]
    EvalLoad --> Res1["Baseline Metrics (results/)"]
    EvalLoad --> Res4["Stage 4 Deliverables (results_stage4/)"]
    EvalLoad --> DataMeta["Vocabularies & Manifests (data/processed*, 65 & 96)"]
```

---

## L. Technologies Used

Verified against the local project environment and [`requirements.txt`](requirements.txt) / [`requirements-ui.txt`](requirements-ui.txt):

| Layer | Verified Technology & Version |
|---|---|
| **Language** | Python `3.13.17` (`3.11–3.13` supported) |
| **Deep Learning** | TensorFlow `2.22.0` · Keras `3.16.0` |
| **Data & Numerics** | NumPy `2.3.2` · Pandas `2.3.1` · Hugging Face `datasets` (`>=2.18.0`) |
| **UI & Charts** | Streamlit `1.52.1` · Altair `6.0.0` · Matplotlib `3.10.5` · Pillow (`>=11.0.0`) |
| **Training Compute & Versioning** | Google Colab (NVIDIA Tesla T4 GPU for `2.0`) · Git & GitHub |

---

## M. Installation and Execution (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC.git
Set-Location Text-Generation-with-LSTM-GRU---SIC

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
# Option A (Lightweight Streamlit UI & verification runtime):
pip install -r requirements-ui.txt
# Option B (Full preprocessing, plotting, notebook, & UI suite):
# pip install -r requirements.txt

# 4. Run all 39 automated unit, QA, & Streamlit AppTest checks
python -m unittest discover -s tests -v

# 5. Launch the Streamlit application (http://localhost:8501)
streamlit run app/app.py
```

---

## N. Project Structure

```text
Text-Generation-with-LSTM-GRU---SIC/
├── .streamlit/
│   └── config.toml                          # Gemini light theme & Streamlit config
├── app/
│   ├── __init__.py
│   ├── app.py                               # Main Streamlit UI (5 pages & Stage 4/5 dashboards)
│   ├── chat_mode.py                         # Conversational AI page (LSTM 2.0 / GRU 2.0)
│   ├── creative_mode.py                     # New Generation workspace & output cards
│   └── ui_helpers.py                        # Version specs, caching, validation, inference & loaders
├── data/
│   ├── README.md
│   ├── processed/                           # V1: char_to_id.json, id_to_char.json, val/test .npy
│   └── processed_enhanced/                  # V2: 96-char JSONs, dataset_manifest.json (.npy gitignored)
├── docs/
│   ├── screenshots/                         # 7 genuine captured UI screenshots (01..07*.png)
│   ├── PROJECT_REPORT.md                    # Complete academic technical report
│   ├── SYSTEM_ARCHITECTURE.md               # End-to-end architecture & dataflow diagrams
│   ├── MODEL_TRAINING_AND_FINE_TUNING.md    # V1 training & V2 continued training guide
│   ├── MODEL_EVALUATION.md                  # Stage 4 four-model benchmark & fairness analysis
│   ├── DATASETS_AND_LICENSES.md             # Corpus sources, licenses, cleaning & splits
│   ├── USER_GUIDE.md                        # Application setup & interactive walkthrough
│   ├── architecture.md / dataset.md / model_documentation.md / evaluation_report.md
│   ├── streamlit_guide.md / QA_Report.md / test_cases.md / project_links.md
│   └── problem_statement.md / methodology_summary.md / PROJECT_DECISIONS.md / meeting_notes.md
├── models/
│   ├── README.md
│   ├── LSTM_best.keras / LSTM_final.keras / LSTM_history.json
│   ├── GRU_best.keras / GRU_final.keras / GRU_history.json
│   ├── lstm_enhanced.keras / lstm_enhanced_history.json
│   ├── gru_enhanced.keras / gru_enhanced_history.json
│   └── enhanced_config.json
├── notebooks/
│   ├── 01_data_preprocessing.ipynb / 02_lstm_gru_training.ipynb / 03_model_evaluation.ipynb
│   ├── 04_model_testing.ipynb               # Team placeholder notebook
│   ├── 05_project_walkthrough.ipynb         # Baseline walkthrough notebook
│   └── 06_enhanced_continued_training.ipynb # Colab T4 V2 continued-training notebook
├── results/                                 # Baseline 1.0 comparison CSV, JSONs & 11 PNGs
├── results_enhanced/                        # V2 Colab training curves (enhanced_training_curves.png)
├── results_stage4/                          # Stage 4 CSV, JSON, MD reports & 4 PNG plots
├── src/
│   ├── data_preprocessing.py / sequence_builder.py / model_factory.py
│   ├── train_models.py / generation.py / evaluation.py
│   ├── data_loader.py / continued_training.py / conversation.py / stage4_evaluation.py
├── tests/
│   ├── test_app_integration.py              # Model equivalence, UI validation & AppTest suite
│   ├── test_enhanced_pipeline.py            # V2 data/transfer/stage3/stage4 verification suite
│   └── test_pipeline_and_qa.py              # Baseline pipeline, checkpoints & link QA suite
├── .gitignore
├── README.md
├── requirements-ui.txt
└── requirements.txt
```

---

## O. Limitations and Future Scope

### Current Technical Limitations
- **Compact Character-Level Capacity:** `115k–156k`-parameter single-layer RNNs capture spelling patterns and formatting rather than deep syntax or factual truth.
- **Short Sliding Context Windows:** Models condition strictly on the last `100` (`1.0`) or `160` (`2.0`) characters (`~15–30` words).
- **Spelling & Grammatical Variability:** Low temperatures risk phrase repetition, whereas high temperatures generate plausible pseudo-words and topic drift.
- **Experimental Dialogue Depth:** `LSTM 2.0` and `GRU 2.0` emulate `USER:`/`ASSISTANT:` turn structure without reasoning or memory beyond `160` characters.
- **Hardware & Telemetry Asymmetry:** Local Windows CPU throughput (`~161–266 chars/s`) is slower than GPU inference, and Version `1.0` training wall-clock time was not logged (`Unavailable`).

### Future Scope *(Planned — Not Yet Implemented)*
- Subword tokenization (BPE / WordPiece) and multi-layer regularized RNNs or hybrid Transformer comparisons.
- Automated wall-clock logging in `src/train_models.py` and larger dialogue filtering datasets.
- Optional cloud hosting (e.g., Streamlit Community Cloud via `requirements-ui.txt`).

---

## P. Team and Contributions

Verified team member names, branches, and baseline responsibilities match [`docs/meeting_notes.md`](docs/meeting_notes.md) and project history; Stages 1–5 per-member updates remain editable placeholders where not attributed per individual in repository records:

| Team Member | Primary Git Branch | Verified Baseline Role | Extended Stages (1–5) & Institutional Notes |
|---|---|---|---|
| **Keerthan** | `feature/streamlit-ui` *(lead integration on `feature/natural-text-and-chat`)* | Team Lead — Streamlit UI, `@tf.function` optimization, UI integration & tests | `[Editable Placeholder: Add Stages 1–5 / Cohort details]` |
| **Deepraj** | `feature/model-engine` | Model Engine (`src/model_factory.py`, `src/train_models.py`, `src/generation.py`, Colab training) | `[Editable Placeholder: Add Stages 1–5 notes]` |
| **Aditi** | `feature/data-pipeline` | Data Pipeline (`src/data_preprocessing.py`, `src/sequence_builder.py`, 65-char dataset) | `[Editable Placeholder: Add Stages 1–5 notes]` |
| **Deepthi** | `feature/evaluation` | Model Evaluation (`src/evaluation.py`, test evaluation, 11 baseline plots) | `[Editable Placeholder: Add Stages 1–5 notes]` |
| **Bharath** | `feature/docs-qa` | Documentation & QA (`docs/`, walkthrough verification, QA suite) | `[Editable Placeholder: Add Stages 1–5 notes]` |

---

## Q. Project Links and Acknowledgements

- **GitHub Repository:** [https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC](https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC)
- **Streamlit Deployment URL:** *No public cloud deployment URL is currently published in the repository; the application runs locally at `http://localhost:8501` via `streamlit run app/app.py`.*
- **Documentation Suite:**
  - [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) · [`docs/SYSTEM_ARCHITECTURE.md`](docs/SYSTEM_ARCHITECTURE.md) · [`docs/MODEL_TRAINING_AND_FINE_TUNING.md`](docs/MODEL_TRAINING_AND_FINE_TUNING.md)
  - [`docs/MODEL_EVALUATION.md`](docs/MODEL_EVALUATION.md) · [`docs/DATASETS_AND_LICENSES.md`](docs/DATASETS_AND_LICENSES.md) · [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)
- **UI Screenshots Gallery:** Live application screenshots captured cleanly in [`docs/screenshots/`](docs/screenshots/).
- **Acknowledgements:** Samsung Innovation Campus (SIC) instructors and Team D; Hugging Face dataset authors (`sarnab/Shakespeare_Corpus`, `Salesforce/wikitext`, `roneneldan/TinyStories`, `OpenAssistant/oasst1`); and the TensorFlow, Keras, Streamlit, NumPy, Pandas, Altair, and Matplotlib communities.
