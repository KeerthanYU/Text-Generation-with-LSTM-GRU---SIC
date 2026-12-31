# Final Technical Report — Character-Level Neural Text Generation using LSTM and GRU

**Program:** Samsung Innovation Campus (SIC) — Team D Capstone Project  
**Repository:** [`KeerthanYU/Text-Generation-with-LSTM-GRU---SIC`](https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC)  
**Application:** **SIC — Neural Text Studio** (`app/app.py`)  

---

## 1. Abstract & Introduction

Character-level language modeling teaches neural sequence networks to predict text one character at a time—learning spelling, punctuation, capitalization, speaker prefixes, and stylistic cadence directly from raw text without subword tokenizers. This project investigates **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** architectures across two preserved generations: **Version 1.0** (dramatic Shakespearean verse over a `65`-character vocabulary) and **Version 2.0** (vocabulary-expanded continued training over Shakespeare, WikiText-2, TinyStories, and OpenAssistant dialogue over a `96`-character vocabulary and `160`-character context horizon). All four checkpoints (**LSTM 1.0**, **GRU 1.0**, **LSTM 2.0**, and **GRU 2.0**) are evaluated fairly on native and leak-free shared-vocabulary benchmarks and served interactively inside **SIC — Neural Text Studio**.

---

## 2. Project Objectives

1. Construct reproducible preprocessing, cleaning, vocabulary generation, and leakage-safe sequence pipelines for both single-corpus (`65` tokens) and multi-domain (`96` tokens) character modeling.
2. Train comparable `LSTM(128)` and `GRU(128)` architectures while preserving Version `1.0` checkpoints untouched when extending to Version `2.0` via verified weight transfer (`recurrent_max_abs_diff = 0.0`).
3. Measure and compare predictive loss, accuracy, perplexity, parameter footprint, disk size, CPU inference speed, and temperature sampling diversity under transparent, bias-controlled evaluation regimes.
4. Deliver an interactive, modular Streamlit application supporting independent version execution, mixed-version prompt validation without silent character coercion, experimental multi-turn `USER:`/`ASSISTANT:` generation, interactive analytics, and full automated verification.

---

## 3. Background & Recurrent Neural Architectures

Standard vanilla RNNs suffer from vanishing gradients across long character spans due to repeated Jacobian multiplication through time. Gated recurrent cells solve this differently:
- **LSTM (`148,289` params in `1.0`; `156,256` params in `2.0`):** Separates short-term hidden output $h_t$ from a dedicated additive cell state $c_t$ controlled by input, forget, and output gates (`131,584` recurrent weights).
- **GRU (`115,777` params in `1.0`; `123,744` params in `2.0`):** Couples state updates through update and reset gates without a separate memory cell (`99,072` recurrent weights—`24.71%` fewer recurrent parameters than LSTM).

Comparing matched `128`-unit LSTM and GRU models on identical data isolates gating efficiency vs capacity directly cleanly.

---

## 4. Methodology & System Implementation

Detailed system architecture diagrams and pipeline mechanics are provided in [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md), [`DATASETS_AND_LICENSES.md`](DATASETS_AND_LICENSES.md), and [`MODEL_TRAINING_AND_FINE_TUNING.md`](MODEL_TRAINING_AND_FINE_TUNING.md):

1. **Data & Vocabulary Isolation:** Version `1.0` uses a `65`-character Shakespeare corpus split contiguously `80:10:10` (`886,436` train / `110,717` val / `110,717` test at `seq_len=100`, `stride=1`). Version `2.0` blends permissive multi-domain corpora (`sarnab/Shakespeare_Corpus` MIT, `Salesforce/wikitext-2-raw-v1` CC BY-SA 3.0 / GFDL, `roneneldan/TinyStories` CDLA-Sharing-1.0, and `OpenAssistant/oasst1` Apache-2.0) into `96` ASCII tokens (preserving original IDs `0..64` verbatim) across `823,479` train (`stride=2`), `206,240` val, and `200,285` test `160`-character windows.
2. **Transfer & Continued Training:** Version `2.0` transfers `1.0` recurrent weights verbatim, warm-starts `0..64` embedding rows and output columns (`pretrain_logit_slice_max_abs_diff = 0.0`), runs Epoch 1 head warmup (`Adam(6e-4)`), and completes multi-domain adaptation on Colab Tesla T4 GPU (`Adam(3e-4)`).
3. **Production Serving (`app/`):** Separate Streamlit caches, `@tf.function` stateless inference steps with `rtol=1e-5, atol=1e-5` baseline equivalence and automatic fallback (`src/generation.py`), strict zero-substitution validation (`validate_prompt_per_model_version`), Top-K + repetition-penalty decoding (`src/conversation.py`), and Gemini-inspired light UI (`app/app.py`, `creative_mode.py`, `chat_mode.py`).

---

## 5. Experimental Results & Comparative Discussion

Complete Stage 4 metrics are archived in [`results_stage4/model_evaluation_results.csv`](../results_stage4/model_evaluation_results.csv) and analyzed in [`MODEL_EVALUATION.md`](MODEL_EVALUATION.md):

| Model Version | Native Held-Out Loss / Acc / PPL | Common `0..64` (`88,263` Seqs) Aligned Loss / Final Acc | Trainable Params / Size | CPU Gen Speed |
|---|---|---|---:|---:|
| **LSTM 1.0** | `1.8347` / `50.32%` / `6.2635` *(110,717 Shakespeare)* | `2.1956` / `44.26%` | `148,289` (`1.726 MB`) | **`265.56 chars/s`** |
| **GRU 1.0** | **`1.7826`** / `50.32%` / **`5.9450`** *(110,717 Shakespeare)* | `2.1283` / `45.00%` | **`115,777`** (`1.354 MB`) | `222.64 chars/s` |
| **LSTM 2.0** | **`1.5583`** / **`55.82%`** / **`4.7507`** *(200,285 Multi-Domain)* | **`1.3956`** / **`59.15%`** | `156,256` (`1.818 MB`) | `181.87 chars/s` |
| **GRU 2.0** | `1.5798` / `55.34%` / `4.8541` *(200,285 Multi-Domain)* | `1.4178` / `58.76%` | `123,744` (`1.445 MB`) | `160.74 chars/s` |

### Discussion of Key Findings
- **Architectural Crossover Across Corpus Complexity:** Within narrow single-domain Shakespeare (`1.0`), `GRU 1.0` achieved lower held-out test loss (`1.7826` vs `1.8347`) with `21.92%` fewer weights. Once broadened to `96` symbols, `160`-char context windows, and heterogeneous modern prose/dialogue (`2.0`), **`LSTM 2.0` surpassed `GRU 2.0`** on test loss (`1.5583` vs `1.5798`), accuracy (`55.82%` vs `55.34%`), perplexity (`4.7507` vs `4.8541`), and CPU generation speed (`181.87` vs `160.74 chars/s`), reflecting the benefit of LSTM's isolated memory cell over longer cross-domain contexts.
- **Controlled Leak-Free Verification:** Excluding `37,299` Version `1.0` train/val-overlapping sequences from `0..64`-only Version `2.0` test rows left **`88,263` strictly unseen sequences**, where `Version 2.0` improved next-character accuracy (`~59.1%` vs `~44.3–45.0%`) despite predicting over a `47.7%` larger logit space (`96` vs `65` classes).

| Stage 4 Quantitative Summary | Stage 4 Interactive Evaluation UI |
|---|---|
| ![Stage 4 Metrics](../results_stage4/model_comparison_metrics.png) | ![Stage 4 Dashboard UI](screenshots/05_stage4_evaluation_dashboard.png) |

---

## 6. Limitations, Ethics & Scope Boundaries

- **Small Character-Level Models ≠ General LLMs:** All four checkpoints remain single-layer `128`-unit recurrent models (`<= 156k` parameters). Both creative continuations and `Conversational AI` turns model character statistics rather than factual accuracy or logical reasoning.
- **Context & Metric Bounds:** Models see strictly `100` (`1.0`) or `160` (`2.0`) trailing characters; Type-Token Ratio rewards novel non-words at high temperatures; Version `1.0` training wall-clock time is unrecorded (`Unavailable`).
- **Strict No-Substitution Guarantee:** Invalid characters never silently disappear; multi-version comparisons skip only incompatible models cleanly with explicit character diagnostics.

---

## 7. Conclusion & References

The project fulfills every objective across data preparation, architecture implementation, compatible cross-version continued training, leakage-checked evaluation, and interactive serving—backed by `39` passing `unittest` & `AppTest` checks.

### References
- Complete documentation index: [`project_links.md`](project_links.md), [`QA_Report.md`](QA_Report.md), [`USER_GUIDE.md`](USER_GUIDE.md).
- Repository: [`https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC`](https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC).
- Primary libraries: TensorFlow `2.22.0`, Keras `3.16.0`, Streamlit `1.52.1`, NumPy `2.3.2`, Pandas `2.3.1`, Altair `6.0.0`, Matplotlib `3.10.5`, Hugging Face `datasets`.
