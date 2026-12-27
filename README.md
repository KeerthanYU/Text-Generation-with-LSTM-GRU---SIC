# Text-Generation-with-LSTM-GRU---SIC

**Character-Level Neural Text Generation using LSTM and GRU**  
*Samsung Innovation Campus (SIC) — Team D Capstone Project*

---

## 1. Introduction

**Character-Level Neural Text Generation using LSTM and GRU** builds, trains, evaluates, and serves two recurrent sequence models—**Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)**—for next-character text generation on Shakespearean plays, paired with **SIC — Neural Text Studio**, a polished interactive Streamlit web application.

## 2. Problem Statement

Traditional statistical or feed-forward text models cannot natively track long character-level dependencies across punctuation, capitalization, speaker prefixes, and dialogue turns. This project implements equivalent LSTM and GRU networks trained on the same character vocabulary (`65` tokens) and sliding-window corpus split (`80:10:10`) to compare predictive perplexity, accuracy, parameter efficiency, evaluation speed, and temperature-sampling behavior end-to-end.

## 3. Project Objectives

- Preprocess Hugging Face `sarnab/Shakespeare_Corpus` into clean newline-delimited text and sorted `65`-character mappings (`char_to_id.json`, `id_to_char.json`).
- Construct leakage-free contiguous `80:10:10` train/validation/test splits and sliding-window `(100,)` `int32` sequence arrays (`stride=1`).
- Implement matched `LSTM_Model` and `GRU_Model` architectures in TensorFlow/Keras and train them under identical optimizer/callback schedules.
- Evaluate trained checkpoints quantitatively (`loss`, `accuracy`, `perplexity`, file size, inference timing) and qualitatively across sampling temperatures.
- Deliver **SIC — Neural Text Studio**, a multi-page Streamlit UI supporting prompt validation, seeded reproducibility, side-by-side comparison, `.txt` export, and full analytics visualization.

## 4. Key Features

- **Dual Recurrent Engine:** Matched `LSTM(128)` (`148,289` params) and `GRU(128)` (`115,777` params) architectures predicting `65`-class character logits over `100`-character contexts.
- **Compiled Inference Acceleration:** `@tf.function` stateless sliding-window step execution with automatic fallback to baseline `src/generation.py` and verified logit equivalence (`rtol=1e-5, atol=1e-5`).
- **Gemini-Inspired Streamlit UI (`SIC — Neural Text Studio`):**
  - **New Generation:** Centered prompt composer, starter Shakespeare prompts, pill model selector (`LSTM`, `GRU`, `Compare Both`), temperature/length/seed popover controls, session history restore, Copy popover, and metadata-tagged `.txt` download.
  - **Model Comparison:** Side-by-side runs with identical inputs, live statistics (`word count`, `chars/s`, `TTR`, `3-gram repetition`), and model architecture specs.
  - **Evaluation & Analytics:** KPI cards, Altair interactive plots, temperature sample explorer, and all `11` committed 300-DPI evaluation charts organized across 4 tabs.
  - **About Project:** Verified dataset, pipeline, model, and limitation specifications.
- **Automated Quality Assurance:** Comprehensive `unittest` integration, preprocessing, model-equivalence, link-integrity, and `AppTest` UI suites in [`tests/`](tests/).

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| **Deep Learning** | Python `3.11–3.13`, TensorFlow `2.22.0` / Keras `3.16.0` |
| **Data Processing** | Hugging Face `datasets`, NumPy `2.3+`, Pandas `2.3+` |
| **Evaluation & Plotting** | Matplotlib `3.10+`, Seaborn `0.13+`, Altair `6.0+`, Pillow `11.0+`, Scikit-learn `1.7+` |
| **Frontend Application** | Streamlit `1.52+` (`AppTest`, `.streamlit/config.toml`) |
| **Notebooks & Collaboration** | Google Colab, Jupyter / `nbformat`, Git & GitHub |

## 6. Dataset Information

- **Source:** [`sarnab/Shakespeare_Corpus`](https://huggingface.co/datasets/sarnab/Shakespeare_Corpus) (`shakespeare.csv`, column `text`)
- **Records:** `7,222` dialogue lines (`0` missing values, `0` empty records after whitespace trimming, `74` duplicate values / `107` duplicate rows preserved intentionally)
- **Cleaned Length:** `1,108,170` characters joined with `"\n"`
- **Vocabulary:** `65` sorted Unicode characters (`\n`, space `' '`, `! $ & ' , - . 3 : ; ?`, `A–Z`, `a–z`)
- **Sequence Arrays (`sequence_length=100`, `stride=1`, `int32`):**
  - **Train (`80%`):** `886,436` sequences (`X_train.npy`, `y_train.npy` — `338.15 MB` each; excluded via `.gitignore`, regenerable locally)
  - **Validation (`10%`):** `110,717` sequences (`X_val.npy`, `y_val.npy` — tracked)
  - **Test (`10%`):** `110,717` sequences (`X_test.npy`, `y_test.npy` — tracked, SHA-256 boundary fingerprint `4497644dee827a92`)

Full details: [`docs/dataset.md`](docs/dataset.md) and [`data/README.md`](data/README.md).

## 7. Project Architecture

```mermaid
flowchart LR
    D["Shakespeare Corpus (7,222 rows)"] --> P["Preprocessing & 65-Char Vocab (src/data_preprocessing.py)"]
    P --> S["Contiguous 80:10:10 Sequences (src/sequence_builder.py)"]
    S --> M["LSTM & GRU Models (src/model_factory.py, src/train_models.py)"]
    M --> C["Saved Checkpoints (models/*.keras, *_history.json)"]
    C --> E["Evaluation Suite (src/evaluation.py, results/)"]
    C --> U["Backend Helpers & Compiled Inference (app/ui_helpers.py, src/generation.py)"]
    E --> UI["SIC Neural Text Studio (app/app.py)"]
    U --> UI
```

Detailed module breakdown & sequence diagrams: [`docs/architecture.md`](docs/architecture.md).

## 8. Complete Workflow

1. **Data Preprocessing ([`notebooks/01_data_preprocessing.ipynb`](notebooks/01_data_preprocessing.ipynb)):** Load CSV, strip whitespace/`\r`, assemble `1,108,170`-character corpus, generate `char_to_id.json` & `id_to_char.json`, split contiguously `80:10:10`, and write chunked memmap sequence arrays.
2. **Model Training ([`notebooks/02_lstm_gru_training.ipynb`](notebooks/02_lstm_gru_training.ipynb)):** Build `LSTM_Model` and `GRU_Model`, train with `Adam(0.001)` + `SparseCategoricalCrossentropy(from_logits=True)` + `EarlyStopping(patience=3)` + `ReduceLROnPlateau`, and export `*_best.keras`, `*_final.keras`, and `*_history.json`.
3. **Evaluation ([`notebooks/03_model_evaluation.ipynb`](notebooks/03_model_evaluation.ipynb)):** Verify weight equivalence, score all `110,717` test sequences, benchmark batch forward passes, run temperature diversity experiments (`T=0.5, 1.0, 1.5`), and export CSV/JSON/PNG reports.
4. **Application Serving ([`app/app.py`](app/app.py)):** Load best checkpoints cleanly with `compile=False`, run `@tf.function` sliding-window generation, and visualize evaluation results interactively.

## 9. LSTM and GRU Overview

| Feature | LSTM (`LSTM_Model`) | GRU (`GRU_Model`) |
|---|---|---|
| **Input Layer** | `Input((100,), dtype=int32)` | `Input((100,), dtype=int32)` |
| **Embedding** | `Embedding(65, 128)` (`8,320` params) | `Embedding(65, 128)` (`8,320` params) |
| **Recurrent Layer** | `LSTM(128, return_sequences=True)` (`131,584` params) | `GRU(128, return_sequences=True)` (`99,072` params) |
| **Output Layer** | `Dense(65)` logits (`8,385` params) | `Dense(65)` logits (`8,385` params) |
| **Total Parameters** | `148,289` | `115,777` (`-21.92%`) |

Full architectural specifications: [`docs/model_documentation.md`](docs/model_documentation.md).

## 10. Installation Instructions

### Prerequisites
- Python `3.11` – `3.13` (verified on Python `3.13.17`, Windows)
- `git`

### Clone and Create Virtual Environment

```bash
git clone https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC.git
cd Text-Generation-with-LSTM-GRU---SIC
python -m venv .venv
```

**Activate environment:**

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **Windows (CMD):** `.venv\Scripts\activate.bat`
- **Linux / macOS:** `source .venv/bin/activate`

## 11. Dependency Installation

**Option A — Streamlit UI & Verification Runtime (recommended locally):**

```bash
pip install -r requirements-ui.txt
```

**Option B — Full Environment (preprocessing, Colab notebooks, matplotlib/seaborn evaluation, and UI):**

```bash
pip install -r requirements.txt
```

## 12. Model Artifact Setup

- All trained checkpoints (`models/LSTM_best.keras`, `models/LSTM_final.keras`, `models/GRU_best.keras`, `models/GRU_final.keras`), history JSONs (`models/*_history.json`), vocabulary files (`data/processed/char_to_id.json`, `id_to_char.json`), validation/test arrays (`X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy`), and evaluation outputs (`results/`) are already committed in this repository.
- Only `X_train.npy` and `y_train.npy` (`338.15 MB` each) are excluded by `.gitignore` due to GitHub's `100 MB` file limit. To regenerate the full dataset locally before retraining:

```python
from src.data_preprocessing import preprocess_dataset
from src.sequence_builder import build_all_sequences

cleaned_corpus, _, char_to_id, _ = preprocess_dataset(output_dir="data/processed")
build_all_sequences(cleaned_corpus, char_to_id, output_dir="data/processed")
```

## 13. Application Execution Instructions

Launch **SIC — Neural Text Studio** from the repository root:

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser. See [`docs/streamlit_guide.md`](docs/streamlit_guide.md) for a full walkthrough of controls and pages.

## 14. Model Training Instructions

Once `X_train.npy` and `y_train.npy` are present in `data/processed/`, train locally or on Google Colab GPU via [`notebooks/02_lstm_gru_training.ipynb`](notebooks/02_lstm_gru_training.ipynb) or Python:

```python
from src.model_factory import build_lstm_model, build_gru_model
from src.train_models import load_datasets, train_model

X_train, y_train, X_val, y_val, _, _ = load_datasets("data/processed")
train_model(build_lstm_model(), X_train, y_train, X_val, y_val, model_name="LSTM", output_dir="models")
train_model(build_gru_model(), X_train, y_train, X_val, y_val, model_name="GRU", output_dir="models")
```

## 15. Evaluation & QA Instructions

Run the complete automated QA suite (`unittest`):

```bash
python -m unittest discover -s tests -v
```

To review or inspect the non-training project walkthrough notebook:
- Open [`notebooks/05_project_walkthrough.ipynb`](notebooks/05_project_walkthrough.ipynb)
- Detailed evaluation notebook: [`notebooks/03_model_evaluation.ipynb`](notebooks/03_model_evaluation.ipynb)

## 16. Results and Comparison

Metrics below match [`results/comparison.csv`](results/comparison.csv) across `110,717` test sequences (`fingerprint 4497644dee827a92`):

| Metric | LSTM (`LSTM_best.keras`) | GRU (`GRU_best.keras`) |
|---|---:|---:|
| **Training Loss (best epoch)** | `1.3578` (Epoch 2) | `1.4924` (Epoch 1) |
| **Best Validation Loss** | `1.5376` (Epoch 2) | `1.5455` (Epoch 1) |
| **Test Loss** | `1.8347` | `1.7826` |
| **Test Accuracy** | `0.5032` | `0.5032` |
| **Perplexity** | `6.2635` | `5.9451` |
| **Training Time** | `Unavailable` | `Unavailable` |
| **Total Parameters** | `148,289` | `115,777` |
| **Model File Size** | `1.726 MB (1,810,184 bytes)` | `1.354 MB (1,420,032 bytes)` |
| **Inference Time** | `175.11 s eval \| 1096.87 ms/batch (128 seqs)` | `141.18 s eval \| 1348.23 ms/batch (128 seqs)` |

Detailed analysis: [`docs/evaluation_report.md`](docs/evaluation_report.md).

## 17. Visual Evaluation & Dashboard Charts

The following verified charts generated by [`src/evaluation.py`](src/evaluation.py) are embedded in the **Evaluation & Analytics** page of the Streamlit app (see [`results/README.md`](results/README.md) for all 11 PNGs; interactive UI browser screenshots are documented in [`docs/streamlit_guide.md`](docs/streamlit_guide.md)):

| Training & Validation Curves | Held-Out Test Loss | Generation Diversity vs Temperature |
|---|---|---|
| ![Training vs Validation Loss](results/train_val_loss_curves.png) | ![Test Loss Comparison](results/test_loss_comparison.png) | ![Generation Diversity](results/generation_diversity_comparison.png) |

## 18. Repository Structure

```text
Text-Generation-with-LSTM-GRU---SIC/
│
├── .streamlit/
│   └── config.toml                        # Gemini light theme & Streamlit config
├── app/
│   ├── __init__.py
│   ├── app.py                             # SIC — Neural Text Studio frontend (4 pages)
│   └── ui_helpers.py                      # Validation, caching, @tf.function inference, exports
├── data/
│   ├── README.md
│   └── processed/
│       ├── .gitkeep
│       ├── char_to_id.json                # 65-character -> ID mapping
│       ├── id_to_char.json                # ID -> 65-character mapping
│       ├── X_val.npy / y_val.npy          # Tracked validation sequence arrays (110,717 x 100)
│       └── X_test.npy / y_test.npy        # Tracked test sequence arrays (110,717 x 100)
├── docs/
│   ├── architecture.md                    # System architecture & Mermaid diagrams
│   ├── dataset.md                         # Dataset specs, vocabulary & splitting workflow
│   ├── evaluation_report.md               # Quantitative comparison & diversity analysis
│   ├── model_documentation.md             # LSTM/GRU layers, training setup & checkpoints
│   ├── streamlit_guide.md                 # UI user guide & feature documentation
│   ├── QA_Report.md                       # Complete QA execution report
│   ├── test_cases.md                      # Test case traceability matrix
│   ├── project_links.md                   # Internal & external reference links
│   ├── problem_statement.md
│   ├── methodology_summary.md
│   ├── PROJECT_DECISIONS.md
│   └── meeting_notes.md
├── models/
│   ├── README.md
│   ├── LSTM_best.keras / LSTM_final.keras / LSTM_history.json
│   └── GRU_best.keras / GRU_final.keras / GRU_history.json
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_lstm_gru_training.ipynb
│   ├── 03_model_evaluation.ipynb
│   ├── 04_model_testing.ipynb             # Reserved team testing placeholder
│   └── 05_project_walkthrough.ipynb       # Complete executed walkthrough notebook
├── results/
│   ├── README.md
│   ├── comparison.csv
│   ├── lstm_gru_comparison_metrics
│   ├── lstm_gru_generation_analysis
│   └── *.png                              # 11 300-DPI evaluation charts
├── src/
│   ├── data_preprocessing.py
│   ├── sequence_builder.py
│   ├── model_factory.py
│   ├── train_models.py
│   ├── generation.py
│   └── evaluation.py
├── tests/
│   ├── test_app_integration.py            # Streamlit AppTest, validation, & @tf.function equivalence tests
│   └── test_pipeline_and_qa.py            # Pipeline, model, evaluation, & documentation QA tests
├── .gitignore
├── requirements.txt
├── requirements-ui.txt
└── README.md
```

## 19. Team Contributions

| Team Member | Branch | Role & Contributions |
|---|---|---|
| **Keerthan** | `feature/streamlit-ui` | **Team Lead / UI & Integration:** Designed **SIC Neural Text Studio**, `@tf.function` sliding-window optimization (`ui_helpers.py`), prompt validation, UI integration tests |
| **Deepraj** | `feature/model-engine` | **Model Engine:** Implemented `src/model_factory.py`, `src/train_models.py`, `src/generation.py`, and Colab GPU training pipeline |
| **Aditi** | `feature/data-pipeline` | **Data Pipeline:** Implemented `src/data_preprocessing.py`, `src/sequence_builder.py`, 65-character vocabulary, `80:10:10` memmap arrays |
| **Deepthi** | `feature/evaluation` | **Model Evaluation:** Implemented `src/evaluation.py`, held-out test metrics, weight checks, diversity analysis, and 11 comparison charts |
| **Bharath** | `feature/docs-qa` | **Documentation & QA:** Repository cleanup, full technical documentation suite, walkthrough notebook, QA testing, and final polishing |

## 20. Limitations

- **Strict 65-Character Vocabulary:** No unknown `<UNK>` token exists; out-of-vocabulary characters (e.g., quotes `"`, tabs, digits other than `'3'`) are rejected safely rather than substituted.
- **Early Validation Overfitting:** With `stride=1`, validation loss reaches minimum at Epoch 1 (GRU) and Epoch 2 (LSTM) before diverging from training loss.
- **Character-Level Horizon:** Stateless 100-character context windows recompute full sequence steps per character and do not model global plot consistency across long passages.
- **Missing Training Duration Log:** Wall-clock training times were not recorded during training (`Unavailable`).

## 21. Future Enhancements

- Add dropout/recurrent regularization and experiment with larger sequence windows or subword tokenization (BPE).
- Record automated per-epoch and total training duration telemetry in `src/train_models.py`.
- Explore optional quantized inference or stateful caching verified against exact baseline logits.
- Host a live cloud deployment (e.g., Streamlit Community Cloud) using `requirements-ui.txt`.

## 22. Acknowledgements and References

- Samsung Innovation Campus (SIC) instructors and Team D collaborators.
- Dataset: [`sarnab/Shakespeare_Corpus`](https://huggingface.co/datasets/sarnab/Shakespeare_Corpus) on Hugging Face.
- Frameworks: TensorFlow/Keras, NumPy, Pandas, Altair, Matplotlib, and Streamlit.
- QA Documentation: [`docs/QA_Report.md`](docs/QA_Report.md) and [`docs/test_cases.md`](docs/test_cases.md).
