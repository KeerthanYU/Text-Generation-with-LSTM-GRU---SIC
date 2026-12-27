# Text-Generation-with-LSTM-GRU---SIC

**Character-Level Text Generation Using LSTM and GRU**

---

## Project Overview

This project focuses on character-level text generation using **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** neural network architectures.

The models will learn patterns from training text and generate new text based on user-provided seed text.

##  Objectives

- Understand character-level text generation.
- Implement LSTM and GRU architectures.
- Compare the performance of both models.
- Experiment with temperature-based text generation.
- Build an interactive Streamlit application.

##  Technology Stack

- Python
- TensorFlow / Keras
- Hugging Face Datasets
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Google Colab
- Git and GitHub

##  Project Structure

```text
Text-Generation-with-LSTM-GRU---SIC/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── __init__.py
│   ├── app.py
│   └── ui_helpers.py
│
├── data/
│   ├── README.md
│   └── processed/
│       ├── char_to_id.json
│       └── id_to_char.json
│
├── docs/
│   ├── problem_statement.md
│   ├── methodology_summary.md
│   ├── test_cases.md
│   ├── meeting_notes.md
│   ├── project_links.md
│   └── PROJECT_DECISIONS.md
│
├── models/
│   ├── GRU_best.keras
│   ├── GRU_final.keras
│   ├── GRU_history.json
│   ├── LSTM_best.keras
│   ├── LSTM_final.keras
│   ├── LSTM_history.json
│   └── README.md
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_lstm_gru_training.ipynb
│   ├── 03_model_evaluation.ipynb
│   ├── 04_model_testing.ipynb
│   └── 05_project_walkthrough.ipynb
│
├── results/
│   ├── comparison.csv
│   ├── lstm_gru_comparison_metrics
│   ├── lstm_gru_generation_analysis
│   └── *.png (11 evaluation comparison charts)
│
├── src/
│   ├── data_preprocessing.py
│   ├── sequence_builder.py
│   ├── model_factory.py
│   ├── train_models.py
│   ├── generation.py
│   └── evaluation.py
│
├── tests/
│   └── test_app_integration.py
│
├── .gitignore
├── requirements-ui.txt
├── requirements.txt
└── README.md
```

##  Team Responsibilities

| Team Member | GitHub Branch | Responsibility |
|---|---|---|
| Keerthan | `feature/streamlit-ui` | Streamlit UI and Integration |
| Deepraj | `feature/model-engine` | LSTM and GRU Implementation |
| Aditi | `feature/data-pipeline` | Dataset Processing |
| Deepthi | `feature/evaluation` | Model Evaluation |
| Bharath | `feature/docs-qa` | Documentation and Quality Assurance |

##  Git Workflow

The project follows a feature-branch development workflow.

| Branch | Purpose |
|---|---|
| `main` | Stable and final project version |
| `develop` | Integration branch |
| `feature/*` | Individual development branches |

### Development Guidelines

1. Each team member works on their assigned feature branch.
2. Commit changes regularly with meaningful commit messages.
3. Push changes to the respective remote feature branch.
4. Create Pull Requests targeting `develop`.
5. Review and test changes before merging.
6. Merge the completed and tested `develop` branch into `main`.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd Text-Generation-with-LSTM-GRU---SIC
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

**For running the Streamlit UI only (recommended on local Windows):**

```bash
pip install -r requirements-ui.txt
```

**For full training, preprocessing, and notebook execution:**

```bash
pip install -r requirements.txt
```

### 6. Launch the Streamlit Application

Run from the repository root:

```bash
streamlit run app/app.py
```

The application loads the trained checkpoints (`models/LSTM_best.keras`, `models/GRU_best.keras`), vocabulary mappings (`data/processed/char_to_id.json`, `data/processed/id_to_char.json`), and evaluation artifacts (`results/`), and provides interactive single-model generation, side-by-side LSTM vs GRU comparison, and an evaluation dashboard.

### 7. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

##  Project Status

**Current Stage:** Streamlit UI & Integration Implemented (Verification Completed on `feature/streamlit-ui`)

- Data preprocessing pipeline, sequence preparation, and 65-character vocabulary mappings (`char_to_id.json`, `id_to_char.json`) are complete.
- Trained LSTM (`148,289` params) and GRU (`115,777` params) checkpoints and evaluation metrics/charts are integrated.
- The Streamlit application (`app/app.py`, `app/ui_helpers.py`) and automated integration tests (`tests/test_app_integration.py`) are implemented and verified.

---

##  License

License information will be added as the project progresses.