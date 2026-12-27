# Test Cases

## Project: Character-Level Text Generation Using LSTM and GRU (`SIC — Neural Text Studio`)

The following test cases verify dataset integrity, preprocessing, sequence building, model checkpoints, text generation, evaluation, documentation links, and the Streamlit frontend.

| ID | Category | Test Scenario | Expected Result | Verification Source & Status |
|----|----------|---------------|-----------------|------------------------------|
| TC01 | Dataset | Hugging Face dataset loading (`sarnab/Shakespeare_Corpus`) | `7,222` records loaded, `0` missing values | **PASS** ([`notebooks/01_data_preprocessing.ipynb`](../notebooks/01_data_preprocessing.ipynb)) |
| TC02 | Dataset | Text cleaning & empty/null handling | Null/empty strings dropped, `\r` removed, duplicates kept | **PASS** (`tests/test_pipeline_and_qa.py`) |
| TC03 | Preprocessing | Character vocabulary & bijection (`65` tokens) | Contiguous `0..64` exact inverse mappings | **PASS** (`tests/test_app_integration.py`, `tests/test_pipeline_and_qa.py`) |
| TC04 | Preprocessing | Character encoding & unknown-char rejection | Valid text encodes; unknown char raises `ValueError` | **PASS** (`tests/test_pipeline_and_qa.py`) |
| TC05 | Sequences | Contiguous `80:10:10` split & `(N, 100)` shift check | `X[:, 1:] == y[:, :-1]`, `dtype=int32`, `X_val`/`X_test` `(110717, 100)` | **PASS** (`tests/test_pipeline_and_qa.py`) |
| TC06 | Models | `LSTM_Model` & `GRU_Model` architectures | `(None, 100) -> (None, 100, 65)`, `148,289` & `115,777` params | **PASS** (`tests/test_app_integration.py`, `tests/test_pipeline_and_qa.py`) |
| TC07 | Checkpoints | `*_best.keras` vs `*_final.keras` weight check | `6` weight tensors identical (`max_abs_diff = 0.0`) | **PASS** (`tests/test_pipeline_and_qa.py`, [`results/lstm_gru_comparison_metrics`](../results/lstm_gru_comparison_metrics)) |
| TC08 | Inference | `@tf.function` compiled logits equivalence | Matches eager baseline (`rtol=1e-5, atol=1e-5`) | **PASS** (`tests/test_app_integration.py`) |
| TC09 | Generation | Baseline `src.generation` & fallback safety | Exact generated length, vocab subset, automatic fallback | **PASS** (`tests/test_app_integration.py`, `tests/test_pipeline_and_qa.py`) |
| TC10 | Generation | Seed reproducibility & parameter bounds | Seed `42` deterministic; invalid temp/length/seed rejected | **PASS** (`tests/test_app_integration.py`) |
| TC11 | Validation | Empty & unsupported prompt characters | CRLF normalized cleanly; invalid prompts blocked | **PASS** (`tests/test_app_integration.py`) |
| TC12 | Streamlit UI | Startup & CSS `<style>` integrity | Valid single `<style>` (`allow_html=True`), no raw text leakage | **PASS** (`tests/test_app_integration.py`, live WebSocket probe) |
| TC13 | Streamlit UI | LSTM, GRU, & Compare Both workflows | Outputs rendered with metadata, Copy popover, & `.txt` exports | **PASS** (`tests/test_app_integration.py`) |
| TC14 | Streamlit UI | Navigation, history restore, & reset | All 4 pages load; `Recent` restores; `Clear`/`+ New` reset | **PASS** (`tests/test_app_integration.py`) |
| TC15 | Evaluation | Evaluation metrics & all 11 PNG graphs | `comparison.csv`, histories, 4 Altair plots, & 11 PNGs load cleanly | **PASS** (`tests/test_app_integration.py`) |
| TC16 | Error Handling | Missing model artifact simulation | Graceful UI error alert without uncaught exception | **PASS** (`tests/test_app_integration.py`) |
| TC17 | Docs & QA | Relative Markdown links & `requirements*.txt` | Zero broken links; zero duplicate package declarations | **PASS** (`tests/test_pipeline_and_qa.py`) |

---

## Live Interactive Runtime Note

- Live HTTP `GET /` (`200`) and WebSocket `/_stcore/stream` rendering have been verified against `streamlit run app/app.py`.
- Full automated results are summarized in [`docs/QA_Report.md`](QA_Report.md).
