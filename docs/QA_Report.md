# Quality Assurance Report — SIC Neural Text Studio

**Project:** Character-Level Neural Text Generation using LSTM and GRU (`KeerthanYU/Text-Generation-with-LSTM-GRU---SIC`)  
**Scope:** End-to-End Repository Audit, Data/Model/Evaluation Pipeline QA, Streamlit UI Integration QA, Dependency & Documentation Verification

---

## 1. QA Objectives

1. Verify data cleaning, 65-character bijection, contiguous `80:10:10` splitting, and sequence array alignment (`X[:, 1:] == y[:, :-1]`).
2. Confirm trained Keras checkpoints (`LSTM_best.keras`, `GRU_best.keras`, `*_final.keras`) match model architecture specs (`148,289` and `115,777` params) and exhibit `max_abs_diff = 0.0` between `best` and `final`.
3. Validate numerical equivalence (`rtol=1e-5, atol=1e-5`) between baseline eager execution and `@tf.function` sliding-window inference, plus automatic fallback resilience.
4. Verify all four pages of **SIC — Neural Text Studio** (`New Generation`, `Model Comparison`, `Evaluation & Analytics`, `About Project`), CSS `<style>` integrity, prompt validation, `.txt` exports, error handling, and all `11` evaluation charts.
5. Verify documentation completeness, zero broken relative Markdown links, dependency consistency, and clean Git status.

---

## 2. Testing Environment

| Component | Verified Value |
|---|---|
| **Operating System** | Windows (local workspace execution) |
| **Python** | `3.13.17` |
| **TensorFlow / Keras** | `tensorflow==2.22.0` / `keras==3.16.0` |
| **Streamlit / Altair** | `streamlit==1.52.1` / `altair==6.0.0` |
| **NumPy / Pandas / Pillow** | `numpy==2.3.2` / `pandas==2.3.1` / `pillow==11.3.0` |
| **Jupyter / nbformat** | `jupyter==1.1.1` / `nbformat==5.11.1` |
| **Test Framework** | Python built-in `unittest` (`tests/test_app_integration.py`, `tests/test_pipeline_and_qa.py`) |

---

## 3. Test Suites Executed & Verified Coverage

### A. `tests/test_app_integration.py` (`11` test methods)
1. **Vocabulary & Validation (`TestVocabularyAndValidation`):**
   - `test_vocabulary_size_and_bijectivity`: Exact 65-character sorted set, `0..64` bijective inverse checks, constant alignment across `src.model_factory`, `src.evaluation`, `src.generation`.
   - `test_preset_prompts_are_valid`: Verifies all 3 evaluation seed prompts from `src.evaluation.DEFAULT_SEED_PROMPTS`.
   - `test_backend_parameter_validation`: Enforces model names, integer length (`50..500`), finite temperature (`0.2..1.5`), and optional seed validation.
   - `test_prompt_validation_and_padding`: Empty/whitespace blocking, unsupported char reporting (`"`, `1`, `2`, `\t`), CRLF→LF normalization, space left-padding, and trailing-100 truncation.
2. **Model Compatibility, Equivalence & Export (`TestModelsEquivalenceAndGeneration`):**
   - `test_model_shapes_and_parameter_counts`: Confirms `(None, 100) -> (None, 100, 65)`, `148,289` (LSTM), `115,777` (GRU).
   - `test_compiled_logits_numerical_equivalence`: Tests custom prompt + held-out `X_test.npy[0]` and `X_test.npy[5000]` windows against eager baseline (`np.allclose` within `1e-5`).
   - `test_optimized_generation_matches_baseline_and_reproduces`: Confirms bit-exact seeded outputs matching baseline `src.generation.generate_text` across LSTM & GRU.
   - `test_fallback_to_baseline_on_compiled_error`: Simulates `@tf.function` tracing failure and verifies clean fallback to `baseline_src_generation`.
   - `test_evaluation_bundle_and_download_formatting`: Confirms `comparison.csv` `(9, 3)`, both training histories, all `11` PNG chart paths, and `.txt` export metadata formatting.
3. **End-to-End Streamlit UI (`TestStreamlitAppEndToEnd`):**
   - `test_app_import_with_app_dir_first_in_sys_path`: Simulates `streamlit run app/app.py` module path ordering cleanly.
   - `test_streamlit_ui_flows_and_error_handling`: Exercises CSS `<style>` (`allow_html=True`, zero `4`-space code-block lines, zero stray escapes), starter prompt chips, `Randomize` seed, LSTM/GRU/Compare Both runs, `Copy` popovers (`st.code`), `.txt` downloads, `Recent` history restore, `Clear history`, invalid prompt button disable, graceful `FileNotFoundError` UI handling, `Model Comparison`, `Evaluation & Analytics` (4 tabs, 4 Altair charts, `22` image elements across tabs + continuous gallery, `Unavailable` training-time display), `About Project`, and `+ New generation` reset.

### B. `tests/test_pipeline_and_qa.py` (`8` test methods)
1. **Data & Sequence Pipeline (`TestDataAndSequencePipelineQA`):**
   - `test_clean_build_vocab_and_encode`: Tests `clean_text()`, `build_vocabulary()`, `create_mappings()`, `encode_text()`, duplicate preservation, and unknown/empty `ValueError` checks *(executed with stubbed `datasets` import when `datasets` package is absent in the UI environment)*.
   - `test_split_corpus_and_create_sequences`: Verifies contiguous `80:10:10` split boundary reconstruction and `(N, 100)` `int32` shifted sequence generation.
   - `test_committed_val_and_test_sequence_arrays`: Validates committed `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy` (`(110717, 100)`, `int32`, shift check, vocabulary ID bounds `0..64`, and `4497644dee827a92` SHA-256 fingerprint).
2. **Model & Evaluation QA (`TestModelAndEvaluationQA`):**
   - `test_model_factory_and_checkpoint_equivalence`: Verifies `build_lstm_model()` / `build_gru_model()` and `best` vs `final` checkpoint equality (`max_abs_diff = 0.0`).
   - `test_baseline_generation_and_validation_errors`: Exercises `src.generation.generate_text()` directly for both models plus empty seed / `temperature=0` / invalid character errors.
   - `test_evaluation_calculations_and_histories`: Verifies `calculate_perplexity()`, `summarize_history()` (`best_epoch`: 2 LSTM, 1 GRU), and `evaluate_generated_text()`.
3. **Documentation & Dependency Integrity (`TestDocsAndRepositoryConsistencyQA`):**
   - `test_required_documentation_and_relative_links`: Verifies existence/non-emptiness of all required docs and resolves every relative Markdown link/image across all `.md` files in the repository.
   - `test_requirements_have_no_duplicates`: Checks `requirements.txt` and `requirements-ui.txt` for duplicate entries and core runtime coverage.

### C. Additional Execution Checks
- **Walkthrough Notebook Execution:** Executed all 8 code cells of [`notebooks/05_project_walkthrough.ipynb`](../notebooks/05_project_walkthrough.ipynb) via `jupyter nbconvert --execute` (`0` errors, verified outputs and embedded chart renders).
- **Live Server Verification:** Verified `streamlit run app/app.py` via WebSocket `/_stcore/stream` probe in earlier UI verification (`GET /` HTTP `200`, `44` `ForwardMsg` frames, `errors=[]`).

---

## 4. Test Execution Summary

Run command:

```bash
python -m unittest discover -s tests -v
```

- **Total automated test methods executed after final documentation & cleanup:** `19` (`11` in `test_app_integration.py` + `8` in `test_pipeline_and_qa.py`)
- **Passed:** `19` (`0` failures, `0` errors, `0` skipped)

---

## 5. Known Limitations & Notes

1. **Offline / UI Environment Scope:** Hugging Face `datasets` (`load_shakespeare_dataset()`) and large training arrays (`X_train.npy`, `y_train.npy`, `338.15 MB` each, gitignored) are validated via [`notebooks/01_data_preprocessing.ipynb`](../notebooks/01_data_preprocessing.ipynb) and [`data/README.md`](../data/README.md) rather than re-downloaded inside offline unit tests; `src.data_preprocessing` module import uses a lightweight `datasets` stub if `datasets` is omitted in UI-only environments.
2. **Browser Screenshot Scope:** Headless Chrome DevTools screenshots could not be attached directly because Chrome remote debugging (`DevToolsActivePort`) was inactive on the host; interactive visual layout should be spot-checked in a browser via `streamlit run app/app.py`.
3. **Training Duration Telemetry:** Training time in `results/comparison.csv` remains `Unavailable` because `src/train_models.py` did not persist wall-clock timing.

---

## 6. Final QA Conclusion

**PASS — Submission Ready.** All automated backend, preprocessing, checkpoint, generation-equivalence, documentation link, and Streamlit UI integration tests pass cleanly with zero unverified claims and preserved model/evaluation artifacts.
