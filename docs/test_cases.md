# Test Cases

## Project: Text Generation Using LSTM and GRU

The following test cases will be used to verify
the functionality and reliability of the system.

| ID | Test Scenario | Input | Expected Result | Status |
|----|---------------|-------|-----------------|---|
| TC01 | Dataset loading | Valid text dataset | Dataset loads successfully | Passed (Notebook 01) |
| TC02 | Empty dataset | Empty file | Appropriate error is displayed | Pending |
| TC03 | Text preprocessing | Raw text | Cleaned and processed text | Passed (Notebook 01) |
| TC04 | Character encoding | Text characters | Characters converted into numerical values | Passed (Verified in `tests/test_app_integration.py`) |
| TC05 | Sequence generation | Encoded text | Valid input-target sequences generated | Passed (Notebook 01) |
| TC06 | LSTM training | Training dataset | LSTM model trains successfully | Passed (Notebook 02 / `models/LSTM_best.keras`) |
| TC07 | GRU training | Training dataset | GRU model trains successfully | Passed (Notebook 02 / `models/GRU_best.keras`) |
| TC08 | Model saving | Trained model | Model is saved successfully | Passed (`models/*_best.keras`) |
| TC09 | Model loading | Saved model | Model loads successfully | Passed (`tests/test_app_integration.py`) |
| TC10 | Valid seed input | Non-empty text | Generated text is displayed | Passed (`tests/test_app_integration.py`) |
| TC11 | Empty seed input | Empty string | Input validation message displayed | Passed (`tests/test_app_integration.py`) |
| TC12 | Model selection | LSTM / GRU | Selected model generates text | Passed (`tests/test_app_integration.py`) |
| TC13 | Generation length | Valid output length | Requested number of characters generated | Passed (`tests/test_app_integration.py`) |
| TC14 | Invalid generation length | Zero or negative value | Validation error displayed | Passed (`tests/test_app_integration.py`) |
| TC15 | Model comparison | Same seed text | Both model outputs displayed | Passed (`tests/test_app_integration.py`) |
| TC16 | Application execution | Streamlit application | Interface loads successfully | Passed (`AppTest` + live WebSocket check) |

## Evaluation Criteria

The models will be evaluated based on:

1. Training and validation loss.
2. Text generation quality.
3. Coherence of generated text.
4. Training time.
5. Inference time.
6. Comparison between LSTM and GRU.

## Test Status

Test cases `TC04` and `TC09`–`TC16` were executed and verified on `feature/streamlit-ui` via `python -m unittest discover -s tests -v` (`11` test methods passing, including Streamlit `AppTest` flows) and a live `streamlit run app/app.py` WebSocket execution check.

| Status | Meaning |
|--------|---------|
| Pending | Not yet tested |
| Passed | Expected result achieved |
| Failed | Unexpected result observed |