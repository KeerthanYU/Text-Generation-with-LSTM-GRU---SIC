# Test Cases

## Project: Text Generation Using LSTM and GRU

The following test cases will be used to verify
the functionality and reliability of the system.

| ID | Test Scenario | Input | Expected Result |
|----|---------------|-------|-----------------|
| TC01 | Dataset loading | Valid text dataset | Dataset loads successfully |
| TC02 | Empty dataset | Empty file | Appropriate error is displayed |
| TC03 | Text preprocessing | Raw text | Cleaned and processed text |
| TC04 | Character encoding | Text characters | Characters converted into numerical values |
| TC05 | Sequence generation | Encoded text | Valid input-target sequences generated |
| TC06 | LSTM training | Training dataset | LSTM model trains successfully |
| TC07 | GRU training | Training dataset | GRU model trains successfully |
| TC08 | Model saving | Trained model | Model is saved successfully |
| TC09 | Model loading | Saved model | Model loads successfully |
| TC10 | Valid seed input | Non-empty text | Generated text is displayed |
| TC11 | Empty seed input | Empty string | Input validation message displayed |
| TC12 | Model selection | LSTM / GRU | Selected model generates text |
| TC13 | Generation length | Valid output length | Requested number of characters generated |
| TC14 | Invalid generation length | Zero or negative value | Validation error displayed |
| TC15 | Model comparison | Same seed text | Both model outputs displayed |
| TC16 | Application execution | Streamlit application | Interface loads successfully |

## Evaluation Criteria

The models will be evaluated based on:

1. Training and validation loss.
2. Text generation quality.
3. Coherence of generated text.
4. Training time.
5. Inference time.
6. Comparison between LSTM and GRU.

## Test Status

Test cases will be updated as implementation progresses.

| Status | Meaning |
|--------|---------|
| Pending | Not yet tested |
| Passed | Expected result achieved |
| Failed | Unexpected result observed |