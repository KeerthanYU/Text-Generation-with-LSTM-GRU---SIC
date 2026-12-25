# Trained Models

This directory contains the trained LSTM and GRU models developed for the **Text Generation with LSTM and GRU** project under the SIC program.

Both models use character-level text generation and were trained using the project's Shakespeare dataset and preprocessing pipeline.

## Model Files

| File | Description |
|---|---|
| `LSTM_best.keras` | LSTM model checkpoint with the best validation performance |
| `LSTM_final.keras` | LSTM model saved at the end of training |
| `LSTM_history.json` | LSTM training history, including loss and accuracy |
| `GRU_best.keras` | GRU model checkpoint with the best validation performance |
| `GRU_final.keras` | GRU model saved at the end of training |
| `GRU_history.json` | GRU training history, including loss and accuracy |

## Model Architecture

Both models use:
- Character-level input sequences of length 100
- Embedding dimension: 128
- Hidden units: 128
- Output vocabulary size: 65 characters
- Dense output layer for next-character prediction

## Loading a Trained Model

The models can be loaded using TensorFlow/Keras:

```python
from tensorflow.keras.models import load_model

lstm_model = load_model("models/LSTM_best.keras")
gru_model = load_model("models/GRU_best.keras")
```

Ensure TensorFlow is installed before loading the models.

## Training and Evaluation

The models were trained and evaluated using the project's training pipeline.

Refer to:

- `notebooks/02_lstm_gru_training.ipynb` for the training workflow and execution outputs.
- `src/model_factory.py` for model architecture definitions.
- `src/train_models.py` for the training pipeline.
- `src/evaluation.py` for model evaluation.
- `src/generation.py` for text generation.

Evaluation metrics and model comparisons are documented in the notebook and the project's results artifacts.

## Notes

- `best` checkpoints represent the best validation checkpoint selected during training.
- `final` checkpoints represent the models saved at the end of training.
- Training history files contain the recorded training metrics.
- The vocabulary mappings and preprocessing configuration must be consistent with those used during training.
