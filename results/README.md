# Evaluation Results Directory

This directory contains all committed quantitative evaluation metrics, generation experiments, and comparison visualizations produced by [`src/evaluation.py`](../src/evaluation.py) and [`notebooks/03_model_evaluation.ipynb`](../notebooks/03_model_evaluation.ipynb).

---

## Structured Data Deliverables

| File | Format | Description |
|---|---|---|
| [`comparison.csv`](comparison.csv) | CSV | Side-by-side summary table across 9 project metrics (`LSTM` vs `GRU`) |
| [`lstm_gru_comparison_metrics`](lstm_gru_comparison_metrics) | UTF-8 JSON *(extensionless filename preserved for compatibility)* | Detailed test loss, accuracy, perplexity, file sizes, weight diff checks (`best` vs `final`), batch forward-pass timings, and history summaries |
| [`lstm_gru_generation_analysis`](lstm_gru_generation_analysis) | UTF-8 JSON *(extensionless filename preserved for compatibility)* | Reproducible 300-character generation outputs and diversity statistics across `T = 0.5, 1.0, 1.5` |

> **Important:** `app/ui_helpers.py` and `tests/test_app_integration.py` reference `lstm_gru_comparison_metrics` and `lstm_gru_generation_analysis` by their exact committed names without a `.json` suffix. Do not rename them without updating those callers.

---

## Evaluation Visualizations (11 Charts, 300-DPI PNG)

| Chart File | Evaluation Tab (Streamlit) | Description |
|---|---|---|
| [`training_loss_comparison.png`](training_loss_comparison.png) | Training & Convergence | LSTM vs GRU training loss progression across epochs |
| [`validation_loss_comparison.png`](validation_loss_comparison.png) | Training & Convergence | LSTM vs GRU validation loss progression highlighting best epochs |
| [`train_val_loss_curves.png`](train_val_loss_curves.png) | Training & Convergence | Side-by-side training vs validation loss overfitting diagnostic |
| [`train_val_accuracy_curves.png`](train_val_accuracy_curves.png) | Training & Convergence | Training vs validation character-level accuracy progression |
| [`test_loss_comparison.png`](test_loss_comparison.png) | Model Comparison | Held-out test loss on `110,717` sequences (`1.8347` vs `1.7826`) |
| [`test_accuracy_comparison.png`](test_accuracy_comparison.png) | Model Comparison | Held-out character accuracy (`0.5032` vs `0.5032`) |
| [`perplexity_comparison.png`](perplexity_comparison.png) | Model Comparison | Perplexity = `exp(test_loss)` (`6.2635` vs `5.9451`) |
| [`parameter_comparison.png`](parameter_comparison.png) | Model Comparison | Trainable parameter count (`148,289` vs `115,777`) |
| [`model_file_size_comparison.png`](model_file_size_comparison.png) | Model Comparison | `.keras` checkpoint disk footprint (`1.726 MB` vs `1.354 MB`) |
| [`generation_diversity_comparison.png`](generation_diversity_comparison.png) | Diversity & Sampling | Word Type-Token Ratio (TTR) and 3-gram repetition across `T=0.5, 1.0, 1.5` |
| [`inference_time_comparison.png`](inference_time_comparison.png) | Diagnostics & All Graphs | Full `110,717`-sequence test evaluation duration (`175.11 s` vs `141.18 s`) |
