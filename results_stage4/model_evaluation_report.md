# Stage 4 — Comprehensive Four-Model Evaluation Report

Evaluation of all four checkpoints (**LSTM 1.0**, **GRU 1.0**, **LSTM 2.0**, **GRU 2.0**) without retraining, weight alteration, or character substitution. All timings were measured on `Windows-11-10.0.26300-SP0` (`TensorFlow 2.22.0`, CPU execution).

---

## 1. Fair Evaluation Methodology & Regimes

Version 1.0 (`65`-char Shakespeare vocabulary, sequence length `100`) and Version 2.0 (`96`-char multi-domain vocabulary, sequence length `160`) optimize over different output head sizes and dataset mixtures. Presenting native test losses from those two splits side-by-side without context would be misleading. Therefore this evaluation strictly separates **three complementary views**:

1. **Native Held-Out Benchmarks (Regime A):** Each version is evaluated strictly on its own held-out test split (`data/processed/X_test.npy` = `110,717` sequences for 1.0; `data/processed_enhanced/X_test.npy` = `200,285` sequences for 2.0). Best used to compare **LSTM vs GRU within the same generation**.
2. **Leak-Free Common Shared-Vocabulary Subset (Regime B):** Constructed dynamically from `data/processed_enhanced/X_test.npy` (`200,285` rows) by keeping only sequences whose inputs and targets fall strictly within IDs `0..64` (`125,562` rows; zero character stripping/coercion) and excluding `37,299` sequences overlapping Version 1.0's `train`/`val` arrays across 100-char windows. The remaining **`88,263` strictly unseen sequences** feed uncorrupted 100-char suffixes `X[:, 60:]` to Version 1.0 and uncorrupted 160-char sequences `X[:, :]` to Version 2.0 to predict identical targets (`t=60..159` and `t=159`). *Caveat:* Version 1.0 has `65`-way logits and is out-of-domain on modern English text, whereas Version 2.0 has `96`-way logits and in-domain exposure plus 60 extra characters of context.
3. **Controlled Prompt Generation & Speed Suite (Regime C):** Benchmarks CPU inference latency, compiled `@tf.function` generation throughput (`chars/sec`), and multi-temperature lexical diversity/repetition metrics.

---

## 2. Four-Model Quantitative Summary

| Metric | LSTM 1.0 (`LSTM_best.keras`) | GRU 1.0 (`GRU_best.keras`) | LSTM 2.0 (`lstm_enhanced.keras`) | GRU 2.0 (`gru_enhanced.keras`) |
|---|---:|---:|---:|---:|
| **Vocabulary Size** | 65 chars | 65 chars | 96 chars | 96 chars |
| **Context Length** | 100 chars | 100 chars | 160 chars | 160 chars |
| **Trainable Parameters** | 148,289 | 115,777 | 156,256 | 123,744 |
| **Checkpoint Size (.keras)** | 1.726 MB | 1.354 MB | 1.818 MB | 1.445 MB |
| **Best Validation Loss** | 1.5376 (ep 2) | 1.5455 (ep 1) | 1.5460 (ep 11) | 1.5702 (ep 7) |
| **Training Duration** | Unavailable | Unavailable | 1455.25 s (24.25 min) | 1206.22 s (20.10 min) |
| **Native Held-Out Test Loss** *(different test sets!)* | 1.8347 | 1.7826 | 1.5583 | 1.5798 |
| **Native Held-Out Accuracy** | 0.5032 (50.32%) | 0.5032 (50.32%) | 0.5582 (55.82%) | 0.5534 (55.34%) |
| **Native Held-Out Perplexity** | 6.2635 | 5.9450 | 4.7507 | 4.8541 |
| **Common Leak-Free Loss (`t=60..159`)** | 2.1956 | 2.1283 | 1.3956 | 1.4178 |
| **Common Leak-Free Acc (`t=60..159`)** | 43.82% | 44.46% | 59.27% | 58.91% |
| **Common Final Next-Char Loss (`t=159`)** | 2.1933 | 2.1164 | 1.4015 | 1.4248 |
| **Common Final Next-Char Acc (`t=159`)** | 44.26% | 45.00% | 59.15% | 58.76% |
| **Batch Forward Pass (`bs=128`)** | 223.88 ms | 262.83 ms | 325.22 ms | 429.91 ms |
| **Single Step Compiled (`bs=1`)** | 2.34 ms | 3.07 ms | 4.17 ms | 4.72 ms |
| **Compiled Gen Speed (CPU)** | 265.6 chars/s | 222.6 chars/s | 181.9 chars/s | 160.7 chars/s |

![Four-Model Comparison Summary](model_comparison_metrics.png)

---

## 3. Within-Generation Architecture Comparisons (LSTM vs GRU)

### A. Version 1.0 — Shakespeare Baseline (`110,717` Test Sequences, `65`-Char Vocab)

- **Predictive Quality:** `GRU 1.0` achieved lower held-out test loss (`1.7826` vs `1.8347`) and lower perplexity (`5.9450` vs `6.2635`), while test accuracy is effectively tied (`50.32%` vs `50.32%`).
- **Parameter & Footprint Efficiency:** `GRU 1.0` uses `115,777` parameters vs `148,289` for `LSTM 1.0` (**21.92% fewer parameters**) and a smaller checkpoint (`1.354 MB` vs `1.726 MB`).
- **Inference Speed (CPU):** Batch forward pass (`128` seqs) is faster for `LSTM 1.0` (`223.9 ms` vs `262.8 ms`), and autoregressive compiled `@tf.function` generation throughput is higher for `LSTM 1.0` (`265.6` vs `222.6 chars/s`), consistent with CPU gate kernel fusion differences in Keras/oneDNN.

### B. Version 2.0 — Enhanced Multi-Domain (`200,285` Test Sequences, `96`-Char Vocab)

- **Predictive Quality:** With expanded vocabulary (`96` chars) and longer context (`160` chars), **`LSTM 2.0` outperformed `GRU 2.0`** on the multi-domain held-out test split: test loss `1.5583` vs `1.5798`, accuracy `55.82%` vs `55.34%`, and perplexity `4.7507` vs `4.8541`.
- **Training & Capacity Dynamics:** On Colab Tesla T4, `LSTM 2.0` converged over `12` epochs (`1,455.25 s`, best epoch `11`, `best_val_loss=1.5460`) while `GRU 2.0` triggered early stopping at epoch `10` (`1,206.22 s`, best epoch `7`, `best_val_loss=1.5702`). The separate memory cell + forget gate in `LSTM 2.0` (`156,256` vs `123,744` params, +26.3%) appears to carry richer cross-domain style shifts over 160-character windows.
- **Inference Speed (CPU):** Both Version 2.0 models process 60% longer sequences (`160` vs `100` steps) per step, so `LSTM 2.0` generates at `181.9 chars/s` vs `160.7 chars/s` for `GRU 2.0`.

![Efficiency and Speed Comparison](efficiency_and_speed_comparison.png)
![Training Convergence Comparison](training_convergence_all_versions.png)

---

## 4. Controlled Common-Dataset Insights & Decoding Ablation

Across the **`88,263` strictly leak-free `0..64` sequences**, Version 2.0 models achieve lower cross-entropy loss (`1.3956` and `1.4178` vs `2.1956` and `2.1283` on trailing-100 targets) and higher accuracy (**~`59.1%` vs ~`44.3%`** on the shared `t=159` final next-character target), even despite Version 2.0 dividing softmax probability across 96 instead of 65 classes. This confirms genuine generalization gains from multi-domain English adaptation and 160-char context on non-Shakespeare modern text.

On shared generation diversity at `T=0.8` (see [generation_quality_examples.md](generation_quality_examples.md) and chart below), note how `Version 2.0` default inference (`top_k=12`, `repetition_penalty=1.15`) vs unpenalized (`top_k=0`, `repetition_penalty=1.00`) compares:
- **LSTM 2.0 (`T=0.8`, default vs unpenalized):** TTR `0.9444` vs `0.8353`, 3-gram rep `0.1048` vs `0.1389`.
- **GRU 2.0 (`T=0.8`, default vs unpenalized):** TTR `0.9380` vs `0.8040`, 3-gram rep `0.0694` vs `0.1667`.

![Generation Diversity and Quality](generation_diversity_and_quality.png)

---

## 5. Limitations & Scientific Guardrails

1. **Model Scale Ceiling:** All four models are single-layer `128`-unit character RNNs (`115k–156k` parameters). They capture local spelling, character rhythm, and dialogue formatting (`USER:/ASSISTANT:`), not factual world knowledge or multi-sentence logical reasoning.
2. **Automated Metrics Do Not Measure Semantics:** Low cross-entropy/perplexity and high Type-Token Ratio do **not** guarantee grammatical correctness, truthfulness, or coherent plots. Higher temperatures inflate TTR even while generating misspelled pseudo-words.
3. **Out-of-Domain Asymmetry in Regime B:** Because `Version 1.0` trained exclusively on Early Modern English (Shakespeare), modern sentences inside the `0..64` leak-free subset naturally challenge `1.0` more than `2.0`.
4. **Hardware & Unlogged Baseline Training Time:** Version 1.0 wall-clock training duration was not logged (`Unavailable`); inference benchmarks reflect local CPU throughput after graph warmup and should not be compared directly to Colab GPU training throughput.
