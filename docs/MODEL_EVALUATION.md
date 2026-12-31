# Model Evaluation — Stage 4 Four-Model Comprehensive Benchmark

This document presents the complete quantitative and qualitative evaluation across all four trained model versions (**LSTM 1.0**, **GRU 1.0**, **LSTM 2.0**, and **GRU 2.0**), executed strictly read-only via [`src/stage4_evaluation.py`](../src/stage4_evaluation.py) on Windows 11 (`Windows-11-10.0.26300-SP0`, `Python 3.13.17`, `TensorFlow 2.22.0`, CPU execution). Source artifacts live in [`results_stage4/`](../results_stage4/).

---

## 1. Fair Evaluation Methodology

Because Version `1.0` (`65`-char Shakespeare vocabulary, sequence length `100`) and Version `2.0` (`96`-char multi-domain vocabulary, sequence length `160`) optimize over different output classes (`65` vs `96`) and data distributions, comparing native held-out test losses side-by-side without separation would be scientifically invalid. Stage 4 strictly separates **three evaluation regimes**:

1. **Regime A — Native Held-Out Benchmarks:** Evaluates `1.0` on `data/processed/X_test.npy` (`110,717` Shakespeare sequences, SHA-256 fingerprint `4497644dee827a92`) and `2.0` on `data/processed_enhanced/X_test.npy` (`200,285` multi-domain sequences, fingerprint `2e934d3401fd6ec9`). Best suited for **within-generation** LSTM vs GRU comparisons.
2. **Regime B — Leak-Free Common Shared-Vocabulary Subset (`88,263` sequences):** Filters `data/processed_enhanced/X_test.npy` (`200,285` rows) strictly to rows whose input and target IDs all fall in `0..64` (`125,562` rows; zero character stripping or substitution), then removes `37,299` rows overlapping Version `1.0`'s `train`/`val` arrays across `100`-character windows. Each of the remaining **`88,263` strictly unseen sequences** feeds its `100`-char suffix `X[:, 60:]` to `1.0` and full `160`-char sequence `X[:, :]` to `2.0` to predict identical ground-truth targets (`t=60..159` and `t=159`).
3. **Regime C — Latency, Throughput & Controlled Generation Diversity:** Measures batch forward passes (`batch_size=128`, 3 warmup + 10 runs), single-step `@tf.function` latency (`batch_size=1`, 5 warmup + 30 runs), compiled autoregressive generation speed (`chars/s`), and deterministic seeded text metrics across `T = 0.5, 0.8, 1.2`.

---

## 2. Complete Four-Model Quantitative Results

Exact values from [`results_stage4/model_evaluation_results.csv`](../results_stage4/model_evaluation_results.csv) and [`results_stage4/stage4_evaluation_summary.json`](../results_stage4/stage4_evaluation_summary.json):

| Metric | LSTM 1.0 | GRU 1.0 | LSTM 2.0 | GRU 2.0 |
|---|---:|---:|---:|---:|
| **Vocabulary / Context Length** | `65` / `100` | `65` / `100` | `96` / `160` | `96` / `160` |
| **Total / Trainable Parameters** | `148,289` | `115,777` | `156,256` | `123,744` |
| **Checkpoint File Size (`.keras`)** | `1.7263 MB` (`1,810,184 B`) | `1.3542 MB` (`1,420,032 B`) | `1.8175 MB` (`1,905,799 B`) | `1.4454 MB` (`1,515,645 B`) |
| **Training Duration** | `Unavailable` | `Unavailable` | `1,455.25 s` (`24.25 min`) | `1,206.22 s` (`20.10 min`) |
| **Best Validation Loss (Epoch)** | `1.5376` (`ep 2/5`) | `1.5455` (`ep 1/4`) | `1.5460` (`ep 11/12`) | `1.5702` (`ep 7/10`) |
| **Native Held-Out Test Sequences** | `110,717` *(Shakespeare)* | `110,717` *(Shakespeare)* | `200,285` *(Multi-Domain)* | `200,285` *(Multi-Domain)* |
| **Native Held-Out Test Loss** | `1.8347` | **`1.7826`** | **`1.5583`** | `1.5798` |
| **Native Held-Out Accuracy** | `0.5032` (`50.32%`) | `0.5032` (`50.32%`) | **`0.5582`** (`55.82%`) | `0.5534` (`55.34%`) |
| **Native Held-Out Perplexity** | `6.2635` | **`5.9450`** | **`4.7507`** | `4.8541` |
| **Native Eval Wall-Clock (`bs=512`)** | `20.42 s` | `21.68 s` | `61.63 s` | `64.54 s` |
| **Common `0..64` Loss (`t=60..159`)** | `2.1956` | `2.1283` | **`1.3956`** | `1.4178` |
| **Common `0..64` Acc (`t=60..159`)** | `0.4382` (`43.82%`) | `0.4446` (`44.46%`) | **`0.5927`** (`59.27%`) | `0.5891` (`58.91%`) |
| **Common Final Next-Char Loss (`t=159`)** | `2.1933` | `2.1164` | **`1.4015`** | `1.4248` |
| **Common Final Next-Char Acc (`t=159`)** | `0.4426` (`44.26%`) | `0.4500` (`45.00%`) | **`0.5915`** (`59.15%`) | `0.5876` (`58.76%`) |
| **Batch Forward Pass (`bs=128`)** | **`223.88 ms`** (±`10.63`) | `262.83 ms` (±`10.52`) | **`325.22 ms`** (±`12.13`) | `429.91 ms` (±`28.66`) |
| **Compiled Single Step (`bs=1`)** | **`2.34 ms`** | `3.07 ms` | **`4.17 ms`** | `4.72 ms` |
| **Autoregressive Gen Speed (`200` chars)** | **`265.56 chars/s`** | `222.64 chars/s` | **`181.87 chars/s`** | `160.74 chars/s` |

---

## 3. Within-Generation Analysis & Architecture Tradeoffs

- **Version 1.0 (Shakespeare, `65`-Char Vocab):** `GRU 1.0` achieved lower test loss (`1.7826` vs `1.8347`) and perplexity (`5.9450` vs `6.2635`) with `21.92%` fewer parameters (`115,777` vs `148,289`) and nearly identical character accuracy (`0.5032`). On CPU interactive inference, `LSTM 1.0` generated faster (`265.56` vs `222.64 chars/s`).
- **Version 2.0 (Multi-Domain, `96`-Char Vocab):** With `160`-character windows spanning literary prose, encyclopedia articles, stories, and `USER:`/`ASSISTANT:` dialogue, **`LSTM 2.0` outperformed `GRU 2.0`** on test loss (`1.5583` vs `1.5798`), accuracy (`55.82%` vs `55.34%`), perplexity (`4.7507` vs `4.8541`), and generation speed (`181.87` vs `160.74 chars/s`). Note also that `LSTM 2.0` continued improving through Epoch `11`, whereas `GRU 2.0` triggered early stopping at Epoch `10`.
- **Common Shared-Vocab Subset (`88,263` Sequences):** Version `2.0` models achieved ~`14.5`–`15.0` percentage points higher final-step next-character accuracy (`59.15%`/`58.76%` vs `44.26%`/`45.00%`) despite predicting over `96` classes instead of `65`, confirming effective domain adaptation alongside longer `160`-char context. Note carefully that removing Shakespeare `1.0` train/val rows leaves predominantly modern prose in the common split, placing `1.0` out-of-domain.

![Stage 4 Quantitative Summary](../results_stage4/model_comparison_metrics.png)

![Efficiency and Speed Comparison](../results_stage4/efficiency_and_speed_comparison.png)

---

## 4. Generation Diversity, Decoding Ablation & Qualitative Samples

Mean generation metrics across the `4` shared `65`-character prompts (`200` new chars each, deterministic seeded runs in [`results_stage4/generation_quality_examples.md`](../results_stage4/generation_quality_examples.md)):

| Temperature | Model | Mean Unique Chars | Mean Word TTR *(higher = diverse)* | Mean 3-Gram Rep *(lower = less repetitive)* |
|---:|---|---:|---:|---:|
| `0.5` | `LSTM 1.0` / `GRU 1.0` | `35.0` / `27.5` | `0.7986` / `0.7291` | `0.1843` / `0.2563` |
| `0.5` | `LSTM 2.0` / `GRU 2.0` *(default)* | `33.0` / `35.8` | `0.8840` / `0.9090` | `0.1578` / `0.1212` |
| `0.8` | `LSTM 1.0` / `GRU 1.0` | `41.8` / `37.2` | `0.9079` / `0.9214` | `0.1086` / `0.1048` |
| `0.8` | `LSTM 2.0` / `GRU 2.0` *(default: K=12, Rep=1.15)* | `37.2` / `41.2` | `0.9444` / `0.9380` | `0.1048` / `0.0694` |
| `0.8` | `LSTM 2.0` / `GRU 2.0` *(ablation: K=0, Rep=1.00)* | `33.5` / `29.5` | `0.8353` / `0.8040` | `0.1389` / `0.1667` |
| `1.2` | `LSTM 1.0` / `GRU 1.0` | `39.2` / `39.5` | `0.9261` / `0.9532` | `0.0808` / `0.0707` |
| `1.2` | `LSTM 2.0` / `GRU 2.0` *(default)* | `44.0` / `48.5` | `0.9775` / `0.9592` | `0.0455` / `0.0568` |

> **Ablation Takeaway:** At `T=0.8` with decoding penalties disabled (`K=0, Rep=1.00`), `LSTM 2.0` and `GRU 2.0` revert closer to conservative repetition (`0.1389` / `0.1667`), proving that default `Top-K=12` and `Repetition Penalty=1.15` substantially reduce loops during generation. For prompts with Version-`2.0`-only symbols (e.g., digits `'0'`, `'1'`, `'2'`, `'6'`, `'%'`, `'('`, `')'`, `'"'`), `1.0` models are explicitly skipped without modifying prompt characters.

![Generation Diversity and Quality](../results_stage4/generation_diversity_and_quality.png)

---

## 5. Limitations of Evaluation & Metrics

1. **Automated Metrics Do Not Verify Meaning:** Type-Token Ratio rewards novel word forms even when characters hallucinate misspelled tokens, and cross-entropy / perplexity evaluate next-character calibration rather than plot consistency or factual accuracy.
2. **Baseline Training Time Missing:** Version `1.0` wall-clock training time is marked `Unavailable` across all deliverables because `src/train_models.py` did not record elapsed training seconds.
3. **Host-Specific CPU Timing:** Latency figures (`~161–266 chars/s`) describe warmed CPU throughput on `Windows 11` rather than Colab GPU throughput.
